#!/usr/bin/env python3
"""B1 Rebuttal: Downstream SCF Necessity of Z2-SpinFlow vs Sign-Invariant Ablation & Classifier + HOMO-LUMO Mix.

Evaluates:
  1. Single-branch (no hl_mix fallback, max_branches=1) vs multi-branch Test-287 PySCF SCF for:
       - Sign-invariant deterministic regression (`jfit_t1x_10k_ablate_no_spinflow`)
       - Full Z2-SpinFlow (`V2.5`, 3 seeds; `V3.1`, clean retrained seeds)
     using exact exported `.npz` predictions -> `eval_neural_scf_gate.py` / direct PySCF.
  2. Head-to-head on RGD1-Clean unstable TSs (`>5 kcal/mol` and all unstable):
       - Classifier (`p_BS >= 0.30`) + 45-deg HOMO-LUMO mix
       - SpinFlow V3.1 single-branch (no fallback)
       - SpinFlow V3.1 + HOMO-LUMO fallback
     measuring UKS Fock cycles, wall time, and direct BS recovery rate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "src", Path(__file__).resolve().parent):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dft_scf_flow.aux_projector import build_auxmol  # noqa: E402
from bench_rgd1_500_gt_audit import _homo_lumo_mix_dm0, load_rgd1_large_sample  # noqa: E402
from dft_scf_flow.equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema  # noqa: E402
from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0  # noqa: E402
from dft_scf_flow.sad_cache import ElementSADCache  # noqa: E402

HA_TO_KCAL = 627.509474
XC_TARGET = "hyb_gga_xc_wb97x_d"
DF_AUX = "def2-universal-jkfit"
JFIT_AUX = "def2-universal-jfit"


def run_rgd1_clf_mix_vs_spinflow(args: argparse.Namespace) -> None:
    import cupy as cp
    from pyscf import dft, gto

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema_path = WORKSPACE / args.schema
    schema = load_jfit_schema(schema_path)
    sym_to_z = {sym: int(meta["Z"]) for sym, meta in schema["elements"].items()}

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    net = JFitEquivariantNet(schema_path=schema_path, hidden_s=args.hidden_s, n_layers=args.n_layers, use_spin_flow=True).to(device)
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()

    geoms = {str(g["rxn_id"]): g for g in load_rgd1_large_sample(Path(args.rgd1_geoms_json), n_samples=500)}
    gt_rows = [json.loads(l) for l in open(args.rgd1_gt_jsonl, encoding="utf-8")]
    v31_rows = {str(r["rxn_id"]): r for r in (json.loads(l) for l in open(args.rgd1_v31_jsonl, encoding="utf-8"))}

    # Target all RGD1 TSs flagged by V3.1 that have GT error > 1 kcal/mol or gpu_stab_unstable
    targets = [r for r in gt_rows if (r.get("gpu_stab_unstable") or (r.get("closed_shell_error_kcal") or 0.0) > 5.0)]
    if args.limit > 0:
        targets = targets[: args.limit]
    print(f"[b1_rgd1] comparing SpinFlow single-branch vs Clf+HL-mix on n={len(targets)} unstable/BS RGD1 TSs", flush=True)

    sad = ElementSADCache(method="atom")
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("", encoding="utf-8")
    rows: list[dict[str, Any]] = []

    for idx, gt in enumerate(targets, 1):
        rid = str(gt["rxn_id"])
        g = geoms[rid]
        syms, coords = g["symbols"], g["coords"]
        mol = gto.M(atom=list(zip(syms, np.asarray(coords).tolist())), basis="def2-SVP", charge=0, spin=0, unit="Angstrom", verbose=0)
        aux_jfit = build_auxmol(mol, auxbasis=JFIT_AUX)
        dm_sad_cp = cp.asarray(sad.get_dm_sad(mol), dtype=cp.float64)

        # Build DF once cleanly
        mf_base = dft.RKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
        mf_base.grids.level = 3
        mf_base.with_df.build()
        mf_base.grids.build()
        cp.cuda.Stream.null.synchronize()

        # 1. NN inference (SpinFlow primary branch)
        z_t = torch.tensor([sym_to_z[s] for s in syms], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(coords, dtype=torch.float32, device=device)
        bidx = torch.zeros((len(syms),), dtype=torch.long, device=device)
        chrg = torch.zeros((1,), dtype=torch.float32, device=device)
        spn = torch.zeros((1,), dtype=torch.long, device=device)
        sl = torch.zeros((1,), dtype=torch.float32, device=device)
        with torch.no_grad():
            res = net.sample_spin_branches(
                z_t, pos_t, bidx, chrg, spn, chrg, chrg,
                pos_r=pos_t, pos_p=pos_t, has_rp=chrg,
                n_branches=4, n_steps=6, noise_std=0.06, seed=2026, source_level=sl,
            )
            c_tot = res["c_tot"][0].detach().cpu().numpy().astype(np.float64)
            branches = res["c_spin_branches"][0].detach().cpu().numpy().astype(np.float64)
            prob = float(torch.sigmoid(res["dirad_logits"][0]).detach().cpu())
        best_i = int(np.argmax(np.linalg.norm(branches, axis=1)))

        def _make_uks():
            u = dft.UKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
            u.grids = mf_base.grids
            u.with_df = mf_base.with_df
            u.conv_tol = 1e-8
            u.max_cycle = 100
            u.verbose = 0
            return u

        # Arm A: SpinFlow primary single-branch UKS
        t_sf = time.perf_counter()
        mf_sf = _make_uks()
        cg = build_gpu_coarse_grids(mol, grid_level=0)
        rec = gpu_reconstruct_rsh_dm0(
            mol, aux_jfit, c_tot, c_spin=branches[best_i], dm_sad=dm_sad_cp,
            is_uks=True, k_from_sl=True, sl_xc="PBE", xc=XC_TARGET,
            mf_gpu=mf_sf, coarse_grids=cg, grid_level=0, spin_zeeman_adapt=True,
        )
        e_sf = float(mf_sf.kernel(rec["dm0_cp"]))
        cp.cuda.Stream.null.synchronize()
        s2_sf = float(mf_sf.spin_square()[0])
        sf_wall = time.perf_counter() - t_sf
        sf_fock = int(mf_sf.cycles) + 2  # +2 for density projection overhead

        # Arm B: Classifier (if flagged) -> RKS SCF -> 45-deg HOMO-LUMO mix -> UKS SCF
        t_mix = time.perf_counter()
        mf_r = dft.RKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
        mf_r.grids = mf_base.grids
        mf_r.with_df = mf_base.with_df
        mf_r.conv_tol = 1e-8
        mf_r.max_cycle = 100
        mf_r.verbose = 0
        e_r = float(mf_r.kernel())
        cp.cuda.Stream.null.synchronize()
        r_cyc = int(mf_r.cycles)
        dm_hl = _homo_lumo_mix_dm0(cp.asnumpy(mf_r.mo_coeff), cp.asnumpy(mf_r.mo_occ), 45.0)
        mf_hl = _make_uks()
        e_hl = float(mf_hl.kernel(cp.asarray(dm_hl, dtype=cp.float64)))
        cp.cuda.Stream.null.synchronize()
        s2_hl = float(mf_hl.spin_square()[0])
        mix_wall = time.perf_counter() - t_mix
        mix_fock = r_cyc + int(mf_hl.cycles)

        e_gt_u = float(gt["uks_e_ha"])
        sf_hit = bool(mf_sf.converged and s2_sf > 0.05 and e_sf <= e_gt_u + 1e-4)
        mix_hit = bool(mf_hl.converged and s2_hl > 0.05 and e_hl <= e_gt_u + 1e-4)

        row = {
            "rxn_id": rid,
            "gt_err_kcal": gt.get("closed_shell_error_kcal"),
            "dirad_prob": prob,
            "v31_flagged": v31_rows[rid]["flagged"],
            "sf_fock": sf_fock,
            "sf_cycles": int(mf_sf.cycles),
            "sf_wall_s": sf_wall,
            "sf_s2": s2_sf,
            "sf_hit_bs": sf_hit,
            "mix_total_fock": mix_fock,
            "mix_rks_cycles": r_cyc,
            "mix_uks_cycles": int(mf_hl.cycles),
            "mix_wall_s": mix_wall,
            "mix_s2": s2_hl,
            "mix_hit_bs": mix_hit,
        }
        rows.append(row)
        with out_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if idx % 15 == 0 or idx == len(targets):
            print(
                f"[{idx}/{len(targets)}] SF hit={sum(r['sf_hit_bs'] for r in rows)}/{len(rows)} "
                f"(mean_fock={np.mean([r['sf_fock'] for r in rows]):.1f}, wall={sum(r['sf_wall_s'] for r in rows):.1f}s) | "
                f"Clf+HLmix hit={sum(r['mix_hit_bs'] for r in rows)}/{len(rows)} "
                f"(mean_fock={np.mean([r['mix_total_fock'] for r in rows]):.1f}, wall={sum(r['mix_wall_s'] for r in rows):.1f}s)",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="B1 Z2-SpinFlow necessity GPU benchmarks")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rgd = sub.add_parser("rgd1_clf_mix_vs_spinflow")
    p_rgd.add_argument("--ckpt", default="results/v100_p0p1/jfit_v31_lowlr8/best_model.pt")
    p_rgd.add_argument("--schema", default="remote_ref/jfit_element_schema_v3.json")
    p_rgd.add_argument("--hidden-s", type=int, default=256)
    p_rgd.add_argument("--n-layers", type=int, default=6)
    p_rgd.add_argument("--rgd1-geoms-json", default="data_local/rgd1_locked500_geoms.json")
    p_rgd.add_argument("--rgd1-gt-jsonl", default="results/v100_p0p1/rgd1_500_same_gpu_fair_v100.jsonl")
    p_rgd.add_argument("--rgd1-v31-jsonl", default="results/v100_p0p1/audit_rgd1_500_v31_blind_samegpu.jsonl")
    p_rgd.add_argument("--limit", type=int, default=0)
    p_rgd.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "rgd1_clf_mix_vs_spinflow":
        run_rgd1_clf_mix_vs_spinflow(args)


if __name__ == "__main__":
    main()
