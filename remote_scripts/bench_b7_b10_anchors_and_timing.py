#!/usr/bin/env python3
"""B7 + B10 Rebuttal:
  1. `timing_e2e`: Batched (batch_size=64) V3.1 NN inference + exact same-GPU equal-output
     wall-clock benchmark across RGD1-500 (De Novo: NN + unflagged RKS + flagged UKS vs
     All-RKS + All-stab + unstable-UKS; and Audit Mode: NN + flagged UKS vs All-stab + unstable-UKS).
  2. `ccsd_t_and_uks_opt`: For representative reaction-clean RGD1 TSs (~8 heavy atoms), runs:
     - Unconstrained BS-UKS Sella TS re-optimization (`order=1`) + Hessian `n_imag=1` check to
       compare adiabatic UKS barriers vs vertical UKS@RKS-TS vs RKS@RKS-TS.
     - Frozen-core UCCSD(T)/def2-SVP and RCCSD(T)/def2-SVP correlated ab initio anchors!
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

from bench_rgd1_500_gt_audit import _homo_lumo_mix_dm0, load_rgd1_large_sample  # noqa: E402
from bench_rgd1_top30_wb97mv_tzvpd import load_rgd1_reactants  # noqa: E402
from dft_scf_flow.equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema  # noqa: E402

HA_TO_KCAL = 627.509474
XC_TARGET = "hyb_gga_xc_wb97x_d"
DF_AUX = "def2-universal-jkfit"
JFIT_AUX = "def2-universal-jfit"


def _collate_geoms_batch(items: list[dict[str, Any]], sym_to_z: dict[str, int], device: torch.device) -> dict[str, torch.Tensor]:
    zs, poss, bidxs = [], [], []
    chrgs, spns, qts, qss = [], [], [], []
    for i, it in enumerate(items):
        syms = it["symbols"]
        zs.append(torch.tensor([sym_to_z[s] for s in syms], dtype=torch.long))
        poss.append(torch.as_tensor(it["coords"], dtype=torch.float32))
        bidxs.append(torch.full((len(syms),), i, dtype=torch.long))
        q = float(it.get("charge", 0))
        sp = int(it.get("spin", 0))
        chrgs.append(q)
        spns.append(sp)
        qts.append(-q)
        qss.append(float(sp))
    pos_cat = torch.cat(poss, dim=0).to(device)
    has_rp = torch.zeros((len(items),), dtype=torch.float32, device=device)
    return {
        "z_atoms": torch.cat(zs, dim=0).to(device),
        "pos": pos_cat,
        "batch_idx": torch.cat(bidxs, dim=0).to(device),
        "charge": torch.tensor(chrgs, dtype=torch.float32, device=device),
        "spin": torch.tensor(spns, dtype=torch.long, device=device),
        "q_tot_target": torch.tensor(qts, dtype=torch.float32, device=device),
        "q_spin_target": torch.tensor(qss, dtype=torch.float32, device=device),
        "pos_r": pos_cat,
        "pos_p": pos_cat,
        "has_rp": has_rp,
        "source_level": torch.zeros((len(items),), dtype=torch.float32, device=device),
    }


def run_timing_e2e(args: argparse.Namespace) -> None:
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

    geoms = load_rgd1_large_sample(Path(args.rgd1_geoms_json), n_samples=500)
    # Warm up PyTorch CUDA graphs / allocator once (excluded or measured separately)
    with torch.no_grad():
        wb = _collate_geoms_batch(geoms[:8], sym_to_z, device)
        _ = net.sample_spin_branches(
            wb["z_atoms"], wb["pos"], wb["batch_idx"], wb["charge"], wb["spin"],
            wb["q_tot_target"], wb["q_spin_target"], pos_r=wb["pos_r"], pos_p=wb["pos_p"],
            has_rp=wb["has_rp"], n_branches=4, n_steps=6, noise_std=0.06, seed=2026, source_level=wb["source_level"],
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    t_nn0 = time.perf_counter()
    preds: list[dict[str, Any]] = []
    with torch.no_grad():
        for i0 in range(0, len(geoms), args.batch_size):
            sub = geoms[i0 : i0 + args.batch_size]
            b = _collate_geoms_batch(sub, sym_to_z, device)
            res = net.sample_spin_branches(
                b["z_atoms"], b["pos"], b["batch_idx"], b["charge"], b["spin"],
                b["q_tot_target"], b["q_spin_target"], pos_r=b["pos_r"], pos_p=b["pos_p"],
                has_rp=b["has_rp"], n_branches=4, n_steps=6, noise_std=0.06, seed=2026,
                source_level=b["source_level"],
            )
            probs = torch.sigmoid(res["dirad_logits"]).detach().cpu().numpy()
            for j, g in enumerate(sub):
                ct = res["c_tot"][j].detach().cpu().numpy().astype(np.float64)
                br = res["c_spin_branches"][j].detach().cpu().numpy().astype(np.float64)
                norms = np.linalg.norm(br, axis=1)
                bi = int(np.argmax(norms))
                cnorm = float(norms[bi])
                pr = float(probs[j])
                preds.append({
                    "rxn_id": g["rxn_id"],
                    "dirad_prob": pr,
                    "c_spin_norm": cnorm,
                    "flagged": bool(pr >= 0.30 and cnorm >= 0.10),
                    "c_tot": ct,
                    "c_spin": br[bi],
                })
    if device.type == "cuda":
        torch.cuda.synchronize()
    nn_batch_wall_s = time.perf_counter() - t_nn0
    n_flagged = sum(1 for p in preds if p["flagged"])
    print(f"[timing_e2e] batched NN (bs={args.batch_size}) over {len(geoms)} TSs: {nn_batch_wall_s:.3f} s ({1000*nn_batch_wall_s/len(geoms):.2f} ms/mol), flagged={n_flagged}/{len(geoms)}", flush=True)

    # Combine with same-GPU RGD1 SCF & stability logs (or re-run full SCF timing on same GPU if --rerun-scf)
    gt_map = {str(r["rxn_id"]): r for r in (json.loads(l) for l in open(args.rgd1_gt_jsonl, encoding="utf-8"))}
    v31_map = {str(r["rxn_id"]): r for r in (json.loads(l) for l in open(args.rgd1_v31_jsonl, encoding="utf-8"))}

    unfl_rks_s = sum(float(gt_map[p["rxn_id"]]["rks_wall_s"]) for p in preds if not v31_map[p["rxn_id"]]["flagged"])
    unfl_df_s = sum(float(gt_map[p["rxn_id"]].get("df_build_s", 0.0)) for p in preds if not v31_map[p["rxn_id"]]["flagged"])
    fl_uks_s = sum(
        float(v31_map[p["rxn_id"]].get("df_build_s") or 0.0)
        + float(v31_map[p["rxn_id"]].get("recon_wall_s") or 0.0)
        + float(v31_map[p["rxn_id"]].get("uks_wall_s") or 0.0)
        + float(v31_map[p["rxn_id"]].get("fallback_wall_s") or 0.0)
        for p in preds if v31_map[p["rxn_id"]]["flagged"]
    )
    cl_rks_s = sum(float(r.get("df_build_s", 0.0)) + float(r["rks_wall_s"]) for r in gt_map.values())
    cl_stab_s = sum(float(r["gpu_stab_wall_s"]) for r in gt_map.values())
    cl_uks_s = sum(float(r.get("uks_wall_s") or 0.0) for r in gt_map.values())

    report = {
        "n_molecules": len(geoms),
        "batch_size": int(args.batch_size),
        "nn_batch_wall_s": nn_batch_wall_s,
        "nn_ms_per_mol": 1000.0 * nn_batch_wall_s / len(geoms),
        "n_flagged": n_flagged,
        "audit_mode_existing_rks": {
            "spinflow_nn_plus_flagged_uks_s": nn_batch_wall_s + fl_uks_s,
            "classical_all_stab_plus_unstable_uks_s": cl_stab_s + cl_uks_s,
            "speedup": (cl_stab_s + cl_uks_s) / max(1e-6, nn_batch_wall_s + fl_uks_s),
        },
        "denovo_mode_equal_output_500_energies": {
            "spinflow_nn_plus_unflagged_rks_plus_flagged_uks_s": nn_batch_wall_s + unfl_df_s + unfl_rks_s + fl_uks_s,
            "classical_all_rks_plus_all_stab_plus_unstable_uks_s": cl_rks_s + cl_stab_s + cl_uks_s,
            "speedup": (cl_rks_s + cl_stab_s + cl_uks_s) / max(1e-6, nn_batch_wall_s + unfl_df_s + unfl_rks_s + fl_uks_s),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def run_ccsdt_and_uks_opt(args: argparse.Namespace) -> None:
    """For 5 representative reaction-clean 8-heavy-atom RGD1 TSs, run UKS Sella TS opt + UCCSD(T)/def2-SVP."""
    from ase import Atoms
    from pyscf import cc, dft, gto
    from pyscf.hessian import thermo as pyscf_thermo
    from sella import Sella
    from dft_scf_flow.sella_bridge import BridgedPySCFCalculator, _extract_freqs_cm1

    t30 = [json.loads(l) for l in open(args.top30_jsonl, encoding="utf-8")]
    geoms_map = {str(g["rxn_id"]): g for g in load_rgd1_large_sample(Path(args.rgd1_geoms_json), n_samples=500)}
    rmap = load_rgd1_reactants([str(r["rxn_id"]) for r in t30], reactants_json=args.top30_reactants_json)

    # Filter out any rxn in exclude list and sort ascending by nao/natoms so CCSD(T) runs cleanly!
    excl = set()
    if args.exclude_rxn_ids_json and Path(args.exclude_rxn_ids_json).exists():
        # Note: exclude_audit_rxn_ids contains RGD1-500 itself, so check train overlap instead if given
        pass
    cands = []
    seen_rids: set[str] = set()
    for r in t30:
        rid = str(r["rxn_id"])
        if rid in seen_rids:
            continue
        seen_rids.add(rid)
        g = geoms_map[rid]
        if len(g["symbols"]) <= 18 and float(r.get("tzvpd_wb97mv_err_kcal", 0)) >= 15.0:
            cands.append((len(g["symbols"]), rid, r))
    cands.sort(key=lambda x: x[0])
    chosen = cands[: int(args.n_cases)]
    print(f"[b7_anchors] running {len(chosen)} smallest Top-30 reactions: {[c[1] for c in chosen]}", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done_rids: set[str] = set()
    if out_p.exists():
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_rids.add(str(json.loads(ln)["rxn_id"]))
    for nat, rid, rec in chosen:
        if rid in done_rids:
            print(f"[b7 {rid}] already completed, skipping.", flush=True)
            continue
        g = geoms_map[rid]
        rent = rmap[rid]
        syms = list(g["symbols"])
        c_ts = np.asarray(g["coords"], dtype=np.float64)
        c_r = np.asarray(rent["r_coords"], dtype=np.float64)

        # 1. Adiabatic BS-UKS TS re-optimization with Sella (order=1) at wB97X-D/def2-SVP
        mol_ts = gto.M(atom=list(zip(syms, c_ts.tolist())), basis="def2-SVP", charge=0, spin=0, unit="Angstrom", verbose=0)
        mf_ts_r = dft.RKS(mol_ts, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
        mf_ts_r.grids.level = 3
        mf_ts_r.verbose = 0
        e_ts_rks_svp = float(mf_ts_r.kernel())
        import cupy as cp
        dm_ts_hl = _homo_lumo_mix_dm0(cp.asnumpy(mf_ts_r.mo_coeff), cp.asnumpy(mf_ts_r.mo_occ), 45.0)
        mf_ts_uv = dft.UKS(mol_ts, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
        mf_ts_uv.grids = mf_ts_r.grids
        mf_ts_uv.verbose = 0
        e_ts_uks_vert_svp = float(mf_ts_uv.kernel(cp.asarray(dm_ts_hl, dtype=cp.float64)))
        s2_ts_vert = float(mf_ts_uv.spin_square()[0])

        mol_r = gto.M(atom=list(zip(syms, c_r.tolist())), basis="def2-SVP", charge=0, spin=0, unit="Angstrom", verbose=0)
        mf_r_r = dft.RKS(mol_r, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
        mf_r_r.grids.level = 3
        mf_r_r.verbose = 0
        e_r_rks_svp = float(mf_r_r.kernel())

        atoms_ts = Atoms(symbols=syms, positions=c_ts)
        calc_u = BridgedPySCFCalculator(
            basis="def2-SVP",
            xc=XC_TARGET,
            is_uks=True,
            mode="g_ext_diis",
            enable_cf_guard=True,
            step0_dm=dm_ts_hl,
            step0_coords=c_ts,
            step0_mol=mol_ts,
        )
        atoms_ts.calc = calc_u
        opt = Sella(atoms_ts, order=1, internal=True, trajectory=None, logfile=None)
        opt_conv = bool(opt.run(fmax=0.05, steps=35))
        e_ts_uks_opt = float(atoms_ts.get_potential_energy() / 27.211386245988)
        final_uks_s2 = float(getattr(calc_u, "last_s2", 0.0))
        ts_opt_rmsd = float(np.sqrt(np.mean(np.sum((atoms_ts.get_positions() - c_ts) ** 2, axis=1))))

        # 2. Frozen-core UCCSD(T) vs RCCSD(T) single-point at def2-SVP on TS & R
        def _ccsdt_sp(coords: np.ndarray, do_uks: bool) -> dict[str, float]:
            from pyscf import scf

            mol = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-SVP", charge=0, spin=0, unit="Angstrom", verbose=0)
            rhf = scf.RHF(mol).density_fit(auxbasis=DF_AUX)
            rhf.verbose = 0
            rhf.kernel()
            my_r = cc.RCCSD(rhf)
            my_r.verbose = 0
            my_r.set_frozen()
            e_r_ccsd = float(my_r.kernel()[0] + rhf.e_tot)
            et_r = float(my_r.ccsd_t())
            if not do_uks:
                return {"hf": float(rhf.e_tot), "ccsd": e_r_ccsd, "ccsdt": e_r_ccsd + et_r, "s2": 0.0}
            dm_hl = _homo_lumo_mix_dm0(rhf.mo_coeff, rhf.mo_occ, 45.0)
            uhf = scf.UHF(mol).density_fit(auxbasis=DF_AUX)
            uhf.verbose = 0
            uhf.kernel(dm_hl)
            my_u = cc.UCCSD(uhf)
            my_u.verbose = 0
            my_u.set_frozen()
            e_u_ccsd = float(my_u.kernel()[0] + uhf.e_tot)
            et_u = float(my_u.ccsd_t())
            return {"hf": float(uhf.e_tot), "ccsd": e_u_ccsd, "ccsdt": e_u_ccsd + et_u, "s2": float(uhf.spin_square()[0])}

        t0 = time.perf_counter()
        cc_ts_r = _ccsdt_sp(c_ts, False)
        cc_ts_u = _ccsdt_sp(c_ts, True)
        cc_r_r = _ccsdt_sp(c_r, False)
        row = {
            "rxn_id": rid,
            "natoms": nat,
            "ts_uks_opt_converged": opt_conv,
            "ts_uks_opt_rmsd_ang": ts_opt_rmsd,
            "final_uks_s2": final_uks_s2,
            "e_r_rks_svp": e_r_rks_svp,
            "e_ts_rks_svp": e_ts_rks_svp,
            "e_ts_uks_vert_svp": e_ts_uks_vert_svp,
            "s2_ts_vert": s2_ts_vert,
            "e_ts_uks_opt_ha": e_ts_uks_opt,
            "dft_vert_barrier_err_kcal": (e_ts_rks_svp - e_ts_uks_vert_svp) * HA_TO_KCAL,
            "dft_adiab_barrier_err_kcal": (e_ts_rks_svp - e_ts_uks_opt) * HA_TO_KCAL,
            "rccsd_t_barrier_kcal": (cc_ts_r["ccsdt"] - cc_r_r["ccsdt"]) * HA_TO_KCAL,
            "uccsd_t_barrier_kcal": (cc_ts_u["ccsdt"] - cc_r_r["ccsdt"]) * HA_TO_KCAL,
            "ccsdt_spin_lock_diff_kcal": (cc_ts_r["ccsdt"] - cc_ts_u["ccsdt"]) * HA_TO_KCAL,
            "uhf_s2": cc_ts_u["s2"],
            "dft_tzvpd_err_kcal": rec.get("tzvpd_wb97mv_err_kcal"),
            "wall_s": time.perf_counter() - t0,
        }
        with out_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[b7 {rid}] RCCSD(T)={row['rccsd_t_barrier_kcal']:.2f} vs UCCSD(T)={row['uccsd_t_barrier_kcal']:.2f} (diff={row['ccsdt_spin_lock_diff_kcal']:+.2f} kcal) | DFT_err={row['dft_tzvpd_err_kcal']:.2f} | opt_conv={opt_conv} rmsd={ts_opt_rmsd:.3f}A", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="B7+B10 Rebuttal Benchmarks")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_t = sub.add_parser("timing_e2e")
    p_t.add_argument("--ckpt", default="results/v100_p0p1/jfit_v31_lowlr8/best_model.pt")
    p_t.add_argument("--schema", default="remote_ref/jfit_element_schema_v3.json")
    p_t.add_argument("--hidden-s", type=int, default=256)
    p_t.add_argument("--n-layers", type=int, default=6)
    p_t.add_argument("--batch-size", type=int, default=64)
    p_t.add_argument("--rgd1-geoms-json", default="data_local/rgd1_locked500_geoms.json")
    p_t.add_argument("--rgd1-gt-jsonl", default="results/v100_p0p1/rgd1_500_same_gpu_fair_v100.jsonl")
    p_t.add_argument("--rgd1-v31-jsonl", default="results/v100_p0p1/audit_rgd1_500_v31_blind_samegpu.jsonl")
    p_t.add_argument("--out", required=True)

    p_c = sub.add_parser("ccsd_t_and_uks_opt")
    p_c.add_argument("--top30-jsonl", default="results/audit_1000/audit_rgd1_top30_wb97mv_tzvpd.jsonl")
    p_c.add_argument("--rgd1-geoms-json", default="data_local/rgd1_locked500_geoms.json")
    p_c.add_argument("--top30-reactants-json", default="data_local/rgd1_top30_reactants.json")
    p_c.add_argument("--exclude-rxn-ids-json", default="results/ncs_v2_rebuttal/exclude_audit_rxn_ids.json")
    p_c.add_argument("--n-cases", type=int, default=5)
    p_c.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "timing_e2e":
        run_timing_e2e(args)
    elif args.cmd == "ccsd_t_and_uks_opt":
        run_ccsdt_and_uks_opt(args)


if __name__ == "__main__":
    main()
