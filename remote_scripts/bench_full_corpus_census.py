#!/usr/bin/env python3
"""Full-Corpus Zero-DFT Spin-Symmetry-Locking Census & Verification:
  1. `rgd1_177k`: Scans all 176,992 RGD1 reactions (batch_size=128, pure geometry) ->
     per-heavy-atom scaling curve (3..10 heavy atoms), zero-overlap corpus flag rates,
     plus exact DFT verification at BOTH wB97X-D/def2-SVP and native B3LYP/def2-TZVP on
     the Top-25 unseen highest-risk TSs (+ reactants).
  2. `omol25_5k`: Scans strictly disjoint ~5,000 OMol25 reactive M_S=0 frames ->
     blind recall on official open-shell frames + Stage-A (wB97X-D/SVP) & Stage-B
     (exact wB97M-V/def2-TZVPD+VV10 + PySCF RKS parity) hunt vs official ORCA `.gbw`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "src", Path(__file__).resolve().parent):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_rgd1_native_b3lyp_tzvp import _run_b3lyp_tzvp_ts  # noqa: E402
from bench_rgd1_500_gt_audit import _homo_lumo_mix_dm0  # noqa: E402
from dft_scf_flow.equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema  # noqa: E402
from dft_scf_flow.orca_density_converter import V3_MAIN_GROUP_ELEMENTS  # noqa: E402

HA_TO_KCAL = 627.509474
DF_AUX = "def2-universal-jkfit"
Z_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I",
}


def _load_v31_net(ckpt_path: str | Path, schema_path: str | Path, device: torch.device) -> tuple[JFitEquivariantNet, dict[str, int]]:
    schema = load_jfit_schema(schema_path)
    sym_to_z = {sym: int(meta["Z"]) for sym, meta in schema["elements"].items()}
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cargs = ckpt.get("args", {})
    net = JFitEquivariantNet(
        schema_path=schema_path,
        hidden_s=int(cargs.get("hidden_s", 256)),
        n_layers=int(cargs.get("n_layers", 6)),
        use_spin_flow=bool(cargs.get("use_spin_flow", True)),
    ).to(device)
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()
    return net, sym_to_z


def _run_wb97xd_svp_pair(symbols: list[str], coords: np.ndarray, charge: int = 0) -> dict[str, Any]:
    import cupy as cp
    from pyscf import dft, gto

    mol = gto.M(atom=list(zip(symbols, coords.tolist())), basis="def2-SVP", charge=charge, spin=0, unit="Angstrom", verbose=0)
    if any(gto.charge(s) > 36 for s in symbols):
        mol.ecp = "def2-SVP"
        mol.build()
    mf_r = dft.RKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis=DF_AUX).to_gpu()
    mf_r.grids.level = 3
    mf_r.conv_tol = 1e-8
    mf_r.max_cycle = 100
    mf_r.verbose = 0
    er = float(mf_r.kernel())
    cp.cuda.Stream.null.synchronize()

    dm_hl = _homo_lumo_mix_dm0(cp.asnumpy(mf_r.mo_coeff), cp.asnumpy(mf_r.mo_occ), 45.0)
    mf_u = dft.UKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis=DF_AUX).to_gpu()
    mf_u.grids = mf_r.grids
    mf_u.with_df = mf_r.with_df
    mf_u.conv_tol = 1e-8
    mf_u.max_cycle = 100
    mf_u.verbose = 0
    eu = float(mf_u.kernel(cp.asarray(dm_hl, dtype=cp.float64)))
    cp.cuda.Stream.null.synchronize()
    s2 = float(mf_u.spin_square()[0])
    dm_u_np = cp.asnumpy(mf_u.make_rdm1()) if (mf_u.converged and s2 > 0.05 and eu < er - 1e-5) else None
    mf_r.with_df.reset()
    cp.get_default_memory_pool().free_all_blocks()
    return {
        "rks_e_ha": er,
        "uks_e_ha": eu,
        "s2": s2,
        "conv": bool(mf_u.converged),
        "drop_kcal": max(0.0, (er - eu) * HA_TO_KCAL) if dm_u_np is not None else 0.0,
        "dm_u_np": dm_u_np,
    }


def run_rgd1_177k(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, sym_to_z = _load_v31_net(args.ckpt, args.schema, device)

    z = np.load(args.rgd1_177k_npz, allow_pickle=False)
    rxn_ids = [b.decode("ascii") for b in z["rxn_id"]]
    z_all = z["z_atoms"].astype(np.int64)
    pos_all = z["ts_coords"].astype(np.float32)
    rpos_all = z["r_coords"].astype(np.float32)
    offs = z["atom_offset"].astype(np.int64)
    n_heavy = z["n_heavy"].astype(np.int64)
    in_v3 = z["in_v3_parent"].astype(bool)
    n_rxns = len(rxn_ids)

    # Atomic Z -> model index LUT
    z_lut = np.zeros(120, dtype=np.int64)
    for sym, idx in sym_to_z.items():
        # standard atomic numbers
        pass
    # Map using schema elements directly
    schema = load_jfit_schema(args.schema)
    for meta in schema["elements"].values():
        zv = int(meta["Z"])
        sym = Z_TO_SYM.get(zv)
        if sym in sym_to_z:
            z_lut[zv] = sym_to_z[sym]

    probs = np.zeros(n_rxns, dtype=np.float32)
    bs = int(args.batch_size)

    # CUDA warmup
    with torch.no_grad():
        i1 = int(offs[min(8, n_rxns)])
        zt = torch.from_numpy(z_lut[z_all[:i1]]).to(device)
        pt = torch.from_numpy(pos_all[:i1]).to(device)
        bi = torch.cat([torch.full((int(offs[k + 1] - offs[k]),), k, dtype=torch.long) for k in range(min(8, n_rxns))]).to(device)
        m = min(8, n_rxns)
        _ = net.forward_backbone(
            zt, pt, bi, torch.zeros(m, device=device), torch.zeros(m, dtype=torch.long, device=device),
            torch.zeros(m, device=device), torch.zeros(m, device=device),
            pos_r=pt, pos_p=pt, has_rp=torch.zeros(m, device=device), source_level=torch.zeros(m, device=device),
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n_rxns, bs):
            end = min(n_rxns, start + bs)
            m = end - start
            a0, a1 = int(offs[start]), int(offs[end])
            lengths = np.diff(offs[start : end + 1])
            b_np = np.repeat(np.arange(m, dtype=np.int64), lengths)
            zt = torch.from_numpy(z_lut[z_all[a0:a1]]).to(device)
            pt = torch.from_numpy(pos_all[a0:a1]).to(device)
            bi = torch.from_numpy(b_np).to(device)
            chrg = torch.zeros((m,), dtype=torch.float32, device=device)
            spn = torch.zeros((m,), dtype=torch.long, device=device)
            sl = torch.zeros((m,), dtype=torch.float32, device=device)
            out = net.forward_backbone(
                zt, pt, bi, chrg, spn, chrg, chrg,
                pos_r=pt, pos_p=pt, has_rp=chrg, source_level=sl,
            )
            probs[start:end] = torch.sigmoid(out["dirad_logits"]).detach().cpu().numpy()
            if (start // bs) % 250 == 0 and start > 0:
                print(f"[rgd1_177k] {end}/{n_rxns} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_scan = time.perf_counter() - t0
    print(f"[rgd1_177k] COMPLETE: scanned {n_rxns} TSs in {wall_scan:.2f}s ({1000*wall_scan/n_rxns:.3f} ms/mol)", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "rgd1_177k_probs.npz",
        rxn_id=z["rxn_id"],
        n_heavy=z["n_heavy"],
        in_v3_parent=z["in_v3_parent"],
        dirad_prob=probs,
    )

    clean_mask = ~in_v3
    by_nh: dict[int, dict[str, Any]] = {}
    for nh in sorted(set(n_heavy.tolist())):
        m_nh = clean_mask & (n_heavy == nh)
        n_c = int(m_nh.sum())
        if n_c == 0:
            continue
        p_c = probs[m_nh]
        by_nh[int(nh)] = {
            "n_clean": n_c,
            "flag_p30": int((p_c >= 0.30).sum()),
            "rate_p30": float((p_c >= 0.30).mean()),
            "flag_p50": int((p_c >= 0.50).sum()),
            "rate_p50": float((p_c >= 0.50).mean()),
            "flag_p90": int((p_c >= 0.90).sum()),
            "rate_p90": float((p_c >= 0.90).mean()),
        }

    summary = {
        "n_total": int(n_rxns),
        "n_zero_overlap": int(clean_mask.sum()),
        "wall_s": wall_scan,
        "ms_per_mol": 1000.0 * wall_scan / n_rxns,
        "all_rates": {
            "p30": int((probs >= 0.30).sum()),
            "p50": int((probs >= 0.50).sum()),
            "p80": int((probs >= 0.80).sum()),
            "p95": int((probs >= 0.95).sum()),
        },
        "clean_rates": {
            "n_clean": int(clean_mask.sum()),
            "p30": int((probs[clean_mask] >= 0.30).sum()),
            "p30_frac": float((probs[clean_mask] >= 0.30).mean()),
            "p50": int((probs[clean_mask] >= 0.50).sum()),
            "p50_frac": float((probs[clean_mask] >= 0.50).mean()),
            "p80": int((probs[clean_mask] >= 0.80).sum()),
            "p95": int((probs[clean_mask] >= 0.95).sum()),
        },
        "by_n_heavy_clean": by_nh,
    }
    (out_dir / "rgd1_177k_census_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Select Top-25 brand-new unseen high-risk reactions across the 177k corpus (exclude clean500 so all 25 are new!)
    excl_rids = set()
    if args.clean500_json and Path(args.clean500_json).exists():
        excl_rids = {str(g["rxn_id"]) for g in json.loads(Path(args.clean500_json).read_text())}
    cand_idx = [i for i in np.argsort(-probs) if (not in_v3[i]) and (rxn_ids[i] not in excl_rids) and n_heavy[i] >= 8]
    # Diversify parent MR_ families
    seen_par: set[str] = set()
    top_idx: list[int] = []
    for i in cand_idx:
        par = "_".join(rxn_ids[i].split("_")[:2])
        if par in seen_par:
            continue
        seen_par.add(par)
        top_idx.append(int(i))
        if len(top_idx) >= int(args.verify_top_k):
            break

    ver_out = out_dir / "rgd1_177k_top25_verified.jsonl"
    ver_out.write_text("", encoding="utf-8")
    for rank, i in enumerate(top_idx, 1):
        rid = rxn_ids[i]
        a0, a1 = int(offs[i]), int(offs[i + 1])
        syms = [Z_TO_SYM[int(zv)] for zv in z_all[a0:a1]]
        c_ts = pos_all[a0:a1].astype(np.float64)
        c_r = rpos_all[a0:a1].astype(np.float64)

        svp_ts = _run_wb97xd_svp_pair(syms, c_ts, 0)
        b3_ts = _run_b3lyp_tzvp_ts(syms, c_ts, basis="def2-TZVP", run_stab=True)
        b3_r = _run_b3lyp_tzvp_ts(syms, c_r, basis="def2-TZVP", run_stab=True)
        row = {
            "rank": rank,
            "rxn_id": rid,
            "natoms": len(syms),
            "n_heavy": int(n_heavy[i]),
            "dirad_prob": float(probs[i]),
            "wb97xd_svp_err_kcal": float(svp_ts["drop_kcal"]),
            "wb97xd_svp_s2": float(svp_ts["s2"]),
            "b3lyp_tzvp_err_kcal": float(b3_ts["ts_lock_err_kcal"]),
            "b3lyp_tzvp_s2": float(b3_ts["uks_s2"]),
            "b3lyp_tzvp_r_closed": bool(b3_r["uks_s2"] <= 0.05),
        }
        with ver_out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[177k Top {rank:2d}/{len(top_idx)}] {rid:<14s} p={probs[i]:.4f} | SVP(wB97XD)={row['wb97xd_svp_err_kcal']:5.2f} kcal | Native B3LYP/TZVP={row['b3lyp_tzvp_err_kcal']:5.2f} kcal (R_closed={row['b3lyp_tzvp_r_closed']})", flush=True)


def run_omol25_5k(args: argparse.Namespace) -> None:
    import cupy as cp
    from pyscf import dft, gto, scf

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, sym_to_z = _load_v31_net(args.ckpt, args.schema, device)

    with gzip.open(args.omol25_clean_gz, "rt", encoding="utf-8") as f:
        all_rows = json.load(f)
    ms0_rows = [r for r in all_rows if int(r["spin"]) == 0 and abs(int(r["charge"])) <= 1 and set(r["symbols"]).issubset(V3_MAIN_GROUP_ELEMENTS)]

    # Batched NN forward_backbone across all M_S=0 clean frames
    probs = np.zeros(len(ms0_rows), dtype=np.float32)
    bs = int(args.batch_size)
    t0 = time.perf_counter()
    with torch.no_grad():
        for i0 in range(0, len(ms0_rows), bs):
            sub = ms0_rows[i0 : i0 + bs]
            zs, poss, bidxs, chrgs, spns, qts, qss = [], [], [], [], [], [], []
            for j, r in enumerate(sub):
                syms = r["symbols"]
                zs.append(torch.tensor([sym_to_z[s] for s in syms], dtype=torch.long))
                poss.append(torch.as_tensor(r["coords"], dtype=torch.float32))
                bidxs.append(torch.full((len(syms),), j, dtype=torch.long))
                q = float(r["charge"])
                chrgs.append(q); spns.append(0); qts.append(-q); qss.append(0.0)
            pcat = torch.cat(poss, dim=0).to(device)
            m = len(sub)
            out = net.forward_backbone(
                torch.cat(zs, dim=0).to(device), pcat, torch.cat(bidxs, dim=0).to(device),
                torch.tensor(chrgs, device=device), torch.tensor(spns, dtype=torch.long, device=device),
                torch.tensor(qts, device=device), torch.tensor(qss, device=device),
                pos_r=pcat, pos_p=pcat, has_rp=torch.zeros(m, device=device), source_level=torch.ones(m, device=device),
            )
            probs[i0 : i0 + m] = torch.sigmoid(out["dirad_logits"]).detach().cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    nn_wall = time.perf_counter() - t0

    for r, p in zip(ms0_rows, probs):
        r["dirad_prob"] = float(p)

    # 1. Official BS recall
    official_bs = [r for r in ms0_rows if r["orca_is_uks"] and r["orca_s2"] >= 0.05]
    official_cl = [r for r in ms0_rows if (not r["orca_is_uks"]) or r["orca_s2"] < 0.01]
    bs_rec30 = sum(1 for r in official_bs if r["dirad_prob"] >= 0.30)

    # 2. Hunt hidden BS failures inside official closed-shell frames
    cands = sorted(
        [r for r in official_cl if r["dirad_prob"] >= 0.30 and r.get("orca_energy_ha") is not None and len(r["symbols"]) <= 65],
        key=lambda r: r["dirad_prob"],
        reverse=True,
    )[: int(args.verify_top_k)]
    print(f"[omol25_5k] clean M_S=0={len(ms0_rows)} (bs={len(official_bs)}, closed={len(official_cl)}) scanned in {nn_wall:.2f}s | bs_recall@0.30={bs_rec30}/{len(official_bs)} | verifying Top-{len(cands)} closed ORCA frames", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ver_p = out_dir / "omol25_hunt5k_verified.jsonl"
    ver_p.write_text("", encoding="utf-8")

    n_svp_hits = n_gbw_beats = 0
    for idx, r in enumerate(cands, 1):
        syms = r["symbols"]
        coords = np.asarray(r["coords"], dtype=np.float64)
        chg = int(r["charge"])
        orca_e = float(r["orca_energy_ha"])
        row: dict[str, Any] = {
            "rank": idx,
            "sample_id": r["sample_id"],
            "source": r["source"],
            "natoms": len(syms),
            "charge": chg,
            "dirad_prob": r["dirad_prob"],
            "orca_energy_ha": orca_e,
            "orca_s2": r["orca_s2"],
            "verified_beats_official_gbw": False,
            "error": None,
        }
        try:
            mol_s = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-SVP", charge=chg, spin=0, unit="Angstrom", verbose=0)
            if any(gto.charge(s) > 36 for s in syms):
                mol_s.ecp = "def2-SVP"
                mol_s.build()
            svp = _run_wb97xd_svp_pair(syms, coords, chg)
            row["svp_drop_kcal"] = svp["drop_kcal"]
            row["svp_s2"] = svp["s2"]
            if svp["dm_u_np"] is not None and svp["drop_kcal"] > 1.0:
                n_svp_hits += 1
                mol_tz = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-TZVPD", charge=chg, spin=0, unit="Angstrom", verbose=0)
                if any(gto.charge(s) > 36 for s in syms):
                    mol_tz.ecp = "def2-TZVPD"
                    mol_tz.build()
                use_df = int(mol_tz.nao) <= 1350
                mf_mv = dft.UKS(mol_tz, xc="wb97m_v")
                if use_df:
                    mf_mv = mf_mv.density_fit(auxbasis=DF_AUX)
                mf_mv = mf_mv.to_gpu()
                mf_mv.nlc = "VV10"; mf_mv.grids.level = 3; mf_mv.nlcgrids.level = 1
                mf_mv.conv_tol = 1e-8; mf_mv.max_cycle = 100; mf_mv.verbose = 0
                dma = scf.addons.project_dm_nr2nr(mol_s, svp["dm_u_np"][0], mol_tz)
                dmb = scf.addons.project_dm_nr2nr(mol_s, svp["dm_u_np"][1], mol_tz)
                e_mv = float(mf_mv.kernel(cp.asarray(np.stack([dma, dmb], axis=0), dtype=cp.float64)))
                cp.cuda.Stream.null.synchronize()
                s2_mv = float(mf_mv.spin_square()[0])
                drop_gbw = (orca_e - e_mv) * HA_TO_KCAL
                row["wb97mv_s2"] = s2_mv
                row["wb97mv_e_ha"] = e_mv
                row["wb97mv_drop_vs_orca_kcal"] = drop_gbw
                if mf_mv.converged and s2_mv > 0.05 and drop_gbw > 1.0:
                    row["verified_beats_official_gbw"] = True
                    n_gbw_beats += 1
                    # PySCF closed-shell RKS parity check
                    mf_mr = dft.RKS(mol_tz, xc="wb97m_v")
                    if use_df:
                        mf_mr = mf_mr.density_fit(auxbasis=DF_AUX)
                    mf_mr = mf_mr.to_gpu()
                    mf_mr.nlc = "VV10"; mf_mr.grids.level = 3; mf_mr.nlcgrids.level = 1
                    mf_mr.conv_tol = 1e-8; mf_mr.max_cycle = 100; mf_mr.verbose = 0
                    e_mr = float(mf_mr.kernel())
                    row["pyscf_rks_minus_orca_mha"] = (e_mr - orca_e) * 1000.0
                    if use_df and getattr(mf_mr, "with_df", None) is not None:
                        mf_mr.with_df.reset()
                if use_df and getattr(mf_mv, "with_df", None) is not None:
                    mf_mv.with_df.reset()
                cp.get_default_memory_pool().free_all_blocks()
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"

        with ver_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[omol25_5k {idx:2d}/{len(cands)}] {r['source'][:38]:38s} p={r['dirad_prob']:.3f} svp={row.get('svp_drop_kcal',0):6.2f} mv_vs_gbw={row.get('wb97mv_drop_vs_orca_kcal',0):6.2f} beat={row['verified_beats_official_gbw']} err={row['error']}", flush=True)

    summary = {
        "n_total_clean": len(all_rows),
        "n_ms0_clean": len(ms0_rows),
        "n_official_bs": len(official_bs),
        "n_official_closed": len(official_cl),
        "nn_wall_s": nn_wall,
        "nn_ms_per_mol": 1000.0 * nn_wall / max(1, len(ms0_rows)),
        "bs_recall_p30": bs_rec30,
        "n_closed_flagged_p30": sum(1 for r in official_cl if r["dirad_prob"] >= 0.30),
        "n_candidates_verified": len(cands),
        "n_svp_hits": n_svp_hits,
        "n_verified_beats_official_gbw": n_gbw_beats,
    }
    (out_dir / "omol25_hunt5k_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-Corpus RGD1-177k and OMol25-5k Census")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("rgd1_177k")
    p1.add_argument("--ckpt", default="data/best_model_v31_lowlr8.pt")
    p1.add_argument("--schema", default="remote_ref/jfit_element_schema_v3.json")
    p1.add_argument("--rgd1-177k-npz", default="data/rgd1_all_177k.npz")
    p1.add_argument("--clean500-json", default="data/rgd1_clean500_geoms.json")
    p1.add_argument("--batch-size", type=int, default=128)
    p1.add_argument("--verify-top-k", type=int, default=25)
    p1.add_argument("--out-dir", default="out/ncs_v2_rebuttal")

    p2 = sub.add_parser("omol25_5k")
    p2.add_argument("--ckpt", default="data/best_model_v31_lowlr8.pt")
    p2.add_argument("--schema", default="remote_ref/jfit_element_schema_v3.json")
    p2.add_argument("--omol25-clean-gz", default="data/omol25_hunt5k_clean.json.gz")
    p2.add_argument("--batch-size", type=int, default=64)
    p2.add_argument("--verify-top-k", type=int, default=35)
    p2.add_argument("--out-dir", default="out/ncs_v2_rebuttal")

    args = ap.parse_args()
    if args.cmd == "rgd1_177k":
        run_rgd1_177k(args)
    elif args.cmd == "omol25_5k":
        run_omol25_5k(args)


if __name__ == "__main__":
    main()
