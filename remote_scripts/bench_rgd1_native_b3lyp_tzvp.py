#!/usr/bin/env python3
"""B6 Rebuttal: Audit RGD1 at its Native Level of Theory (B3LYP-D3 / def2-TZVP).

Evaluates:
  - `--mode top30`: Top-30 locked RGD1 TSs + Reactants at B3LYP/def2-TZVP (+ D3(BJ) if available).
  - `--mode sample`: Reaction-clean subset of RGD1-500 TSs (or full 500) at B3LYP/def2-TZVP
    with RKS, GPU external stability, and BS-UKS (plus optional SpinFlow V3.1 blind prediction).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "remote_ref", Path(__file__).resolve().parent):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_rgd1_500_gt_audit import _homo_lumo_mix_dm0, load_rgd1_large_sample  # noqa: E402
from bench_rgd1_top30_wb97mv_tzvpd import load_rgd1_reactants  # noqa: E402

HA_TO_KCAL = 627.509474
XC_NATIVE = "b3lyp"
BASIS_NATIVE = "def2-TZVP"
DF_AUX = "def2-universal-jkfit"


def _calc_d3bj_kcal(symbols: list[str], coords_ang: np.ndarray, xc: str = "b3lyp") -> float | None:
    """Optional Grimme D3(BJ) dispersion correction in Ha (geometry-only; cancels identically at fixed TS!)."""
    try:
        from pyscf import gto
        mol = gto.M(atom=list(zip(symbols, np.asarray(coords_ang).tolist())), basis="sto-3g", verbose=0)
        # Prefer dftd3 / pyscf dispersion if installed
        try:
            import dftd3.interface as d3i  # type: ignore
            Z_MAP = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17}
            BOHR = 1.8897261246257702
            disp = d3i.DispersionModel(np.array([Z_MAP[s] for s in symbols]), np.asarray(coords_ang) * BOHR)
            res = disp.get_dispersion(d3i.RationalDampingParam(method=xc), grad=False)
            return float(res["energy"])
        except Exception:
            if hasattr(mol, "energy_tot"):
                return None
            return None
    except Exception:
        return None


def _run_b3lyp_tzvp_ts(
    symbols: list[str],
    coords: np.ndarray,
    charge: int = 0,
    basis: str = BASIS_NATIVE,
    nao_df_cap: int = 1350,
    run_stab: bool = True,
    dm_spin_init: np.ndarray | None = None,
) -> dict[str, Any]:
    import cupy as cp
    from pyscf import dft, gto

    mol = gto.M(
        atom=list(zip(symbols, np.asarray(coords, dtype=np.float64).tolist())),
        basis=basis,
        charge=int(charge),
        spin=0,
        unit="Angstrom",
        verbose=0,
    )
    use_df = int(mol.nao) <= int(nao_df_cap)
    mf_r = dft.RKS(mol, xc=XC_NATIVE)
    if use_df:
        mf_r = mf_r.density_fit(auxbasis=DF_AUX)
    mf_r = mf_r.to_gpu()
    mf_r.grids.level = 3
    mf_r.conv_tol = 1e-8
    mf_r.max_cycle = 100
    mf_r.verbose = 0

    t0 = time.perf_counter()
    e_rks = float(mf_r.kernel())
    cp.cuda.Stream.null.synchronize()
    rks_wall = time.perf_counter() - t0

    mo_c_r = cp.asnumpy(mf_r.mo_coeff)
    mo_occ_r = cp.asnumpy(mf_r.mo_occ)
    mo_e_r = cp.asnumpy(mf_r.mo_energy)

    is_unstable = False
    mo_ext_g = None
    stab_wall = 0.0
    if run_stab:
        t_s = time.perf_counter()
        try:
            rks_st = dft.RKS(mol, xc=XC_NATIVE)
            if use_df:
                rks_st = rks_st.density_fit(auxbasis=DF_AUX)
            rks_st = rks_st.to_gpu()
            rks_st.grids.level = 1
            rks_st.verbose = 0
            if use_df:
                rks_st.with_df = mf_r.with_df
            rks_st.mo_coeff = cp.asarray(mo_c_r, dtype=cp.float64)
            rks_st.mo_occ = cp.asarray(mo_occ_r, dtype=cp.float64)
            rks_st.mo_energy = cp.asarray(mo_e_r, dtype=cp.float64)
            rks_st.e_tot = float(e_rks)
            _, mo_ext_g, _, stable_g = rks_st.stability(internal=False, external=True, return_status=True, nroots=1, tol=1e-3)
            cp.cuda.Stream.null.synchronize()
            is_unstable = not bool(stable_g)
        except Exception:
            mf_cpu = mf_r.to_cpu()
            mf_cpu.verbose = 0
            mf_cpu.grids.level = 0
            mf_cpu.grids.build()
            _, mo_ext_g, _, stable_c = mf_cpu.stability(internal=False, external=True, return_status=True)
            is_unstable = not bool(stable_c)
        stab_wall = time.perf_counter() - t_s

    e_uks = e_rks
    s2_uks = 0.0
    uks_wall = 0.0
    uks_cyc = 0
    uks_conv = True

    def _run_u(dm0_np: np.ndarray) -> tuple[float, float, int, bool, float]:
        t_u = time.perf_counter()
        mf_u = dft.UKS(mol, xc=XC_NATIVE)
        if use_df:
            mf_u = mf_u.density_fit(auxbasis=DF_AUX)
        mf_u = mf_u.to_gpu()
        mf_u.grids = mf_r.grids
        if use_df:
            mf_u.with_df = mf_r.with_df
        mf_u.conv_tol = 1e-8
        mf_u.max_cycle = 100
        mf_u.verbose = 0
        eu = float(mf_u.kernel(cp.asarray(dm0_np, dtype=cp.float64)))
        cp.cuda.Stream.null.synchronize()
        s2u = float(mf_u.spin_square()[0])
        return eu, s2u, int(mf_u.cycles), bool(mf_u.converged), time.perf_counter() - t_u

    if is_unstable:
        nocc = int(np.sum(mo_occ_r > 0.5))
        if isinstance(mo_ext_g, (tuple, list)) and len(mo_ext_g) == 2:
            ca = cp.asnumpy(mo_ext_g[0]) if hasattr(mo_ext_g[0], "get") else np.asarray(mo_ext_g[0], dtype=np.float64)
            cb = cp.asnumpy(mo_ext_g[1]) if hasattr(mo_ext_g[1], "get") else np.asarray(mo_ext_g[1], dtype=np.float64)
            dm0 = np.stack([ca[:, :nocc] @ ca[:, :nocc].T, cb[:, :nocc] @ cb[:, :nocc].T], axis=0)
        else:
            dm0 = _homo_lumo_mix_dm0(mo_c_r, mo_occ_r, 45.0)
        eu, s2u, cycu, convu, wu = _run_u(dm0)
        uks_wall += wu
        uks_cyc += cycu
        if convu and s2u > 0.05 and eu < e_rks - 1e-5:
            e_uks, s2_uks, uks_conv = eu, s2u, convu

    if dm_spin_init is not None:
        eu2, s2u2, cycu2, convu2, wu2 = _run_u(dm_spin_init)
        uks_wall += wu2
        if convu2 and s2u2 > 0.05 and eu2 < e_uks - 1e-5:
            e_uks, s2_uks, uks_conv, uks_cyc = eu2, s2u2, convu2, cycu2

    if s2_uks <= 0.05 and not is_unstable:
        # Also test HOMO-LUMO mix when run_stab=False or subtle instability
        if not run_stab:
            dm_hl = _homo_lumo_mix_dm0(mo_c_r, mo_occ_r, 45.0)
            eu3, s2u3, cycu3, convu3, wu3 = _run_u(dm_hl)
            uks_wall += wu3
            if convu3 and s2u3 > 0.05 and eu3 < e_uks - 1e-5:
                e_uks, s2_uks, uks_conv, uks_cyc = eu3, s2u3, convu3, cycu3

    return {
        "nao": int(mol.nao),
        "rks_e_ha": e_rks,
        "rks_conv": bool(mf_r.converged),
        "rks_cycles": int(mf_r.cycles),
        "rks_wall_s": rks_wall,
        "stab_unstable": bool(is_unstable),
        "stab_wall_s": stab_wall,
        "uks_e_ha": e_uks,
        "uks_s2": s2_uks,
        "uks_conv": bool(uks_conv),
        "uks_cycles": int(uks_cyc),
        "uks_wall_s": uks_wall,
        "ts_lock_err_kcal": max(0.0, (e_rks - e_uks) * HA_TO_KCAL),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="RGD1 Native B3LYP(-D3)/def2-TZVP Audit")
    ap.add_argument("--mode", choices=["top30", "sample"], required=True)
    ap.add_argument("--rgd1-geoms-json", default="data_local/rgd1_locked500_geoms.json")
    ap.add_argument("--top30-jsonl", default="results/audit_1000/audit_rgd1_top30_wb97mv_tzvpd.jsonl")
    ap.add_argument("--top30-reactants-json", default="data_local/rgd1_top30_reactants.json")
    ap.add_argument("--rgd1-gt-jsonl", default="results/v100_p0p1/rgd1_500_same_gpu_fair_v100.jsonl")
    ap.add_argument("--rgd1-v31-jsonl", default="results/v100_p0p1/audit_rgd1_500_v31_blind_samegpu.jsonl")
    ap.add_argument("--exclude-rxn-ids-json", default="results/ncs_v2_rebuttal/exclude_audit_rxn_ids.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--basis", default=BASIS_NATIVE)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and out_p.exists():
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows.append(r)
                if not r.get("error"):
                    done.add(str(r["rxn_id"]))

    if args.mode == "top30":
        t30 = [json.loads(l) for l in open(args.top30_jsonl, encoding="utf-8")]
        rids = [str(r["rxn_id"]) for r in t30]
        rmap = load_rgd1_reactants(rids, reactants_json=args.top30_reactants_json)
        gmap = {str(g["rxn_id"]): g for g in load_rgd1_large_sample(Path(args.rgd1_geoms_json), n_samples=500)}
        for idx, rec in enumerate(t30, 1):
            rid = str(rec["rxn_id"])
            if rid in done:
                continue
            g = gmap[rid]
            r_ent = rmap[rid]
            ts_res = _run_b3lyp_tzvp_ts(g["symbols"], g["coords"], basis=args.basis, run_stab=True)
            r_res = _run_b3lyp_tzvp_ts(r_ent["symbols"], r_ent["r_coords"], basis=args.basis, run_stab=True)
            d3_ts = _calc_d3bj_kcal(g["symbols"], g["coords"], "b3lyp")
            d3_r = _calc_d3bj_kcal(r_ent["symbols"], r_ent["r_coords"], "b3lyp")
            d3_diff_kcal = 0.0 if (d3_ts is None or d3_r is None) else float((d3_ts - d3_r) * HA_TO_KCAL)
            bar_rks = (ts_res["rks_e_ha"] - r_res["rks_e_ha"]) * HA_TO_KCAL + d3_diff_kcal
            bar_uks = (ts_res["uks_e_ha"] - r_res["uks_e_ha"]) * HA_TO_KCAL + d3_diff_kcal
            out_row = {
                "rxn_id": rid,
                "basis": args.basis,
                "xc": XC_NATIVE,
                "d3_applied": d3_ts is not None,
                "d3_barrier_shift_kcal": d3_diff_kcal,
                "ts_lock_err_b3lyp_tzvp_kcal": ts_res["ts_lock_err_kcal"],
                "ts_uks_s2": ts_res["uks_s2"],
                "r_lock_err_b3lyp_tzvp_kcal": r_res["ts_lock_err_kcal"],
                "r_uks_s2": r_res["uks_s2"],
                "r_is_closed": bool(r_res["uks_s2"] <= 0.05),
                "barrier_rks_kcal": bar_rks,
                "barrier_uks_kcal": bar_uks,
                "barrier_err_b3lyp_tzvp_kcal": bar_rks - bar_uks,
                "svp_wb97xd_err_kcal": rec.get("svp_wb97xd_err_kcal"),
                "tzvpd_wb97mv_err_kcal": rec.get("tzvpd_wb97mv_err_kcal"),
            }
            with out_p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out_row) + "\n")
            print(f"[top30 {idx:2d}/30] {rid:<14s} TS_err(B3LYP/TZVP)={out_row['ts_lock_err_b3lyp_tzvp_kcal']:6.2f} kcal (<S2>={ts_res['uks_s2']:.3f}) | R_closed={out_row['r_is_closed']} | wB97MV={rec.get('tzvpd_wb97mv_err_kcal'):6.2f}", flush=True)
    else:
        import tarfile, re
        # Identify train overlapping parent MR IDs to prioritize strictly reaction-clean subset
        geoms = load_rgd1_large_sample(Path(args.rgd1_geoms_json), n_samples=500)
        gt_map = {str(r["rxn_id"]): r for r in (json.loads(l) for l in open(args.rgd1_gt_jsonl, encoding="utf-8"))}
        v31_map = {str(r["rxn_id"]): r for r in (json.loads(l) for l in open(args.rgd1_v31_jsonl, encoding="utf-8"))}
        # Exclude train-overlapping reaction IDs if present in data_local/v3_jfit
        train_parents: set[str] = set()
        pat = re.compile(r"rgd_uks__(MR_\d+)_\d+_")
        for idx_c in range(16):
            tgz = WORKSPACE / f"data_local/v3_jfit/train_chunk_{idx_c:02d}.tgz"
            if not tgz.exists():
                continue
            with tarfile.open(tgz, "r:gz") as tf:
                f_rec = tf.extractfile(f"train_chunk_{idx_c:02d}/records.jsonl")
                if f_rec is None:
                    continue
                for raw in f_rec:
                    m = pat.search(raw.decode("utf-8", errors="ignore"))
                    if m:
                        train_parents.add(m.group(1))
        clean_geoms = [g for g in geoms if ("_".join(str(g["rxn_id"]).split("_")[:2])) not in train_parents]
        rng = random.Random(args.seed)
        rng.shuffle(clean_geoms)
        chosen = clean_geoms[: min(int(args.limit), len(clean_geoms))]
        print(f"[b3lyp_sample] clean_pool={len(clean_geoms)}/{len(geoms)} chosen={len(chosen)} basis={args.basis}", flush=True)
        for idx, g in enumerate(chosen, 1):
            rid = str(g["rxn_id"])
            if rid in done:
                continue
            res = _run_b3lyp_tzvp_ts(g["symbols"], g["coords"], basis=args.basis, run_stab=True)
            out_row = {
                "rxn_id": rid,
                "basis": args.basis,
                "xc": XC_NATIVE,
                "wb97xd_svp_err_kcal": gt_map[rid].get("closed_shell_error_kcal"),
                "wb97xd_svp_unstable": gt_map[rid].get("gpu_stab_unstable"),
                "v31_flagged": v31_map[rid].get("flagged"),
                "v31_dirad_prob": v31_map[rid].get("dirad_prob"),
                **res,
            }
            with out_p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out_row) + "\n")
            if idx % 10 == 0 or res["ts_lock_err_kcal"] > 5.0:
                print(f"[sample {idx:3d}/{len(chosen)}] {rid:<14s} B3LYP/TZVP err={res['ts_lock_err_kcal']:6.2f} kcal (<S2>={res['uks_s2']:.3f}) | wB97XD/SVP={gt_map[rid].get('closed_shell_error_kcal'):6.2f} | flag={v31_map[rid].get('flagged')}", flush=True)


if __name__ == "__main__":
    main()
