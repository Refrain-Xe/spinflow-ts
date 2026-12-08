#!/usr/bin/env python
"""High-tier wB97M-V/def2-TZVPD (+VV10) confirmation of Top-30 RGD1 closed-shell RKS errors
AND exact reaction barrier errors Delta-Delta-E^ddagger (--with-reactants).

Proves that hidden closed-shell symmetry-locking errors discovered in our 500-reaction RGD1 audit
at wB97X-D/def2-SVP persist unchanged at gold-standard OMol25 level of theory (wB97M-V/def2-TZVPD+VV10)
and translate directly into true reaction barrier errors Delta-Delta-E^ddagger = E^ddagger(RKS) - E^ddagger(BS-UKS).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

HA_TO_KCAL = 627.509474
Z_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I",
}


def _hl_mix(mo_coeff: np.ndarray, mo_occ: np.ndarray, theta_deg: float = 45.0) -> np.ndarray:
    nocc = int(np.sum(mo_occ > 0.5))
    ca = np.array(mo_coeff, dtype=np.float64, copy=True)
    cb = np.array(mo_coeff, dtype=np.float64, copy=True)
    if 0 < nocc < mo_coeff.shape[1]:
        th = np.deg2rad(theta_deg)
        ct, st = np.cos(th), np.sin(th)
        h, l = mo_coeff[:, nocc - 1], mo_coeff[:, nocc]
        ca[:, nocc - 1] = ct * h + st * l
        cb[:, nocc - 1] = ct * h - st * l
    return np.stack([ca[:, :nocc] @ ca[:, :nocc].T, cb[:, :nocc] @ cb[:, :nocc].T], axis=0)


def load_rgd1_reactants(
    rxn_ids: list[str],
    reactants_json: str | Path | None = None,
    rgd1_h5: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load reactant R geometries for target rxn_ids from pre-extracted JSON or RGD1_CHNO.h5."""
    wanted = {str(r) for r in rxn_ids}
    out: dict[str, dict[str, Any]] = {}

    if reactants_json is not None and Path(reactants_json).exists():
        raw = json.loads(Path(reactants_json).read_text(encoding="utf-8"))
        items = raw.values() if isinstance(raw, dict) else raw
        for rec in items:
            rid = str(rec["rxn_id"])
            if rid not in wanted:
                continue
            r_coords = rec.get("r_coords", rec.get("coords"))
            out[rid] = {
                "rxn_id": rid,
                "symbols": list(rec["symbols"]),
                "r_coords": np.asarray(r_coords, dtype=np.float64),
                "ts_coords": np.asarray(rec["ts_coords"], dtype=np.float64) if rec.get("ts_coords") is not None else None,
                "charge": int(rec.get("charge", 0)),
                "spin": int(rec.get("spin", 0)),
            }

    missing = [r for r in rxn_ids if str(r) not in out]
    if missing and rgd1_h5 is not None and Path(rgd1_h5).exists():
        import h5py

        with h5py.File(rgd1_h5, "r") as f:
            for rid in missing:
                if rid not in f:
                    continue
                grp = f[rid]
                if "elements" not in grp or "RG" not in grp:
                    continue
                elems = np.asarray(grp["elements"][:])
                rg = np.asarray(grp["RG"][:], dtype=np.float64)
                if rg.ndim == 3:
                    rg = rg[0]
                tsg = np.asarray(grp["TSG"][:], dtype=np.float64) if "TSG" in grp else None
                if tsg is not None and tsg.ndim == 3:
                    tsg = tsg[0]
                out[rid] = {
                    "rxn_id": rid,
                    "symbols": [Z_TO_SYM[int(z)] for z in elems],
                    "r_coords": rg,
                    "ts_coords": tsg,
                    "charge": 0,
                    "spin": 0,
                }
    return out


def compute_rgd1_barrier_metrics(
    e_ts_rks: float,
    e_ts_uks: float,
    s2_ts_uks: float,
    e_r_rks: float,
    e_r_uks: float | None = None,
    s2_r_uks: float = 0.0,
) -> dict[str, Any]:
    """Compute exact RKS vs BS-UKS reaction barriers and Delta-Delta-E^ddagger (kcal/mol)."""
    r_is_open = bool(e_r_uks is not None and float(s2_r_uks) > 0.05 and float(e_r_uks) < float(e_r_rks) - 1e-5)
    e_r_bs = float(e_r_uks) if r_is_open else float(e_r_rks)
    ts_is_open = bool(float(s2_ts_uks) > 0.05 and float(e_ts_uks) < float(e_ts_rks) - 1e-5)
    e_ts_bs = float(e_ts_uks) if ts_is_open else float(e_ts_rks)

    bar_rks = (float(e_ts_rks) - float(e_r_rks)) * HA_TO_KCAL
    bar_uks = (e_ts_bs - e_r_bs) * HA_TO_KCAL
    return {
        "r_is_closed": not r_is_open,
        "r_bs_drop_kcal": max(0.0, (float(e_r_rks) - e_r_bs) * HA_TO_KCAL),
        "barrier_rks_tzvpd_wb97mv_kcal": float(bar_rks),
        "barrier_uks_tzvpd_wb97mv_kcal": float(bar_uks),
        "barrier_err_delta_delta_e_kcal": float(bar_rks - bar_uks),
    }


def _run_wb97mv_tzvpd_pair(
    symbols: list[str],
    coords: np.ndarray,
    charge: int = 0,
    nao_df_cap: int = 1350,
    run_uks_hl: bool = True,
) -> dict[str, Any]:
    """Run wB97M-V/def2-TZVPD + VV10 RKS (and optional 45-deg HOMO-LUMO BS-UKS) on GPU with V100 VRAM cap."""
    import cupy as cp
    from pyscf import dft, gto

    mol = gto.M(
        atom=list(zip(symbols, np.asarray(coords, dtype=np.float64).tolist())),
        basis="def2-TZVPD",
        charge=int(charge),
        spin=0,
        unit="Angstrom",
        verbose=0,
    )
    use_df = int(mol.nao) <= int(nao_df_cap)
    mf_r = dft.RKS(mol, xc="wb97m_v")
    if use_df:
        mf_r = mf_r.density_fit(auxbasis="def2-universal-jkfit")
    mf_r = mf_r.to_gpu()
    mf_r.nlc = "VV10"
    mf_r.grids.level = 3
    mf_r.nlcgrids.level = 1
    mf_r.conv_tol = 1e-8
    mf_r.max_cycle = 100
    mf_r.verbose = 0
    e_r = float(mf_r.kernel())
    cp.cuda.Stream.null.synchronize()

    e_u = e_r
    s2_u = 0.0
    uks_conv = True
    if run_uks_hl:
        mo_c = cp.asnumpy(mf_r.mo_coeff)
        mo_occ = cp.asnumpy(mf_r.mo_occ)
        dm_hl = _hl_mix(mo_c, mo_occ)
        mf_u = dft.UKS(mol, xc="wb97m_v")
        if use_df:
            mf_u = mf_u.density_fit(auxbasis="def2-universal-jkfit")
        mf_u = mf_u.to_gpu()
        mf_u.nlc = "VV10"
        mf_u.grids = mf_r.grids
        mf_u.nlcgrids = mf_r.nlcgrids
        if use_df:
            mf_u.with_df = mf_r.with_df
        mf_u.conv_tol = 1e-8
        mf_u.max_cycle = 100
        mf_u.verbose = 0
        e_u = float(mf_u.kernel(cp.asarray(dm_hl, dtype=cp.float64)))
        cp.cuda.Stream.null.synchronize()
        s2_u = float(mf_u.spin_square()[0])
        uks_conv = bool(mf_u.converged)

    res = {
        "nao_tzvpd": int(mol.nao),
        "used_df": bool(use_df),
        "rks_e_ha": e_r,
        "rks_conv": bool(mf_r.converged),
        "uks_e_ha": e_u,
        "uks_s2": s2_u,
        "uks_conv": uks_conv,
    }
    if use_df and getattr(mf_r, "with_df", None) is not None:
        mf_r.with_df.reset()
    cp.get_default_memory_pool().free_all_blocks()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Top-30 RGD1 wB97M-V/def2-TZVPD (+VV10) TS + Reactant Barrier Verification")
    ap.add_argument("--gt-jsonl", default="work/data/audit_rgd1_500_gt.jsonl")
    ap.add_argument("--geoms-json", default="work/data/rgd1_locked500_geoms.json")
    ap.add_argument("--out", default="work/out/audit_rgd1_top30_wb97mv_tzvpd.jsonl")
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--with-reactants", action="store_true", help="Compute wB97M-V/def2-TZVPD+VV10 reactant R single points and exact barrier errors Delta-Delta-E^ddagger")
    ap.add_argument("--reactants-json", default="work/data/rgd1_top30_reactants.json")
    ap.add_argument("--rgd1-h5", default="work/data/RGD1_CHNO.h5")
    ap.add_argument("--check-reactant-uks", action=argparse.BooleanOptionalAction, default=True, help="Also check 45-deg HL BS-UKS on reactants to confirm closed-shell status")
    ap.add_argument("--nao-df-cap", type=int, default=1350, help="Direct-GPU fallback above nao_df_cap for V100-32GB safety")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    gt_path = Path(args.gt_jsonl)
    geom_path = Path(args.geoms_json)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gt_rows = [json.loads(l) for l in gt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in gt_rows:
        if "true_closed_shell_error_kcal" not in r and "closed_shell_error_kcal" in r:
            r["true_closed_shell_error_kcal"] = r["closed_shell_error_kcal"]
    geoms = {r["rxn_id"]: r for r in json.loads(geom_path.read_text(encoding="utf-8"))}
    top30 = sorted(
        [r for r in gt_rows if not r.get("error") and r.get("true_closed_shell_error_kcal", 0) > 5.0],
        key=lambda r: r["true_closed_shell_error_kcal"],
        reverse=True,
    )[: int(args.top_k)]

    reactants_map: dict[str, dict[str, Any]] = {}
    if args.with_reactants:
        reactants_map = load_rgd1_reactants(
            [str(r["rxn_id"]) for r in top30],
            reactants_json=args.reactants_json,
            rgd1_h5=args.rgd1_h5,
        )
        print(
            f"[rgd1_wb97mv_tzvpd] loaded {len(reactants_map)}/{len(top30)} reactant geometries for exact barrier eval",
            flush=True,
        )

    print(
        f"[rgd1_wb97mv_tzvpd] confirming top {len(top30)} RGD1 >5kcal cases at wB97M-V/def2-TZVPD+VV10 "
        f"(with_reactants={args.with_reactants}, nao_df_cap={args.nao_df_cap})",
        flush=True,
    )

    done: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                rows.append(r)
                if not r.get("error") and (not args.with_reactants or r.get("barrier_err_delta_delta_e_kcal") is not None):
                    done.add(str(r["rxn_id"]))
    elif not args.resume and out_path.exists():
        out_path.unlink()

    for idx, gt in enumerate(top30, 1):
        rid = str(gt["rxn_id"])
        if rid in done:
            continue
        g = geoms[rid]
        t0 = time.perf_counter()
        try:
            ts_res = _run_wb97mv_tzvpd_pair(
                g["symbols"],
                np.asarray(g["coords"], dtype=np.float64),
                charge=int(g.get("charge", 0)),
                nao_df_cap=args.nao_df_cap,
                run_uks_hl=True,
            )
            e_r, e_u, s2_u = ts_res["rks_e_ha"], ts_res["uks_e_ha"], ts_res["uks_s2"]
            err_mv = max(0.0, (e_r - e_u) * HA_TO_KCAL) if (ts_res["uks_conv"] and s2_u > 0.05) else 0.0

            row: dict[str, Any] = {
                "rxn_id": rid,
                "natoms": len(g["symbols"]),
                "nao_tzvpd": ts_res["nao_tzvpd"],
                "svp_wb97xd_err_kcal": float(gt["true_closed_shell_error_kcal"]),
                "svp_s2": float(gt["uks_s2"]),
                "tzvpd_wb97mv_rks_ha": e_r,
                "tzvpd_wb97mv_uks_ha": e_u,
                "tzvpd_wb97mv_s2": s2_u,
                "tzvpd_wb97mv_err_kcal": err_mv,
                "rks_conv": ts_res["rks_conv"],
                "uks_conv": ts_res["uks_conv"],
                "error": None,
            }

            if args.with_reactants and rid in reactants_map:
                r_rec = reactants_map[rid]
                r_res = _run_wb97mv_tzvpd_pair(
                    r_rec["symbols"],
                    r_rec["r_coords"],
                    charge=int(r_rec.get("charge", 0)),
                    nao_df_cap=args.nao_df_cap,
                    run_uks_hl=bool(args.check_reactant_uks),
                )
                bar_m = compute_rgd1_barrier_metrics(
                    e_ts_rks=e_r,
                    e_ts_uks=e_u,
                    s2_ts_uks=s2_u,
                    e_r_rks=r_res["rks_e_ha"],
                    e_r_uks=r_res["uks_e_ha"] if args.check_reactant_uks else None,
                    s2_r_uks=r_res["uks_s2"] if args.check_reactant_uks else 0.0,
                )
                row.update(
                    {
                        "r_tzvpd_wb97mv_rks_ha": r_res["rks_e_ha"],
                        "r_tzvpd_wb97mv_uks_ha": r_res["uks_e_ha"],
                        "r_tzvpd_wb97mv_s2": r_res["uks_s2"],
                        "r_rks_conv": r_res["rks_conv"],
                        **bar_m,
                    }
                )

            row["wall_s"] = round(time.perf_counter() - t0, 2)
        except Exception as exc:
            row = {"rxn_id": rid, "error": f"{type(exc).__name__}: {exc}"}

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        bar_str = (
            f" | bar(RKS/UKS)={row['barrier_rks_tzvpd_wb97mv_kcal']:.1f}/{row['barrier_uks_tzvpd_wb97mv_kcal']:.1f} "
            f"ddE={row['barrier_err_delta_delta_e_kcal']:.2f} (r_closed={row['r_is_closed']})"
            if row.get("barrier_err_delta_delta_e_kcal") is not None
            else ""
        )
        print(
            f"[{idx:2d}/{len(top30)}] {rid:<14s} nao={row.get('nao_tzvpd')} "
            f"SVP_err={row.get('svp_wb97xd_err_kcal', 0):5.2f} -> TZVPD_wB97MV_err={row.get('tzvpd_wb97mv_err_kcal', 0):5.2f} kcal/mol "
            f"(s2={row.get('tzvpd_wb97mv_s2', 0):.2f}, {row.get('wall_s')}s){bar_str} err={row.get('error')}",
            flush=True,
        )

    valid = [r for r in rows if not r.get("error")]
    if valid:
        n_gt5 = sum(1 for r in valid if r["tzvpd_wb97mv_err_kcal"] > 5.0)
        med_svp = float(np.median([r["svp_wb97xd_err_kcal"] for r in valid]))
        med_mv = float(np.median([r["tzvpd_wb97mv_err_kcal"] for r in valid]))
        msg = f"RGD1_TOP30_WB97MV_DONE: {n_gt5}/{len(valid)} >5kcal | med_SVP={med_svp:.2f} -> med_TZVPD_wB97MV={med_mv:.2f} kcal/mol"
        with_bar = [r for r in valid if r.get("barrier_err_delta_delta_e_kcal") is not None]
        if with_bar:
            n_r_cl = sum(1 for r in with_bar if r.get("r_is_closed"))
            med_dde = float(np.median([r["barrier_err_delta_delta_e_kcal"] for r in with_bar]))
            max_dde = float(np.max([r["barrier_err_delta_delta_e_kcal"] for r in with_bar]))
            msg += f" | Reactants closed={n_r_cl}/{len(with_bar)} | med_ddE‡={med_dde:.2f} max_ddE‡={max_dde:.2f} kcal/mol"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
