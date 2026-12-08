#!/usr/bin/env python
"""Sprint 1.1: Paired Classical Initial-Guess Baselines on Test-287 (SAD 'atom' & Extended Huckel 'huckel').

Evaluates PySCF standard initial guesses (`minao`, `sap`, `atom` [SAD], `huckel` [Extended Huckel])
under identical `wB97X-D/def2-SVP` (`def2-universal-jkfit`, `grid_level=3`, `conv_tol=1e-8`)
against locked Test-287 ground-truth energies/spins from `neural_scf_test287_v25_10k_p0.jsonl`.
Supports GPU (`gpu4pyscf`, default on A100) or CPU (`--cpu`), with per-row JSONL checkpoint resume.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUX = "def2-universal-jkfit"
HA_TO_KCAL = 627.509474


def _load_gt_refs(ref_jsonl: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    for ln in ref_jsonl.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        sv = int(r["sid"])
        if sv in seen:
            continue
        seen.add(sv)
        rows.append(
            {
                "sample_id": str(r["sample_id"]),
                "sid": sv,
                "e_gt": float(r["e_gt"]),
                "s2_gt": float(r["gt_s2"]),
                "is_diradical_gt": bool(r["is_diradical_gt"]),
            }
        )
    rows.sort(key=lambda x: x["sid"])
    return rows


def _load_ts_geoms(endpoints_npz: Path, target_sids: set[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with np.load(endpoints_npz, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        offs = z["atom_offset"]
        syms = z["symbols"]
        coords = z["coords"]
        charges = z["charge"]
        spins = z["spin"]
        for i in range(len(sids)):
            sv = int(sids[i])
            if sv not in target_sids or str(roles[i]) != "TS":
                continue
            i0, i1 = int(offs[i]), int(offs[i + 1])
            out[sv] = {
                "symbols": [str(s) for s in syms[i0:i1]],
                "coords": np.asarray(coords[i0:i1], dtype=np.float64),
                "charge": int(charges[i]),
                "spin": int(spins[i]),
            }
    return out


def _run_guess_key(
    mol: Any,
    with_df: Any,
    guess_key: str,
    is_uks_gt: bool,
    e_gt: float,
    s2_gt: float,
    use_gpu: bool,
) -> dict[str, Any]:
    from pyscf import dft

    cp = None
    if use_gpu:
        import cupy as cp  # type: ignore[no-redef]

    t0 = time.perf_counter()
    mf = (dft.UKS(mol, xc=XC) if is_uks_gt else dft.RKS(mol, xc=XC)).density_fit(auxbasis=DF_AUX)
    if use_gpu:
        mf = mf.to_gpu()
    mf.grids.level = 3
    mf.conv_tol = 1e-8
    mf.max_cycle = 100
    mf.verbose = 0
    mf.with_df = with_df

    # Compute initial guess on CPU PySCF mf (guarantees identical support for 'atom', 'huckel', 'sap', 'minao')
    mf_cpu_guess = dft.UKS(mol, xc=XC) if is_uks_gt else dft.RKS(mol, xc=XC)
    dm0_np = np.asarray(mf_cpu_guess.get_init_guess(mol, key=guess_key), dtype=np.float64)
    if is_uks_gt and dm0_np.ndim == 2:
        dm0_np = np.stack([0.5 * dm0_np, 0.5 * dm0_np], axis=0)
    dm0 = cp.asarray(dm0_np, dtype=cp.float64) if (use_gpu and cp is not None) else dm0_np

    e0_kcal = float((float(mf.energy_tot(dm=dm0)) - e_gt) * HA_TO_KCAL)
    e_fin = float(mf.kernel(dm0))
    if use_gpu and cp is not None:
        cp.cuda.Stream.null.synchronize()
    wall_s = float(time.perf_counter() - t0)
    cyc = int(mf.cycles)
    conv = bool(mf.converged)
    s2_fin = float(mf.spin_square()[0]) if is_uks_gt else 0.0
    beat_gt = bool(conv and e_fin < e_gt - 1e-5)
    hit_gs = bool(
        conv
        and (
            beat_gt
            or (abs(e_fin - e_gt) < 1e-5 and (not is_uks_gt or abs(s2_fin - s2_gt) < 0.05))
        )
    )
    return {
        "cycles": cyc,
        "converged": conv,
        "e0_err_kcal": e0_kcal,
        "e_fin": e_fin,
        "s2_fin": s2_fin,
        "hit_gs": hit_gs,
        "beat_gt": beat_gt,
        "wall_s": wall_s,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Test-287 Classical Initial-Guess Baselines (SAD/Huckel/SAP/MINAO)")
    ap.add_argument("--ref-jsonl", required=True, help="Locked neural_scf_test287_v25_10k_p0.jsonl")
    ap.add_argument("--endpoints-npz", required=True, help="t1x_all_endpoints.npz or t1x_test_endpoints.npz")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--keys", default="minao,sap,atom,huckel", help="Comma-separated PySCF init_guess keys")
    ap.add_argument("--cpu", action="store_true", help="Run on CPU PySCF instead of GPU4PySCF")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    from pyscf import dft, gto

    use_gpu = not args.cpu
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    refs = _load_gt_refs(Path(args.ref_jsonl))
    if args.limit > 0:
        refs = refs[: args.limit]
    geoms = _load_ts_geoms(Path(args.endpoints_npz), {r["sid"] for r in refs})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[int] = set()
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
                if not d.get("error"):
                    done.add(int(d["sid"]))
            except json.JSONDecodeError:
                continue
    elif not args.resume and out_path.exists():
        out_path.unlink()

    print(
        f"[test287_baselines] n_total={len(refs)} done={len(done)} keys={keys} backend={'GPU' if use_gpu else 'CPU'}",
        flush=True,
    )

    for idx, ref in enumerate(refs, 1):
        sv = int(ref["sid"])
        if sv in done:
            continue
        g = geoms[sv]
        mol = gto.M(
            atom=list(zip(g["symbols"], g["coords"].tolist())),
            basis=BASIS,
            charge=int(g["charge"]),
            spin=int(g["spin"]),
            unit="Angstrom",
            verbose=0,
        )
        is_uks_gt = bool(ref["is_diradical_gt"])
        mf_df = (dft.UKS(mol, xc=XC) if is_uks_gt else dft.RKS(mol, xc=XC)).density_fit(auxbasis=DF_AUX)
        if use_gpu:
            mf_df = mf_df.to_gpu()
        mf_df.with_df.build()

        row: dict[str, Any] = {
            "sample_id": ref["sample_id"],
            "sid": sv,
            "natoms": len(g["symbols"]),
            "is_diradical_gt": is_uks_gt,
            "e_gt": ref["e_gt"],
            "gt_s2": ref["s2_gt"],
            "backend": "gpu4pyscf" if use_gpu else "pyscf_cpu",
            "error": None,
        }
        try:
            for k in keys:
                res = _run_guess_key(mol, mf_df.with_df, k, is_uks_gt, ref["e_gt"], ref["s2_gt"], use_gpu)
                prefix = "sad" if k == "atom" else k
                for field, val in res.items():
                    row[f"{prefix}_{field}"] = val
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                mf_df.with_df.reset()
            except Exception:
                pass
            if use_gpu:
                import cupy as cp

                cp.get_default_memory_pool().free_all_blocks()

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        done.add(sv)
        if idx % 10 == 0 or is_uks_gt or idx == len(refs):
            summary_bits = " ".join(
                f"{('sad' if k=='atom' else k)}={row.get(('sad' if k=='atom' else k)+'_cycles')}({int(bool(row.get(('sad' if k=='atom' else k)+'_hit_gs')))})"
                for k in keys
            )
            print(f"[{idx:3d}/{len(refs)}] {ref['sample_id']} dirad={int(is_uks_gt)} {summary_bits}", flush=True)


if __name__ == "__main__":
    main()
