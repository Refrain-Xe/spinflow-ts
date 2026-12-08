#!/usr/bin/env python
"""Phase 4 GT Hygiene Cleanup on GPU (A100) (--resume safe, flush per molecule):
  1. Re-evaluate ALL TRIP50 R/P endpoints with do_stab=True (uhf_stability checked!)
     and export corrected labels to trip50_rp_stab_clean.jsonl + trip50_rp_clean_jfit.npz.
  2. Re-evaluate ALL ROST61 natoms > 45 complexes with do_stab=True
     and export corrected GT status to rost61_gt45_stab_clean.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

sys.path.insert(0, "/content/work/src")
from dft_scf_flow.aux_projector import build_auxmol
from dft_scf_flow.sad_cache import ElementSADCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gpu_mainline_b_dataset import (
    AUXBASIS,
    BASIS,
    HA_TO_KCAL,
    _array_md5,
    _build_mol,
    _cleanup_gpu,
    _converge_gpu_scf_cascade,
    _gpu_dm_to_aux_coeffs,
    _hybrid_stability_check,
    load_rost61_all,
    load_trip50_all,
)


def _load_done(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
            if not r.get("error"):
                done.add(r["sample_id"])
        except json.JSONDecodeError:
            continue
    return done


def _save_npz_entry(npz_path: Path, sid: str, ct: np.ndarray, cs: np.ndarray) -> None:
    payload: dict[str, np.ndarray] = {}
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as z:
            payload = {k: z[k] for k in z.files}
    payload[f"{sid}::c_tot"] = ct
    payload[f"{sid}::c_spin"] = cs
    tmp = Path(str(npz_path) + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **payload)
    os.replace(tmp, npz_path)


def _run_batch(specs: list[dict[str, Any]], out_jsonl: Path, out_npz: Path | None, sad: ElementSADCache) -> None:
    from gpu4pyscf.df import int3c2e_bdiv

    done = _load_done(out_jsonl)
    print(f"[clean_gt] {out_jsonl.name}: total={len(specs)} done={len(done)} pending={len(specs)-len(done)}", flush=True)
    for idx, spec in enumerate(specs, 1):
        sid = spec["sample_id"]
        if sid in done:
            continue
        t0 = time.perf_counter()
        mf_gt = None
        row: dict[str, Any] = {
            "sample_id": sid,
            "dataset": spec["dataset"],
            "role": spec["role"],
            "natoms": int(spec["natoms"]),
            "charge": int(spec["charge"]),
            "spin": int(spec["spin"]),
            "stab_checked": True,
            "error": None,
        }
        try:
            mol = _build_mol(spec["symbols"], spec["coords"], BASIS, spec["charge"], spec["spin"])
            base = _converge_gpu_scf_cascade(mol, is_uks=bool(spec["is_uks"]), max_cycle=100)
            if not base["converged"]:
                raise RuntimeError(f"Base SCF did not converge (stage={base['solver_stage']})")
            st = _hybrid_stability_check(mol, base["mf"], is_uks=bool(spec["is_uks"]), max_rotations=2)
            mf_gt = st["mf"]
            is_uks_gt = bool(st["is_uks_final"])
            e_base = float(base["e_tot"])
            e_gt = float(mf_gt.e_tot)
            s2_base = float(base["s2"])
            s2_gt = float(mf_gt.spin_square()[0]) if is_uks_gt else 0.0

            row.update(
                {
                    "e_base": e_base,
                    "s2_base": s2_base,
                    "e_gt": e_gt,
                    "s2_gt": s2_gt,
                    "is_uks_gt": is_uks_gt,
                    "stab_unstable_detected": bool(st["stab_unstable_detected"]),
                    "stab_rotations": int(st["stab_rotations"]),
                    "stab_stable_final": bool(st["stab_stable_final"]),
                    "switched_to_uks": bool(st["switched_to_uks"]),
                    "stab_delta_e_kcal": float(st["stab_delta_e_kcal"]),
                    "base_scf_s": float(base["wall_s"]),
                    "stab_s": float(st["stab_s"]),
                    "wall_s": time.perf_counter() - t0,
                }
            )
            if out_npz is not None:
                aux_jfit = build_auxmol(mol, auxbasis=AUXBASIS)
                dm_gt_cp = cp.asarray(mf_gt.make_rdm1(), dtype=cp.float64)
                dm_sad_cp = cp.asarray(sad.get_dm_sad(mol), dtype=cp.float64)
                s_ao_cp = cp.asarray(mol.intor("int1e_ovlp"), dtype=cp.float64)
                opt3c = int3c2e_bdiv.Int3c2eOpt(mol, aux_jfit).build()
                proj = _gpu_dm_to_aux_coeffs(mol, aux_jfit, dm_gt_cp, dm_sad_cp, s_ao_cp, opt3c=opt3c)
                row["label_md5"] = _array_md5([proj["c_tot"], proj["c_spin"]])
                _save_npz_entry(out_npz, sid, proj["c_tot"], proj["c_spin"])

            print(
                f"  [{idx}/{len(specs)}] {sid:<14s} nat={spec['natoms']:2d} unstable={int(row['stab_unstable_detected'])} "
                f"dE={row['stab_delta_e_kcal']:+7.3f} kcal s2={s2_base:.3f}->{s2_gt:.3f} "
                f"stab={row['stab_stable_final']} ({row['wall_s']:.1f}s)",
                flush=True,
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
            row["wall_s"] = time.perf_counter() - t0
            print(f"  [{idx}/{len(specs)}] {sid:<14s} ERROR: {row['error']}", flush=True)
        finally:
            try:
                if mf_gt is not None and getattr(mf_gt, "with_df", None) is not None:
                    mf_gt.with_df.reset()
            except Exception:
                pass
            mf_gt = None
            _cleanup_gpu()

        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean TRIP50 R/P and ROST61 >45 GT via stability checks")
    ap.add_argument("--trip50-extxyz", default="work/data/TRIP50/data/trip50.extxyz")
    ap.add_argument("--rost61-dir", default="work/data/ROST61/rost61")
    ap.add_argument("--out-trip-jsonl", default="work/out/trip50_rp_stab_clean.jsonl")
    ap.add_argument("--out-trip-npz", default="work/out/trip50_rp_clean_jfit.npz")
    ap.add_argument("--out-rost-jsonl", default="work/out/rost61_gt45_stab_clean.jsonl")
    ap.add_argument("--skip-trip", action="store_true")
    ap.add_argument("--skip-rost", action="store_true")
    args = ap.parse_args()

    sad = ElementSADCache(method="atom")

    if not args.skip_trip:
        trip_rp = [s for s in load_trip50_all(args.trip50_extxyz) if s["role"] != "TS"]
        _run_batch(trip_rp, Path(args.out_trip_jsonl), Path(args.out_trip_npz), sad)

    if not args.skip_rost:
        rost_gt45 = [s for s in load_rost61_all(args.rost61_dir) if int(s["natoms"]) > 45]
        _run_batch(rost_gt45, Path(args.out_rost_jsonl), None, sad)


if __name__ == "__main__":
    main()
