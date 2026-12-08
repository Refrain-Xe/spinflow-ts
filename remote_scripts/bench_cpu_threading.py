#!/usr/bin/env python
"""Empirical cpu9950x throughput benchmark across (workers, omp_threads, blas_threads)."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gen_t1x_train_cpu_jfit import (
    _extract_sids_from_dir,
    _hill_formula_from_symbols,
    _init_worker,
    _worker_solve_sample,
)


def _load_slice(npz_path: str, train1k: str, val_dir: str, test_dir: str, start: int, count: int, seed: int = 202605):
    existing_sids = (
        _extract_sids_from_dir(Path(train1k))
        | _extract_sids_from_dir(Path(val_dir))
        | _extract_sids_from_dir(Path(test_dir))
    )
    all_ts = {}
    with np.load(npz_path, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        offs = z["atom_offset"]
        syms = z["symbols"]
        coords = z["coords"]
        charges = z["charge"]
        spins = z["spin"]
        e_refs = z["e_ref_wb97x_eV"]
        for i in range(len(sids)):
            if str(roles[i]) != "TS":
                continue
            sv = int(sids[i])
            i0, i1 = int(offs[i]), int(offs[i + 1])
            sym_list = [str(s) for s in syms[i0:i1]]
            all_ts[sv] = {
                "sample_id": f"T1x_sid{sv}_TS",
                "sid": sv,
                "symbols": sym_list,
                "formula": _hill_formula_from_symbols(sym_list),
                "coords": np.asarray(coords[i0:i1], dtype=np.float64),
                "charge": int(charges[i]),
                "spin": int(spins[i]),
                "e_ref_wb97x_eV": float(e_refs[i]),
            }
    va_sids = _extract_sids_from_dir(Path(val_dir))
    te_sids = _extract_sids_from_dir(Path(test_dir))
    forbidden = {all_ts[s]["formula"] for s in va_sids | te_sids if s in all_ts}
    candidates = [
        ent for sv, ent in sorted(all_ts.items())
        if ent["formula"] not in forbidden and sv not in existing_sids
    ]
    perm = np.random.default_rng(seed).permutation(len(candidates))
    return [candidates[int(k)] for k in perm[start : start + count]]


def _run_cfg(specs, workers: int, omp: int, blas: int) -> dict:
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(omp, blas),
    ) as ex:
        results = list(ex.map(_worker_solve_sample, specs))
    wall = time.perf_counter() - t0
    ok = sum(1 for rec, _ in results if rec.get("converged") and not rec.get("error"))
    mol_min = 60.0 * len(specs) / max(1e-6, wall)
    return {"workers": workers, "omp": omp, "blas": blas, "n": len(specs), "ok": ok, "wall_s": wall, "mol_per_min": mol_min}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--train1k-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--start-idx", type=int, default=6600)
    args = ap.parse_args()

    specs32 = _load_slice(args.npz, args.train1k_dir, args.val_dir, args.test_dir, args.start_idx, 32)
    specs8 = specs32[:8]
    print(f"[bench] Loaded {len(specs8)} (Phase A) & {len(specs32)} (Phase B) T1x TSs starting idx={args.start_idx}", flush=True)

    phase_a = [(1, 32, 1), (1, 32, 32), (2, 16, 1), (2, 16, 16), (8, 4, 1)]
    print("\n=== Phase A: Exact Same 8 TSs (Thread Scaling Check) ===", flush=True)
    for w, omp, blas in phase_a:
        r = _run_cfg(specs8, w, omp, blas)
        print(f"cfg=({w:2d}w x {omp:2d}omp, blas={blas:2d}) | ok={r['ok']}/{r['n']} wall={r['wall_s']:6.2f}s | throughput={r['mol_per_min']:5.2f} mol/min", flush=True)

    phase_b = [(8, 4, 1), (16, 2, 1), (32, 1, 1)]
    print("\n=== Phase B: Exact Same 32 TSs (32-Core Process Saturation) ===", flush=True)
    best = None
    for w, omp, blas in phase_b:
        r = _run_cfg(specs32, w, omp, blas)
        print(f"cfg=({w:2d}w x {omp:2d}omp, blas={blas:2d}) | ok={r['ok']}/{r['n']} wall={r['wall_s']:6.2f}s | throughput={r['mol_per_min']:5.2f} mol/min", flush=True)
        if best is None or r["mol_per_min"] > best["mol_per_min"]:
            best = r
    print(f"\n[WINNER] workers={best['workers']} omp={best['omp']} blas={best['blas']} throughput={best['mol_per_min']:.2f} mol/min", flush=True)


if __name__ == "__main__":
    main()
