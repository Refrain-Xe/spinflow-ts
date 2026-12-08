#!/usr/bin/env python
"""Master Spec v2.0 Step 2: A100-40G UKS Analytical Hessian VRAM Knee Test (28/40/50/60 atoms)."""

from __future__ import annotations

import os
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np
from pyscf import dft, gto

sys.path.insert(0, "/content/work/src")
from dft_scf_flow.io_datasets import load_rost61_3d, load_trip50_ts


def _vram_used_gb() -> float:
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    return float((total_b - free_b) / (1024**3))


def _cleanup_gpu() -> None:
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def main() -> None:
    ap = argparse.ArgumentParser(description="A100-40G UKS analytical Hessian VRAM knee curve")
    ap.add_argument("--data-root", default="/content/work/data")
    ap.add_argument("--out", default="/content/work/logs/gpu_hessian_knee.jsonl")
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    args = ap.parse_args()

    root = Path(args.data_root)
    trip_map = {s.sample_id: s for s in load_trip50_ts(str(root / "TRIP50" / "data" / "trip50.extxyz"), limit=200)}
    rost_map = {s.sample_id: s for s in load_rost61_3d(str(root / "ROST61" / "rost61"), limit=200)}

    targets = [trip_map["TRIP50_22-TS"], rost_map["ROST61_m28"], rost_map["ROST61_m117"], rost_map["ROST61_m72"]]
    bases = ["def2-SVP", "def2-TZVP"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    for basis in bases:
        tzvp_oom_hit = False
        for sample in targets:
            if basis == "def2-TZVP" and len(sample.symbols) >= 60:
                continue
            row: dict[str, Any] = {
                "sample_id": sample.sample_id,
                "basis": basis,
                "natoms": len(sample.symbols),
                "charge": int(sample.charge),
                "spin": int(sample.spin),
                "nao": None,
                "scf_converged": False,
                "scf_cycles": None,
                "scf_s": None,
                "scf_peak_vram_gb": None,
                "hess_ok": False,
                "hess_s": None,
                "hess_peak_vram_gb": None,
                "oom": False,
                "error": None,
            }
            if tzvp_oom_hit:
                row["oom"] = True
                row["error"] = "Skipped after earlier OOM on smaller system in same basis"
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                continue

            mf = None
            hobj = None
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                mol = sample.to_mol(basis=basis)
                row["nao"] = int(mol.nao)

                mf = dft.UKS(mol, xc=args.xc).density_fit(auxbasis="def2-universal-jkfit").to_gpu()
                mf.grids.level = 3
                mf.conv_tol = 1e-8
                mf.max_cycle = 100
                mf.verbose = 0

                t0 = time.perf_counter()
                mf.kernel()
                cp.cuda.Stream.null.synchronize()
                row["scf_s"] = time.perf_counter() - t0
                row["scf_converged"] = bool(mf.converged)
                row["scf_cycles"] = int(mf.cycles)
                row["scf_peak_vram_gb"] = max(
                    _vram_used_gb(),
                    float(cp.get_default_memory_pool().total_bytes() / (1024**3)),
                )

                t1 = time.perf_counter()
                hobj = mf.Hessian()
                hess = hobj.kernel()
                cp.cuda.Stream.null.synchronize()
                row["hess_s"] = time.perf_counter() - t1
                row["hess_ok"] = bool(hess is not None and np.all(np.isfinite(np.asarray(hess))))
                row["hess_peak_vram_gb"] = _vram_used_gb()
                print(
                    f"{sample.sample_id:<14s} {basis:<9s} nat={row['natoms']:2d} nao={row['nao']:4d} spin={row['spin']} | "
                    f"scf={row['scf_cycles']:2d}cyc/{row['scf_s']:.1f}s ({row['scf_peak_vram_gb']:.2f}G) | "
                    f"hess_ok={int(row['hess_ok'])}/{row['hess_s']:.1f}s (peak={row['hess_peak_vram_gb']:.2f}G)",
                    flush=True,
                )
            except Exception as exc:
                msg = str(exc)
                is_oom = "out of memory" in msg.lower() or isinstance(
                    exc, (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError, MemoryError)
                )
                row["oom"] = is_oom
                row["error"] = f"{type(exc).__name__}: {msg[:240]}"
                row["hess_peak_vram_gb"] = _vram_used_gb()
                if basis == "def2-TZVP" and is_oom:
                    tzvp_oom_hit = True
                print(f"FAIL {sample.sample_id} {basis}: {row['error']}", flush=True)
            finally:
                try:
                    if mf is not None:
                        mf.with_df.reset()
                except Exception:
                    pass
                hobj = mf = None
                _cleanup_gpu()
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
