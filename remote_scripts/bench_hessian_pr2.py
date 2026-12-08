#!/usr/bin/env python
"""Diagnostic benchmark for gpu4pyscf DF-UKS analytical Hessian (PR #2).

Runs isolated subprocesses with clean CONTRACT_ENGINE selection (cupy vs cutensor)
and a 50 ms background memGetInfo() peak-VRAM monitor so >100 MB cudaFree calls
cannot mask true peak memory usage. Captures full tracebacks on OOM/error.
"""
from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import gc
import json
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

XC = "hyb_gga_xc_wb97x_d"
DF_AUX = "def2-universal-jkfit"


def _run_single(sample_id: str, basis: str, engine: str, data_root: str) -> dict[str, Any]:
    if engine == "cupy":
        os.environ["CONTRACT_ENGINE"] = "cupy"
    else:
        os.environ.pop("CONTRACT_ENGINE", None)

    import cupy as cp
    import numpy as np
    from pyscf import dft
    from gpu4pyscf.lib import cutensor as g4_cutensor

    sys.path.insert(0, "/content/work/src")
    from dft_scf_flow.io_datasets import load_rost61_3d, load_trip50_ts

    root = Path(data_root)
    if sample_id.startswith("TRIP50_"):
        smap = {s.sample_id: s for s in load_trip50_ts(str(root / "TRIP50" / "data" / "trip50.extxyz"), limit=200)}
    else:
        smap = {s.sample_id: s for s in load_rost61_3d(str(root / "ROST61" / "rost61"), limit=200)}
    sample = smap[sample_id]

    row: dict[str, Any] = {
        "sample_id": sample_id,
        "basis": basis,
        "engine": engine,
        "cutensor_active": bool(g4_cutensor.contract_engine is None and g4_cutensor.cutensor is not None),
        "contract_engine_attr": g4_cutensor.contract_engine,
        "natoms": len(sample.symbols),
        "charge": int(sample.charge),
        "spin": int(sample.spin),
        "nao": None,
        "nocc_a": None,
        "nocc_b": None,
        "scf_converged": False,
        "scf_cycles": None,
        "scf_s": None,
        "scf_true_peak_vram_gb": None,
        "hess_ok": False,
        "hess_s": None,
        "hess_end_vram_gb": None,
        "hess_true_peak_vram_gb": None,
        "oom": False,
        "error": None,
        "traceback": None,
    }

    stop_flag = False
    peak_used_bytes = [0]

    def _reset_peak() -> None:
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        peak_used_bytes[0] = int(total_b - free_b)

    def _monitor() -> None:
        dev_id = cp.cuda.device.get_device_id()
        with cp.cuda.Device(dev_id):
            while not stop_flag:
                try:
                    free_b, total_b = cp.cuda.runtime.memGetInfo()
                    used_b = int(total_b - free_b)
                    if used_b > peak_used_bytes[0]:
                        peak_used_bytes[0] = used_b
                except Exception:
                    pass
                time.sleep(0.05)

    t_mon = threading.Thread(target=_monitor, daemon=True)
    _reset_peak()
    t_mon.start()

    mf = None
    hobj = None
    try:
        mol = sample.to_mol(basis=basis)
        row["nao"] = int(mol.nao)
        nelec = mol.nelec
        row["nocc_a"] = int(nelec[0])
        row["nocc_b"] = int(nelec[1])

        mf = dft.UKS(mol, xc=XC).density_fit(auxbasis=DF_AUX).to_gpu()
        mf.grids.level = 3
        mf.conv_tol = 1e-8
        mf.max_cycle = 100
        mf.verbose = 0

        _reset_peak()
        t0 = time.perf_counter()
        mf.kernel()
        cp.cuda.Stream.null.synchronize()
        row["scf_s"] = round(time.perf_counter() - t0, 3)
        row["scf_converged"] = bool(mf.converged)
        row["scf_cycles"] = int(mf.cycles)
        row["scf_true_peak_vram_gb"] = round(peak_used_bytes[0] / (1024**3), 3)

        mf.with_df.reset()
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        _reset_peak()

        t1 = time.perf_counter()
        hobj = mf.Hessian()
        hess = hobj.kernel()
        cp.cuda.Stream.null.synchronize()
        row["hess_s"] = round(time.perf_counter() - t1, 3)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        row["hess_end_vram_gb"] = round((total_b - free_b) / (1024**3), 3)
        row["hess_true_peak_vram_gb"] = round(peak_used_bytes[0] / (1024**3), 3)
        row["hess_ok"] = bool(hess is not None and np.all(np.isfinite(np.asarray(hess))))
    except Exception as exc:
        tb = traceback.format_exc()
        msg = str(exc)
        is_oom = (
            "out of memory" in msg.lower()
            or isinstance(exc, (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError, MemoryError))
        )
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        row["hess_end_vram_gb"] = round((total_b - free_b) / (1024**3), 3)
        row["hess_true_peak_vram_gb"] = round(peak_used_bytes[0] / (1024**3), 3)
        row["oom"] = is_oom
        row["error"] = f"{type(exc).__name__}: {msg[:240]}"
        row["traceback"] = tb
    finally:
        stop_flag = True
        t_mon.join(timeout=1.0)
        try:
            if mf is not None:
                mf.with_df.reset()
        except Exception:
            pass
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="PR #2 UKS Hessian Diagnostic Benchmark")
    ap.add_argument("--data-root", default="work/data")
    ap.add_argument("--out", default="work/out/hessian_pr2_diag.jsonl")
    ap.add_argument("--single", nargs=3, metavar=("SAMPLE_ID", "BASIS", "ENGINE"), default=None)
    args = ap.parse_args()

    if args.single:
        res = _run_single(args.single[0], args.single[1], args.single[2], args.data_root)
        print(json.dumps(res), flush=True)
        return

    cases = [
        ("ROST61_m28", "def2-SVP", "cupy"),
        ("TRIP50_22-TS", "def2-SVP", "cutensor"),
        ("ROST61_m28", "def2-SVP", "cutensor"),
        ("ROST61_m117", "def2-SVP", "cutensor"),
        ("ROST61_m72", "def2-SVP", "cutensor"),
        ("ROST61_m28", "def2-TZVP", "cutensor"),
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    for sample_id, basis, engine in cases:
        print(f"[hess_pr2] running {sample_id} {basis} engine={engine} ...", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, "--data-root", args.data_root, "--single", sample_id, basis, engine],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        if lines:
            row = json.loads(lines[-1])
        else:
            row = {
                "sample_id": sample_id,
                "basis": basis,
                "engine": engine,
                "oom": False,
                "error": f"Subprocess failed rc={proc.returncode}: {proc.stderr[-300:]}",
                "traceback": proc.stderr,
            }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"  -> ok={row.get('hess_ok')} oom={row.get('oom')} cutensor={row.get('cutensor_active')} "
            f"scf={row.get('scf_s')}s peak_vram={row.get('hess_true_peak_vram_gb')}GB "
            f"end_vram={row.get('hess_end_vram_gb')}GB hess_s={row.get('hess_s')}s "
            f"err={row.get('error')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
