#!/usr/bin/env python3
"""CPU-only GFN2-xTB FOD & HOMO-LUMO gap baseline evaluator (Grimme & Hansen, Angew. Chem. 2015).

Runs `xtb --gfn 2 --chrg <q> --uhf <uhf> --fod` across a JSON list of geometries using
single-threaded workers (`OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

RE_NFOD = re.compile(r"NFOD\s*:\s*([-+]?\d+(?:\.\d+)?)")
RE_GAP = re.compile(r"HOMO-LUMO GAP\s+([-+]?\d+(?:\.\d+)?)\s+eV")
RE_ETOT = re.compile(r"TOTAL ENERGY\s+([-+]?\d+(?:\.\d+)?)\s+Eh")


def parse_xtb_fod_output(stdout: str, fod_file_text: str | None = None) -> dict[str, Any]:
    """Parse NFOD, HOMO-LUMO gap (eV), total energy (Eh), and max per-atom FOD."""
    nfod = None
    m_nfod = RE_NFOD.search(stdout)
    if m_nfod:
        nfod = float(m_nfod.group(1))
    gap_ev = None
    m_gap = RE_GAP.search(stdout)
    if m_gap:
        gap_ev = float(m_gap.group(1))
    etot_eh = None
    m_etot = RE_ETOT.search(stdout)
    if m_etot:
        etot_eh = float(m_etot.group(1))

    max_atom_fod = None
    if fod_file_text:
        vals: list[float] = []
        for ln in fod_file_text.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            try:
                vals.append(float(toks[-1]))
            except ValueError:
                continue
        if vals:
            max_atom_fod = float(max(vals))

    return {
        "nfod": nfod,
        "hl_gap_ev": gap_ev,
        "etot_eh": etot_eh,
        "max_atom_fod": max_atom_fod,
        "converged": nfod is not None and ("normal termination" in stdout.lower() or etot_eh is not None),
    }


def _run_one(task: tuple[dict[str, Any], str, float]) -> dict[str, Any]:
    rec, xtb_bin, timeout_s = task
    rid = str(rec["id"])
    syms = list(rec["symbols"])
    coords = rec["coords"]
    charge = int(rec.get("charge", 0))
    spin = int(rec.get("spin", 0))  # 2*S (number of unpaired electrons)

    lines = [str(len(syms)), rid]
    for s, (x, y, z) in zip(syms, coords):
        lines.append(f"{s:<3s} {float(x):16.10f} {float(y):16.10f} {float(z):16.10f}")
    xyz_text = "\n".join(lines) + "\n"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.perf_counter()
    used_retry = False
    parsed: dict[str, Any] = {"nfod": None, "hl_gap_ev": None, "etot_eh": None, "max_atom_fod": None, "converged": False}
    err_msg = None

    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        (tp / "mol.xyz").write_text(xyz_text, encoding="utf-8")
        cmd = [xtb_bin, "mol.xyz", "--gfn", "2", "--chrg", str(charge), "--uhf", str(spin), "--fod"]
        try:
            proc = subprocess.run(cmd, cwd=tmpd, env=env, capture_output=True, text=True, timeout=timeout_s)
            fod_txt = (tp / "fod").read_text(encoding="utf-8", errors="replace") if (tp / "fod").exists() else None
            parsed = parse_xtb_fod_output(proc.stdout, fod_txt)
            if not parsed["converged"]:
                used_retry = True
                cmd2 = [xtb_bin, "mol.xyz", "--gfn", "2", "--chrg", str(charge), "--uhf", str(spin), "--fod", "--iterations", "500"]
                proc2 = subprocess.run(cmd2, cwd=tmpd, env=env, capture_output=True, text=True, timeout=timeout_s)
                fod_txt2 = (tp / "fod").read_text(encoding="utf-8", errors="replace") if (tp / "fod").exists() else None
                parsed = parse_xtb_fod_output(proc2.stdout, fod_txt2)
                if not parsed["converged"]:
                    err_msg = f"rc={proc2.returncode}"
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"

    return {
        "id": rid,
        "charge": charge,
        "spin": spin,
        "natoms": len(syms),
        "wall_s": time.perf_counter() - t0,
        "used_retry": used_retry,
        "error": err_msg,
        **parsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate GFN2-xTB FOD & HOMO-LUMO gap baselines on CPU")
    ap.add_argument("--input-json", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--xtb-bin", default="xtb")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout-s", type=float, default=30.0)
    args = ap.parse_args()

    items = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    tasks = [(it, args.xtb_bin, float(args.timeout_s)) for it in items]
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        rows = list(ex.map(_run_one, tasks, chunksize=8))
    wall_total = time.perf_counter() - t0

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_conv = sum(1 for r in rows if r["converged"])
    print(f"[xtb_fod] done n={len(rows)} converged={n_conv}/{len(rows)} wall_total={wall_total:.2f}s out={out_p}")


if __name__ == "__main__":
    main()
