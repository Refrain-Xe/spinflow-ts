#!/usr/bin/env python
"""GPU Job 3A: Package 2 Pilot — Sella (RS-PRFO) Triplet TS Optimization on 10 TRIP50 TSs.

Runs 10 diverse TRIP50 triplet TSs (natoms <= 28 < 30 VRAM Hessian cutoff, spin=2 UKS)
comparing arm_minao vs arm_lru_lowdin (JAX_PLATFORMS=cpu, wB97X-D/def2-SVP,
conv_tol=1e-10, grid_response=True) + analytical GPU Hessian certification.
"""
from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from sella import Sella

sys.path.insert(0, "/content/work/src")
from dft_scf_flow.io_datasets import load_trip50_ts
from dft_scf_flow.local_frame_wigner import kabsch_rmsd
from dft_scf_flow.sella_bridge import BridgedPySCFCalculator, _cleanup_gpu

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUXBASIS = "def2-universal-jkfit"
SCHEMA_VERSION = "sella_trip50_v1"


def _make_perturbed_coords(coords_ts: np.ndarray, seed: int, target_rmsd: float = 0.08) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    pos0 = coords_ts - coords_ts.mean(axis=0, keepdims=True)
    disp = rng.normal(0.0, 1.0, size=coords_ts.shape)
    disp -= disp.mean(axis=0, keepdims=True)
    basis_rot = []
    for axis in np.eye(3):
        b = np.cross(axis, pos0)
        nrm = np.linalg.norm(b)
        if nrm > 1e-12:
            basis_rot.append(b.ravel() / nrm)
    if basis_rot:
        q_rot, _ = np.linalg.qr(np.column_stack(basis_rot))
        d_flat = disp.ravel()
        d_flat = d_flat - q_rot @ (q_rot.T @ d_flat)
        disp = d_flat.reshape(coords_ts.shape)
        disp -= disp.mean(axis=0, keepdims=True)
    cur_rmsd = float(np.sqrt(np.mean(np.sum(disp**2, axis=1))))
    for rmsd_try in (target_rmsd, 0.05):
        cand = coords_ts + (rmsd_try / max(1e-12, cur_rmsd)) * disp
        diff = cand[:, None, :] - cand[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dists, np.inf)
        if float(np.min(dists)) >= 0.65:
            _, _, actual_rmsd = kabsch_rmsd(coords_ts, cand)
            return cand, float(actual_rmsd)
    cand = coords_ts + (0.05 / max(1e-12, cur_rmsd)) * disp
    _, _, actual_rmsd = kabsch_rmsd(coords_ts, cand)
    return cand, float(actual_rmsd)


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU Job 3A: Sella TRIP50 triplet pilot (10 TSs)")
    ap.add_argument("--extxyz", default="/content/work/data/TRIP50/data/trip50.extxyz")
    ap.add_argument("--out", default="/content/work/out/gpu_sella_trip50_10.jsonl")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--fmax", type=float, default=0.03)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str]] = set()
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("schema_version") == SCHEMA_VERSION and r.get("error") is None:
                    done.add((str(r["sample_id"]), str(r["arm"])))
    elif not args.resume and out_path.exists():
        out_path.unlink()

    all_ts = [s for s in load_trip50_ts(args.extxyz, limit=200) if len(s.symbols) <= 28]
    if len(all_ts) <= args.limit:
        chosen = all_ts
    else:
        sel_pos = np.linspace(0, len(all_ts) - 1, args.limit, dtype=int)
        chosen = [all_ts[i] for i in sel_pos]

    print(f"[sella_trip50] running {len(chosen)} TRIP50 TSs (natoms <= 28)", flush=True)
    for idx, sp in enumerate(chosen):
        coords_init, init_rmsd = _make_perturbed_coords(sp.coords_ts, seed=3026 + idx, target_rmsd=0.08)
        print(f"\n[{idx+1}/{len(chosen)}] {sp.sample_id} nat={len(sp.symbols)} spin={sp.spin} init_rmsd={init_rmsd:.4f}A", flush=True)
        for arm_name, mode in (("arm_minao", "minao"), ("arm_lru_lowdin", "lru_lowdin")):
            if (sp.sample_id, arm_name) in done:
                continue
            t0 = time.perf_counter()
            used_cart = False
            try:
                def _run(internal_flag: bool):
                    c = BridgedPySCFCalculator(
                        basis=BASIS,
                        xc=XC,
                        df_auxbasis=DF_AUXBASIS,
                        charge=int(sp.charge),
                        spin=int(sp.spin),
                        is_uks=True,
                        mode=mode,
                        conv_tol=1e-10,
                        conv_tol_grad=3e-6,
                        grid_level=3,
                        max_cycle=100,
                    )
                    at = Atoms(symbols=sp.symbols, positions=coords_init.copy())
                    at.calc = c
                    opt = Sella(at, order=1, internal=internal_flag, eta=1e-3, delta0=0.08, logfile=None, trajectory=None)
                    c.attach_to_sella(opt)
                    conv = bool(opt.run(fmax=args.fmax, steps=args.steps))
                    nsteps = int(getattr(opt, "nsteps", 0))
                    return c, at, conv, nsteps

                try:
                    calc, atoms_fin, opt_conv, nsteps = _run(True)
                except Exception:
                    used_cart = True
                    _cleanup_gpu()
                    calc, atoms_fin, opt_conv, nsteps = _run(False)

                stats = calc.summary_stats()
                hess = calc.certify_saddle_hessian(atoms_fin)
                _, _, fin_rmsd = kabsch_rmsd(atoms_fin.get_positions(), sp.coords_ts)
                row = {
                    "schema_version": SCHEMA_VERSION,
                    "sample_id": sp.sample_id,
                    "natoms": len(sp.symbols),
                    "charge": int(sp.charge),
                    "spin": int(sp.spin),
                    "arm": arm_name,
                    "mode": mode,
                    "init_rmsd_ang": float(init_rmsd),
                    "opt_converged": bool(opt_conv),
                    "opt_steps": nsteps,
                    "used_cartesian_fallback": used_cart,
                    "final_rmsd_to_gt_ts": float(fin_rmsd),
                    "final_e_ha": float(hess["e_ha"]),
                    "final_s2": float(hess["s2"]),
                    "n_imag": int(hess["n_imag"]),
                    "imag_freqs_cm1": hess["imag_freqs_cm1"],
                    "lowest_6_freqs_cm1": hess["lowest_6_freqs_cm1"],
                    "hess_s": float(hess["hess_s"]),
                    "saddle_certified": bool(opt_conv and hess["n_imag"] == 1),
                    "total_evals": stats["total_evals"],
                    "total_scf_cycles": stats["total_scf_cycles"],
                    "total_fock_evals": stats["total_fock_evals"],
                    "lane_counts": stats["lane_counts"],
                    "lane_mean_cycles": stats["lane_mean_cycles"],
                    "scf_wall_s": stats["total_wall_s"],
                    "total_wall_s": float(time.perf_counter() - t0),
                    "error": None,
                }
                print(
                    f"  {sp.sample_id} [{arm_name:<14s}] opt={int(opt_conv)} steps={nsteps:2d} "
                    f"evals={row['total_evals']:2d} fock={row['total_fock_evals']:4d} "
                    f"n_imag={row['n_imag']} cert={int(row['saddle_certified'])} s2={row['final_s2']:.3f} t={row['total_wall_s']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                row = {
                    "schema_version": SCHEMA_VERSION,
                    "sample_id": sp.sample_id,
                    "natoms": len(sp.symbols),
                    "arm": arm_name,
                    "saddle_certified": False,
                    "total_wall_s": float(time.perf_counter() - t0),
                    "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                }
                print(f"  {sp.sample_id} [{arm_name:<14s}] ERROR: {row['error']}", flush=True)
            finally:
                calc = None
                _cleanup_gpu()
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())


if __name__ == "__main__":
    main()
