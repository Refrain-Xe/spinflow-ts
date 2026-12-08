#!/usr/bin/env python
"""Sprint 2.1: Zero-SCF OMol25 (ORCA def2-TZVPD) -> def2-universal-jfit Shard Projector.

Reads OMol25 sample directories containing (`density_mat.npz`, `orca.tar.zst`), applies
Carbon's V3 physical quality filters, performs exact ORCA 6.0 def2-TZVPD -> PySCF libcint
AO shell-order + spherical-harmonic + f/g phase conversion, projects (D_tot - D_SAD, D_spin)
directly onto `def2-universal-jfit` with ZERO SCF iterations, and emits compact shards
100% compatible with `JFitCoeffDataset` and `train_jfit_equivariant.py --decouple-spin-flow`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "src", WORKSPACE / "remote_ref", Path(__file__).resolve().parent):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from orca_density_converter import (  # noqa: E402
    V3_MAIN_GROUP_ELEMENTS,
    build_orca_to_pyscf_ao_map,
    convert_orca_dm_to_pyscf,
    filter_omol25_sample,
    load_omol25_density_npz,
    parse_orca_tar_zst,
)

JFIT_AUX = "def2-universal-jfit"
_SAD_CACHE: Any = None


def classify_v3_tier(meta: dict[str, Any]) -> tuple[str, bool, bool]:
    """Return (tier_name, is_diradical, dirad_verified) following Carbon's V3 spec."""
    spin = int(meta["spin"])
    is_uks = bool(meta["is_unrestricted"])
    s2 = float(meta["s2_actual"])
    gap = meta.get("homo_lumo_gap_ev")
    nat = int(meta["natoms"])

    if spin > 0:
        return "tier3_radical_spos", False, False
    if is_uks and 0.05 <= s2 <= 1.05:
        return "tier1_ms0_bs", True, True
    if is_uks and s2 < 1e-3 and (gap is not None and float(gap) > 4.5):
        return "tier2_ms0_closed_verified", False, True
    if (not is_uks) and nat >= 30:
        return "tier4_large_closed", False, False
    return "tier2_ms0_closed_unverified", False, False


def _init_worker(omp_threads: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    global _SAD_CACHE
    from dft_scf_flow.sad_cache import ElementSADCache

    _SAD_CACHE = ElementSADCache(method="atom")


def _project_one_dir(args_tuple: tuple[str, int, float, bool]) -> dict[str, Any]:
    sdir_str, max_natoms, max_rel_tr, use_gpu = args_tuple
    sdir = Path(sdir_str)
    sample_id = f"OMol25_{sdir.name}"
    t0 = time.perf_counter()
    try:
        from pyscf import gto
        from dft_scf_flow.aux_projector import build_auxmol, dm_to_aux_coeffs
        if use_gpu:
            import cupy as cp
            from dft_scf_flow.gpu_fast_recon import gpu_dm_to_aux_coeffs

        meta = parse_orca_tar_zst(sdir / "orca.tar.zst")
        ok, reason = filter_omol25_sample(
            meta,
            allowed_elements=V3_MAIN_GROUP_ELEMENTS,
            max_natoms=max_natoms,
            source_path=sdir.name,
        )
        if not ok:
            return {"sample_id": sample_id, "ok": False, "reason": reason}

        symbols = meta["symbols"]
        coords = np.asarray(meta["coords"], dtype=np.float64)
        charge = int(meta["charge"])
        spin = int(meta["spin"])
        tier, is_dirad, dirad_verified = classify_v3_tier(meta)

        kw: dict[str, Any] = {
            "atom": list(zip(symbols, coords.tolist())),
            "basis": "def2-TZVPD",
            "charge": charge,
            "spin": spin,
            "unit": "Angstrom",
            "verbose": 0,
        }
        if any(gto.charge(s) > 36 for s in symbols):
            kw["ecp"] = "def2-TZVPD"
        mol = gto.M(**kw)

        dm_tot_orca, dm_spin_orca = load_omol25_density_npz(sdir / "density_mat.npz")
        ao_perm, ao_signs = build_orca_to_pyscf_ao_map(mol)
        dm_tot_py = convert_orca_dm_to_pyscf(dm_tot_orca, ao_perm, ao_signs)
        dm_spin_py = convert_orca_dm_to_pyscf(dm_spin_orca, ao_perm, ao_signs) if dm_spin_orca is not None else None

        s_ao = mol.intor("int1e_ovlp")
        tr_err = abs(float(np.einsum("ij,ij->", dm_tot_py, s_ao)) - float(mol.nelectron))
        rel_tr = tr_err / max(1.0, float(mol.nelectron))
        if rel_tr > max_rel_tr:
            return {"sample_id": sample_id, "ok": False, "reason": f"trace_err:{tr_err:.2e}"}
        spin_tr_err = (
            abs(float(np.einsum("ij,ij->", dm_spin_py, s_ao)) - float(spin))
            if dm_spin_py is not None
            else 0.0
        )

        aux_jfit = build_auxmol(mol, auxbasis=JFIT_AUX)
        dm_sad = _SAD_CACHE.get_dm_sad(mol)
        need_spin = (spin > 0) or is_dirad
        if need_spin and dm_spin_py is not None:
            dm_in = np.stack([0.5 * (dm_tot_py + dm_spin_py), 0.5 * (dm_tot_py - dm_spin_py)], axis=0)
        else:
            dm_in = dm_tot_py

        if use_gpu:
            proj = gpu_dm_to_aux_coeffs(mol, aux_jfit, dm_in, dm_sad=dm_sad, s_ao=s_ao, enforce_conservation=True)
            cp.get_default_memory_pool().free_all_blocks()
        else:
            proj = dm_to_aux_coeffs(mol, aux_jfit, dm_in, dm_sad=dm_sad, metric="coulomb", enforce_conservation=True)
        c_tot_f64 = np.asarray(proj["c_tot"], dtype=np.float64)
        # Canonicalize OMol25 (def2-TZVPD) targets into the unified SAD(def2-SVP) reference frame
        # so T1x (def2-SVP) and OMol25 (def2-TZVPD) share an exact zero-conflict target distribution!
        sad_shift = _SAD_CACHE.get_sad_basis_shift(mol, "def2-TZVPD", "def2-SVP", auxbasis=JFIT_AUX)
        if sad_shift.size == c_tot_f64.size:
            c_tot_f64 = c_tot_f64 + sad_shift
        c_tot = c_tot_f64.astype(np.float32)
        c_spin = (
            np.asarray(proj["c_spin"], dtype=np.float32)
            if (need_spin and proj.get("c_spin") is not None)
            else np.zeros_like(c_tot)
        )

        return {
            "sample_id": sample_id,
            "ok": True,
            "symbols": symbols,
            "coords": coords.astype(np.float32),
            "charge": charge,
            "spin": spin,
            "c_tot": c_tot,
            "c_spin": c_spin,
            "rec": {
                "sample_id": sample_id,
                "source_dir": sdir.name,
                "natoms": len(symbols),
                "charge": charge,
                "spin": spin,
                "converged": True,
                "error": None,
                "q_tot_target": float(proj["q_tot_target"]),
                "q_spin_target": float(proj["q_spin_target"]) if need_spin else 0.0,
                "is_diradical": bool(is_dirad),
                "dirad_verified": bool(dirad_verified),
                "tier": tier,
                "orca_s2": float(meta["s2_actual"]),
                "scf_cycles": meta.get("scf_cycles"),
                "homo_lumo_gap_ev": meta.get("homo_lumo_gap_ev"),
                "trace_err": tr_err,
                "rel_trace_err": rel_tr,
                "spin_trace_err": spin_tr_err,
                "naux_jfit": int(c_tot.size),
                "wall_s": float(time.perf_counter() - t0),
            },
        }
    except Exception as exc:
        return {"sample_id": sample_id, "ok": False, "reason": f"EXC:{type(exc).__name__}:{str(exc)[:140]}"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-SCF OMol25 -> def2-universal-jfit shard projector")
    ap.add_argument("--input-dir", required=True, help="Directory of OMol25 sample subdirectories")
    ap.add_argument("--out-dir", required=True, help="Output directory for records.jsonl, shard_*.npz, geoms.npz")
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--max-natoms", type=int, default=120)
    ap.add_argument("--max-rel-tr", type=float, default=1e-6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--omp-threads", type=int, default=1)
    ap.add_argument("--gpu", action="store_true", help="Use single-process GPU int3c2e_bdiv projection (~100x faster on large AOs)")
    ap.add_argument("--start-shard-id", type=int, default=0)
    args = ap.parse_args()

    in_root = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dirs = sorted(
        [
            str(d)
            for d in in_root.iterdir()
            if d.is_dir() and (d / "density_mat.npz").exists() and (d / "orca.tar.zst").exists()
        ]
    )
    print(f"[omol25_proj] input_dirs={len(dirs)} gpu={args.gpu} workers={args.workers} out_dir={out_dir}", flush=True)

    rec_path = out_dir / "records.jsonl"
    shard_id = int(args.start_shard_id)
    npz_buf: dict[str, np.ndarray] = {}
    geom_sids: list[str] = []
    geom_offs: list[int] = [0]
    geom_syms: list[str] = []
    geom_coords: list[np.ndarray] = []
    geom_charges: list[int] = []
    geom_spins: list[int] = []

    n_ok = n_skip = 0
    t_start = time.perf_counter()

    def _flush_shard() -> None:
        nonlocal shard_id, npz_buf
        if not npz_buf:
            return
        sp = out_dir / f"shard_{shard_id:04d}.npz"
        np.savez_compressed(sp, **npz_buf)
        npz_buf = {}
        shard_id += 1

    tasks = [(d, int(args.max_natoms), float(args.max_rel_tr), bool(args.gpu)) for d in dirs]

    def _consume(i: int, res: dict[str, Any]) -> None:
        nonlocal n_ok, n_skip
        if not res.get("ok"):
            n_skip += 1
            return
        sid = res["sample_id"]
        rec = res["rec"]
        rec["shard_id"] = shard_id
        npz_buf[f"{sid}::c_tot"] = res["c_tot"]
        npz_buf[f"{sid}::c_spin"] = res["c_spin"]

        geom_sids.append(sid)
        geom_syms.extend(res["symbols"])
        geom_coords.append(res["coords"])
        geom_offs.append(len(geom_syms))
        geom_charges.append(int(res["charge"]))
        geom_spins.append(int(res["spin"]))

        with rec_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        n_ok += 1

        if len(npz_buf) >= 2 * int(args.shard_size):
            _flush_shard()
        if i % 50 == 0 or i == len(tasks):
            dt = time.perf_counter() - t_start
            print(
                f"  [{i}/{len(tasks)}] ok={n_ok} skip={n_skip} rate={i/max(dt,1e-3):.2f}/s shards={shard_id}",
                flush=True,
            )

    if args.gpu:
        global _SAD_CACHE
        from dft_scf_flow.sad_cache import ElementSADCache

        _SAD_CACHE = ElementSADCache(method="atom")
        for i, t in enumerate(tasks, 1):
            _consume(i, _project_one_dir(t))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=(args.omp_threads,)) as pool:
            for i, res in enumerate(pool.imap_unordered(_project_one_dir, tasks, chunksize=4), 1):
                _consume(i, res)

    _flush_shard()
    if geom_sids:
        np.savez_compressed(
            out_dir / "geoms.npz",
            sample_id=np.asarray(geom_sids, dtype=str),
            atom_offset=np.asarray(geom_offs, dtype=np.int64),
            symbols=np.asarray(geom_syms, dtype=str),
            coords=np.concatenate(geom_coords, axis=0).astype(np.float32),
            charge=np.asarray(geom_charges, dtype=np.int32),
            spin=np.asarray(geom_spins, dtype=np.int32),
        )
    print(f"[omol25_proj] DONE ok={n_ok} skip={n_skip} wall={time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
