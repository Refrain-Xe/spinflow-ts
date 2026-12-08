#!/usr/bin/env python
"""Overnight GPU Job 3B: Generate hyb_gga_xc_wb97x_d / def2-SVP SCF energies and
def2-universal-jfit AO-SAD Coulomb c_tot labels for Transition1x endpoints on A100.

Features:
  - Filters split (default: train) from /content/work/data/t1x_all_endpoints.npz
  - GPU RKS wB97X-D/def2-SVP + DF(def2-universal-jkfit), grids.level=3, conv_tol=1e-8
  - GPU int3c2e_bdiv AO-SAD Coulomb projection into def2-universal-jfit
  - Cross-checks CPU dm_to_aux_coeffs parity (< 1e-8) on geometry 0
  - Resumable shard_XXXXX.npz (--shard-size 300) + records.jsonl (atomic .tmp + os.replace)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np
from pyscf import dft, gto

sys.path.insert(0, "/content/work/src")
from dft_scf_flow.aux_projector import aux_int1e1c, build_auxmol, dm_to_aux_coeffs
from dft_scf_flow.sad_cache import ElementSADCache

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUXBASIS = "def2-universal-jkfit"
AUXBASIS = "def2-universal-jfit"
GRID_LEVEL = 3
CONV_TOL = 1e-8
SCHEMA_VERSION = "t1x_wb97xd_gpu_jfit_v1"


def _cleanup_gpu() -> None:
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def _array_md5(arr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(arr, dtype="<f8").tobytes()).hexdigest()


def _load_split(npz_path: str, split: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with np.load(npz_path, allow_pickle=False) as z:
        splits = z["split"]
        idx_all = np.flatnonzero(splits == split) if split != "all" else np.arange(len(splits))
        offs = z["atom_offset"]
        sample_ids = z["sample_id"]
        sids = z["sid"]
        roles = z["frame_role"]
        nats = z["natoms"]
        syms_all = z["symbols"]
        coords_all = z["coords"]
        charges = z["charge"]
        spins = z["spin"]
        e_refs = z["e_ref_wb97x_eV"]
        for local_idx, row in enumerate(idx_all):
            r = int(row)
            i0, i1 = int(offs[r]), int(offs[r + 1])
            items.append(
                {
                    "idx": local_idx,
                    "split": str(splits[r]),
                    "sample_id": str(sample_ids[r]),
                    "sid": int(sids[r]),
                    "role": str(roles[r]),
                    "natoms": int(nats[r]),
                    "symbols": [str(s) for s in syms_all[i0:i1]],
                    "coords": np.asarray(coords_all[i0:i1], dtype=np.float64),
                    "charge": int(charges[r]),
                    "spin": int(spins[r]),
                    "e_ref_wb97x_eV": float(e_refs[r]),
                }
            )
    return items


def _flush_shard(out_dir: Path, records_path: Path, shard_id: int, buf: list[tuple[dict[str, Any], np.ndarray | None]]) -> None:
    if not buf:
        return
    valid = [(r, ct) for (r, ct) in buf if ct is not None]
    if valid:
        sp = out_dir / f"shard_{shard_id:05d}.npz"
        payload: dict[str, np.ndarray] = {}
        if sp.exists():
            with np.load(sp, allow_pickle=False) as z:
                payload = {k: z[k] for k in z.files}
        for r, ct in valid:
            payload[f"{r['sample_id']}::c_tot"] = ct
        tmp = out_dir / f"shard_{shard_id:05d}.npz.tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **payload)
        os.replace(tmp, sp)
    with open(records_path, "a", encoding="utf-8") as f:
        for r, _ in buf:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())
    buf.clear()


def _resume_done(out_dir: Path, records_path: Path) -> set[str]:
    done: set[str] = set()
    if not records_path.exists():
        return done
    claims: dict[str, int] = {}
    with open(records_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("schema_version") != SCHEMA_VERSION or r.get("error") or not r.get("converged"):
                continue
            claims[r["sample_id"]] = int(r["shard_id"])
    cache: dict[int, set[str]] = {}
    for sid_str, shard_id in claims.items():
        if shard_id not in cache:
            sp = out_dir / f"shard_{shard_id:05d}.npz"
            if sp.exists():
                with np.load(sp, allow_pickle=False) as z:
                    cache[shard_id] = set(z.files)
            else:
                cache[shard_id] = set()
        if f"{sid_str}::c_tot" in cache[shard_id]:
            done.add(sid_str)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU Transition1x wB97X-D/def2-SVP jfit label production")
    ap.add_argument("--npz", default="/content/work/data/t1x_all_endpoints.npz")
    ap.add_argument("--out-dir", default="/content/work/out/t1x_wb97xd_jfit")
    ap.add_argument("--split", default="train")
    ap.add_argument("--shard-size", type=int, default=300)
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from gpu4pyscf.df import int3c2e_bdiv

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"

    items = _load_split(args.npz, args.split)
    if args.limit is not None:
        items = items[: args.limit]
    done = _resume_done(out_dir, records_path) if args.resume else set()
    print(f"[gpu_t1x_jfit] split={args.split} target={len(items)} done={len(done)} pending={len(items)-len(done)}", flush=True)

    sad = ElementSADCache(method="atom")
    parity_ok = False
    t_start = time.perf_counter()
    buffers: dict[int, list[tuple[dict[str, Any], np.ndarray | None]]] = {}
    processed = 0
    converged_cnt = 0

    for spec in items:
        sample_id = spec["sample_id"]
        if sample_id in done:
            continue
        shard_id = int(spec["idx"]) // int(args.shard_size)
        mf = None
        opt3c = None
        t0 = time.perf_counter()
        rec: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "idx": int(spec["idx"]),
            "split": spec["split"],
            "sample_id": sample_id,
            "sid": int(spec["sid"]),
            "role": spec["role"],
            "natoms": int(spec["natoms"]),
            "shard_id": shard_id,
            "converged": False,
            "error": None,
        }
        c_tot_np = None
        try:
            mol = gto.M(
                atom=list(zip(spec["symbols"], spec["coords"].tolist())),
                basis=BASIS,
                charge=spec["charge"],
                spin=spec["spin"],
                unit="Angstrom",
                verbose=0,
            )
            aux_jfit = build_auxmol(mol, auxbasis=AUXBASIS)
            mf = dft.RKS(mol, xc=XC).density_fit(auxbasis=DF_AUXBASIS).to_gpu()
            mf.grids.level = GRID_LEVEL
            mf.conv_tol = CONV_TOL
            mf.max_cycle = 100
            mf.verbose = 0
            e_scf = float(mf.kernel())
            cyc = int(mf.cycles)
            stage = "diis"
            if not mf.converged:
                mf_n = mf.newton()
                mf_n.grids.level = GRID_LEVEL
                mf_n.conv_tol = CONV_TOL
                mf_n.max_cycle = 60
                mf_n.verbose = 0
                e_scf = float(mf_n.kernel(mf.make_rdm1()))
                cyc += int(mf_n.cycles)
                mf = mf_n
                stage = "newton"
            if not mf.converged:
                rec["error"] = "scf_not_converged"
            else:
                dm_cp = cp.asarray(mf.make_rdm1(), dtype=cp.float64)
                dm_sad_np = sad.get_dm_sad(mol)
                dm_sad_cp = cp.asarray(dm_sad_np, dtype=cp.float64)
                s_ao_cp = cp.asarray(mol.intor("int1e_ovlp"), dtype=cp.float64)
                ddm_tot = dm_cp - dm_sad_cp
                q_tot = float(cp.einsum("ij,ij->", ddm_tot, s_ao_cp))

                opt3c = int3c2e_bdiv.Int3c2eOpt(mol, aux_jfit).build()
                m_aux = int3c2e_bdiv.int2c2e(aux_jfit)
                m_aux[cp.diag_indices(aux_jfit.nao)] += 1e-10
                rhs = int3c2e_bdiv.contract_int3c2e_dm(mol, aux_jfit, ddm_tot, hermi=1, int3c2e_opt=opt3c)
                c_tot = cp.linalg.solve(m_aux, rhs)
                q_int_cp = cp.asarray(aux_int1e1c(aux_jfit), dtype=cp.float64)
                qn2 = float(cp.dot(q_int_cp, q_int_cp))
                if qn2 > 0.0:
                    c_tot = c_tot + ((q_tot - float(cp.dot(q_int_cp, c_tot))) / qn2) * q_int_cp
                c_tot_np = cp.asnumpy(c_tot).astype(np.float64)

                if not parity_ok:
                    p_cpu = dm_to_aux_coeffs(mol, aux_jfit, cp.asnumpy(dm_cp), dm_sad=dm_sad_np, metric="coulomb", enforce_conservation=True)
                    diff = float(np.max(np.abs(c_tot_np - p_cpu["c_tot"])))
                    if diff >= 1e-8:
                        raise AssertionError(f"Parity check failed: diff={diff:.3e}")
                    parity_ok = True
                    print(f"[PARITY PASS] {sample_id}: max|c_tot_gpu - c_tot_cpu| = {diff:.3e}", flush=True)

                rec.update(
                    {
                        "converged": True,
                        "scf_stage": stage,
                        "cycles": cyc,
                        "e_scf": e_scf,
                        "e_ref_wb97x_eV": spec["e_ref_wb97x_eV"],
                        "nao": int(mol.nao),
                        "naux": int(aux_jfit.nao),
                        "q_tot_target": q_tot,
                        "md5": _array_md5(c_tot_np),
                        "wall_s": time.perf_counter() - t0,
                    }
                )
                converged_cnt += 1
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:220]}"
            c_tot_np = None
        finally:
            try:
                if mf is not None and getattr(mf, "with_df", None) is not None:
                    mf.with_df.reset()
            except Exception:
                pass
            mf = opt3c = None
            processed += 1
            if processed % 25 == 0:
                _cleanup_gpu()

        buf = buffers.setdefault(shard_id, [])
        buf.append((rec, c_tot_np))
        if len(buf) >= 50:
            _flush_shard(out_dir, records_path, shard_id, buf)

        if processed % 100 == 0:
            dt = time.perf_counter() - t_start
            print(f"[gpu_t1x_jfit] processed={processed} conv={converged_cnt} rate={processed / max(1e-6, dt / 3600):.0f}/h elapsed={dt:.1f}s", flush=True)

    for sid_k in sorted(list(buffers.keys())):
        _flush_shard(out_dir, records_path, sid_k, buffers[sid_k])
    _cleanup_gpu()
    print(f"[gpu_t1x_jfit] DONE processed={processed} conv={converged_cnt} elapsed={time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
