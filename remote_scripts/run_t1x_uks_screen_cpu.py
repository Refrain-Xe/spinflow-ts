#!/usr/bin/env python
"""Phase 1-B (CPU fallback on local CPU workstation, <= 8 physical cores):
Transition1x test-split TS RKS->UKS broken-symmetry diradical screening at
hyb_gga_xc_wb97x_d / def2-SVP with def2-universal-jfit AO-SAD Coulomb labels
and rsh_kpbe_g1 (PBE pre-diag + K_RSH) cycle-0 variational verification.

Red lines:
  - Strictly <= 8 physical cores (default 4 workers x 2 OMP threads, OPENBLAS/MKL/NUMEXPR=1)
  - CPU only (CUDA_VISIBLE_DEVICES="" so RTX 4060 Ti is completely untouched)
  - Always xc="hyb_gga_xc_wb97x_d", sl_xc="PBE", auxbasis="def2-universal-jfit"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUXBASIS = "def2-universal-jkfit"
AUXBASIS = "def2-universal-jfit"
GRID_LEVEL = 3
CONV_TOL = 1e-8
STAB_GRID_LEVEL = 1
MAX_STAB_CYCLES = 3
STAB_NROOTS = 1
STAB_TOL = 1e-3
DE_BREAK_EH = 1e-5
S2_BREAK = 0.05
HA_TO_KCAL = 627.509474
SCHEMA_VERSION = "t1x_uks_cpu_v1_jfit"

SMOKE_DIRADICAL_SIDS = (8831, 7938, 7060, 8885)
SMOKE_NORMAL_SIDS = (249, 1062)

_WORKER_CFG: dict[str, Any] = {}


def _init_worker(cfg: dict[str, Any]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(cfg["omp_threads"])
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg["openblas_threads"])
    os.environ["MKL_NUM_THREADS"] = str(cfg["openblas_threads"])
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYSCF_MAX_MEMORY"] = str(cfg["pyscf_max_memory"])
    global _WORKER_CFG
    _WORKER_CFG = cfg


def _array_md5(arrays: list[np.ndarray]) -> str:
    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def _run_one(task: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    can_idx, fr = task
    from pyscf import dft, gto
    from dft_scf_flow.aux_projector import build_auxmol, dm_to_aux_coeffs
    from dft_scf_flow.local_frame_wigner import reconstruct_rsh_dm0
    from dft_scf_flow.sad_cache import ElementSADCache
    from dft_scf_flow.stability import run_stabilized_scf

    cfg = _WORKER_CFG
    max_cycle = int(cfg["max_cycle"])
    t_total0 = time.perf_counter()

    rec: dict[str, Any] = {
        "can_idx": int(can_idx),
        "schema_version": SCHEMA_VERSION,
        "xc": XC,
        "basis": BASIS,
        "df_auxbasis": DF_AUXBASIS,
        "auxbasis": AUXBASIS,
        "grid_level": GRID_LEVEL,
        "conv_tol": CONV_TOL,
        "sample_id": fr["sample_id"],
        "sid": int(fr["sid"]),
        "frame_role": "TS",
        "natoms": int(fr["natoms"]),
        "charge": int(fr["charge"]),
        "spin": int(fr["spin"]),
        "e_ref_wb97x_eV": float(fr["e_ref_wb97x_eV"]),
        "nao": None,
        "naux_jfit": None,
        "e_rks_init": None,
        "rks_init_cycles": None,
        "init_converged": False,
        "switched_to_uks": False,
        "stab_rotations": 0,
        "stable_final": None,
        "e_final": None,
        "total_cycles": None,
        "s2_final": None,
        "converged": False,
        "is_diradical": False,
        "kpbe_recon_s": None,
        "kpbe_e0_err_kcal": None,
        "kpbe_cycles": None,
        "kpbe_eric": None,
        "kpbe_eric_vs_total": None,
        "kpbe_e": None,
        "kpbe_s2": None,
        "kpbe_converged": None,
        "kpbe_hit_gs": None,
        "q_tot_target": None,
        "q_spin_target": None,
        "label_md5": None,
        "shard_id": int(can_idx) // int(cfg["shard_size"]),
        "error": None,
        "wall_s": 0.0,
    }

    try:
        mol = gto.M(
            atom=list(zip(fr["symbols"], fr["coords"].tolist())),
            basis=BASIS,
            charge=int(fr["charge"]),
            spin=int(fr["spin"]),
            unit="Angstrom",
            verbose=0,
        )
        aux_jfit = build_auxmol(mol, auxbasis=AUXBASIS)
        rec["nao"] = int(mol.nao)
        rec["naux_jfit"] = int(aux_jfit.nao)

        base = run_stabilized_scf(
            mol,
            xc=XC,
            is_uks=False,
            dm0=None,
            check_rks_to_uks=True,
            max_stab_cycles=MAX_STAB_CYCLES,
            with_df=True,
            df_auxbasis=DF_AUXBASIS,
            grid_level=GRID_LEVEL,
            max_cycle=max_cycle,
            conv_tol=CONV_TOL,
            stab_nroots=STAB_NROOTS,
            stab_tol=STAB_TOL,
            stab_grid_level=STAB_GRID_LEVEL,
        )

        # Fallback to SOSCF if initial RKS DIIS failed to converge in max_cycle
        if not base["init_converged"]:
            mf_fb = dft.RKS(mol, xc=XC).density_fit(auxbasis=DF_AUXBASIS).newton()
            mf_fb.grids.level = GRID_LEVEL
            mf_fb.conv_tol = CONV_TOL
            mf_fb.max_cycle = max_cycle
            mf_fb.verbose = 0
            mf_fb.kernel()
            if mf_fb.converged:
                dm_seed = np.asarray(mf_fb.make_rdm1(), dtype=np.float64)
                base2 = run_stabilized_scf(
                    mol,
                    xc=XC,
                    is_uks=False,
                    dm0=dm_seed,
                    check_rks_to_uks=True,
                    max_stab_cycles=MAX_STAB_CYCLES,
                    with_df=True,
                    df_auxbasis=DF_AUXBASIS,
                    grid_level=GRID_LEVEL,
                    max_cycle=max_cycle,
                    conv_tol=CONV_TOL,
                    stab_nroots=STAB_NROOTS,
                    stab_tol=STAB_TOL,
                    stab_grid_level=STAB_GRID_LEVEL,
                )
                base2["init_cycles"] += int(mf_fb.cycles)
                base2["total_cycles"] += int(mf_fb.cycles)
                base = base2

        e_rks_init = float(base["e_init"])
        e_final = float(base["e_final"])
        s2_final = float(base["s2_final"])
        rks_init_cycles = int(base["init_cycles"])
        total_cycles = int(base["total_cycles"])
        switched_to_uks = bool(base["switched_to_uks"])
        converged = bool(base["final_converged"])
        is_diradical = bool(
            switched_to_uks and ((e_final < e_rks_init - DE_BREAK_EH) or (s2_final > S2_BREAK))
        )

        rec.update(
            {
                "e_rks_init": e_rks_init,
                "rks_init_cycles": rks_init_cycles,
                "init_converged": bool(base["init_converged"]),
                "switched_to_uks": switched_to_uks,
                "stab_rotations": int(base["stab_rotations"]),
                "stable_final": base["stable_final"],
                "e_final": e_final,
                "total_cycles": total_cycles,
                "s2_final": s2_final,
                "converged": converged,
                "is_diradical": is_diradical,
            }
        )

        if not converged:
            rec["error"] = "scf_did_not_converge"
            rec["wall_s"] = time.perf_counter() - t_total0
            return rec, None, None

        dm_final = np.asarray(base["dm_final"], dtype=np.float64)
        sad = ElementSADCache(method="atom")
        dm_sad = sad.get_dm_sad(mol)
        proj = dm_to_aux_coeffs(
            mol,
            aux_jfit,
            dm_final,
            dm_sad=dm_sad,
            metric="coulomb",
            enforce_conservation=True,
        )
        c_tot = np.asarray(proj["c_tot"], dtype=np.float64)
        if proj["is_uks"] and proj["c_spin"] is not None:
            c_spin = np.asarray(proj["c_spin"], dtype=np.float64)
        else:
            c_spin = np.zeros_like(c_tot, dtype=np.float64)

        rec["q_tot_target"] = float(proj["q_tot_target"])
        rec["q_spin_target"] = float(proj.get("q_spin_target") or 0.0)
        rec["label_md5"] = _array_md5([c_tot, c_spin])

        if is_diradical:
            mf_ref = dft.UKS(mol, xc=XC).density_fit(auxbasis=DF_AUXBASIS)
            mf_ref.grids.level = GRID_LEVEL
            mf_ref.conv_tol = CONV_TOL
            mf_ref.max_cycle = max_cycle
            mf_ref.verbose = 0
            mf_ref.with_df.build()

            coarse_grids = dft.gen_grid.Grids(mol)
            coarse_grids.level = 1
            coarse_grids.build()

            rec_kpbe = reconstruct_rsh_dm0(
                mol,
                aux_jfit,
                c_tot,
                c_spin=c_spin,
                dm_proj=None,
                k_from_sl=True,
                sl_xc="PBE",
                xc=XC,
                dm_sad=dm_sad,
                is_uks=True,
                grid_level=1,
                mf=mf_ref,
                coarse_grids=coarse_grids,
            )
            dm0 = np.asarray(rec_kpbe["dm0"], dtype=np.float64)
            e0_err_kcal = float((mf_ref.energy_tot(dm=dm0) - e_final) * HA_TO_KCAL)
            e_kpbe = float(mf_ref.kernel(dm0))
            cyc_kpbe = int(mf_ref.cycles)
            conv_kpbe = bool(mf_ref.converged)
            s2_kpbe = float(mf_ref.spin_square()[0])
            hit_gs = bool(
                conv_kpbe
                and abs(e_kpbe - e_final) < 1e-5
                and abs(s2_kpbe - s2_final) < 0.05
            )
            rec.update(
                {
                    "kpbe_recon_s": float(rec_kpbe["timings"]["total_s"]),
                    "kpbe_e0_err_kcal": e0_err_kcal,
                    "kpbe_cycles": cyc_kpbe,
                    "kpbe_eric": float((cyc_kpbe + 1) / max(1, rks_init_cycles)),
                    "kpbe_eric_vs_total": float((cyc_kpbe + 1) / max(1, total_cycles)),
                    "kpbe_e": e_kpbe,
                    "kpbe_s2": s2_kpbe,
                    "kpbe_converged": conv_kpbe,
                    "kpbe_hit_gs": hit_gs,
                }
            )

        rec["wall_s"] = time.perf_counter() - t_total0
        return rec, c_tot, c_spin
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:260]}"
        rec["wall_s"] = time.perf_counter() - t_total0
        return rec, None, None


def load_ts_frames(npz_path: str, split: str | None = None) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    with np.load(npz_path, allow_pickle=False) as z:
        role = z["frame_role"]
        mask = role == "TS"
        if split is not None:
            if "split" not in z.files:
                raise KeyError(f"--split={split!r} requested but {npz_path} has no 'split' array")
            mask = mask & (z["split"] == split)
        ts_idx_all = np.flatnonzero(mask)
        sids = z["sid"]
        order = np.argsort(sids[ts_idx_all], kind="stable")
        ts_idx_all = ts_idx_all[order]

        offs = z["atom_offset"]
        sample_ids = z["sample_id"]
        nats = z["natoms"]
        syms_all = z["symbols"]
        coords_all = z["coords"]
        charges = z["charge"]
        spins = z["spin"]
        e_refs = z["e_ref_wb97x_eV"]

        for can_idx, row in enumerate(ts_idx_all):
            r = int(row)
            i0, i1 = int(offs[r]), int(offs[r + 1])
            frames.append(
                {
                    "can_idx": can_idx,
                    "sample_id": str(sample_ids[r]),
                    "sid": int(sids[r]),
                    "natoms": int(nats[r]),
                    "symbols": [str(s) for s in syms_all[i0:i1]],
                    "coords": np.asarray(coords_all[i0:i1], dtype=np.float64),
                    "charge": int(charges[r]),
                    "spin": int(spins[r]),
                    "e_ref_wb97x_eV": float(e_refs[r]),
                }
            )
    return frames


def _flush_shards_and_records(
    out_dir: Path,
    records_path: Path,
    shard_buffers: dict[int, list[tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]]],
) -> int:
    flushed = 0
    recs_to_append: list[dict[str, Any]] = []
    for shard_id in sorted(list(shard_buffers.keys())):
        items = shard_buffers.pop(shard_id)
        if not items:
            continue
        coeff_items = [(r, ct, cs) for (r, ct, cs) in items if ct is not None and cs is not None]
        if coeff_items:
            shard_path = out_dir / f"shard_{shard_id:05d}.npz"
            payload: dict[str, np.ndarray] = {}
            if shard_path.exists():
                with np.load(shard_path, allow_pickle=False) as z:
                    payload = {k: z[k] for k in z.files}
            for r, ct, cs in coeff_items:
                sid_key = r["sample_id"]
                payload[f"{sid_key}::c_tot"] = ct
                payload[f"{sid_key}::c_spin"] = cs
            tmp_path = out_dir / f"shard_{shard_id:05d}.npz.tmp"
            with open(tmp_path, "wb") as f:
                np.savez(f, **payload)
            os.replace(tmp_path, shard_path)
        for r, _, _ in items:
            recs_to_append.append(r)
            flushed += 1

    if recs_to_append:
        recs_to_append.sort(key=lambda r: int(r["can_idx"]))
        with open(records_path, "a", encoding="utf-8") as f:
            for r in recs_to_append:
                f.write(json.dumps(r) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return flushed


def _resume_done_set(records_path: Path, out_dir: Path) -> set[str]:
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
            if r.get("schema_version") != SCHEMA_VERSION:
                continue
            if r.get("error") or not r.get("converged"):
                continue
            claims[r["sample_id"]] = int(r["shard_id"])

    shard_keys_cache: dict[int, set[str]] = {}
    for sample_id, shard_id in claims.items():
        if shard_id not in shard_keys_cache:
            sp = out_dir / f"shard_{shard_id:05d}.npz"
            if sp.exists():
                with np.load(sp, allow_pickle=False) as z:
                    shard_keys_cache[shard_id] = set(z.files)
            else:
                shard_keys_cache[shard_id] = set()
        present = shard_keys_cache[shard_id]
        if f"{sample_id}::c_tot" in present and f"{sample_id}::c_spin" in present:
            done.add(sample_id)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU Phase 1-B T1x wB97X-D/def2-SVP UKS diradical screening")
    ap.add_argument("--npz", default="data/t1x_test_endpoints.npz")
    ap.add_argument("--split", default=None, help="Optional split filter when using t1x_all_endpoints.npz (train|val|test)")
    ap.add_argument("--out-dir", default="data/t1x_uks_cpu_jfit")
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=2)
    ap.add_argument("--openblas-threads", type=int, default=1)
    ap.add_argument("--pyscf-max-memory", type=int, default=4000)
    ap.add_argument("--max-cycle", type=int, default=100)
    ap.add_argument("--flush-every", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sids", nargs="+", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.workers * args.omp_threads > 8:
        raise SystemExit(
            f"Refusing to exceed 8 physical cores on local CPU workstation: workers({args.workers}) * omp_threads({args.omp_threads}) > 8"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"

    all_frames = load_ts_frames(args.npz, split=args.split)
    selected = all_frames
    if args.smoke:
        keep = set(SMOKE_DIRADICAL_SIDS) | set(SMOKE_NORMAL_SIDS)
        selected = [f for f in all_frames if f["sid"] in keep]
    elif args.sids:
        keep = set(args.sids)
        selected = [f for f in all_frames if f["sid"] in keep]
    if args.limit is not None:
        selected = selected[: args.limit]

    done_ids: set[str] = set()
    if args.resume:
        done_ids = _resume_done_set(records_path, out_dir)
    pending = [(f["can_idx"], f) for f in selected if f["sample_id"] not in done_ids]

    print(
        f"[t1x_uks_cpu] total={len(selected)} done={len(done_ids)} pending={len(pending)} "
        f"workers={args.workers} omp={args.omp_threads} shard_size={args.shard_size}",
        flush=True,
    )

    if not pending:
        print("[t1x_uks_cpu] Nothing pending.", flush=True)
        return

    cfg = {
        "omp_threads": int(args.omp_threads),
        "openblas_threads": int(args.openblas_threads),
        "pyscf_max_memory": int(args.pyscf_max_memory),
        "max_cycle": int(args.max_cycle),
        "shard_size": int(args.shard_size),
    }

    t0 = time.perf_counter()
    shard_buffers: dict[int, list[tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]]] = {}
    buf_count = 0
    n_done = 0
    n_dirad = 0
    n_conv = 0
    n_kpbe_hit = 0

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for rec, ct, cs in pool.imap_unordered(_run_one, pending):
            n_done += 1
            if rec["converged"]:
                n_conv += 1
            if rec["is_diradical"]:
                n_dirad += 1
                if rec.get("kpbe_hit_gs"):
                    n_kpbe_hit += 1
            kpbe_info = (
                f" kpbe_e0={rec['kpbe_e0_err_kcal']:+.2f}kcal cyc={rec['kpbe_cycles']} "
                f"s2={rec['kpbe_s2']:.3f} hit={int(bool(rec['kpbe_hit_gs']))}"
                if rec["is_diradical"] and rec.get("kpbe_e0_err_kcal") is not None
                else ""
            )
            print(
                f"[{n_done}/{len(pending)}] {rec['sample_id']} nat={rec['natoms']} "
                f"conv={int(rec['converged'])} dirad={int(rec['is_diradical'])} "
                f"e_init={rec['e_rks_init']} e_fin={rec['e_final']} s2={rec['s2_final']} "
                f"cyc={rec['rks_init_cycles']}/{rec['total_cycles']} t={rec['wall_s']:.1f}s"
                f"{kpbe_info}"
                + (f" ERR={rec['error']}" if rec["error"] else ""),
                flush=True,
            )
            shard_buffers.setdefault(int(rec["shard_id"]), []).append((rec, ct, cs))
            buf_count += 1
            if buf_count >= int(args.flush_every):
                _flush_shards_and_records(out_dir, records_path, shard_buffers)
                buf_count = 0

    if buf_count > 0:
        _flush_shards_and_records(out_dir, records_path, shard_buffers)

    print(
        f"[t1x_uks_cpu] COMPLETE done={n_done} conv={n_conv}/{n_done} "
        f"diradicals={n_dirad} kpbe_hit_gs={n_kpbe_hit}/{n_dirad} "
        f"elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
