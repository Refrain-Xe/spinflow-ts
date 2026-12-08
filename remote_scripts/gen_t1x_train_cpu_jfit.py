#!/usr/bin/env python
"""Generate strictly zero-leakage CPU-parallel T1x DF-UKS/jfit training labels.

Matches the exact seed, candidate pool, zero-leakage filtering, shard schema,
and records.jsonl format of `gen_t1x_train_gpu_jfit.py` so GPU (A100) and
cpu9950x generate disjoint slices of the remaining Transition1x pool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np

# Note: do NOT import pyscf at module top level before worker env vars are set.

WORKSPACE = Path(__file__).resolve().parents[1]
if (WORKSPACE / "src").exists():
    sys.path.insert(0, str(WORKSPACE / "src"))
if (WORKSPACE / "remote_ref").exists():
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUXBASIS = "def2-universal-jkfit"
AUXBASIS = "def2-universal-jfit"
GRID_LEVEL = 3
CONV_TOL = 1e-8
HA_TO_KCAL = 627.509474

_WORKER_SAD = None


def _hill_formula_from_symbols(symbols: list[str]) -> str:
    counts: dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    parts: list[str] = []
    if "C" in counts:
        n = counts.pop("C")
        parts.append("C" if n == 1 else f"C{n}")
        if "H" in counts:
            nh = counts.pop("H")
            parts.append("H" if nh == 1 else f"H{nh}")
    for el in sorted(counts):
        n = counts[el]
        parts.append(el if n == 1 else f"{el}{n}")
    return "".join(parts)


def _array_md5(arrays: list[np.ndarray]) -> str:
    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def _extract_sids_from_dir(coeff_dir: Path) -> set[int]:
    rec_file = coeff_dir / "records.jsonl"
    sids: set[int] = set()
    if not rec_file.exists():
        raise FileNotFoundError(f"Missing records.jsonl in {coeff_dir}")
    with open(rec_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("error"):
                continue
            sv = r.get("sid")
            if sv is None:
                sid_str = str(r.get("sample_id", ""))
                if "sid" in sid_str:
                    sv = int(sid_str.split("sid")[1].split("_")[0])
            if sv is not None:
                sids.add(int(sv))
    return sids


def _load_resume_state(out_dir: Path) -> tuple[set[str], int, int]:
    """Return (done_sample_ids, next_shard_id, n_existing_dirad)."""
    done: set[str] = set()
    max_shard_id = -1
    n_dirad = 0
    rec_file = out_dir / "records.jsonl"
    if rec_file.exists():
        with open(rec_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add(str(r["sample_id"]))
                sh_id = int(r.get("shard_id", -1))
                if sh_id > max_shard_id:
                    max_shard_id = sh_id
                if r.get("is_diradical") and not r.get("error") and r.get("converged"):
                    n_dirad += 1
    for sp in out_dir.glob("shard_*.npz"):
        try:
            sh_id = int(sp.stem.split("_")[1])
            if sh_id > max_shard_id:
                max_shard_id = sh_id
        except Exception:
            pass
    return done, max_shard_id + 1, n_dirad


def _flush_shard(
    out_dir: Path,
    shard_id: int,
    npz_buf: dict[str, np.ndarray],
    rec_buf: list[dict[str, Any]],
) -> None:
    if not rec_buf:
        return
    if npz_buf:
        shard_path = out_dir / f"shard_{shard_id:05d}.npz"
        tmp_path = out_dir / f".shard_{shard_id:05d}.npz.tmp"
        with open(tmp_path, "wb") as f:
            np.savez(f, **npz_buf)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, shard_path)

    rec_path = out_dir / "records.jsonl"
    with open(rec_path, "a", encoding="utf-8") as f:
        for rec in rec_buf:
            f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _init_worker(omp_threads: int, blas_threads: int) -> None:
    global _WORKER_SAD
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(blas_threads)
    os.environ["MKL_NUM_THREADS"] = str(blas_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(blas_threads)

    from dft_scf_flow.sad_cache import ElementSADCache

    _WORKER_SAD = ElementSADCache(method="atom")


def _worker_solve_sample(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from pyscf import dft, gto

    from dft_scf_flow.aux_projector import build_auxmol, dm_to_aux_coeffs
    from dft_scf_flow.sad_cache import ElementSADCache
    from dft_scf_flow.stability import run_stabilized_scf

    global _WORKER_SAD
    if _WORKER_SAD is None:
        _WORKER_SAD = ElementSADCache(method="atom")

    t0 = time.perf_counter()
    sid = int(spec["sid"])
    sample_id = str(spec["sample_id"])
    rec: dict[str, Any] = {
        "schema_version": "t1x_uks_cpu_v25_jfit",
        "xc": XC,
        "basis": BASIS,
        "df_auxbasis": DF_AUXBASIS,
        "auxbasis": AUXBASIS,
        "grid_level": GRID_LEVEL,
        "conv_tol": CONV_TOL,
        "sample_id": sample_id,
        "sid": sid,
        "frame_role": "TS",
        "formula": spec["formula"],
        "natoms": len(spec["symbols"]),
        "charge": int(spec["charge"]),
        "spin": int(spec["spin"]),
        "e_ref_wb97x_eV": float(spec["e_ref_wb97x_eV"]),
        "error": None,
    }
    npz_items: dict[str, np.ndarray] = {}

    try:
        mol = gto.M(
            atom=list(zip(spec["symbols"], np.asarray(spec["coords"], dtype=np.float64).tolist())),
            basis=BASIS,
            charge=int(spec["charge"]),
            spin=int(spec["spin"]),
            unit="Angstrom",
            verbose=0,
        )
        aux_jfit = build_auxmol(mol, auxbasis=AUXBASIS)
        is_open_init = bool(spec["spin"] != 0)

        res = run_stabilized_scf(
            mol,
            xc=XC,
            is_uks=is_open_init,
            dm0=None,
            check_rks_to_uks=True,
            max_stab_cycles=2,
            with_df=True,
            df_auxbasis=DF_AUXBASIS,
            grid_level=GRID_LEVEL,
            max_cycle=100,
            conv_tol=CONV_TOL,
            stab_nroots=1,
            stab_tol=1e-3,
            stab_grid_level=1,
        )
        if not res["final_converged"]:
            mf_n = (
                dft.UKS(mol, xc=XC) if res["is_uks_final"] else dft.RKS(mol, xc=XC)
            ).density_fit(auxbasis=DF_AUXBASIS).newton()
            mf_n.grids.level = GRID_LEVEL
            mf_n.conv_tol = CONV_TOL
            mf_n.max_cycle = 60
            mf_n.verbose = 0
            mf_n.kernel(res["dm_final"])
            if not mf_n.converged:
                raise RuntimeError("CPU SCF failed to converge even after SOSCF newton fallback")
            dm_seed = np.asarray(mf_n.make_rdm1(), dtype=np.float64)
            res = run_stabilized_scf(
                mol,
                xc=XC,
                is_uks=bool(res["is_uks_final"]),
                dm0=dm_seed,
                check_rks_to_uks=(not bool(res["is_uks_final"])),
                max_stab_cycles=2,
                with_df=True,
                df_auxbasis=DF_AUXBASIS,
                grid_level=GRID_LEVEL,
                max_cycle=100,
                conv_tol=CONV_TOL,
                stab_nroots=1,
                stab_tol=1e-3,
                stab_grid_level=1,
            )
            if not res["final_converged"]:
                raise RuntimeError("Stabilized CPU SCF did not converge after SOSCF seed")

        dm_final = np.asarray(res["dm_final"], dtype=np.float64)
        is_uks_gt = bool(res["is_uks_final"])
        e_init = float(res["e_init"])
        e_final = float(res["e_final"])
        s2_final = float(res["s2_final"]) if is_uks_gt else 0.0
        is_diradical = bool(is_uks_gt and s2_final > 0.01)

        dm_sad = np.asarray(_WORKER_SAD.get_dm_sad(mol), dtype=np.float64)
        proj = dm_to_aux_coeffs(
            mol,
            aux_jfit,
            dm_final,
            dm_sad=dm_sad,
            metric="coulomb",
            enforce_conservation=True,
        )
        ct = np.asarray(proj["c_tot"], dtype=np.float64)
        if proj["c_spin"] is None or (not is_diradical and not is_uks_gt):
            cs = np.zeros_like(ct)
        else:
            cs = np.asarray(proj["c_spin"], dtype=np.float64)

        npz_items[f"{sample_id}::c_tot"] = ct
        npz_items[f"{sample_id}::c_spin"] = cs

        rec.update(
            {
                "nao": int(mol.nao),
                "naux_jfit": int(aux_jfit.nao),
                "e_rks_init": e_init,
                "rks_init_cycles": int(res["init_cycles"]),
                "init_converged": bool(res["init_converged"]),
                "switched_to_uks": bool(res["switched_to_uks"]),
                "stab_rotations": int(res["stab_rotations"]),
                "stable_final": bool(res["stable_final"]) if res["stable_final"] is not None else True,
                "stab_delta_e_kcal": float((e_final - e_init) * HA_TO_KCAL),
                "e_final": e_final,
                "s2_final": s2_final,
                "converged": True,
                "is_diradical": is_diradical,
                "q_tot_target": float(proj["q_tot_target"]),
                "q_spin_target": float(proj["q_spin_target"]),
                "label_md5": _array_md5([ct, cs]),
                "wall_s": time.perf_counter() - t0,
            }
        )
    except Exception as exc:
        rec.update(
            {
                "shard_id": -1,
                "converged": False,
                "is_diradical": False,
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                "wall_s": time.perf_counter() - t0,
            }
        )
    return rec, npz_items


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate zero-leakage T1x CPU-parallel jfit labels")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--train1k-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start-idx", type=int, default=6600)
    ap.add_argument("--end-idx", type=int, default=8562)
    ap.add_argument("--sids-file", default=None)
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=202605)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--omp-threads", type=int, default=2)
    ap.add_argument("--blas-threads", type=int, default=1)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    t_global = time.perf_counter()
    tr1_sids = _extract_sids_from_dir(Path(args.train1k_dir))
    va_sids = _extract_sids_from_dir(Path(args.val_dir))
    te_sids = _extract_sids_from_dir(Path(args.test_dir))
    existing_sids = tr1_sids | va_sids | te_sids

    all_ts_by_sid: dict[int, dict[str, Any]] = {}
    with np.load(args.npz, allow_pickle=False) as z:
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
            all_ts_by_sid[sv] = {
                "sample_id": f"T1x_sid{sv}_TS",
                "sid": sv,
                "symbols": sym_list,
                "formula": _hill_formula_from_symbols(sym_list),
                "coords": np.asarray(coords[i0:i1], dtype=np.float64),
                "charge": int(charges[i]),
                "spin": int(spins[i]),
                "e_ref_wb97x_eV": float(e_refs[i]),
            }

    val_formulas = {all_ts_by_sid[s]["formula"] for s in va_sids if s in all_ts_by_sid}
    test_formulas = {all_ts_by_sid[s]["formula"] for s in te_sids if s in all_ts_by_sid}
    forbidden_formulas = val_formulas | test_formulas

    candidates = [
        ent
        for sv, ent in sorted(all_ts_by_sid.items())
        if ent["formula"] not in forbidden_formulas and sv not in existing_sids
    ]
    if args.sids_file:
        target_sids = [int(sv) for sv in json.loads(Path(args.sids_file).read_text(encoding="utf-8"))]
        selected = []
        for sv in target_sids:
            ent = all_ts_by_sid[sv]
            assert ent["formula"] not in forbidden_formulas, f"Formula leakage for sid={sv} ({ent['formula']})!"
            selected.append(ent)
        slice_desc = f"sids_file={args.sids_file}"
    else:
        end_idx = args.end_idx if args.end_idx is not None else len(candidates)
        if not (0 <= args.start_idx <= end_idx <= len(candidates)):
            raise RuntimeError(
                f"Invalid slice [{args.start_idx}:{end_idx}) for pool size {len(candidates)}"
            )

        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(candidates))
        selected = [candidates[int(k)] for k in perm[args.start_idx : end_idx]]
        slice_desc = f"slice=[{args.start_idx}:{end_idx})"

    selected_formulas = {e["formula"] for e in selected}
    selected_sids = {e["sid"] for e in selected}
    assert len(selected_formulas & forbidden_formulas) == 0, "Formula leakage into val/test detected!"
    if not args.sids_file:
        assert len(selected_sids & existing_sids) == 0, "SID overlap with train1k/val/test detected!"
    print(
        f"[gen_t1x_cpu] pool={len(candidates)} {slice_desc} "
        f"selected={len(selected)} selected_formulas={len(selected_formulas)} "
        f"workers={args.workers} omp={args.omp_threads} blas={args.blas_threads}",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        done_ids, next_shard_id, n_dirad_prev = _load_resume_state(out_dir)
    else:
        for p in out_dir.glob("shard_*.npz"):
            p.unlink()
        rec_p = out_dir / "records.jsonl"
        if rec_p.exists():
            rec_p.unlink()
        done_ids, next_shard_id, n_dirad_prev = set(), 0, 0

    pending = [e for e in selected if e["sample_id"] not in done_ids]
    print(
        f"[gen_t1x_cpu] out_dir={out_dir} done={len(done_ids)} pending={len(pending)} "
        f"next_shard={next_shard_id}",
        flush=True,
    )
    if not pending:
        return

    shard_id = next_shard_id
    npz_buf: dict[str, np.ndarray] = {}
    rec_buf: list[dict[str, Any]] = []
    n_done_run = 0
    n_dirad_run = 0
    n_err_run = 0
    t_loop = time.perf_counter()
    log_every = 25 if len(pending) >= 50 else max(1, min(10, len(pending)))

    try:
        ctx = mp.get_context("spawn")
        max_in_flight = max(args.workers * 4, 8)
        it = iter(pending)
        in_flight: set = set()
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(args.omp_threads, args.blas_threads),
        ) as ex:
            for _ in range(min(max_in_flight, len(pending))):
                try:
                    in_flight.add(ex.submit(_worker_solve_sample, next(it)))
                except StopIteration:
                    break

            while in_flight:
                done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    try:
                        nxt = next(it)
                        in_flight.add(ex.submit(_worker_solve_sample, nxt))
                    except StopIteration:
                        pass

                    rec, npz_items = fut.result()
                    if rec.get("converged") and not rec.get("error"):
                        rec["shard_id"] = shard_id
                        npz_buf.update(npz_items)
                        if rec.get("is_diradical"):
                            n_dirad_run += 1
                    else:
                        n_err_run += 1
                        print(f"  [ERR] {rec['sample_id']}: {rec.get('error')}", flush=True)

                    rec_buf.append(rec)
                    n_done_run += 1

                    n_valid_in_buf = sum(1 for r in rec_buf if r.get("converged") and not r.get("error"))
                    if n_valid_in_buf >= args.shard_size or len(rec_buf) >= args.shard_size * 2:
                        _flush_shard(out_dir, shard_id, npz_buf, rec_buf)
                        shard_id += 1
                        npz_buf.clear()
                        rec_buf.clear()

                    if n_done_run % log_every == 0 or n_done_run == len(pending):
                        elapsed = time.perf_counter() - t_loop
                        rate = elapsed / max(1, n_done_run)
                        eta_min = rate * max(0, len(pending) - n_done_run) / 60.0
                        tot_done = len(done_ids) + n_done_run
                        tot_dir = n_dirad_prev + n_dirad_run
                        mol_per_min = 60.0 / max(1e-6, rate)
                        print(
                            f"[gen_t1x_cpu {tot_done}/{len(selected)}] wall/mol={rate:.2f}s "
                            f"({mol_per_min:.1f} mol/min) dirad={tot_dir} "
                            f"({100.0 * tot_dir / max(1, tot_done):.1f}%) err={n_err_run} "
                            f"eta={eta_min:.1f}m",
                            flush=True,
                        )
    finally:
        if rec_buf:
            _flush_shard(out_dir, shard_id, npz_buf, rec_buf)
            npz_buf.clear()
            rec_buf.clear()

    total_wall = time.perf_counter() - t_global
    mol_min = (60.0 * n_done_run / total_wall) if total_wall > 0 else 0.0
    print(
        f"[gen_t1x_cpu DONE] total_wall={total_wall:.1f}s run_done={n_done_run} "
        f"throughput={mol_min:.2f}mol/min run_dirad={n_dirad_run} run_err={n_err_run}",
        flush=True,
    )


if __name__ == "__main__":
    main()
