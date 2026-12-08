#!/usr/bin/env python
# Phase 1-A: Transition1x coefficient-label batch production (cpu9950x, 32 threads).
#
# Caliber (hard-coded; see data/t1x_coeffs/README.md):
#   SCF    : RKS PBE/def2-SVP + RI-J (density_fit, def2-universal-jkfit),
#            grids.level=3, conv_tol=1e-8, max_cycle=100, minao guess, Newton fallback.
#   Labels : AO-space SAD subtraction + Coulomb-metric projection onto etb:1.5
#            auxiliary basis with exact l=0 conservation (Phase-0 gate caliber
#            oracle_aosad_etb15_gga): dD = D - D_SAD  ->  (c_tot, c_spin).
#   charge=0, spin=0 for every T1x species; c_spin stored as exact zeros (RKS).
#
# Sharding: shard_XXXXX.npz every --shard-size (150) geometries over the canonical
# (sid, R/TS/P) order; written via .tmp + os.replace; manifest.jsonl one line per
# sample; --resume scans manifest + shard files and skips finished samples.
#
# Concurrency red line: workers * omp_threads = 32 (default 16x2),
# OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = NUMEXPR_NUM_THREADS = 1.
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import signal
import time
from collections import defaultdict
from pathlib import Path

CALIBER = {
    "xc": "PBE",
    "basis": "def2-SVP",
    "df_auxbasis": "def2-universal-jkfit",
    "auxbasis": "def2-universal-jfit",
    "metric": "coulomb",
    "grid_level": 3,
    "conv_tol": 1e-8,
    "max_cycle": 100,
    "charge": 0,
    "spin": 0,
    "endpoint_method": "final_cycle_v2",
    "schema_version": "t1x_coeffs_v2_jfit",
}

_WORKER_CFG = {}


def _init_worker(cfg):
    os.environ["OMP_NUM_THREADS"] = str(cfg["omp_threads"])
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg["openblas_threads"])
    os.environ["MKL_NUM_THREADS"] = str(cfg["openblas_threads"])
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYSCF_MAX_MEMORY"] = str(cfg.get("pyscf_max_memory", 3000))
    global _WORKER_CFG
    _WORKER_CFG = cfg


def _array_md5(arrays):
    import numpy as np

    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def _run_one(task):
    idx, spec = task
    cal_active = _WORKER_CFG.get("caliber", CALIBER)
    rec = {
        "idx": idx,
        "sample_id": spec["sample_id"],
        "natoms": spec["natoms"],
        "role": spec["role"],
        "sid": spec["sid"],
        "endpoint_method": spec["endpoint_method"],
        "band_len": spec["band_len"],
        "caliber": dict(cal_active),
        "schema_version": cal_active["schema_version"],
    }
    try:
        import numpy as np
        from pyscf import dft, gto
        from dft_scf_flow.sad_cache import ElementSADCache
        from dft_scf_flow.aux_projector import build_auxmol, dm_to_aux_coeffs

        cfg = _WORKER_CFG
        cal = cfg["caliber"]
        t0 = time.perf_counter()
        symbols = spec["symbols"]
        coords = np.asarray(spec["coords"], dtype=np.float64)
        mol = gto.M(
            atom=list(zip(symbols, coords.tolist())),
            basis=cal["basis"],
            charge=cal["charge"],
            spin=cal["spin"],
            unit="Angstrom",
            verbose=0,
        )
        mf = dft.RKS(mol, xc=cal["xc"])
        try:
            mf = mf.density_fit(auxbasis=cal["df_auxbasis"])
        except Exception:
            mf = mf.density_fit(auxbasis="def2-universal-jfit")
        mf.grids.level = cal["grid_level"]
        mf.max_cycle = cal["max_cycle"]
        mf.conv_tol = cal["conv_tol"]
        mf.verbose = 0
        mf.kernel()
        e_scf = float(mf.e_tot)
        n_iter = int(mf.cycles)
        conv = bool(mf.converged)
        mode = "df_rks"
        if not conv:
            mf2 = mf.newton()
            mf2.grids.level = cal["grid_level"]
            mf2.conv_tol = cal["conv_tol"]
            mf2.max_cycle = cal["max_cycle"]
            mf2.verbose = 0
            try:
                mf2.kernel(mf.make_rdm1())
                if not mf2.converged:
                    mf2.kernel()
            except Exception:
                pass
            if getattr(mf2, "converged", False):
                mf = mf2
                e_scf = float(mf.e_tot)
                n_iter += int(mf.cycles)
                conv = True
                mode = "df_rks_newton"
        if not conv:
            rec.update({"converged": False, "e_scf": e_scf, "n_iter": n_iter, "scf_mode": mode,
                        "wall_s": time.perf_counter() - t0, "error": "scf_not_converged"})
            return rec, None, None

        dm = np.asarray(mf.make_rdm1(), dtype=np.float64)
        sad = ElementSADCache(method="atom")
        dm_sad = sad.get_dm_sad(mol)
        auxmol = build_auxmol(mol, auxbasis=cal["auxbasis"])
        proj = dm_to_aux_coeffs(mol, auxmol, dm, dm_sad=dm_sad, metric=cal["metric"], enforce_conservation=True)
        c_tot = np.asarray(proj["c_tot"], dtype=np.float64)
        if proj["is_uks"]:
            c_spin = np.asarray(proj["c_spin"], dtype=np.float64)
        else:
            c_spin = np.zeros_like(c_tot)
        naux = int(auxmol.nao)
        if c_tot.shape != (naux,) or c_spin.shape != (naux,):
            raise RuntimeError("c dim mismatch: c_tot=%s naux=%d" % (str(c_tot.shape), naux))
        rec.update({
            "converged": True,
            "scf_mode": mode,
            "e_scf": e_scf,
            "n_iter": n_iter,
            "nao": int(mol.nao),
            "naux": naux,
            "q_tot_target": float(proj["q_tot_target"]),
            "q_spin_target": float(proj.get("q_spin_target") or 0.0),
            "md5": _array_md5([c_tot, c_spin]),
            "wall_s": time.perf_counter() - t0,
        })
        return rec, c_tot, c_spin
    except Exception as exc:
        rec.update({"converged": False, "e_scf": None, "n_iter": None, "scf_mode": "error",
                    "wall_s": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:300])})
        return rec, None, None


def _flush_shard(out_dir, manifest_path, shard_id, buf):
    import numpy as np
    if not buf:
        return 0
    path = out_dir / ("shard_%05d.npz" % shard_id)
    payload = {}
    if path.exists():
        with np.load(path) as z:
            payload = {k: z[k] for k in z.files}
    for sid, (rec, ct, cs) in buf.items():
        payload[sid + "::c_tot"] = ct
        payload[sid + "::c_spin"] = cs
    tmp = out_dir / ("shard_%05d.npz.tmp" % shard_id)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **payload)
    os.replace(tmp, path)
    with open(manifest_path, "a", encoding="utf-8") as f:
        for sid in sorted(buf):
            f.write(json.dumps(buf[sid][0]) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return len(buf)


def _acquire_lock(out_dir):
    lock = out_dir / ".runner.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip() or "0")
            os.kill(pid, 0)
            raise SystemExit("Another t1x runner (pid %d) holds %s; refusing to start." % (pid, lock))
        except ProcessLookupError:
            pass
        except PermissionError:
            raise SystemExit("Lock %s held by a foreign process; refusing." % lock)
    lock.write_text(str(os.getpid()))
    return lock


def _release_lock(lock):
    try:
        if lock is not None and lock.exists():
            lock.unlink()
    except OSError:
        pass


def _resume_scan(manifest_path, out_dir):
    import numpy as np
    done = {}
    if not manifest_path.exists():
        return done
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["sample_id"]] = rec
    if not done:
        return done
    shard_files = defaultdict(set)
    for sid, rec in done.items():
        shard_files[rec["shard"]].add(sid)
    bad = 0
    for shard_id, sids in shard_files.items():
        p = out_dir / ("shard_%05d.npz" % shard_id)
        if not p.exists():
            for sid in sids:
                done.pop(sid, None)
            bad += len(sids)
            continue
        with np.load(p) as z:
            keys = set(z.files)
            for sid in list(sids):
                if (sid + "::c_tot") not in keys:
                    done.pop(sid, None); bad += 1
    if bad:
        print("[resume] dropped %d manifest rows with missing shard data; they will be recomputed" % bad, flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "t1x coeffs runner")
    ap.add_argument("--parquet", required=True, help="glob for Transition1x parquet file(s)")
    ap.add_argument("--out-dir", default="data/t1x_coeffs")
    ap.add_argument("--auxbasis", default="def2-universal-jfit", help="Auxiliary basis for density coeffs (default def2-universal-jfit)")
    ap.add_argument("--shard-size", type=int, default=150)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=2)
    ap.add_argument("--openblas-threads", type=int, default=1)
    ap.add_argument("--pyscf-max-memory", type=int, default=3000)
    ap.add_argument("--limit-sids", type=int, default=None)
    ap.add_argument("--limit-geoms", type=int, default=None)
    ap.add_argument("--flush-interval", type=float, default=900.0)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    total_threads = args.workers * args.omp_threads
    print("config: %dw x %dt = %d threads, openblas=%d, auxbasis=%s, shard=%d" %
          (args.workers, args.omp_threads, total_threads, args.openblas_threads, args.auxbasis, args.shard_size), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    lock = _acquire_lock(out_dir)

    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    from dft_scf_flow.io_datasets_t1x import load_transition1x_full

    t0 = time.perf_counter()
    samples = load_transition1x_full(args.parquet, limit_sids=args.limit_sids)
    if args.limit_geoms:
        samples = samples[: args.limit_geoms]
    specs = []
    for idx, s in enumerate(samples):
        specs.append({
            "idx": idx,
            "sample_id": s.sample_id,
            "symbols": list(s.symbols),
            "coords": [[float(x) for x in c] for c in s.coords_ts.tolist()],
            "natoms": len(s.symbols),
            "role": s.meta["role"],
            "sid": s.meta["sid"],
            "endpoint_method": s.meta["endpoint_method"],
            "band_len": s.meta["band_len"],
            "shard": idx // args.shard_size,
        })
    print("loaded %d geometries (%d reactions) in %.1fs from %s" %
          (len(specs), len({sp["sid"] for sp in specs}), time.perf_counter() - t0, args.parquet), flush=True)

    done = {} if args.no_resume else _resume_scan(manifest_path, out_dir)
    pending = [sp for sp in specs if sp["sample_id"] not in done]
    pending.sort(key=lambda sp: (-sp["natoms"], sp["idx"]))
    expected = defaultdict(int)
    for sp in specs:
        expected[sp["shard"]] += 1
    pending_per_shard = defaultdict(int)
    for sp in pending:
        pending_per_shard[sp["shard"]] += 1
    print("resume: done=%d pending=%d (total=%d)" % (len(done), len(pending), len(specs)), flush=True)
    if not pending:
        print("nothing to do; exiting")
        _release_lock(lock)
        return

    run_caliber = dict(CALIBER)
    run_caliber["auxbasis"] = args.auxbasis
    cfg = {"omp_threads": args.omp_threads, "openblas_threads": args.openblas_threads,
           "pyscf_max_memory": args.pyscf_max_memory, "caliber": run_caliber}
    buffers = defaultdict(dict)
    n_done, n_fail = 0, 0
    t_start = time.perf_counter()
    last_flush = t_start

    def _term_handler(signum, frame):
        raise SystemExit("signal %d received" % signum)

    signal.signal(signal.SIGTERM, _term_handler)
    signal.signal(signal.SIGINT, _term_handler)

    try:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            for rec, ct, cs in pool.imap_unordered(_run_one, [(sp["idx"], sp) for sp in pending], chunksize=1):
                now = time.perf_counter()
                sp = specs[rec["idx"]]
                if rec.get("converged") and ct is not None and sp["sample_id"] not in done:
                    shard_id = sp["shard"]
                    rec["shard"] = shard_id
                    buffers[shard_id][sp["sample_id"]] = (rec, ct, cs)
                    n_done += 1
                    if len(buffers[shard_id]) >= pending_per_shard[shard_id]:
                        n = _flush_shard(out_dir, manifest_path, shard_id, buffers[shard_id])
                        for sid in buffers.pop(shard_id):
                            done[sid] = True
                        print("[flush] shard_%05d complete (%d samples)" % (shard_id, n), flush=True)
                else:
                    n_fail += 1
                    print("[FAIL] %s: %s" % (rec["sample_id"], rec.get("error", "unknown")), flush=True)
                print("[%d/%d] %-18s nat=%2d %-2s e=%s cyc=%s conv=%d mode=%s naux=%s wall=%.1fs" %
                      (n_done + n_fail, len(pending), rec["sample_id"], rec["natoms"], rec.get("role", "?"),
                       ("%.8f" % rec["e_scf"]) if rec.get("e_scf") is not None else "NA",
                       str(rec.get("n_iter")), int(bool(rec.get("converged"))), rec.get("scf_mode", "?"),
                       str(rec.get("naux")), rec.get("wall_s") or 0.0), flush=True)
                if n_done and (n_done % 100 == 0):
                    rate = n_done / ((now - t_start) / 3600.0)
                    eta_h = (len(pending) - n_done - n_fail) / max(rate, 1e-9)
                    print("[rate] %d done in %.1f min -> %.0f geom/h, ETA %.1f h" %
                          (n_done, (now - t_start) / 60.0, rate, eta_h), flush=True)
                if (now - last_flush) >= args.flush_interval and buffers:
                    for shard_id in sorted(buffers):
                        n = _flush_shard(out_dir, manifest_path, shard_id, buffers[shard_id])
                        for sid in buffers[shard_id]:
                            done[sid] = True
                        print("[flush] shard_%05d partial (%d samples)" % (shard_id, n), flush=True)
                    buffers.clear()
                    last_flush = now
    except SystemExit as exc:
        print("terminating: %s" % exc, flush=True)
    finally:
        try:
            for shard_id in sorted(buffers):
                n = _flush_shard(out_dir, manifest_path, shard_id, buffers[shard_id])
                print("[flush] shard_%05d final-partial (%d samples)" % (shard_id, n), flush=True)
        except Exception as exc:
            print("final flush error: %s" % exc, flush=True)
        elapsed_h = (time.perf_counter() - t_start) / 3600.0
        print("=== session summary: done_this_session=%d failed=%d elapsed=%.2f h ===" % (n_done, n_fail, elapsed_h), flush=True)
        _release_lock(lock)


if __name__ == "__main__":
    main()
