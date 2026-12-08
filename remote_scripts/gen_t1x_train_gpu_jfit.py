#!/usr/bin/env python
"""Generate strictly zero-leakage GPU-accelerated T1x DF-UKS/jfit training labels
(+4,000 new TSs disjoint in chemical formula from val225 and test287) using
native GPU stability checks on GPU (A100).

Usage:
    python -u remote_scripts/gen_t1x_train_gpu_jfit.py \
        --npz work/data/t1x_all_endpoints.npz \
        --train1k-dir work/data/t1x_uks_cpu_train1k_jfit \
        --val-dir work/data/t1x_uks_cpu_val_jfit \
        --test-dir work/data/t1x_uks_cpu_jfit \
        --out-dir work/data/t1x_uks_gpu_train4k_jfit \
        --target-n 4000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if (WORKSPACE / "src").exists():
    sys.path.insert(0, str(WORKSPACE / "src"))
if (WORKSPACE / "remote_ref").exists():
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dft_scf_flow.aux_projector import build_auxmol
from dft_scf_flow.equivariant_jfit_net import hill_formula_from_symbols
from dft_scf_flow.sad_cache import ElementSADCache

from run_gpu_mainline_b_dataset import (
    AUXBASIS,
    BASIS,
    CONV_TOL,
    DF_AUXBASIS,
    GRID_LEVEL,
    XC,
    _array_md5,
    _build_mol,
    _cleanup_gpu,
    _converge_gpu_scf_cascade,
    _gpu_dm_to_aux_coeffs,
    _hybrid_stability_check,
    _vram_gb,
)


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate zero-leakage T1x GPU jfit training labels")
    ap.add_argument("--npz", default="work/data/t1x_all_endpoints.npz")
    ap.add_argument("--train1k-dir", default="work/data/t1x_uks_cpu_train1k_jfit")
    ap.add_argument("--val-dir", default="work/data/t1x_uks_cpu_val_jfit")
    ap.add_argument("--test-dir", default="work/data/t1x_uks_cpu_jfit")
    ap.add_argument("--out-dir", default="work/data/t1x_uks_gpu_train4k_jfit")
    ap.add_argument("--target-n", type=int, default=4000)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--sids-file", default=None)
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=202605)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    from gpu4pyscf.df import int3c2e_bdiv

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
                "formula": hill_formula_from_symbols(sym_list),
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
        end_idx = args.end_idx if args.end_idx is not None else min(len(candidates), args.start_idx + args.target_n)
        if not (0 <= args.start_idx <= end_idx <= len(candidates)):
            raise RuntimeError(
                f"Invalid slice [{args.start_idx}:{end_idx}) for zero-leakage pool size {len(candidates)}"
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
        f"[gen_t1x] pool={len(candidates)} {slice_desc} selected={len(selected)} "
        f"selected_formulas={len(selected_formulas)} forbidden_formulas={len(forbidden_formulas)} overlap=0",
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
        f"[gen_t1x] out_dir={out_dir} done={len(done_ids)} pending={len(pending)} next_shard={next_shard_id}",
        flush=True,
    )

    sad = ElementSADCache(method="atom")
    shard_id = next_shard_id
    npz_buf: dict[str, np.ndarray] = {}
    rec_buf: list[dict[str, Any]] = []
    n_done_run = 0
    n_dirad_run = 0
    n_err_run = 0
    t_loop = time.perf_counter()

    try:
        for idx, spec in enumerate(pending, 1):
            t0 = time.perf_counter()
            sid = spec["sid"]
            sample_id = spec["sample_id"]
            mf_base = None
            mf_gt = None
            rec: dict[str, Any] = {
                "schema_version": "t1x_uks_gpu_v25_jfit",
                "xc": XC,
                "basis": BASIS,
                "df_auxbasis": DF_AUXBASIS,
                "auxbasis": AUXBASIS,
                "grid_level": GRID_LEVEL,
                "conv_tol": CONV_TOL,
                "sample_id": sample_id,
                "sid": int(sid),
                "frame_role": "TS",
                "formula": spec["formula"],
                "natoms": len(spec["symbols"]),
                "charge": int(spec["charge"]),
                "spin": int(spec["spin"]),
                "e_ref_wb97x_eV": float(spec["e_ref_wb97x_eV"]),
                "shard_id": shard_id,
                "error": None,
            }
            try:
                mol = _build_mol(spec["symbols"], spec["coords"], BASIS, spec["charge"], spec["spin"])
                aux_jfit = build_auxmol(mol, auxbasis=AUXBASIS)
                is_open_init = bool(spec["spin"] != 0)

                base = _converge_gpu_scf_cascade(mol, is_uks=is_open_init, max_cycle=100)
                mf_base = base["mf"]
                if not base["converged"]:
                    raise RuntimeError(f"Base SCF failed to converge (stage={base['solver_stage']})")

                st = _hybrid_stability_check(mol, mf_base, is_uks=is_open_init, max_rotations=2, use_gpu=True)
                mf_gt = st["mf"]
                is_uks_gt = bool(st["is_uks_final"])
                if not bool(mf_gt.converged):
                    raise RuntimeError("Rotated SCF failed to converge after stability flip")

                dm_gt_cp = cp.asarray(mf_gt.make_rdm1(), dtype=cp.float64)
                e_final = float(mf_gt.e_tot)
                s2_final = float(mf_gt.spin_square()[0]) if is_uks_gt else 0.0
                is_diradical = bool(is_uks_gt and s2_final > 0.01)

                dm_sad_cp = cp.asarray(sad.get_dm_sad(mol), dtype=cp.float64)
                s_ao_cp = cp.asarray(mol.intor("int1e_ovlp"), dtype=cp.float64)
                opt3c = int3c2e_bdiv.Int3c2eOpt(mol, aux_jfit).build()
                proj = _gpu_dm_to_aux_coeffs(mol, aux_jfit, dm_gt_cp, dm_sad_cp, s_ao_cp, opt3c=opt3c)

                ct = np.asarray(proj["c_tot"], dtype=np.float64)
                cs = np.asarray(proj["c_spin"], dtype=np.float64)
                if not is_diradical and not is_uks_gt:
                    cs = np.zeros_like(ct)

                npz_buf[f"{sample_id}::c_tot"] = ct
                npz_buf[f"{sample_id}::c_spin"] = cs

                rec.update(
                    {
                        "nao": int(mol.nao),
                        "naux_jfit": int(aux_jfit.nao),
                        "e_rks_init": float(base["e_tot"]),
                        "rks_init_cycles": int(base["diis_cycles"]),
                        "init_converged": True,
                        "switched_to_uks": bool(st["switched_to_uks"]),
                        "stab_rotations": int(st["stab_rotations"]),
                        "stable_final": bool(st["stab_stable_final"]),
                        "stab_delta_e_kcal": float(st["stab_delta_e_kcal"]),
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
                if is_diradical:
                    n_dirad_run += 1
            except Exception as exc:
                n_err_run += 1
                rec.update(
                    {
                        "shard_id": -1,
                        "converged": False,
                        "is_diradical": False,
                        "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                        "wall_s": time.perf_counter() - t0,
                    }
                )
                print(f"  [ERR {idx}/{len(pending)}] {sample_id}: {rec['error']}", flush=True)
            finally:
                for mf_obj in (mf_gt, mf_base):
                    try:
                        if mf_obj is not None and getattr(mf_obj, "with_df", None) is not None:
                            mf_obj.with_df.reset()
                    except Exception:
                        pass
                mf_gt = mf_base = None
                if (idx % 20 == 0) or (_vram_gb() > 16.0):
                    _cleanup_gpu()

            rec_buf.append(rec)
            n_done_run += 1

            n_valid_in_buf = sum(1 for r in rec_buf if r.get("converged") and not r.get("error"))
            if n_valid_in_buf >= args.shard_size or len(rec_buf) >= args.shard_size * 2:
                _flush_shard(out_dir, shard_id, npz_buf, rec_buf)
                shard_id += 1
                npz_buf.clear()
                rec_buf.clear()

            if idx % 50 == 0 or idx == len(pending):
                elapsed = time.perf_counter() - t_loop
                rate = elapsed / max(1, idx)
                eta_min = rate * max(0, len(pending) - idx) / 60.0
                tot_done = len(done_ids) + n_done_run
                tot_dir = n_dirad_prev + n_dirad_run
                print(
                    f"[gen_t1x {tot_done}/{len(selected)}] rate={rate:.2f}s/mol "
                    f"dirad={tot_dir} ({100.0 * tot_dir / max(1, tot_done):.1f}%) "
                    f"err={n_err_run} eta={eta_min:.1f}m",
                    flush=True,
                )
    finally:
        if rec_buf:
            _flush_shard(out_dir, shard_id, npz_buf, rec_buf)
            npz_buf.clear()
            rec_buf.clear()
        _cleanup_gpu()

    print(
        f"[gen_t1x DONE] total_wall={time.perf_counter()-t_global:.1f}s run_done={n_done_run} "
        f"run_dirad={n_dirad_run} run_err={n_err_run}",
        flush=True,
    )


if __name__ == "__main__":
    main()
