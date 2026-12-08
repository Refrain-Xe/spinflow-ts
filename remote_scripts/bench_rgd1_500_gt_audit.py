#!/usr/bin/env python
"""Sprint 2.3a Ground-Truth Audit: Exact RKS vs Stability-Certified BS-UKS on 500 RGD1 TSs (>=8 heavy atoms).

Uses the exact same deterministic selection (`seed=20261201`, `min_heavy=8`, `limit=500`) as
`bench_audit_1000_reactions.py --mode rgd1`, providing:
  1. Model-independent ground-truth prevalence of hidden closed-shell symmetry-locking errors
     (>1, >5, >10, >20 kcal/mol) in original RGD1 organic transition states at wB97X-D/def2-SVP.
  2. Exact wall-clock timing of classical RKS + RKS->UKS stability certification (`rks_wall_s`,
     `stab_wall_s`, `uks_wall_s`) so blind SpinFlow-TS V3 recall, precision, and end-to-end
     speedup can be evaluated rigorously on the exact same 500 reactions.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HA_TO_KCAL = 627.509474
XC_TARGET = "hyb_gga_xc_wb97x_d"
DF_AUX = "def2-universal-jkfit"
Z_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I",
}


def load_rgd1_large_sample(
    h5_path: Path, n_samples: int = 500, min_heavy: int = 8, seed: int = 20261201
) -> list[dict[str, Any]]:
    """Exact same deterministic sampling as bench_audit_1000_reactions.py (supports pre-extracted .json too)."""
    if str(h5_path).endswith(".json"):
        raw = json.loads(h5_path.read_text(encoding="utf-8"))
        return [
            {
                "rxn_id": str(r["rxn_id"]),
                "symbols": list(r["symbols"]),
                "coords": np.asarray(r["coords"], dtype=np.float64),
                "charge": int(r.get("charge", 0)),
                "spin": int(r.get("spin", 0)),
            }
            for r in raw[:n_samples]
        ]
    import h5py

    cands: list[tuple[str, list[str], np.ndarray]] = []
    with h5py.File(h5_path, "r") as f:
        keys = sorted(f.keys())
        rng = random.Random(seed)
        rng.shuffle(keys)
        for k in keys:
            grp = f[k]
            if "elements" not in grp or "TSG" not in grp:
                continue
            elems = np.asarray(grp["elements"][:])
            n_heavy = int(np.sum(elems > 1))
            if n_heavy < min_heavy:
                continue
            if any(int(z) not in Z_TO_SYM for z in elems):
                continue
            tsg = np.asarray(grp["TSG"][:], dtype=np.float64)
            if tsg.ndim == 3:
                tsg = tsg[0]
            if tsg.shape != (len(elems), 3):
                continue
            syms = [Z_TO_SYM[int(z)] for z in elems]
            cands.append((str(k), syms, tsg))
            if len(cands) >= n_samples:
                break
    return [{"rxn_id": k, "symbols": syms, "coords": coords, "charge": 0, "spin": 0} for k, syms, coords in cands]


def _homo_lumo_mix_dm0(mo_coeff: np.ndarray, mo_occ: np.ndarray, theta_deg: float = 45.0) -> np.ndarray:
    """45-degree HOMO/LUMO spin-symmetry-breaking guess from RKS orbitals."""
    nocc = int(np.sum(mo_occ > 0.5))
    c_a = np.array(mo_coeff, dtype=np.float64, copy=True)
    c_b = np.array(mo_coeff, dtype=np.float64, copy=True)
    if 0 < nocc < mo_coeff.shape[1]:
        th = np.deg2rad(theta_deg)
        ct, st = np.cos(th), np.sin(th)
        h = mo_coeff[:, nocc - 1]
        l = mo_coeff[:, nocc]
        c_a[:, nocc - 1] = ct * h + st * l
        c_b[:, nocc - 1] = ct * h - st * l
    dm_a = c_a[:, :nocc] @ c_a[:, :nocc].T
    dm_b = c_b[:, :nocc] @ c_b[:, :nocc].T
    return np.stack([dm_a, dm_b], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgd1-h5", default="/content/work1/data/RGD1_CHNO.h5")
    ap.add_argument("--out", default="/content/work1/out/audit_rgd1_500_gt.jsonl")
    ap.add_argument("--basis", default="def2-SVP")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--min-heavy", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument(
        "--gpu-stab",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run same-GPU rks_gpu.stability() (grid_level=1, reusing with_df) instead of slow CPU stability()",
    )
    ap.add_argument("--nao-df-cap", type=int, default=1350, help="Direct-GPU fallback above nao_df_cap for V100-32GB safety")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    import cupy as cp
    from pyscf import dft, gto

    try:
        gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8", errors="ignore")
    except Exception:
        gpu_name = "cuda"

    items = load_rgd1_large_sample(Path(args.rgd1_h5), n_samples=args.limit, min_heavy=args.min_heavy, seed=args.seed)
    print(
        f"[rgd1_gt_audit] gpu={gpu_name} loaded={len(items)} min_heavy={args.min_heavy} "
        f"basis={args.basis} xc={XC_TARGET} gpu_stab={args.gpu_stab}",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows.append(r)
                if not r.get("error"):
                    done.add(str(r["rxn_id"]))
    print(f"[rgd1_gt_audit] resuming: done={len(done)} pending={len(items) - len(done)}", flush=True)

    for idx, it in enumerate(items, 1):
        rid = str(it["rxn_id"])
        if rid in done:
            continue
        try:
            syms, coords = it["symbols"], it["coords"]
            mol = gto.M(
                atom=list(zip(syms, np.asarray(coords, dtype=np.float64).tolist())),
                basis=args.basis,
                charge=0,
                spin=0,
                unit="Angstrom",
                verbose=0,
            )
            use_df = int(mol.nao) <= int(args.nao_df_cap)

            # Build shared DF & grids on GPU once (explicitly timed in df_build_s!)
            t_df0 = time.perf_counter()
            mf_rks = dft.RKS(mol, xc=XC_TARGET)
            if use_df:
                mf_rks = mf_rks.density_fit(auxbasis=DF_AUX)
            mf_rks = mf_rks.to_gpu()
            mf_rks.grids.level = 3
            mf_rks.conv_tol = 1e-8
            mf_rks.max_cycle = 100
            mf_rks.verbose = 0
            if use_df:
                mf_rks.with_df.build()
            mf_rks.grids.build()
            cp.cuda.Stream.null.synchronize()
            df_build_s = time.perf_counter() - t_df0

            # 1. Closed-shell RKS baseline (GPU)
            t0 = time.perf_counter()
            e_rks = float(mf_rks.kernel())
            cp.cuda.Stream.null.synchronize()
            rks_wall_s = time.perf_counter() - t0
            rks_cyc = int(mf_rks.cycles)
            rks_conv = bool(mf_rks.converged)

            def _mk_uks_gpu():
                mf_u = dft.UKS(mol, xc=XC_TARGET)
                if use_df:
                    mf_u = mf_u.density_fit(auxbasis=DF_AUX)
                mf_u = mf_u.to_gpu()
                mf_u.grids = mf_rks.grids
                if use_df:
                    mf_u.with_df = mf_rks.with_df
                mf_u.conv_tol = 1e-8
                mf_u.max_cycle = 100
                mf_u.verbose = 0
                return mf_u

            mo_c_r = cp.asnumpy(mf_rks.mo_coeff)
            mo_occ_r = cp.asnumpy(mf_rks.mo_occ)
            mo_e_r = cp.asnumpy(mf_rks.mo_energy)

            e_uks = e_rks
            uks_s2 = 0.0
            uks_cyc = 0
            uks_wall_s = 0.0
            hl_mix_wall_s = 0.0
            uks_conv = True
            stab_wall_s = 0.0
            stab_backend = "gpu" if args.gpu_stab else "cpu"
            is_unstable = False

            if args.gpu_stab:
                # Same-GPU external stability timing (fair apples-to-apples classical baseline!)
                t_st = time.perf_counter()
                mo_ext_g = None
                try:
                    rks_st = dft.RKS(mol, xc=XC_TARGET)
                    if use_df:
                        rks_st = rks_st.density_fit(auxbasis=DF_AUX)
                    rks_st = rks_st.to_gpu()
                    rks_st.grids.level = 1
                    rks_st.verbose = 0
                    if use_df:
                        rks_st.with_df = mf_rks.with_df
                    rks_st.mo_coeff = cp.asarray(mo_c_r, dtype=cp.float64)
                    rks_st.mo_occ = cp.asarray(mo_occ_r, dtype=cp.float64)
                    rks_st.mo_energy = cp.asarray(mo_e_r, dtype=cp.float64)
                    rks_st.e_tot = float(e_rks)
                    _, mo_ext_g, _, stable_g = rks_st.stability(
                        internal=False, external=True, return_status=True, nroots=1, tol=1e-3
                    )
                    cp.cuda.Stream.null.synchronize()
                    is_unstable = not bool(stable_g)
                except Exception:
                    stab_backend = "cpu_fallback"
                    mf_cpu = mf_rks.to_cpu()
                    mf_cpu.verbose = 0
                    mf_cpu.grids.level = 0
                    mf_cpu.grids.build()
                    _, mo_ext_g, _, stable_c = mf_cpu.stability(internal=False, external=True, return_status=True)
                    is_unstable = not bool(stable_c)
                stab_wall_s = time.perf_counter() - t_st

                if is_unstable:
                    t2 = time.perf_counter()
                    nocc = int(np.sum(mo_occ_r > 0.5))
                    if isinstance(mo_ext_g, (tuple, list)) and len(mo_ext_g) == 2:
                        ca = cp.asnumpy(mo_ext_g[0]) if hasattr(mo_ext_g[0], "get") else np.asarray(mo_ext_g[0], dtype=np.float64)
                        cb = cp.asnumpy(mo_ext_g[1]) if hasattr(mo_ext_g[1], "get") else np.asarray(mo_ext_g[1], dtype=np.float64)
                        dm0 = np.stack([ca[:, :nocc] @ ca[:, :nocc].T, cb[:, :nocc] @ cb[:, :nocc].T], axis=0)
                    else:
                        dm0 = _homo_lumo_mix_dm0(mo_c_r, mo_occ_r, 45.0)
                    mf_u = _mk_uks_gpu()
                    e_u = float(mf_u.kernel(cp.asarray(dm0, dtype=cp.float64)))
                    cp.cuda.Stream.null.synchronize()
                    s2_u = float(mf_u.spin_square()[0])
                    uks_wall_s += time.perf_counter() - t2
                    uks_cyc += int(mf_u.cycles)
                    if mf_u.converged and s2_u > 0.05 and e_u < e_rks - 1e-5:
                        e_uks = e_u
                        uks_s2 = s2_u
                        uks_conv = True

                # If stability missed or collapsed, run GPU 45-deg HOMO-LUMO mix as catch-all verification
                if (not is_unstable) or uks_s2 <= 0.05:
                    t_hl = time.perf_counter()
                    dm_hl = _homo_lumo_mix_dm0(mo_c_r, mo_occ_r, 45.0)
                    mf_hl = _mk_uks_gpu()
                    e_hl = float(mf_hl.kernel(cp.asarray(dm_hl, dtype=cp.float64)))
                    cp.cuda.Stream.null.synchronize()
                    s2_hl = float(mf_hl.spin_square()[0])
                    hl_mix_wall_s = time.perf_counter() - t_hl
                    if mf_hl.converged and s2_hl > 0.05 and e_hl < e_uks - 1e-4:
                        is_unstable = True
                        e_uks = e_hl
                        uks_s2 = s2_hl
                        uks_conv = True
                        uks_cyc += int(mf_hl.cycles)
            else:
                # Legacy path: GPU HOMO-LUMO mix first, then CPU level=0 stability catch-all
                mf_cpu = mf_rks.to_cpu()
                mf_cpu.verbose = 0
                t1 = time.perf_counter()
                mf_uks = _mk_uks_gpu()
                dm_hl = _homo_lumo_mix_dm0(mf_cpu.mo_coeff, mf_cpu.mo_occ, 45.0)
                e_hl = float(mf_uks.kernel(cp.asarray(dm_hl, dtype=cp.float64)))
                cp.cuda.Stream.null.synchronize()
                s2_hl = float(mf_uks.spin_square()[0])
                hl_mix_wall_s = time.perf_counter() - t1
                uks_wall_s = hl_mix_wall_s
                uks_cyc = int(mf_uks.cycles)
                if mf_uks.converged and s2_hl > 0.05 and e_hl < e_rks - 1e-4:
                    is_unstable = True
                    e_uks = e_hl
                    uks_s2 = s2_hl
                    uks_conv = True
                else:
                    t_st = time.perf_counter()
                    mf_cpu.grids.level = 0
                    mf_cpu.grids.build()
                    _, mo_ext, _, stable_ext = mf_cpu.stability(internal=False, external=True, return_status=True)
                    stab_wall_s = time.perf_counter() - t_st
                    is_unstable = not bool(stable_ext)
                    if is_unstable:
                        t2 = time.perf_counter()
                        nocc = int(np.sum(mf_cpu.mo_occ > 0.5))
                        if isinstance(mo_ext, (tuple, list)) and len(mo_ext) == 2:
                            ca = np.asarray(mo_ext[0], dtype=np.float64)
                            cb = np.asarray(mo_ext[1], dtype=np.float64)
                            dm0 = np.stack([ca[:, :nocc] @ ca[:, :nocc].T, cb[:, :nocc] @ cb[:, :nocc].T], axis=0)
                        else:
                            dm0 = _homo_lumo_mix_dm0(mf_cpu.mo_coeff, mf_cpu.mo_occ, 45.0)
                        mf_uks2 = _mk_uks_gpu()
                        e2 = float(mf_uks2.kernel(cp.asarray(dm0, dtype=cp.float64)))
                        cp.cuda.Stream.null.synchronize()
                        s2_2 = float(mf_uks2.spin_square()[0])
                        uks_wall_s += time.perf_counter() - t2
                        uks_cyc += int(mf_uks2.cycles)
                        if mf_uks2.converged and e2 < e_rks:
                            e_uks = e2
                            uks_s2 = s2_2
                            uks_conv = True

            err_kcal = max(0.0, (e_rks - e_uks) * HA_TO_KCAL) if (is_unstable and uks_conv and uks_s2 > 0.05) else 0.0
            row = {
                "rxn_id": rid,
                "gpu_name": gpu_name,
                "natoms": len(syms),
                "n_heavy": sum(1 for s in syms if s != "H"),
                "df_build_s": df_build_s,
                "rks_e_ha": e_rks,
                "rks_cycles": rks_cyc,
                "rks_wall_s": rks_wall_s,
                "rks_converged": rks_conv,
                "rks_unstable_ext": is_unstable,
                "stab_backend": stab_backend,
                "stab_wall_s": stab_wall_s,
                "hl_mix_wall_s": hl_mix_wall_s,
                "uks_e_ha": e_uks,
                "uks_cycles": uks_cyc,
                "uks_wall_s": uks_wall_s,
                "uks_s2": uks_s2,
                "uks_converged": uks_conv,
                "true_closed_shell_error_kcal": err_kcal,
                "error": None,
            }
            if use_df:
                mf_rks.with_df.reset()
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as exc:
            row = {"rxn_id": rid, "gpu_name": gpu_name, "error": f"{type(exc).__name__}: {exc}"}

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        if idx % 10 == 0 or row.get("true_closed_shell_error_kcal", 0.0) > 5.0 or idx == len(items):
            print(
                f"[RGD1-GT {idx:3d}/{len(items)}] {rid} nat={row.get('natoms')} unst={int(bool(row.get('rks_unstable_ext')))} "
                f"s2={row.get('uks_s2', 0):.2f} err_kcal={row.get('true_closed_shell_error_kcal', 0):.2f} "
                f"df={row.get('df_build_s', 0):.2f}s rks={row.get('rks_wall_s', 0):.2f}s "
                f"stab({row.get('stab_backend')})={row.get('stab_wall_s', 0):.2f}s err={row.get('error')}",
                flush=True,
            )

    valid = [r for r in rows if not r.get("error")]
    n_unst = sum(1 for r in valid if r.get("rks_unstable_ext"))
    gt1 = sum(1 for r in valid if r["true_closed_shell_error_kcal"] > 1.0)
    gt5 = sum(1 for r in valid if r["true_closed_shell_error_kcal"] > 5.0)
    gt10 = sum(1 for r in valid if r["true_closed_shell_error_kcal"] > 10.0)
    gt20 = sum(1 for r in valid if r["true_closed_shell_error_kcal"] > 20.0)
    sum_df = sum(float(r.get("df_build_s", 0.0)) for r in valid)
    sum_rks = sum(float(r.get("rks_wall_s", 0.0)) for r in valid)
    sum_st = sum(float(r.get("stab_wall_s", 0.0)) for r in valid)
    sum_uks = sum(float(r.get("uks_wall_s", 0.0)) for r in valid)
    print(
        f"\n[RGD1_GT_SUMMARY n={len(valid)} gpu={gpu_name}] unstable={n_unst} ({100*n_unst/max(1,len(valid)):.1f}%) | "
        f">1kcal={gt1} ({100*gt1/max(1,len(valid)):.1f}%) | >5kcal={gt5} ({100*gt5/max(1,len(valid)):.1f}%) | "
        f">10kcal={gt10} ({100*gt10/max(1,len(valid)):.1f}%) | >20kcal={gt20} ({100*gt20/max(1,len(valid)):.1f}%) | "
        f"wall(df/rks/stab/uks)={sum_df:.1f}/{sum_rks:.1f}/{sum_st:.1f}/{sum_uks:.1f}s (tot={sum_df+sum_rks+sum_st+sum_uks:.1f}s)",
        flush=True,
    )
    print("RGD1_GT_AUDIT_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
