#!/usr/bin/env python
"""Overnight GPU Job 1: Full TRIP50 (156 geoms: R/TS/P) + Full ROST61 pure-3d (54 complexes)
at hyb_gga_xc_wb97x_d / def2-SVP with def2-universal-jfit AO-SAD Coulomb labels
and Phase 0.5 fast GPU reconstruction benchmarks (rsh_kpbe_g1, rsh_dgt_g1, zero_param_dproj, rsh_dproj_g1).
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
import scipy.linalg
from pyscf import dft, gto

sys.path.insert(0, "/content/work/src")
from dft_scf_flow.aux_projector import aux_int1e1c, build_auxmol, dm_to_aux_coeffs
from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
from dft_scf_flow.io_datasets import load_rost61_3d
from dft_scf_flow.local_frame_wigner import project_dual_endpoint_dm
from dft_scf_flow.sad_cache import ElementSADCache

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUXBASIS = "def2-universal-jkfit"
AUXBASIS = "def2-universal-jfit"
GRID_LEVEL = 3
CONV_TOL = 1e-8
HA_TO_KCAL = 627.509474
SCHEMA_VERSION = "mainline_b_gpu_v1_jfit"


def _vram_gb() -> float:
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    return float((total_b - free_b) / (1024**3))


def _cleanup_gpu() -> None:
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def _array_md5(arrays: list[np.ndarray]) -> str:
    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def _build_mol(symbols: list[str], coords: np.ndarray, basis: str, charge: int, spin: int) -> gto.Mole:
    return gto.M(
        atom=list(zip(symbols, np.asarray(coords, dtype=np.float64).tolist())),
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        verbose=0,
    )


def _new_gpu_mf(mol: gto.Mole, xc: str, is_uks: bool, grid_level: int = GRID_LEVEL, conv_tol: float = CONV_TOL, max_cycle: int = 100, with_df=None):
    mf = (dft.UKS(mol, xc=xc) if is_uks else dft.RKS(mol, xc=xc)).density_fit(auxbasis=DF_AUXBASIS).to_gpu()
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.verbose = 0
    if with_df is not None:
        mf.with_df = with_df
    return mf


def _tag_dm_for_gpu(dm_np: np.ndarray, mol: gto.Mole, is_uks: bool) -> cp.ndarray:
    """Recover orthogonal MOs from purified density matrix and tag GPU array to avoid SVD fallback."""
    from gpu4pyscf.lib.cupy_helper import tag_array

    dm_arr = np.asarray(dm_np, dtype=np.float64)
    nao = int(mol.nao)
    s_ao = mol.intor("int1e_ovlp")
    s_sym = 0.5 * (s_ao + s_ao.T)
    sv, svec = scipy.linalg.eigh(s_sym)
    sv = np.maximum(sv, 1e-12)
    s_half = (svec * np.sqrt(sv)) @ svec.T
    s_inv_half = (svec / np.sqrt(sv)) @ svec.T

    def _occ_orbitals(dm_s: np.ndarray, nocc: int) -> np.ndarray:
        p = s_half @ dm_s @ s_half
        p = 0.5 * (p + p.T)
        w, v = scipy.linalg.eigh(p)
        v_occ = v[:, ::-1][:, :nocc]
        return s_inv_half @ v_occ

    if is_uks:
        na, nb = mol.nelec
        dm2 = np.stack([0.5 * dm_arr, 0.5 * dm_arr], axis=0) if dm_arr.ndim == 2 else dm_arr
        ca = _occ_orbitals(dm2[0], na)
        cb = _occ_orbitals(dm2[1], nb)
        mo_coeff = np.zeros((2, nao, nao), dtype=np.float64)
        mo_occ = np.zeros((2, nao), dtype=np.float64)
        mo_coeff[0, :, :na] = ca
        mo_coeff[1, :, :nb] = cb
        mo_occ[0, :na] = 1.0
        mo_occ[1, :nb] = 1.0
        return tag_array(
            cp.asarray(dm2, dtype=cp.float64),
            mo_coeff=cp.asarray(mo_coeff, dtype=cp.float64),
            mo_occ=cp.asarray(mo_occ, dtype=cp.float64),
        )

    nocc = mol.nelectron // 2
    dm_r = (dm_arr[0] + dm_arr[1]) if dm_arr.ndim == 3 else dm_arr
    c_occ = _occ_orbitals(0.5 * dm_r, nocc)
    mo_coeff = np.zeros((nao, nao), dtype=np.float64)
    mo_occ = np.zeros(nao, dtype=np.float64)
    mo_coeff[:, :nocc] = c_occ
    mo_occ[:nocc] = 2.0
    return tag_array(
        cp.asarray(dm_r, dtype=cp.float64),
        mo_coeff=cp.asarray(mo_coeff, dtype=cp.float64),
        mo_occ=cp.asarray(mo_occ, dtype=cp.float64),
    )


def _converge_gpu_scf_cascade(mol: gto.Mole, is_uks: bool, max_cycle: int = 100) -> dict[str, Any]:
    """DIIS -> level_shift=0.2/damp=0.2 + unshifted polish -> newton() SOSCF cascade (reusing DF)."""
    t0 = time.perf_counter()
    mf = _new_gpu_mf(mol, XC, is_uks=is_uks, max_cycle=max_cycle)
    mf.kernel()
    cp.cuda.Stream.null.synchronize()
    diis_cycles = int(mf.cycles)
    tot_cycles = diis_cycles
    stage = "diis"

    if not mf.converged:
        dm_cur = mf.make_rdm1()
        mf_ls = _new_gpu_mf(mol, XC, is_uks=is_uks, max_cycle=80, with_df=mf.with_df)
        mf_ls.level_shift = 0.2
        mf_ls.damp = 0.2
        mf_ls.kernel(dm_cur)
        cp.cuda.Stream.null.synchronize()
        tot_cycles += int(mf_ls.cycles)

        mf_pol = _new_gpu_mf(mol, XC, is_uks=is_uks, max_cycle=60, with_df=mf.with_df)
        mf_pol.kernel(mf_ls.make_rdm1())
        cp.cuda.Stream.null.synchronize()
        tot_cycles += int(mf_pol.cycles)
        stage = "level_shift"
        mf = mf_pol

        if not mf.converged:
            mf_n = mf.newton()
            mf_n.grids.level = GRID_LEVEL
            mf_n.conv_tol = CONV_TOL
            mf_n.max_cycle = 60
            mf_n.verbose = 0
            mf_n.kernel(mf.make_rdm1())
            cp.cuda.Stream.null.synchronize()
            tot_cycles += int(mf_n.cycles)
            stage = "newton"
            mf = mf_n

    return {
        "mf": mf,
        "converged": bool(mf.converged),
        "diis_cycles": diis_cycles,
        "total_cycles": tot_cycles,
        "solver_stage": stage,
        "e_tot": float(mf.e_tot),
        "s2": float(mf.spin_square()[0]) if is_uks else 0.0,
        "dm_cp": cp.asarray(mf.make_rdm1(), dtype=cp.float64),
        "wall_s": time.perf_counter() - t0,
    }


def _hybrid_stability_check(
    mol: gto.Mole,
    mf_gpu,
    is_uks: bool,
    max_rotations: int = 2,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Coarse-grid GPU-native internal/external stability check (with CPU fallback),
    re-converging any rotated wavefunction on GPU."""
    mf_cur = mf_gpu
    e_init = float(mf_cur.e_tot)
    rotations = 0
    unstable_detected = False
    stable_final = None
    switched_to_uks = False
    is_uks_cur = is_uks
    t0 = time.perf_counter()

    gpu_oom_exc = (
        cp.cuda.memory.OutOfMemoryError,
        cp.cuda.runtime.CUDARuntimeError,
        NotImplementedError,
        AttributeError,
    )

    def _probe_once(mf_cur_in, is_uks_in: bool) -> tuple[cp.ndarray | None, bool, bool]:
        if use_gpu:
            from gpu4pyscf.dft import gen_grid as gpu_gen_grid

            orig_g = mf_cur_in.grids
            coarse = gpu_gen_grid.Grids(mol)
            coarse.level = 1
            coarse.build()
            mf_cur_in.grids = coarse
            try:
                if is_uks_in:
                    mo_new, _, stable_i, _ = mf_cur_in.stability(
                        internal=True, external=False, return_status=True, nroots=1, tol=1e-3
                    )
                    cp.cuda.Stream.null.synchronize()
                    need_switch = False
                    is_stable = bool(stable_i)
                else:
                    mo_i, mo_e, stable_i, stable_e = mf_cur_in.stability(
                        internal=True, external=True, return_status=True, nroots=1, tol=1e-3
                    )
                    cp.cuda.Stream.null.synchronize()
                    need_switch = not bool(stable_e)
                    mo_new = mo_e if need_switch else mo_i
                    is_stable = bool(stable_i and stable_e)

                if is_stable:
                    return None, False, True
                if need_switch:
                    mf_uks_gpu = mf_cur_in.to_uks()
                    dm_rot = mf_uks_gpu.make_rdm1(mo_new, (mf_cur_in.mo_occ * 0.5, mf_cur_in.mo_occ * 0.5))
                else:
                    dm_rot = mf_cur_in.make_rdm1(mo_new, mf_cur_in.mo_occ)
                dm_rot_cp = cp.asarray(dm_rot, dtype=cp.float64)
                cp.cuda.Stream.null.synchronize()
                return dm_rot_cp, need_switch, False
            except gpu_oom_exc:
                _cleanup_gpu()
            finally:
                mf_cur_in.grids = orig_g
                coarse = None
                _cleanup_gpu()

        # CPU fallback path
        mf_cpu = mf_cur_in.to_cpu()
        mf_cpu.verbose = 0
        coarse = dft.gen_grid.Grids(mol)
        coarse.level = 1
        coarse.build()
        orig_g = mf_cpu.grids
        mf_cpu.grids = coarse
        try:
            if is_uks_in:
                mo_new, _, stable_i, _ = mf_cpu.stability(
                    internal=True, external=False, return_status=True, nroots=1, tol=1e-3
                )
                need_switch = False
                is_stable = bool(stable_i)
            else:
                mo_i, mo_e, stable_i, stable_e = mf_cpu.stability(
                    internal=True, external=True, return_status=True, nroots=1, tol=1e-3
                )
                need_switch = not bool(stable_e)
                mo_new = mo_e if need_switch else mo_i
                is_stable = bool(stable_i and stable_e)

            if is_stable:
                return None, False, True
            if need_switch:
                mf_uks_cpu = mf_cpu.to_uks()
                dm_rot = mf_uks_cpu.make_rdm1(mo_new, (mf_cpu.mo_occ * 0.5, mf_cpu.mo_occ * 0.5))
                del mf_uks_cpu
            else:
                dm_rot = mf_cpu.make_rdm1(mo_new, mf_cpu.mo_occ)
            return cp.asarray(dm_rot, dtype=cp.float64), need_switch, False
        finally:
            mf_cpu.grids = orig_g
            del mf_cpu

    for _ in range(max_rotations):
        dm_rot_cp, need_switch_uks, is_stable = _probe_once(mf_cur, is_uks_cur)
        if is_stable:
            stable_final = True
            break

        unstable_detected = True
        rotations += 1
        if need_switch_uks:
            is_uks_cur = True
            switched_to_uks = True

        mf_next = _new_gpu_mf(mol, XC, is_uks=is_uks_cur, max_cycle=100, with_df=mf_cur.with_df)
        mf_next.kernel(dm_rot_cp)
        cp.cuda.Stream.null.synchronize()
        del dm_rot_cp
        _cleanup_gpu()
        if not mf_next.converged:
            mf_n = mf_next.newton()
            mf_n.grids.level = GRID_LEVEL
            mf_n.conv_tol = CONV_TOL
            mf_n.max_cycle = 60
            mf_n.verbose = 0
            mf_n.kernel(mf_next.make_rdm1())
            cp.cuda.Stream.null.synchronize()
            mf_next = mf_n
        mf_cur = mf_next

    if stable_final is None:
        _, _, is_st_fin = _probe_once(mf_cur, is_uks_cur)
        stable_final = bool(is_st_fin)

    e_fin = float(mf_cur.e_tot)
    return {
        "mf": mf_cur,
        "is_uks_final": is_uks_cur,
        "switched_to_uks": switched_to_uks,
        "stab_unstable_detected": unstable_detected,
        "stab_rotations": rotations,
        "stab_stable_final": stable_final,
        "stab_delta_e_kcal": float((e_fin - e_init) * HA_TO_KCAL),
        "stab_s": time.perf_counter() - t0,
    }


def _gpu_dm_to_aux_coeffs(mol: gto.Mole, auxmol: gto.Mole, dm_cp: cp.ndarray, dm_sad_cp: cp.ndarray, s_ao_cp: cp.ndarray, opt3c, reg: float = 1e-10):
    from gpu4pyscf.df import int3c2e_bdiv

    is_uks = dm_cp.ndim == 3 and dm_cp.shape[0] == 2
    dm_tot = (dm_cp[0] + dm_cp[1]) if is_uks else dm_cp
    dm_spin = (dm_cp[0] - dm_cp[1]) if is_uks else None
    ddm_tot = dm_tot - dm_sad_cp
    q_tot_target = float(cp.einsum("ij,ij->", ddm_tot, s_ao_cp))

    m_aux = int3c2e_bdiv.int2c2e(auxmol)
    m_aux[cp.diag_indices(auxmol.nao)] += reg
    rhs_tot = int3c2e_bdiv.contract_int3c2e_dm(mol, auxmol, ddm_tot, hermi=1, int3c2e_opt=opt3c)

    if is_uks:
        q_spin_target = float(cp.einsum("ij,ij->", dm_spin, s_ao_cp))
        rhs_spin = int3c2e_bdiv.contract_int3c2e_dm(mol, auxmol, dm_spin, hermi=1, int3c2e_opt=opt3c)
        sol_mat = cp.linalg.solve(m_aux, cp.column_stack([rhs_tot, rhs_spin]))
        c_tot = sol_mat[:, 0]
        c_spin = sol_mat[:, 1]
    else:
        q_spin_target = 0.0
        c_tot = cp.linalg.solve(m_aux, rhs_tot)
        c_spin = None

    q_int_cp = cp.asarray(aux_int1e1c(auxmol), dtype=cp.float64)
    q_norm2 = float(cp.dot(q_int_cp, q_int_cp))
    if q_norm2 > 0.0:
        c_tot = c_tot + ((q_tot_target - float(cp.dot(q_int_cp, c_tot))) / q_norm2) * q_int_cp
        if is_uks and c_spin is not None:
            c_spin = c_spin + ((q_spin_target - float(cp.dot(q_int_cp, c_spin))) / q_norm2) * q_int_cp

    c_tot_np = cp.asnumpy(c_tot).astype(np.float64)
    c_spin_np = cp.asnumpy(c_spin).astype(np.float64) if c_spin is not None else np.zeros_like(c_tot_np)
    return {
        "c_tot_cp": c_tot,
        "c_spin_cp": c_spin,
        "c_tot": c_tot_np,
        "c_spin": c_spin_np,
        "q_tot_target": q_tot_target,
        "q_spin_target": q_spin_target,
    }


def load_trip50_all(extxyz_path: str) -> list[dict[str, Any]]:
    lines = open(extxyz_path, "r", encoding="utf-8").read().splitlines()
    role_prio = {"R1": 0, "R2": 1, "P1": 2, "P2": 3, "TS": 4}
    records: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        nat = int(lines[i].strip())
        hdr = lines[i + 1]
        kv: dict[str, str] = {}
        for tok in hdr.split():
            if "=" in tok and not tok.startswith("pbc"):
                k, v = tok.split("=", 1)
                kv[k] = v
        syms, coords = [], []
        for ln in lines[i + 2 : i + 2 + nat]:
            parts = ln.split()
            syms.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
        rxn_str = kv.get("rxn", "999999")
        rxn_int = int(rxn_str) if rxn_str.isdigit() else 999999
        role = kv.get("role", "UNK")
        mult = int(kv.get("spin_multiplicity", 3))
        chrg = int(kv.get("charge", 0))
        sid = kv.get("species_id", f"{rxn_str}-{role}")
        records.append(
            {
                "dataset": "TRIP50",
                "sample_id": f"TRIP50_{sid}",
                "rxn": rxn_str,
                "rxn_int": rxn_int,
                "role": role,
                "role_prio": role_prio.get(role, 5),
                "symbols": syms,
                "coords": np.asarray(coords, dtype=np.float64),
                "natoms": nat,
                "charge": chrg,
                "spin": mult - 1,
                "is_uks": (mult - 1) != 0,
            }
        )
        i += nat + 2
    records.sort(key=lambda x: (x["rxn_int"], x["rxn"], x["role_prio"], x["sample_id"]))
    return records


def load_rost61_all(rost61_dir: str) -> list[dict[str, Any]]:
    items = load_rost61_3d(rost61_dir, limit=500)
    out = []
    for it in items:
        out.append(
            {
                "dataset": "ROST61",
                "sample_id": it.sample_id,
                "rxn": it.sample_id,
                "rxn_int": 0,
                "role": "COMPLEX",
                "role_prio": 0,
                "symbols": it.symbols,
                "coords": np.asarray(it.coords_ts, dtype=np.float64),
                "natoms": len(it.symbols),
                "charge": int(it.charge),
                "spin": int(it.spin),
                "is_uks": True,
                "metals": (it.meta or {}).get("metals", []),
            }
        )
    return out


def _flush_results(jsonl_path: Path, npz_path: Path, recs: list[dict[str, Any]], coeff_map: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    if not recs:
        return
    if coeff_map:
        payload: dict[str, np.ndarray] = {}
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as z:
                payload = {k: z[k] for k in z.files}
        for sid, (ct, cs) in coeff_map.items():
            payload[f"{sid}::c_tot"] = ct
            payload[f"{sid}::c_spin"] = cs
        tmp = Path(str(npz_path) + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **payload)
        os.replace(tmp, npz_path)
        coeff_map.clear()
    with open(jsonl_path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())
    recs.clear()


def _resume_done(jsonl_path: Path, npz_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists() or not npz_path.exists():
        return done
    with np.load(npz_path, allow_pickle=False) as z:
        present = set(z.files)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("schema_version") != SCHEMA_VERSION or r.get("error") or not r.get("base_converged"):
                continue
            sid = r["sample_id"]
            if f"{sid}::c_tot" in present and f"{sid}::c_spin" in present:
                done.add(sid)
    return done


def run_dataset(
    name: str,
    specs: list[dict[str, Any]],
    jsonl_path: Path,
    npz_path: Path,
    sad: ElementSADCache,
    resume: bool,
    parity_checked: list[bool],
) -> None:
    from gpu4pyscf.df import int3c2e_bdiv
    from gpu4pyscf.dft import numint as gpuni

    done = _resume_done(jsonl_path, npz_path) if resume else set()
    if not resume:
        if jsonl_path.exists():
            jsonl_path.unlink()
        if npz_path.exists():
            npz_path.unlink()

    print(f"\n=== {name}: total={len(specs)}, done={len(done)}, pending={len(specs) - len(done)} ===", flush=True)
    # Cache unimolecular R1/P1 densities within TRIP50 rxn until matching TS runs
    rxn_roles_present: dict[str, set[str]] = {}
    for s in specs:
        rxn_roles_present.setdefault(s["rxn"], set()).add(s["role"])
    ep_cache: dict[str, dict[str, Any]] = {}

    rec_buf: list[dict[str, Any]] = []
    coeff_buf: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for idx, spec in enumerate(specs):
        sid = spec["sample_id"]
        if sid in done:
            continue
        mf_base = mf_gt = mf_work = None
        opt3c = opt_mol = opt_aux = coarse_grids = None
        t_all = time.perf_counter()
        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "dataset": name,
            "sample_id": sid,
            "rxn": spec["rxn"],
            "role": spec["role"],
            "natoms": int(spec["natoms"]),
            "charge": int(spec["charge"]),
            "spin": int(spec["spin"]),
            "is_uks": bool(spec["is_uks"]),
            "metals": spec.get("metals"),
            "nao": None,
            "naux_jfit": None,
            "base_converged": False,
            "error": None,
            "oom": False,
        }
        try:
            mol = _build_mol(spec["symbols"], spec["coords"], BASIS, spec["charge"], spec["spin"])
            aux_jfit = build_auxmol(mol, auxbasis=AUXBASIS)
            row["nao"] = int(mol.nao)
            row["naux_jfit"] = int(aux_jfit.nao)

            # 1. Baseline SCF cascade
            base_res = _converge_gpu_scf_cascade(mol, is_uks=spec["is_uks"], max_cycle=100)
            mf_base = base_res["mf"]
            mf_gt = mf_base
            is_uks_gt = bool(spec["is_uks"])
            row.update(
                {
                    "base_converged": base_res["converged"],
                    "base_cycles": base_res["diis_cycles"],
                    "base_total_cycles": base_res["total_cycles"],
                    "base_solver_stage": base_res["solver_stage"],
                    "e_base": base_res["e_tot"],
                    "s2_base": base_res["s2"],
                    "base_scf_s": base_res["wall_s"],
                }
            )
            if not base_res["converged"]:
                raise RuntimeError(f"Baseline SCF did not converge even after newton (stage={base_res['solver_stage']})")

            # 2. Hybrid CPU internal stability check on all TRIP50 (R/P/TS) and all ROST61 complexes
            do_stab = True
            if do_stab:
                st = _hybrid_stability_check(mol, mf_gt, is_uks=is_uks_gt, max_rotations=2)
                mf_gt = st["mf"]
                is_uks_gt = st["is_uks_final"]
                row.update(
                    {
                        "stab_checked": True,
                        "stab_unstable_detected": st["stab_unstable_detected"],
                        "stab_rotations": st["stab_rotations"],
                        "stab_stable_final": st["stab_stable_final"],
                        "stab_delta_e_kcal": st["stab_delta_e_kcal"],
                        "switched_to_uks": st["switched_to_uks"],
                        "stab_s": st["stab_s"],
                    }
                )
            else:
                row["stab_checked"] = False
                row["stab_unstable_detected"] = False

            e_gt = float(mf_gt.e_tot)
            s2_gt = float(mf_gt.spin_square()[0]) if is_uks_gt else 0.0
            dm_gt_cp = cp.asarray(mf_gt.make_rdm1(), dtype=cp.float64)
            row["e_gt"] = e_gt
            row["s2_gt"] = s2_gt
            row["is_uks_gt"] = is_uks_gt

            if name == "TRIP50" and spec["role"] in ("R1", "P1"):
                roles_in_rxn = rxn_roles_present.get(spec["rxn"], set())
                if "TS" in roles_in_rxn and "R2" not in roles_in_rxn and "P2" not in roles_in_rxn:
                    ep_cache.setdefault(spec["rxn"], {})[spec["role"]] = {
                        "mol": mol,
                        "dm": cp.asnumpy(dm_gt_cp).astype(np.float64),
                        "symbols": list(spec["symbols"]),
                    }

            # 3. GPU AO-SAD Coulomb projection into def2-universal-jfit
            dm_sad_np = sad.get_dm_sad(mol)
            dm_sad_cp = cp.asarray(dm_sad_np, dtype=cp.float64)
            s_ao_cp = cp.asarray(mol.intor("int1e_ovlp"), dtype=cp.float64)
            sv, svec = cp.linalg.eigh(0.5 * (s_ao_cp + s_ao_cp.T))
            sv = cp.maximum(sv, 1e-12)
            x_orth_cp = svec / cp.sqrt(sv)[None, :]

            opt3c = int3c2e_bdiv.Int3c2eOpt(mol, aux_jfit).build()
            proj = _gpu_dm_to_aux_coeffs(mol, aux_jfit, dm_gt_cp, dm_sad_cp, s_ao_cp, opt3c=opt3c)

            if not parity_checked[0]:
                proj_cpu = dm_to_aux_coeffs(
                    mol, aux_jfit, cp.asnumpy(dm_gt_cp), dm_sad=dm_sad_np, metric="coulomb", enforce_conservation=True
                )
                diff_tot = float(np.max(np.abs(proj["c_tot"] - proj_cpu["c_tot"])))
                diff_spin = float(np.max(np.abs(proj["c_spin"] - proj_cpu["c_spin"]))) if is_uks_gt else 0.0
                if max(diff_tot, diff_spin) >= 1e-8:
                    raise AssertionError(f"GPU/CPU jfit projection parity failed: diff_tot={diff_tot:.3e}, diff_spin={diff_spin:.3e}")
                parity_checked[0] = True
                print(f"[PARITY PASS] {sid}: max|c_tot_gpu - c_tot_cpu| = {diff_tot:.3e}, c_spin = {diff_spin:.3e}", flush=True)

            row["q_tot_target"] = proj["q_tot_target"]
            row["q_spin_target"] = proj["q_spin_target"]
            row["label_md5"] = _array_md5([proj["c_tot"], proj["c_spin"]])
            coeff_buf[sid] = (proj["c_tot"], proj["c_spin"])

            # 4. Benchmark rsh_kpbe_g1 & rsh_dgt_g1 reusing cached DF handles
            mf_work = _new_gpu_mf(mol, XC, is_uks=is_uks_gt, max_cycle=100, with_df=mf_gt.with_df)
            opt_mol = gpuni._GDFTOpt.from_mol(mol)
            opt_aux = gpuni._GDFTOpt.from_mol(aux_jfit)
            coarse_grids = build_gpu_coarse_grids(mol, grid_level=1)

            def _bench_dm0(tag_prefix: str, dm0_cp: cp.ndarray, extra_fock: int, recon_s: float) -> None:
                e0_err = float((float(mf_work.energy_tot(dm=dm0_cp)) - e_gt) * HA_TO_KCAL)
                t0 = time.perf_counter()
                mf_work.kernel(dm0_cp)
                cp.cuda.Stream.null.synchronize()
                scf_s = time.perf_counter() - t0
                cyc = int(mf_work.cycles)
                conv = bool(mf_work.converged)
                e_fin = float(mf_work.e_tot)
                s2_fin = float(mf_work.spin_square()[0]) if is_uks_gt else 0.0
                hit = bool(conv and abs(e_fin - e_gt) < 1e-5 and (not is_uks_gt or abs(s2_fin - s2_gt) < 0.05))
                ref_cyc = max(1, int(row["base_total_cycles"]))
                row.update(
                    {
                        f"{tag_prefix}_recon_s": float(recon_s),
                        f"{tag_prefix}_scf_s": float(scf_s),
                        f"{tag_prefix}_e0_err_kcal": e0_err,
                        f"{tag_prefix}_cycles": cyc,
                        f"{tag_prefix}_eric": float((cyc + extra_fock) / ref_cyc),
                        f"{tag_prefix}_converged": conv,
                        f"{tag_prefix}_e": e_fin,
                        f"{tag_prefix}_s2": s2_fin,
                        f"{tag_prefix}_hit_gs": hit,
                    }
                )

            rec_kpbe = gpu_reconstruct_rsh_dm0(
                mol, aux_jfit, proj["c_tot_cp"], c_spin=proj["c_spin_cp"], dm_proj=None,
                mf_gpu=mf_work, xc=XC, sl_xc="PBE", k_from_sl=True,
                dm_sad=dm_sad_cp, s_ao=s_ao_cp, x_orth=x_orth_cp,
                opt3c=opt3c, opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                grid_level=1, is_uks=is_uks_gt,
            )
            _bench_dm0("kpbe", rec_kpbe["dm0_cp"], extra_fock=1, recon_s=rec_kpbe["timings"]["total_s"])

            dm_gt_tagged = _tag_dm_for_gpu(cp.asnumpy(dm_gt_cp), mol, is_uks=is_uks_gt)
            rec_dgt = gpu_reconstruct_rsh_dm0(
                mol, aux_jfit, proj["c_tot_cp"], c_spin=proj["c_spin_cp"], dm_proj=dm_gt_tagged,
                mf_gpu=mf_work, xc=XC, sl_xc="PBE", k_from_sl=False,
                dm_sad=dm_sad_cp, s_ao=s_ao_cp, x_orth=x_orth_cp,
                opt3c=opt3c, opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                grid_level=1, is_uks=is_uks_gt,
            )
            _bench_dm0("dgt", rec_dgt["dm0_cp"], extra_fock=1, recon_s=rec_dgt["timings"]["total_s"])

            # 5. Unimolecular TRIP50 TS endpoint projection (zero_param_dproj & rsh_dproj_g1)
            row["ep_available"] = False
            if name == "TRIP50" and spec["role"] == "TS" and spec["rxn"] in ep_cache:
                ec = ep_cache.pop(spec["rxn"])
                if "R1" in ec and "P1" in ec and ec["R1"]["symbols"] == spec["symbols"] and ec["P1"]["symbols"] == spec["symbols"]:
                    row["ep_available"] = True
                    t_ep0 = time.perf_counter()
                    ep = project_dual_endpoint_dm(
                        mol_ts=mol,
                        mol_r=ec["R1"]["mol"],
                        dm_r=ec["R1"]["dm"],
                        mol_p=ec["P1"]["mol"],
                        dm_p=ec["P1"]["dm"],
                        use_local_frames=True,
                    )
                    ep_s = time.perf_counter() - t_ep0
                    dm_ep_cp = _tag_dm_for_gpu(ep["dm_proj"], mol, is_uks=is_uks_gt)
                    _bench_dm0("dproj", dm_ep_cp, extra_fock=0, recon_s=ep_s)

                    rec_hyb = gpu_reconstruct_rsh_dm0(
                        mol, aux_jfit, proj["c_tot_cp"], c_spin=proj["c_spin_cp"], dm_proj=dm_ep_cp,
                        mf_gpu=mf_work, xc=XC, sl_xc="PBE", k_from_sl=False,
                        dm_sad=dm_sad_cp, s_ao=s_ao_cp, x_orth=x_orth_cp,
                        opt3c=opt3c, opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                        grid_level=1, is_uks=is_uks_gt,
                    )
                    _bench_dm0("rsh_dproj", rec_hyb["dm0_cp"], extra_fock=1, recon_s=ep_s + rec_hyb["timings"]["total_s"])

            row["peak_vram_gb"] = _vram_gb()
            row["wall_s"] = time.perf_counter() - t_all
            print(
                f"[{idx+1}/{len(specs)}] {sid:<16s} nat={row['natoms']:2d} nao={row['nao']:3d} "
                f"stage={row['base_solver_stage']:<11s} base={row['base_total_cycles']:3d} "
                f"stab={int(row['stab_unstable_detected'])} | "
                f"kpbe={row['kpbe_cycles']:2d}(e0={row['kpbe_e0_err_kcal']:+.1f}kcal,ERIC={row['kpbe_eric']:.2f},hit={int(row['kpbe_hit_gs'])}) "
                f"dgt={row['dgt_cycles']:2d} | {row['wall_s']:.1f}s vram={row['peak_vram_gb']:.2f}G",
                flush=True,
            )
        except Exception as exc:
            row["oom"] = "out of memory" in str(exc).lower() or isinstance(
                exc, (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError)
            )
            row["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
            row["wall_s"] = time.perf_counter() - t_all
            print(f"[{idx+1}/{len(specs)}] ERROR {sid}: {row['error']}", flush=True)
        finally:
            for m in (mf_gt, mf_base, mf_work):
                try:
                    if m is not None and getattr(m, "with_df", None) is not None:
                        m.with_df.reset()
                except Exception:
                    pass
            mf_base = mf_gt = mf_work = opt3c = opt_mol = opt_aux = coarse_grids = None
            _cleanup_gpu()
            rec_buf.append(row)
            if len(rec_buf) >= 5:
                _flush_results(jsonl_path, npz_path, rec_buf, coeff_buf)

    if rec_buf:
        _flush_results(jsonl_path, npz_path, rec_buf, coeff_buf)


def main() -> None:
    ap = argparse.ArgumentParser(description="Overnight GPU Job 1: Full TRIP50 + ROST61")
    ap.add_argument("--data-root", default="/content/work/data")
    ap.add_argument("--out-dir", default="/content/work/out")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root)

    sad = ElementSADCache(method="atom")
    trip_specs = load_trip50_all(str(root / "TRIP50" / "data" / "trip50.extxyz"))
    rost_specs = load_rost61_all(str(root / "ROST61" / "rost61"))
    parity_checked = [False]

    run_dataset(
        "TRIP50",
        trip_specs,
        out_dir / "gpu_trip50_full_svp.jsonl",
        out_dir / "trip50_jfit_coeffs.npz",
        sad=sad,
        resume=args.resume,
        parity_checked=parity_checked,
    )
    run_dataset(
        "ROST61",
        rost_specs,
        out_dir / "gpu_rost61_3d_svp.jsonl",
        out_dir / "rost61_3d_jfit_coeffs.npz",
        sad=sad,
        resume=args.resume,
        parity_checked=parity_checked,
    )
    print("\n[gpu_mainline_b] ALL COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
