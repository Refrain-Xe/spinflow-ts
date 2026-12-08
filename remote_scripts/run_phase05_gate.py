#!/usr/bin/env python
"""Phase 0.5 Hybrid Endpoint Projection Gate Benchmark (CPU, 8 physical cores on local CPU workstation).

Evaluates Master Spec v2.0 Section 2 on:
  1) All 20 Phase 0 Gate Transition1x reactions (including 4 M_S=0 BS diradicals)
     at hyb_gga_xc_wb97x_d / def2-SVP (grid_level=3 SCF, grid_level=1 pseudo-Fock,
     def2-universal-jfit auxiliary basis), with honest SAIL 2026 ERIC accounting
     (ERIC = (cycles + extra_fock) / baseline_cycles).
  2) 4 open-shell 3d-metal ROST61 complexes at hyb_gga_xc_wb97x_d / def2-SVP
     (rigid rotation invariance + jfit grid_level=1 reconstruction timing & parity).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

HA_TO_KCAL = 627.509474

GATE_SIDS = [
    4439, 1155, 4120, 249, 4517, 9246, 2554, 1093, 1285, 4105,
    1062, 1790, 8548, 5969, 7953, 4063, 7938, 7060, 8885, 8831,
]
DIRADICAL_SIDS = {7938, 7060, 8885, 8831}
ROST61_METALS = ["ROST61_m30", "ROST61_m68", "ROST61_m79", "ROST61_m1"]

METHOD_ORDER = [
    "baseline_minao",
    "zero_param_dproj",
    "jfit_pbe_lvl1",
    "rsh_kpbe_g1",
    "rsh_dproj_hybrid",
    "rsh_dmix_hybrid",
]

_WORKER_CFG: dict[str, Any] = {}


def _set_worker_threads(omp_threads: int, openblas_threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(openblas_threads)
    os.environ["MKL_NUM_THREADS"] = str(openblas_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYSCF_MAX_MEMORY"] = "4000"


def _init_worker(cfg: dict[str, Any]) -> None:
    _set_worker_threads(cfg["omp_threads"], cfg["openblas_threads"])
    global _WORKER_CFG
    _WORKER_CFG = cfg


def _load_t1x_gate_reactions(npz_path: str) -> list[dict[str, Any]]:
    with np.load(npz_path, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        natoms = z["natoms"]
        offs = z["atom_offset"]
        symbols = z["symbols"]
        coords = z["coords"]

        by_sid: dict[int, dict[str, Any]] = {}
        for idx in range(len(sids)):
            sid_val = int(sids[idx])
            if sid_val not in GATE_SIDS:
                continue
            i0, i1 = int(offs[idx]), int(offs[idx + 1])
            role = str(roles[idx])
            entry = by_sid.setdefault(
                sid_val,
                {
                    "sid": sid_val,
                    "sample_id": f"T1x_sid{sid_val}",
                    "symbols": [str(s) for s in symbols[i0:i1]],
                    "natoms": int(natoms[idx]),
                },
            )
            entry[f"coords_{role.lower()}"] = np.asarray(coords[i0:i1], dtype=np.float64)

    out = [by_sid[s] for s in GATE_SIDS if s in by_sid]
    if len(out) != len(GATE_SIDS):
        found = {x["sid"] for x in out}
        missing = [s for s in GATE_SIDS if s not in found]
        raise RuntimeError(f"Missing gate sids in {npz_path}: {missing}")
    return out


def _build_mol(symbols: list[str], coords: np.ndarray, basis: str, charge: int = 0, spin: int = 0):
    from pyscf import gto

    return gto.M(
        atom=list(zip(symbols, np.asarray(coords, dtype=np.float64).tolist())),
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        verbose=0,
    )


def _converge_closed_shell_endpoint(mol, xc: str, df_aux: str, grid_level: int, max_cycle: int) -> dict[str, Any]:
    from pyscf import dft

    t0 = time.perf_counter()
    mf = dft.RKS(mol, xc=xc).density_fit(auxbasis=df_aux)
    mf.grids.level = grid_level
    mf.conv_tol = 1e-8
    mf.max_cycle = max_cycle
    mf.verbose = 0
    mf.kernel()
    cyc = int(mf.cycles)
    if not mf.converged:
        mf_n = mf.newton()
        mf_n.grids.level = grid_level
        mf_n.conv_tol = 1e-8
        mf_n.max_cycle = max_cycle
        mf_n.verbose = 0
        mf_n.kernel(mf.make_rdm1())
        if mf_n.converged:
            mf = mf_n
            cyc += int(mf_n.cycles)
    return {
        "converged": bool(mf.converged),
        "cycles": cyc,
        "e_tot": float(mf.e_tot),
        "dm": np.asarray(mf.make_rdm1(), dtype=np.float64),
        "wall_s": time.perf_counter() - t0,
    }


def _run_one_t1x(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, spec = task
    from pyscf import dft
    from dft_scf_flow import (
        ElementSADCache,
        build_auxmol,
        dm_to_aux_coeffs,
        project_dual_endpoint_dm,
        reconstruct_rsh_dm0,
        run_stabilized_scf,
    )

    cfg = _WORKER_CFG
    xc = cfg["xc"]
    basis = cfg["basis"]
    df_aux = cfg["df_auxbasis"]
    grid_level = cfg["grid_level"]
    max_cycle = cfg["max_cycle"]

    t_sample0 = time.perf_counter()
    syms = spec["symbols"]
    mol_r = _build_mol(syms, spec["coords_r"], basis=basis, charge=0, spin=0)
    mol_ts = _build_mol(syms, spec["coords_ts"], basis=basis, charge=0, spin=0)
    mol_p = _build_mol(syms, spec["coords_p"], basis=basis, charge=0, spin=0)

    # 1. Converge closed-shell R and P endpoints
    res_r = _converge_closed_shell_endpoint(mol_r, xc=xc, df_aux=df_aux, grid_level=grid_level, max_cycle=max_cycle)
    res_p = _converge_closed_shell_endpoint(mol_p, xc=xc, df_aux=df_aux, grid_level=grid_level, max_cycle=max_cycle)
    if not (res_r["converged"] and res_p["converged"]):
        raise RuntimeError(f"{spec['sample_id']} endpoint R/P failed to converge")

    # 2. Converge TS baseline + stability-verified GT
    base = run_stabilized_scf(
        mol_ts,
        xc=xc,
        is_uks=False,
        dm0=None,
        check_rks_to_uks=True,
        max_stab_cycles=5,
        with_df=True,
        df_auxbasis=df_aux,
        grid_level=grid_level,
        max_cycle=max_cycle,
        conv_tol=1e-8,
        stab_nroots=1,
        stab_tol=1e-3,
        stab_grid_level=1,
    )
    gt_converged = bool(base["final_converged"])
    e_gt = float(base["e_final"])
    s2_gt = float(base["s2_final"])
    dm_gt = np.asarray(base["dm_final"], dtype=np.float64)
    is_uks_gt = bool(base["is_uks_final"])
    base_hit_gs = bool(
        base["init_converged"]
        and gt_converged
        and abs(base["e_init"] - e_gt) < 1e-5
        and (not base["switched_to_uks"])
        and (not is_uks_gt or abs(base["init_s2"] - s2_gt) < 0.05)
    )

    # 3. Oracle jfit projection of TS GT density + dual-endpoint AO rotation & purification
    sad = ElementSADCache(method="atom")
    dm_sad = sad.get_dm_sad(mol_ts)
    aux_jfit = build_auxmol(mol_ts, auxbasis="def2-universal-jfit")
    t0 = time.perf_counter()
    proj = dm_to_aux_coeffs(mol_ts, aux_jfit, dm_gt, dm_sad=dm_sad, metric="coulomb", enforce_conservation=True)
    proj_coeff_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    ep = project_dual_endpoint_dm(
        mol_ts=mol_ts,
        mol_r=mol_r,
        dm_r=res_r["dm"],
        mol_p=mol_p,
        dm_p=res_p["dm"],
        weight_s=None,
        use_local_frames=True,
    )
    ep_proj_s = time.perf_counter() - t0

    # Pre-build reusable coarse grid & DF handle for accurate recon timing (without DF rebuild overhead)
    coarse_grids = dft.gen_grid.Grids(mol_ts)
    coarse_grids.level = 1
    coarse_grids.build()
    mf_reuse = (dft.UKS(mol_ts, xc=xc) if is_uks_gt else dft.RKS(mol_ts, xc=xc)).density_fit(auxbasis=df_aux)
    mf_reuse.grids.level = grid_level
    mf_reuse.conv_tol = 1e-8
    mf_reuse.max_cycle = max_cycle
    mf_reuse.verbose = 0
    mf_reuse.with_df.build()

    dm_minao_0 = np.asarray(mf_reuse.init_guess_by_minao(mol_ts), dtype=np.float64)
    if is_uks_gt and dm_minao_0.ndim == 2:
        dm_minao_0 = np.stack([0.5 * dm_minao_0, 0.5 * dm_minao_0], axis=0)
    base_e0_err_kcal = float((mf_reuse.energy_tot(dm=dm_minao_0) - e_gt) * HA_TO_KCAL)

    methods_out: dict[str, Any] = {
        "baseline_minao": {
            "cycles": int(base["init_cycles"]),
            "total_cycles": int(base["total_cycles"]),
            "converged": bool(base["init_converged"]),
            "e_init": float(base["e_init"]),
            "e0_err_kcal": base_e0_err_kcal,
            "e_init_err_kcal": float((base["e_init"] - e_gt) * HA_TO_KCAL),
            "init_s2": float(base["init_s2"]),
            "hit_true_gs": base_hit_gs,
            "switched_to_uks": bool(base["switched_to_uks"]),
            "stab_rotations": int(base["stab_rotations"]),
            "wall_s": float(base["wall_s"]),
        }
    }

    def _eval_guess(mname: str, dm0, extra_fock: int, recon_s: float, bs_triggered: bool = False) -> None:
        dm_in = dm0
        if is_uks_gt and np.asarray(dm_in).ndim == 2:
            dm_in = np.stack([0.5 * dm_in, 0.5 * dm_in], axis=0)
        e0_err_kcal = float((mf_reuse.energy_tot(dm=dm_in) - e_gt) * HA_TO_KCAL)
        ora = run_stabilized_scf(
            mol_ts,
            xc=xc,
            is_uks=is_uks_gt,
            dm0=dm_in,
            check_rks_to_uks=False,
            max_stab_cycles=0,
            with_df=True,
            df_auxbasis=df_aux,
            grid_level=grid_level,
            max_cycle=max_cycle,
            conv_tol=1e-8,
        )
        hit_gs = bool(
            ora["init_converged"]
            and gt_converged
            and abs(ora["e_init"] - e_gt) < 1e-5
            and (not is_uks_gt or abs(ora["init_s2"] - s2_gt) < 0.05)
        )
        b_init = int(base["init_cycles"])
        b_tot = int(base["total_cycles"])
        c_ora = int(ora["init_cycles"])
        ric = (c_ora / b_init) if (ora["init_converged"] and base["init_converged"] and b_init > 0) else None
        eric = ((c_ora + extra_fock) / b_init) if (ora["init_converged"] and base["init_converged"] and b_init > 0) else None
        eric_vs_total = ((c_ora + extra_fock) / b_tot) if (ora["init_converged"] and gt_converged and b_tot > 0) else None
        methods_out[mname] = {
            "cycles": c_ora,
            "extra_fock": int(extra_fock),
            "eff_cycles": int(c_ora + extra_fock),
            "converged": bool(ora["init_converged"]),
            "e_init": float(ora["e_init"]),
            "e0_err_kcal": e0_err_kcal,
            "de_ha": float(ora["e_init"] - e_gt),
            "e_init_err_kcal": float((ora["e_init"] - e_gt) * HA_TO_KCAL),
            "init_s2": float(ora["init_s2"]),
            "hit_true_gs": hit_gs,
            "ric": ric,
            "eric": eric,
            "eric_vs_total": eric_vs_total,
            "recon_s": float(recon_s),
            "scf_s": float(ora["wall_s"]),
            "bs_triggered": bool(bs_triggered),
        }

    # Method 1: zero-parameter endpoint projection (no pseudo-Fock!)
    _eval_guess("zero_param_dproj", ep["dm_proj"], extra_fock=0, recon_s=ep_proj_s, bs_triggered=False)

    # Method 2: PBE coarse-grid jfit reconstruction (dm_proj=None, sl_xc="PBE")
    rec_sl = reconstruct_rsh_dm0(
        mol_ts,
        aux_jfit,
        proj["c_tot"],
        c_spin=proj["c_spin"],
        dm_proj=None,
        k_from_sl=False,
        sl_xc="PBE",
        xc=xc,
        dm_sad=dm_sad,
        is_uks=is_uks_gt,
        grid_level=1,
        mf=mf_reuse,
        coarse_grids=coarse_grids,
    )
    _eval_guess("jfit_pbe_lvl1", rec_sl["dm0"], extra_fock=1, recon_s=rec_sl["timings"]["total_s"], bs_triggered=rec_sl["bs_triggered"])

    # Method 3: RSH with K[D_PBE] (zero R/P endpoint overhead!)
    rec_kpbe = reconstruct_rsh_dm0(
        mol_ts,
        aux_jfit,
        proj["c_tot"],
        c_spin=proj["c_spin"],
        dm_proj=None,
        k_from_sl=True,
        sl_xc="PBE",
        xc=xc,
        dm_sad=dm_sad,
        is_uks=is_uks_gt,
        grid_level=1,
        mf=mf_reuse,
        coarse_grids=coarse_grids,
    )
    _eval_guess("rsh_kpbe_g1", rec_kpbe["dm0"], extra_fock=1, recon_s=rec_kpbe["timings"]["total_s"], bs_triggered=rec_kpbe["bs_triggered"])

    # Method 4: Phase 0.5 RSH D_proj reconstruction (hybrid_proj with PBE pre-diag for BS)
    rec_hyb = reconstruct_rsh_dm0(
        mol_ts,
        aux_jfit,
        proj["c_tot"],
        c_spin=proj["c_spin"],
        dm_proj=ep["dm_proj"],
        k_from_sl=False,
        sl_xc="PBE",
        xc=xc,
        dm_sad=dm_sad,
        is_uks=is_uks_gt,
        grid_level=1,
        bs_mode="hybrid_proj",
        mf=mf_reuse,
        coarse_grids=coarse_grids,
    )
    _eval_guess(
        "rsh_dproj_hybrid",
        rec_hyb["dm0"],
        extra_fock=1,
        recon_s=ep_proj_s + rec_hyb["timings"]["total_s"],
        bs_triggered=rec_hyb["bs_triggered"],
    )

    # Method 5: Ablation feeding raw convex mix D_mix directly into K_RSH (PBE pre-diag for BS)
    rec_mix = reconstruct_rsh_dm0(
        mol_ts,
        aux_jfit,
        proj["c_tot"],
        c_spin=proj["c_spin"],
        dm_proj=ep["dm_mix"],
        k_from_sl=False,
        sl_xc="PBE",
        xc=xc,
        dm_sad=dm_sad,
        is_uks=is_uks_gt,
        grid_level=1,
        bs_mode="hybrid_proj",
        mf=mf_reuse,
        coarse_grids=coarse_grids,
    )
    _eval_guess(
        "rsh_dmix_hybrid",
        rec_mix["dm0"],
        extra_fock=1,
        recon_s=ep_proj_s + rec_mix["timings"]["total_s"],
        bs_triggered=rec_mix["bs_triggered"],
    )

    return {
        "index": idx,
        "sid": int(spec["sid"]),
        "sample_id": spec["sample_id"],
        "natoms": int(spec["natoms"]),
        "nao": int(mol_ts.nao),
        "naux_jfit": int(aux_jfit.nao),
        "is_diradical": bool(spec["sid"] in DIRADICAL_SIDS),
        "gt_converged": gt_converged,
        "gt_stable": bool(base["stable_final"]),
        "is_uks_gt": is_uks_gt,
        "e_gt": e_gt,
        "s2_gt": s2_gt,
        "weight_s": float(ep["weight_s"]),
        "max_disp_r": float(ep["max_disp_r"]),
        "max_disp_p": float(ep["max_disp_p"]),
        "rmsd_r": float(ep["rmsd_r"]),
        "rmsd_p": float(ep["rmsd_p"]),
        "proj_coeff_s": float(proj_coeff_s),
        "ep_proj_s": float(ep_proj_s),
        "total_sample_wall_s": time.perf_counter() - t_sample0,
        "methods": methods_out,
    }


def _aggregate_t1x(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {
        "ALL_20": records,
        "CLOSED_SHELL_16": [r for r in records if not r["is_uks_gt"]],
        "DIRADICAL_4": [r for r in records if r["is_uks_gt"]],
    }
    summary: dict[str, Any] = {}
    for gname, sub in groups.items():
        gdict: dict[str, Any] = {"n_total": len(sub), "methods": {}}
        if not sub:
            summary[gname] = gdict
            continue
        for m in METHOD_ORDER:
            entries = [r["methods"][m] for r in sub if m in r["methods"]]
            if m == "baseline_minao":
                cycs = [e["cycles"] for e in entries if e["converged"]]
                tot_cycs = [e["total_cycles"] for e in entries if e["converged"]]
                e0s = [abs(e["e0_err_kcal"]) for e in entries if "e0_err_kcal" in e]
                gdict["methods"][m] = {
                    "n_eval": len(entries),
                    "conv_rate": len(cycs) / max(1, len(entries)),
                    "gs_recovery_rate": sum(1 for e in entries if e["hit_true_gs"]) / max(1, len(entries)),
                    "mean_cycles": float(np.mean(cycs)) if cycs else None,
                    "mean_total_cycles": float(np.mean(tot_cycs)) if tot_cycs else None,
                    "mean_abs_e0_err_kcal": float(np.mean(e0s)) if e0s else None,
                    "median_abs_e0_err_kcal": float(np.median(e0s)) if e0s else None,
                }
            else:
                rics = [e["ric"] for e in entries if e["ric"] is not None]
                erics = [e["eric"] for e in entries if e["eric"] is not None]
                erics_gs = [e["eric"] for e in entries if e["eric"] is not None and e["hit_true_gs"]]
                erics_tot = [e["eric_vs_total"] for e in entries if e["eric_vs_total"] is not None]
                e0s = [abs(e["e0_err_kcal"]) for e in entries if "e0_err_kcal" in e]
                gs_count = sum(1 for e in entries if e["hit_true_gs"])
                rescued = sum(
                    1
                    for r in sub
                    if m in r["methods"]
                    and (not r["methods"]["baseline_minao"]["hit_true_gs"])
                    and r["methods"][m]["hit_true_gs"]
                )
                gdict["methods"][m] = {
                    "n_eval": len(entries),
                    "conv_rate": sum(1 for e in entries if e["converged"]) / max(1, len(entries)),
                    "gs_recovery_rate": gs_count / max(1, len(entries)),
                    "gs_count": gs_count,
                    "diradicals_rescued": rescued,
                    "mean_cycles": float(np.mean([e["cycles"] for e in entries if e["converged"]])) if entries else None,
                    "mean_ric": float(np.mean(rics)) if rics else None,
                    "mean_eric": float(np.mean(erics)) if erics else None,
                    "median_eric": float(np.median(erics)) if erics else None,
                    "gs_only_mean_eric": float(np.mean(erics_gs)) if erics_gs else None,
                    "mean_eric_vs_total": float(np.mean(erics_tot)) if erics_tot else None,
                    "mean_abs_e0_err_kcal": float(np.mean(e0s)) if e0s else None,
                    "median_abs_e0_err_kcal": float(np.median(e0s)) if e0s else None,
                    "mean_recon_s": float(np.mean([e["recon_s"] for e in entries])) if entries else None,
                    "mean_scf_s": float(np.mean([e["scf_s"] for e in entries])) if entries else None,
                }
        summary[gname] = gdict
    return summary


def _run_rost61_metals(rost_dir: str, xc: str, basis: str, df_aux: str) -> list[dict[str, Any]]:
    from pyscf import dft
    from dft_scf_flow import (
        ElementSADCache,
        build_ao_rotation_matrix,
        build_auxmol,
        compute_local_rotations,
        dm_to_aux_coeffs,
        reconstruct_rsh_dm0,
        rotate_dm,
        run_stabilized_scf,
    )
    from dft_scf_flow.io_datasets import load_rost61_3d

    all_m = {s.sample_id: s for s in load_rost61_3d(rost_dir, limit=100)}
    rng = np.random.default_rng(2026)
    out = []
    sad = ElementSADCache(method="atom")

    for sid in ROST61_METALS:
        sample = all_m[sid]
        mol = sample.to_mol(basis=basis)
        base = run_stabilized_scf(
            mol,
            xc=xc,
            is_uks=True,
            check_rks_to_uks=False,
            max_stab_cycles=3,
            with_df=True,
            df_auxbasis=df_aux,
            grid_level=3,
            max_cycle=120,
            conv_tol=1e-8,
            stab_nroots=1,
            stab_tol=1e-3,
            stab_grid_level=1,
        )
        dm_gt = np.asarray(base["dm_final"], dtype=np.float64)
        e_gt = float(base["e_final"])
        s2_gt = float(base["s2_final"])

        # 1. Rigid rotation invariance check
        q_rot = Rotation.random(random_state=rng).as_matrix()
        coords_rot = np.asarray(sample.coords_ts, dtype=np.float64) @ q_rot.T + np.array([[0.5, -0.8, 1.1]])
        mol_rot = _build_mol(sample.symbols, coords_rot, basis=basis, charge=sample.charge, spin=sample.spin)
        mf_rot = dft.UKS(mol_rot, xc=xc).density_fit(auxbasis=df_aux)
        mf_rot.grids.level = 3
        mf_rot.grids.build()
        mf_rot.verbose = 0
        q_locals, _, _ = compute_local_rotations(sample.symbols, sample.coords_ts, coords_rot, reg=1e-3)
        dm_rotated = rotate_dm(dm_gt, build_ao_rotation_matrix(mol, q_locals))
        rot_de_ha = abs(float(mf_rot.energy_tot(dm=dm_rotated)) - e_gt)

        # 2. jfit grid_level=1 reconstruction vs semilocal gga
        dm_sad = sad.get_dm_sad(mol)
        aux_jfit = build_auxmol(mol, auxbasis="def2-universal-jfit")
        proj = dm_to_aux_coeffs(mol, aux_jfit, dm_gt, dm_sad=dm_sad, metric="coulomb", enforce_conservation=True)
        coarse_grids = dft.gen_grid.Grids(mol)
        coarse_grids.level = 1
        coarse_grids.build()
        mf_reuse = dft.UKS(mol, xc=xc).density_fit(auxbasis=df_aux)
        mf_reuse.grids.level = 3
        mf_reuse.conv_tol = 1e-8
        mf_reuse.verbose = 0
        mf_reuse.with_df.build()

        rec_pbe = reconstruct_rsh_dm0(
            mol, aux_jfit, proj["c_tot"], c_spin=proj["c_spin"], dm_proj=None, k_from_sl=False,
            sl_xc="PBE", xc=xc, dm_sad=dm_sad, is_uks=True, grid_level=1, mf=mf_reuse, coarse_grids=coarse_grids,
        )
        pbe_e0 = float((mf_reuse.energy_tot(dm=rec_pbe["dm0"]) - e_gt) * HA_TO_KCAL)
        ora_pbe = run_stabilized_scf(
            mol, xc=xc, is_uks=True, dm0=rec_pbe["dm0"], check_rks_to_uks=False, max_stab_cycles=0,
            with_df=True, df_auxbasis=df_aux, grid_level=3, max_cycle=120, conv_tol=1e-8,
        )
        rec_kpbe = reconstruct_rsh_dm0(
            mol, aux_jfit, proj["c_tot"], c_spin=proj["c_spin"], dm_proj=None, k_from_sl=True,
            sl_xc="PBE", xc=xc, dm_sad=dm_sad, is_uks=True, grid_level=1, mf=mf_reuse, coarse_grids=coarse_grids,
        )
        kpbe_e0 = float((mf_reuse.energy_tot(dm=rec_kpbe["dm0"]) - e_gt) * HA_TO_KCAL)
        ora_kpbe = run_stabilized_scf(
            mol, xc=xc, is_uks=True, dm0=rec_kpbe["dm0"], check_rks_to_uks=False, max_stab_cycles=0,
            with_df=True, df_auxbasis=df_aux, grid_level=3, max_cycle=120, conv_tol=1e-8,
        )
        rec_hyb = reconstruct_rsh_dm0(
            mol, aux_jfit, proj["c_tot"], c_spin=proj["c_spin"], dm_proj=dm_gt, k_from_sl=False,
            sl_xc="PBE", xc=xc, dm_sad=dm_sad, is_uks=True, grid_level=1, mf=mf_reuse, coarse_grids=coarse_grids,
        )
        hyb_e0 = float((mf_reuse.energy_tot(dm=rec_hyb["dm0"]) - e_gt) * HA_TO_KCAL)
        ora_hyb = run_stabilized_scf(
            mol, xc=xc, is_uks=True, dm0=rec_hyb["dm0"], check_rks_to_uks=False, max_stab_cycles=0,
            with_df=True, df_auxbasis=df_aux, grid_level=3, max_cycle=120, conv_tol=1e-8,
        )
        out.append({
            "sample_id": sid,
            "natoms": int(mol.natm),
            "nao": int(mol.nao),
            "naux_jfit": int(aux_jfit.nao),
            "charge": int(sample.charge),
            "spin": int(sample.spin),
            "baseline_cycles": int(base["init_cycles"]),
            "e_gt": e_gt,
            "s2_gt": s2_gt,
            "rigid_rot_de_ha": rot_de_ha,
            "jfit_pbe_lvl1_cycles": int(ora_pbe["init_cycles"]),
            "jfit_pbe_lvl1_hit_gs": bool(ora_pbe["init_converged"] and abs(ora_pbe["e_init"] - e_gt) < 1e-5 and abs(ora_pbe["init_s2"] - s2_gt) < 0.05),
            "jfit_pbe_lvl1_eric": float((ora_pbe["init_cycles"] + 1) / max(1, base["init_cycles"])),
            "jfit_pbe_lvl1_e0_err_kcal": pbe_e0,
            "jfit_pbe_lvl1_recon_s": float(rec_pbe["timings"]["total_s"]),
            "rsh_kpbe_g1_cycles": int(ora_kpbe["init_cycles"]),
            "rsh_kpbe_g1_hit_gs": bool(ora_kpbe["init_converged"] and abs(ora_kpbe["e_init"] - e_gt) < 1e-5 and abs(ora_kpbe["init_s2"] - s2_gt) < 0.05),
            "rsh_kpbe_g1_eric": float((ora_kpbe["init_cycles"] + 1) / max(1, base["init_cycles"])),
            "rsh_kpbe_g1_e0_err_kcal": kpbe_e0,
            "rsh_kpbe_g1_recon_s": float(rec_kpbe["timings"]["total_s"]),
            "rsh_dgt_lvl1_cycles": int(ora_hyb["init_cycles"]),
            "rsh_dgt_lvl1_hit_gs": bool(ora_hyb["init_converged"] and abs(ora_hyb["e_init"] - e_gt) < 1e-5 and abs(ora_hyb["init_s2"] - s2_gt) < 0.05),
            "rsh_dgt_lvl1_eric": float((ora_hyb["init_cycles"] + 1) / max(1, base["init_cycles"])),
            "rsh_dgt_lvl1_e0_err_kcal": hyb_e0,
            "rsh_dgt_lvl1_recon_s": float(rec_hyb["timings"]["total_s"]),
        })
    return out


def _run_sella_lane_sweep(npz_path: str, xc: str, basis: str, df_aux: str) -> list[dict[str, Any]]:
    """Measure Sella Lane A/B/C behavior (zero-param local Lowdin vs rsh_dproj) across max_disp."""
    from pyscf import dft
    from dft_scf_flow import (
        ElementSADCache,
        build_auxmol,
        dm_to_aux_coeffs,
        project_dual_endpoint_dm,
        reconstruct_rsh_dm0,
        run_stabilized_scf,
    )

    specs = {sp["sid"]: sp for sp in _load_t1x_gate_reactions(npz_path)}
    sad = ElementSADCache(method="atom")
    rng = np.random.default_rng(7)
    steps = [0.002, 0.01, 0.03, 0.05, 0.10, 0.20]
    rows: list[dict[str, Any]] = []

    for sid in (4063, 4439, 7938):
        sp = specs[sid]
        syms = sp["symbols"]
        c_ts = sp["coords_ts"]
        mol_ts = _build_mol(syms, c_ts, basis=basis, charge=0, spin=0)
        base = run_stabilized_scf(
            mol_ts, xc=xc, is_uks=False, check_rks_to_uks=True, max_stab_cycles=5,
            with_df=True, df_auxbasis=df_aux, grid_level=3, max_cycle=100, conv_tol=1e-8, stab_grid_level=1,
        )
        is_uks = bool(base["is_uks_final"])
        dm_gt = np.asarray(base["dm_final"], dtype=np.float64)
        e_gt = float(base["e_final"])
        s2_gt = float(base["s2_final"])
        base_c = int(base["init_cycles"])

        dm_sad = sad.get_dm_sad(mol_ts)
        aux_jfit = build_auxmol(mol_ts, auxbasis="def2-universal-jfit")
        pj = dm_to_aux_coeffs(mol_ts, aux_jfit, dm_gt, dm_sad=dm_sad, metric="coulomb", enforce_conservation=True)
        coarse_grids = dft.gen_grid.Grids(mol_ts)
        coarse_grids.level = 1
        coarse_grids.build()
        mf_ts = (dft.UKS(mol_ts, xc=xc) if is_uks else dft.RKS(mol_ts, xc=xc)).density_fit(auxbasis=df_aux)
        mf_ts.grids.level = 3
        mf_ts.conv_tol = 1e-8
        mf_ts.verbose = 0
        mf_ts.with_df.build()

        unit_dir = rng.normal(size=c_ts.shape)
        unit_dir /= np.max(np.linalg.norm(unit_dir, axis=1))
        prev_dm_anc = dm_gt

        for step in steps:
            c_anc = c_ts + step * unit_dir
            m_anc = _build_mol(syms, c_anc, basis=basis, charge=0, spin=0)
            res_anc = run_stabilized_scf(
                m_anc, xc=xc, is_uks=is_uks, dm0=prev_dm_anc, check_rks_to_uks=False, max_stab_cycles=0,
                with_df=True, df_auxbasis=df_aux, grid_level=3, max_cycle=100, conv_tol=1e-8,
            )
            dm_anc = np.asarray(res_anc["dm_final"], dtype=np.float64)
            ep_s = project_dual_endpoint_dm(mol_ts, m_anc, dm_anc, m_anc, dm_anc, weight_s=0.0, use_local_frames=True)

            r0 = run_stabilized_scf(
                mol_ts, xc=xc, is_uks=is_uks, dm0=ep_s["dm_proj"], check_rks_to_uks=False, max_stab_cycles=0,
                with_df=True, df_auxbasis=df_aux, grid_level=3, max_cycle=100, conv_tol=1e-8,
            )
            hit_r0 = bool(r0["init_converged"] and abs(r0["e_init"] - e_gt) < 1e-5 and (not is_uks or abs(r0["init_s2"] - s2_gt) < 0.05))
            e0_r0 = float((mf_ts.energy_tot(dm=ep_s["dm_proj"]) - e_gt) * HA_TO_KCAL)

            rec_s = reconstruct_rsh_dm0(
                mol_ts, aux_jfit, pj["c_tot"], c_spin=pj["c_spin"], dm_proj=ep_s["dm_proj"], k_from_sl=False,
                sl_xc="PBE", xc=xc, dm_sad=dm_sad, is_uks=is_uks, grid_level=1, bs_mode="hybrid_proj",
                mf=mf_ts, coarse_grids=coarse_grids,
            )
            rh = run_stabilized_scf(
                mol_ts, xc=xc, is_uks=is_uks, dm0=rec_s["dm0"], check_rks_to_uks=False, max_stab_cycles=0,
                with_df=True, df_auxbasis=df_aux, grid_level=3, max_cycle=100, conv_tol=1e-8,
            )
            hit_rh = bool(rh["init_converged"] and abs(rh["e_init"] - e_gt) < 1e-5 and (not is_uks or abs(rh["init_s2"] - s2_gt) < 0.05))
            e0_rh = float((mf_ts.energy_tot(dm=rec_s["dm0"]) - e_gt) * HA_TO_KCAL)

            rows.append({
                "sid": int(sid),
                "is_uks": is_uks,
                "max_disp_ang": float(step),
                "base_cycles": base_c,
                "dm_proj_frob_err": float(np.linalg.norm(ep_s["dm_proj"] - dm_gt)),
                "dproj0_cycles": int(r0["init_cycles"]),
                "dproj0_eric": float(r0["init_cycles"] / max(1, base_c)),
                "dproj0_e0_err_kcal": e0_r0,
                "dproj0_s2": float(r0["init_s2"]),
                "dproj0_hit_gs": hit_r0,
                "rsh_dproj_cycles": int(rh["init_cycles"]),
                "rsh_dproj_eric": float((rh["init_cycles"] + 1) / max(1, base_c)),
                "rsh_dproj_e0_err_kcal": e0_rh,
                "rsh_dproj_s2": float(rh["init_s2"]),
                "rsh_dproj_hit_gs": hit_rh,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0.5 CPU Gate benchmark on 20 T1x TS + 4 ROST61 3d metals")
    ap.add_argument("--npz", default="data/t1x_test_endpoints.npz")
    ap.add_argument("--rost-dir", default="data/ROST61/rost61")
    ap.add_argument("--out-jsonl", default="logs/phase05_gate_t1x_20.jsonl")
    ap.add_argument("--out-summary", default="logs/phase05_gate_summary.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=2)
    ap.add_argument("--openblas-threads", type=int, default=1)
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    ap.add_argument("--basis", default="def2-SVP")
    ap.add_argument("--df-auxbasis", default="def2-universal-jkfit")
    ap.add_argument("--grid-level", type=int, default=3)
    ap.add_argument("--max-cycle", type=int, default=100)
    args = ap.parse_args()

    total_threads = args.workers * args.omp_threads
    if total_threads > 8:
        raise SystemExit(f"Concurrency {args.workers}x{args.omp_threads}={total_threads} exceeds 8-core CPU limit")

    _set_worker_threads(args.omp_threads, args.openblas_threads)
    t_all = time.perf_counter()

    specs = _load_t1x_gate_reactions(args.npz)
    cfg = {
        "xc": args.xc,
        "basis": args.basis,
        "df_auxbasis": args.df_auxbasis,
        "grid_level": args.grid_level,
        "max_cycle": args.max_cycle,
        "omp_threads": args.omp_threads,
        "openblas_threads": args.openblas_threads,
    }
    print(f"Phase 0.5 Gate: {len(specs)} T1x reactions, {args.workers}w x {args.omp_threads}t = {total_threads} threads", flush=True)

    ctx = mp.get_context("spawn")
    records: list[dict[str, Any]] = []
    with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for rec in pool.imap_unordered(_run_one_t1x, list(enumerate(specs)), chunksize=1):
            records.append(rec)
            b = rec["methods"]["baseline_minao"]
            z = rec["methods"]["zero_param_dproj"]
            g = rec["methods"]["jfit_pbe_lvl1"]
            kp = rec["methods"]["rsh_kpbe_g1"]
            h = rec["methods"]["rsh_dproj_hybrid"]
            print(
                f"[{len(records):2d}/{len(specs)}] {rec['sample_id']:<12s} nat={rec['natoms']:2d} uks={int(rec['is_uks_gt'])} "
                f"base={b['cycles']:2d}(gs={int(b['hit_true_gs'])}) "
                f"dproj0={z['cycles']:2d}(gs={int(z['hit_true_gs'])}) "
                f"pbe1={g['cycles']:2d}(eric={g['eric']:.2f},e0={g['e0_err_kcal']:+.1f},gs={int(g['hit_true_gs'])}) "
                f"kpbe={kp['cycles']:2d}(eric={kp['eric']:.2f},e0={kp['e0_err_kcal']:+.1f},gs={int(kp['hit_true_gs'])}) "
                f"hyb={h['cycles']:2d}(eric={h['eric']:.2f},gs={int(h['hit_true_gs'])})",
                flush=True,
            )

    records.sort(key=lambda r: r["index"])
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    t1x_summary = _aggregate_t1x(records)

    print("\nRunning 4 ROST61 3d-metal checks...", flush=True)
    _set_worker_threads(min(8, total_threads), args.openblas_threads)
    metals = _run_rost61_metals(args.rost_dir, xc=args.xc, basis=args.basis, df_aux=args.df_auxbasis)
    for m in metals:
        print(
            f"  {m['sample_id']:<12s} nat={m['natoms']:2d} nao={m['nao']:3d} "
            f"rot_dE={m['rigid_rot_de_ha']:.2e} base={m['baseline_cycles']:2d} "
            f"pbe1={m['jfit_pbe_lvl1_cycles']:2d}(eric={m['jfit_pbe_lvl1_eric']:.2f},e0={m['jfit_pbe_lvl1_e0_err_kcal']:+.1f},gs={int(m['jfit_pbe_lvl1_hit_gs'])}) "
            f"kpbe={m['rsh_kpbe_g1_cycles']:2d}(eric={m['rsh_kpbe_g1_eric']:.2f},e0={m['rsh_kpbe_g1_e0_err_kcal']:+.1f},gs={int(m['rsh_kpbe_g1_hit_gs'])}) "
            f"dgt={m['rsh_dgt_lvl1_cycles']:2d}(eric={m['rsh_dgt_lvl1_eric']:.2f})",
            flush=True,
        )

    print("\nRunning Sella Lane A/B/C sweep (4063, 4439, 7938)...", flush=True)
    sella_sweep = _run_sella_lane_sweep(args.npz, xc=args.xc, basis=args.basis, df_aux=args.df_auxbasis)
    for sr in sella_sweep:
        print(
            f"  sid={sr['sid']:4d} uks={int(sr['is_uks'])} disp={sr['max_disp_ang']:.3f}A | "
            f"dproj0={sr['dproj0_cycles']:2d}/{sr['base_cycles']} (ERIC={sr['dproj0_eric']:.2f}, s2={sr['dproj0_s2']:.3f}, gs={int(sr['dproj0_hit_gs'])}) | "
            f"rsh_dproj={sr['rsh_dproj_cycles']:2d}/{sr['base_cycles']} (ERIC={sr['rsh_dproj_eric']:.2f}, s2={sr['rsh_dproj_s2']:.3f}, gs={int(sr['rsh_dproj_hit_gs'])})",
            flush=True,
        )

    summary_payload = {
        "config": {
            "xc": args.xc,
            "basis": args.basis,
            "df_auxbasis": args.df_auxbasis,
            "auxbasis_proj": "def2-universal-jfit",
            "scf_grid_level": args.grid_level,
            "recon_grid_level": 1,
            "workers": args.workers,
            "omp_threads": args.omp_threads,
            "wall_s": time.perf_counter() - t_all,
        },
        "t1x": t1x_summary,
        "rost61_metals": metals,
        "sella_lane_sweep": sella_sweep,
    }
    out_sum = Path(args.out_summary)
    with open(out_sum, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n=== T1x Phase 0.5 Summary (ALL_20) ===", flush=True)
    for m in METHOD_ORDER:
        st = t1x_summary["ALL_20"]["methods"][m]
        if m == "baseline_minao":
            print(f"  {m:<20s}: conv={st['conv_rate']:.2f} gs={st['gs_recovery_rate']:.2f} mean_cyc={st['mean_cycles']:.2f} med_|e0|={st['median_abs_e0_err_kcal']:.1f}kcal")
        else:
            print(
                f"  {m:<20s}: gs={st['gs_count']:2d}/20 ({st['gs_recovery_rate']:.2f}) "
                f"mean_RIC={st['mean_ric']:.3f} mean_ERIC={st['mean_eric']:.3f} "
                f"med_ERIC={st['median_eric']:.3f} med_|e0|={st['median_abs_e0_err_kcal']:.2f}kcal recon={st['mean_recon_s']:.3f}s"
            )


if __name__ == "__main__":
    main()
