#!/usr/bin/env python
"""Phase 2 Real PySCF SCF Evaluation of V1/V2 JFitEquivariantNet Predictions on Held-Out Gate T1x TSs.

Evaluates cycle-0 energy error, true ground-state hit rate, cycles, honest 2-Fock ERIC,
SAP baseline comparison, and multi-branch variational diradical BS rescue against minao and SAP.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics as st
import time
from pathlib import Path
from typing import Any

import numpy as np

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUX = "def2-universal-jkfit"
AUXBASIS = "def2-universal-jfit"
HA_TO_KCAL = 627.509474

GATE_SIDS = [
    4439, 1155, 4120, 249, 4517, 9246, 2554, 1093, 1285, 4105,
    1062, 1790, 8548, 5969, 7953, 4063, 7938, 7060, 8885, 8831,
]
DIRADICAL_SIDS = {7938, 7060, 8885, 8831}

_CFG: dict[str, Any] = {}


def _init_worker(cfg: dict[str, Any]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(cfg["omp_threads"])
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYSCF_MAX_MEMORY"] = "4000"
    global _CFG
    _CFG = cfg


def _dedup_spin_branches(branches: np.ndarray, cos_thresh: float = 0.90, max_branches: int = 3) -> list[np.ndarray]:
    """Keep up to max_branches directions distinct up to Z_2 sign flip."""
    kept: list[np.ndarray] = []
    for br in np.asarray(branches, dtype=np.float64):
        n_b = float(np.linalg.norm(br))
        if n_b < 1e-8:
            continue
        is_dup = False
        for k in kept:
            cos = abs(float(np.dot(br, k))) / max(1e-12, n_b * float(np.linalg.norm(k)))
            if cos >= cos_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(br)
        if len(kept) >= max_branches:
            break
    if not kept and len(branches) > 0:
        kept.append(np.asarray(branches[0], dtype=np.float64))
    return kept


def _homo_lumo_mix_dm_np(mo_c: np.ndarray, nelec_tot: int, nao: int) -> np.ndarray:
    """Build 45-degree HOMO-LUMO broken-symmetry UKS density matrix on CPU."""
    nocc = int(nelec_tot) // 2
    if 0 < nocc < int(mo_c.shape[1]):
        c_occ = mo_c[:, :nocc]
        c_a = c_occ.copy()
        c_b = c_occ.copy()
        homo = mo_c[:, nocc - 1]
        lumo = mo_c[:, nocc]
        inv_s2 = 1.0 / np.sqrt(2.0)
        c_a[:, nocc - 1] = inv_s2 * (homo + lumo)
        c_b[:, nocc - 1] = inv_s2 * (homo - lumo)
        dm_a = c_a @ c_a.T
        dm_b = c_b @ c_b.T
    elif nocc > 0:
        c_occ = mo_c[:, :nocc]
        dm_a = c_occ @ c_occ.T
        dm_b = dm_a.copy()
    else:
        dm_a = np.zeros((nao, nao), dtype=np.float64)
        dm_b = dm_a.copy()
    return np.stack([dm_a, dm_b], axis=0)


def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
    from pyscf import dft, gto
    from dft_scf_flow import ElementSADCache, build_auxmol, reconstruct_rsh_dm0, run_stabilized_scf

    t_wall_all = time.perf_counter()
    mol = gto.M(
        atom=list(zip(task["symbols"], task["coords"].tolist())),
        basis=BASIS,
        charge=0,
        spin=0,
        unit="Angstrom",
        verbose=0,
    )
    aux_jfit = build_auxmol(mol, auxbasis=AUXBASIS)
    sad = ElementSADCache(method="atom")
    dm_sad = sad.get_dm_sad(mol)

    # 1. Exact GT reference via stability protocol
    gt = run_stabilized_scf(
        mol, xc=XC, is_uks=False, dm0=None, check_rks_to_uks=True,
        max_stab_cycles=3, with_df=True, df_auxbasis=DF_AUX,
        grid_level=3, max_cycle=100, conv_tol=1e-8, stab_grid_level=1,
    )
    e_gt = float(gt["e_final"])
    s2_gt = float(gt["s2_final"])
    is_uks_gt = bool(gt["is_uks_final"])
    base_wall_s = float(gt["wall_s"])

    mf_ref = (dft.UKS(mol, xc=XC) if is_uks_gt else dft.RKS(mol, xc=XC)).density_fit(auxbasis=DF_AUX)
    mf_ref.grids.level = 3
    mf_ref.conv_tol = 1e-8
    mf_ref.max_cycle = 100
    mf_ref.verbose = 0
    mf_ref.with_df.build()

    coarse_grids = dft.gen_grid.Grids(mol)
    coarse_grids.level = 1
    coarse_grids.build()

    dm_minao_0 = np.asarray(mf_ref.init_guess_by_minao(mol), dtype=np.float64)
    if is_uks_gt and dm_minao_0.ndim == 2:
        dm_minao_0 = np.stack([0.5 * dm_minao_0, 0.5 * dm_minao_0], axis=0)
    base_e0_kcal = float((mf_ref.energy_tot(dm=dm_minao_0) - e_gt) * HA_TO_KCAL)

    # 1b. Honest standalone MINAO pure SCF wall time (reusing mf_ref.with_df, no stability())
    t_minao0 = time.perf_counter()
    mf_minao_pure = (dft.UKS(mol, xc=XC) if is_uks_gt else dft.RKS(mol, xc=XC)).density_fit(auxbasis=DF_AUX)
    mf_minao_pure.grids.level = 3
    mf_minao_pure.conv_tol = 1e-8
    mf_minao_pure.max_cycle = 100
    mf_minao_pure.verbose = 0
    mf_minao_pure.with_df = mf_ref.with_df
    mf_minao_pure.kernel(dm_minao_0)
    minao_pure_scf_wall_s = time.perf_counter() - t_minao0
    minao_pure_cycles = int(mf_minao_pure.cycles)

    # 2. SAP strong initial guess baseline
    t_sap0 = time.perf_counter()
    mf_sap = (dft.UKS(mol, xc=XC) if is_uks_gt else dft.RKS(mol, xc=XC)).density_fit(auxbasis=DF_AUX)
    mf_sap.grids.level = 3
    mf_sap.conv_tol = 1e-8
    mf_sap.max_cycle = 100
    mf_sap.verbose = 0
    mf_sap.with_df = mf_ref.with_df
    dm_sap_0 = np.asarray(mf_sap.get_init_guess(mol, key="sap"), dtype=np.float64)
    sap_e0_kcal = float((mf_sap.energy_tot(dm=dm_sap_0) - e_gt) * HA_TO_KCAL)
    e_sap = float(mf_sap.kernel(dm_sap_0))
    sap_wall_s = time.perf_counter() - t_sap0
    sap_cyc = int(mf_sap.cycles)
    sap_s2 = float(mf_sap.spin_square()[0]) if is_uks_gt else 0.0
    sap_hit_gs = bool(
        mf_sap.converged
        and abs(e_sap - e_gt) < 1e-5
        and (not is_uks_gt or abs(sap_s2 - s2_gt) < 0.05)
    )

    # 2b. Fair UKS HOMO-LUMO guess=mix baselines (minao+1F eig vs converged RKS + mix)
    mf_tmp_r = dft.RKS(mol, xc=XC).density_fit(auxbasis=DF_AUX)
    mf_tmp_r.grids.level = 3
    mf_tmp_r.conv_tol = 1e-8
    mf_tmp_r.max_cycle = 100
    mf_tmp_r.verbose = 0
    mf_tmp_r.with_df = mf_ref.with_df
    dm_minao_rks = np.asarray(mf_tmp_r.init_guess_by_minao(mol), dtype=np.float64)

    t_mm0 = time.perf_counter()
    fock_m = mf_tmp_r.get_fock(dm=dm_minao_rks)
    s_m = mf_tmp_r.get_ovlp()
    _, mo_m = mf_tmp_r.eig(fock_m, s_m)
    dm_mix_m = _homo_lumo_mix_dm_np(np.asarray(mo_m, dtype=np.float64), int(mol.nelectron), int(mol.nao))
    mf_um = dft.UKS(mol, xc=XC).density_fit(auxbasis=DF_AUX)
    mf_um.grids.level = 3
    mf_um.conv_tol = 1e-8
    mf_um.max_cycle = 100
    mf_um.verbose = 0
    mf_um.with_df = mf_ref.with_df
    e_um = float(mf_um.kernel(dm_mix_m))
    uks_mix_minao_wall_s = time.perf_counter() - t_mm0
    uks_mix_minao_cycles = int(mf_um.cycles)
    uks_mix_minao_total_fock = int(mf_um.cycles) + 1
    uks_mix_minao_s2 = float(mf_um.spin_square()[0])
    uks_mix_minao_beat_gt = bool(mf_um.converged and e_um < e_gt - 1e-5)
    uks_mix_minao_hit_gs = bool(
        mf_um.converged
        and (
            uks_mix_minao_beat_gt
            or (abs(e_um - e_gt) < 1e-5 and (not is_uks_gt or abs(uks_mix_minao_s2 - s2_gt) < 0.05))
        )
    )

    t_mr0 = time.perf_counter()
    mf_tmp_r.kernel(dm_minao_rks)
    rks_pre_cyc = int(mf_tmp_r.cycles)
    dm_mix_r = _homo_lumo_mix_dm_np(np.asarray(mf_tmp_r.mo_coeff, dtype=np.float64), int(mol.nelectron), int(mol.nao))
    mf_ur = dft.UKS(mol, xc=XC).density_fit(auxbasis=DF_AUX)
    mf_ur.grids.level = 3
    mf_ur.conv_tol = 1e-8
    mf_ur.max_cycle = 100
    mf_ur.verbose = 0
    mf_ur.with_df = mf_ref.with_df
    e_ur = float(mf_ur.kernel(dm_mix_r))
    uks_mix_rks_wall_s = time.perf_counter() - t_mr0
    uks_mix_rks_cycles = int(mf_ur.cycles)
    uks_mix_rks_total_fock = rks_pre_cyc + int(mf_ur.cycles)
    uks_mix_rks_s2 = float(mf_ur.spin_square()[0])
    uks_mix_rks_beat_gt = bool(mf_ur.converged and e_ur < e_gt - 1e-5)
    uks_mix_rks_hit_gs = bool(
        mf_ur.converged
        and (
            uks_mix_rks_beat_gt
            or (abs(e_ur - e_gt) < 1e-5 and (not is_uks_gt or abs(uks_mix_rks_s2 - s2_gt) < 0.05))
        )
    )

    # 3. Neural Prediction -> Single RKS or Multi-Branch Variational Funnel -> SCF
    c_tot = np.asarray(task["c_tot"], dtype=np.float64)
    c_spin = np.asarray(task["c_spin"], dtype=np.float64)
    has_flow_branches = task.get("c_spin_branches") is not None
    c_spin_branches = (
        np.asarray(task["c_spin_branches"], dtype=np.float64)
        if has_flow_branches
        else c_spin[None, :]
    )
    dirad_prob = float(task["dirad_prob"])
    c_spin_norm = float(np.linalg.norm(c_spin))
    # Decoupled V2 flow emits conditional c_spin even on closed-shell mols -> route by dirad_prob only;
    # keep c_spin_norm fallback only for deterministic V1 models (without c_spin_branches).
    pred_wants_uks = bool(
        (dirad_prob >= float(_CFG["uks_prob_thresh"]))
        or ((not has_flow_branches) and (c_spin_norm > float(_CFG["uks_spin_norm_thresh"])))
    )

    t_pred0 = time.perf_counter()
    selected_mode = "closed_direct"
    funnel_candidates_eval = 1
    recon_s = 0.0

    if not pred_wants_uks:
        mf_pred = dft.RKS(mol, xc=XC).density_fit(auxbasis=DF_AUX)
        mf_pred.grids.level = 3
        mf_pred.conv_tol = 1e-8
        mf_pred.max_cycle = 100
        mf_pred.verbose = 0
        mf_pred.with_df = mf_ref.with_df
        use_rsh_kpbe = (_CFG.get("closed_recon", "rsh_kpbe") == "rsh_kpbe")
        rec = reconstruct_rsh_dm0(
            mol, aux_jfit, c_tot, c_spin=None,
            dm_proj=None, k_from_sl=use_rsh_kpbe, sl_xc="PBE", xc=XC,
            dm_sad=dm_sad, is_uks=False, grid_level=1,
            mf=mf_pred, coarse_grids=coarse_grids,
        )
        recon_s = float(rec["timings"]["total_s"])
        dm0 = np.asarray(rec["dm0"], dtype=np.float64)
        e0_err_kcal = float((mf_pred.energy_tot(dm=dm0) - e_gt) * HA_TO_KCAL)
        pred_is_uks = False
        extra_fock_recon = 2 if use_rsh_kpbe else 1
        funnel_extra_focks = 0
        chosen_cspin_norm = 0.0
    else:
        # Variational funnel comparing closed-shell RKS candidate against deduplicated BS branches
        mf_rks_cand = dft.RKS(mol, xc=XC).density_fit(auxbasis=DF_AUX)
        mf_rks_cand.grids.level = 3
        mf_rks_cand.conv_tol = 1e-8
        mf_rks_cand.max_cycle = 100
        mf_rks_cand.verbose = 0
        mf_rks_cand.with_df = mf_ref.with_df
        rec_c = reconstruct_rsh_dm0(
            mol, aux_jfit, c_tot, c_spin=None,
            dm_proj=None, k_from_sl=True, sl_xc="PBE", xc=XC,
            dm_sad=dm_sad, is_uks=False, grid_level=1,
            mf=mf_rks_cand, coarse_grids=coarse_grids,
        )
        recon_s += float(rec_c["timings"]["total_s"])
        dm0_closed = np.asarray(rec_c["dm0"], dtype=np.float64)
        e_closed_ha = float(mf_rks_cand.energy_tot(dm=dm0_closed))

        mf_uks_cand = dft.UKS(mol, xc=XC).density_fit(auxbasis=DF_AUX)
        mf_uks_cand.grids.level = 3
        mf_uks_cand.conv_tol = 1e-8
        mf_uks_cand.max_cycle = 100
        mf_uks_cand.verbose = 0
        mf_uks_cand.with_df = mf_ref.with_df

        uniq_branches = _dedup_spin_branches(
            c_spin_branches, cos_thresh=0.90, max_branches=int(_CFG["max_branches"])
        )
        best_e_ha = e_closed_ha
        best_dm0 = dm0_closed
        pred_is_uks = False
        selected_mode = "closed_funnel"
        chosen_cspin_norm = 0.0

        for bi, br in enumerate(uniq_branches):
            rec_b = reconstruct_rsh_dm0(
                mol, aux_jfit, c_tot, c_spin=br,
                dm_proj=None, k_from_sl=True, sl_xc="PBE", xc=XC,
                dm_sad=dm_sad, is_uks=True, grid_level=1,
                mf=mf_uks_cand, coarse_grids=coarse_grids,
            )
            recon_s += float(rec_b["timings"]["total_s"])
            dm_b = np.asarray(rec_b["dm0"], dtype=np.float64)
            e_b_ha = float(mf_uks_cand.energy_tot(dm=dm_b))
            if e_b_ha < best_e_ha:
                best_e_ha = e_b_ha
                best_dm0 = dm_b
                pred_is_uks = True
                selected_mode = f"uks_bs_branch_{bi}"
                chosen_cspin_norm = float(np.linalg.norm(br))

        funnel_candidates_eval = 1 + len(uniq_branches)
        extra_fock_recon = 2
        # Honest accounting: each candidate did 2-Fock recon + 1 variational grid energy evaluation
        funnel_extra_focks = 2 * len(uniq_branches) + funnel_candidates_eval
        mf_pred = mf_uks_cand if pred_is_uks else mf_rks_cand
        dm0 = best_dm0
        e0_err_kcal = float((best_e_ha - e_gt) * HA_TO_KCAL)

    damp_cycles = 0
    dm_scf_start = dm0
    if _CFG.get("bs_damp_init", True) and pred_is_uks:
        mf_damp = dft.UKS(mol, xc=XC).density_fit(auxbasis=DF_AUX)
        mf_damp.grids.level = 3
        mf_damp.conv_tol = 1e-8
        mf_damp.max_cycle = 4
        mf_damp.damp = 0.25
        mf_damp.level_shift = 0.15
        mf_damp.verbose = 0
        mf_damp.with_df = mf_ref.with_df
        mf_damp.kernel(dm0)
        damp_cycles = int(mf_damp.cycles)
        dm_scf_start = np.asarray(mf_damp.make_rdm1(), dtype=np.float64)

    e_pred = float(mf_pred.kernel(dm_scf_start))
    pred_wall_s = time.perf_counter() - t_pred0
    cyc_pred = damp_cycles + int(mf_pred.cycles)
    conv_pred = bool(mf_pred.converged)
    s2_pred = float(mf_pred.spin_square()[0]) if pred_is_uks else 0.0
    pred_beat_gt = bool(conv_pred and e_pred < e_gt - 1e-5)
    hit_gs = bool(
        conv_pred
        and (
            pred_beat_gt
            or (abs(e_pred - e_gt) < 1e-5 and (not is_uks_gt or abs(s2_pred - s2_gt) < 0.05))
        )
    )

    total_fock_honest = int(cyc_pred + extra_fock_recon + funnel_extra_focks)
    eric_1fock = float((cyc_pred + 1) / max(1, int(gt["init_cycles"])))
    eric_2fock = float(total_fock_honest / max(1, int(gt["init_cycles"])))
    eric_tot = float(total_fock_honest / max(1, int(gt["total_cycles"])))
    eric_vs_sap = float(total_fock_honest / max(1, sap_cyc))
    rtr_pure_scf = float(pred_wall_s / max(1e-6, minao_pure_scf_wall_s))
    rtr_blind_workflow = float(pred_wall_s / max(1e-6, base_wall_s))
    rtr_wall = rtr_blind_workflow

    return {
        "sample_id": task["sample_id"],
        "sid": int(task["sid"]),
        "closed_recon": _CFG.get("closed_recon", "rsh_kpbe"),
        "is_diradical_gt": bool(is_uks_gt),
        "pred_wants_uks": pred_wants_uks,
        "selected_mode": selected_mode,
        "funnel_candidates_eval": funnel_candidates_eval,
        "dirad_prob": dirad_prob,
        "c_spin_norm": c_spin_norm,
        "chosen_cspin_norm": chosen_cspin_norm,
        "base_init_cycles": int(gt["init_cycles"]),
        "base_total_cycles": int(gt["total_cycles"]),
        "base_e0_err_kcal": base_e0_kcal,
        "base_hit_gs": bool(not gt["switched_to_uks"]),
        "base_wall_s": base_wall_s,
        "minao_pure_cycles": minao_pure_cycles,
        "minao_pure_scf_wall_s": minao_pure_scf_wall_s,
        "uks_mix_minao_cycles": uks_mix_minao_cycles,
        "uks_mix_minao_total_fock": uks_mix_minao_total_fock,
        "uks_mix_minao_wall_s": uks_mix_minao_wall_s,
        "uks_mix_minao_s2": uks_mix_minao_s2,
        "uks_mix_minao_e": e_um,
        "uks_mix_minao_hit_gs": uks_mix_minao_hit_gs,
        "uks_mix_minao_beat_gt": uks_mix_minao_beat_gt,
        "uks_mix_rks_cycles": uks_mix_rks_cycles,
        "uks_mix_rks_total_fock": uks_mix_rks_total_fock,
        "uks_mix_rks_wall_s": uks_mix_rks_wall_s,
        "uks_mix_rks_s2": uks_mix_rks_s2,
        "uks_mix_rks_e": e_ur,
        "uks_mix_rks_hit_gs": uks_mix_rks_hit_gs,
        "uks_mix_rks_beat_gt": uks_mix_rks_beat_gt,
        "sap_cycles": sap_cyc,
        "sap_e0_err_kcal": sap_e0_kcal,
        "sap_s2": sap_s2,
        "sap_hit_gs": sap_hit_gs,
        "sap_wall_s": sap_wall_s,
        "pred_damp_cycles": damp_cycles,
        "pred_cycles": cyc_pred,
        "extra_fock_recon": extra_fock_recon,
        "funnel_extra_focks": funnel_extra_focks,
        "total_fock_honest": total_fock_honest,
        "pred_converged": conv_pred,
        "pred_e0_err_kcal": e0_err_kcal,
        "pred_e": e_pred,
        "e_gt": e_gt,
        "pred_s2": s2_pred,
        "gt_s2": s2_gt,
        "pred_hit_gs": hit_gs,
        "pred_beat_gt": pred_beat_gt,
        "pred_eric": eric_1fock,
        "pred_eric_2fock_honest": eric_2fock,
        "pred_eric_vs_total": eric_tot,
        "pred_eric_vs_sap": eric_vs_sap,
        "rtr_pure_scf": rtr_pure_scf,
        "rtr_blind_workflow": rtr_blind_workflow,
        "rtr_wall": rtr_wall,
        "recon_s": recon_s,
        "pred_wall_s": pred_wall_s,
        "wall_s": time.perf_counter() - t_wall_all,
    }


def _select_target_sids(subset: str, test_records_path: str) -> list[int]:
    if subset == "gate20":
        return list(GATE_SIDS)
    if subset in ("gate100", "all"):
        dirad_sids: list[int] = []
        closed_sids: list[int] = []
        seen: set[int] = set()
        with open(test_records_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("error") or not r.get("converged"):
                    continue
                sv = int(r["sid"])
                if sv in seen:
                    continue
                seen.add(sv)
                if r.get("is_diradical"):
                    dirad_sids.append(sv)
                else:
                    closed_sids.append(sv)
        if subset == "all":
            return sorted(seen)
        dirad_sids = sorted(dirad_sids)
        closed_set = set(closed_sids)
        gate_closed = [s for s in GATE_SIDS if s in closed_set]
        rem_closed = sorted(s for s in closed_sids if s not in set(gate_closed))
        n_need = max(0, 100 - len(dirad_sids) - len(gate_closed))
        if n_need > 0 and rem_closed:
            pos = np.linspace(0, len(rem_closed) - 1, min(n_need, len(rem_closed)), dtype=int)
            picked = [rem_closed[int(i)] for i in pos]
        else:
            picked = []
        return gate_closed + picked + dirad_sids
    raise ValueError(f"Unsupported subset: {subset!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Real PySCF SCF benchmark of neural JFit predictions")
    ap.add_argument("--pred-npz", required=True)
    ap.add_argument("--endpoints-npz", default="work/data/t1x_test_endpoints.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", choices=["gate20", "gate100", "all"], default="gate20")
    ap.add_argument("--test-records", default="work/data/t1x_uks_cpu_jfit/records.jsonl")
    ap.add_argument("--closed-recon", choices=["rsh_kpbe", "pure_pbe"], default="rsh_kpbe")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=2)
    ap.add_argument("--uks-prob-thresh", type=float, default=0.30)
    ap.add_argument("--uks-spin-norm-thresh", type=float, default=0.10)
    ap.add_argument("--max-branches", type=int, default=3)
    ap.add_argument("--bs-damp-init", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    target_sids = _select_target_sids(args.subset, args.test_records)
    target_set = set(target_sids)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    done_sids: set[int] = set()
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not rec.get("error"):
                rows.append(rec)
                done_sids.add(int(rec["sid"]))
    elif not args.resume and out_path.exists():
        out_path.unlink()

    preds = np.load(args.pred_npz, allow_pickle=False)
    tasks = []
    with np.load(args.endpoints_npz, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        offs = z["atom_offset"]
        syms = z["symbols"]
        coords = z["coords"]
        by_sid = {}
        for i in range(len(sids)):
            sv = int(sids[i])
            if sv in target_set and str(roles[i]) == "TS":
                i0, i1 = int(offs[i]), int(offs[i + 1])
                sample_id = f"T1x_sid{sv}_TS"
                br_key = f"{sample_id}::c_spin_branches"
                by_sid[sv] = {
                    "sample_id": sample_id,
                    "sid": sv,
                    "symbols": [str(s) for s in syms[i0:i1]],
                    "coords": np.asarray(coords[i0:i1], dtype=np.float64),
                    "c_tot": preds[f"{sample_id}::c_tot"],
                    "c_spin": preds[f"{sample_id}::c_spin"],
                    "c_spin_branches": preds[br_key] if br_key in preds.files else None,
                    "dirad_prob": float(preds[f"{sample_id}::dirad_prob"][0]),
                }
        tasks = [by_sid[s] for s in target_sids if s in by_sid and s not in done_sids]

    print(
        f"[eval_gate] subset={args.subset} closed_recon={args.closed_recon} "
        f"target={len(target_sids)} done={len(done_sids)} pending={len(tasks)}",
        flush=True,
    )
    if tasks:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            args.workers,
            initializer=_init_worker,
            initargs=({
                "omp_threads": args.omp_threads,
                "uks_prob_thresh": args.uks_prob_thresh,
                "uks_spin_norm_thresh": args.uks_spin_norm_thresh,
                "max_branches": args.max_branches,
                "closed_recon": args.closed_recon,
                "bs_damp_init": args.bs_damp_init,
            },),
        ) as pool:
            for r in pool.imap(_eval_one, tasks):
                rows.append(r)
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                print(
                    f"{r['sample_id']:<15s} dirad={int(r['is_diradical_gt'])} mode={r['selected_mode']:<15s} "
                    f"p={r['dirad_prob']:.2f} | minao={r['base_init_cycles']:2d}/{r['base_total_cycles']:2d} "
                    f"mix_m={r.get('uks_mix_minao_total_fock', 0):2d} mix_r={r.get('uks_mix_rks_total_fock', 0):2d} "
                    f"sap={r['sap_cycles']:2d} pred={r['pred_cycles']:2d}(+{r['extra_fock_recon']+r['funnel_extra_focks']}) "
                    f"e0={r['pred_e0_err_kcal']:+.1f}kcal ERIC2F={r['pred_eric_2fock_honest']:.2f} "
                    f"RTRp={r.get('rtr_pure_scf', 0):.2f} RTRb={r.get('rtr_blind_workflow', r['rtr_wall']):.2f} "
                    f"hit={int(r['pred_hit_gs'])}(bt={int(bool(r.get('pred_beat_gt')))})",
                    flush=True,
                )

    closed = [r for r in rows if not r["is_diradical_gt"]]
    dirads = [r for r in rows if r["is_diradical_gt"]]
    print(
        f"\nSUMMARY ({len(rows)}): GS_hit={sum(r['pred_hit_gs'] for r in rows)}/{len(rows)} "
        f"(beat_gt={sum(1 for r in rows if r.get('pred_beat_gt'))}, "
        f"base={sum(r['base_hit_gs'] for r in rows)}/{len(rows)}, sap={sum(r['sap_hit_gs'] for r in rows)}/{len(rows)}, "
        f"uks_mix_m={sum(1 for r in rows if r.get('uks_mix_minao_hit_gs'))}/{len(rows)}, "
        f"uks_mix_r={sum(1 for r in rows if r.get('uks_mix_rks_hit_gs'))}/{len(rows)}), "
        f"dirad_hit={sum(r['pred_hit_gs'] for r in dirads)}/{len(dirads)}, "
        f"med|e0|={st.median(abs(r['pred_e0_err_kcal']) for r in rows):.2f} kcal, "
        f"mean_ERIC2F_honest={st.mean(r['pred_eric_2fock_honest'] for r in rows):.3f}, "
        f"mean_RTR_pure={st.mean(r.get('rtr_pure_scf', r['rtr_wall']) for r in rows):.3f}, "
        f"mean_RTR_blind={st.mean(r.get('rtr_blind_workflow', r['rtr_wall']) for r in rows):.3f}",
        flush=True,
    )
    if closed:
        print(
            f"  [CLOSED {len(closed)}] hit={sum(r['pred_hit_gs'] for r in closed)}/{len(closed)} "
            f"med|e0|={st.median(abs(r['pred_e0_err_kcal']) for r in closed):.2f} "
            f"mean_cyc={st.mean(r['pred_cycles'] for r in closed):.2f}/{st.mean(r['base_init_cycles'] for r in closed):.2f} "
            f"mean_ERIC_honest={st.mean(r['pred_eric_2fock_honest'] for r in closed):.3f} "
            f"mean_RTR_pure={st.mean(r.get('rtr_pure_scf', r['rtr_wall']) for r in closed):.3f} "
            f"mean_RTR_blind={st.mean(r.get('rtr_blind_workflow', r['rtr_wall']) for r in closed):.3f} "
            f"uks_mix_m_wall={st.mean(r.get('uks_mix_minao_wall_s', 0) for r in closed):.2f}s",
            flush=True,
        )
    if dirads:
        print(
            f"  [DIRAD {len(dirads)}] hit={sum(r['pred_hit_gs'] for r in dirads)}/{len(dirads)} "
            f"(base={sum(r['base_hit_gs'] for r in dirads)}/{len(dirads)}, sap={sum(r['sap_hit_gs'] for r in dirads)}/{len(dirads)}, "
            f"uks_mix_m={sum(1 for r in dirads if r.get('uks_mix_minao_hit_gs'))}/{len(dirads)}, "
            f"uks_mix_r={sum(1 for r in dirads if r.get('uks_mix_rks_hit_gs'))}/{len(dirads)}) "
            f"med|e0|={st.median(abs(r['pred_e0_err_kcal']) for r in dirads):.2f} "
            f"mean_ERIC_vs_tot={st.mean(r['pred_eric_vs_total'] for r in dirads):.3f} "
            f"mean_RTR_blind={st.mean(r.get('rtr_blind_workflow', r['rtr_wall']) for r in dirads):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
