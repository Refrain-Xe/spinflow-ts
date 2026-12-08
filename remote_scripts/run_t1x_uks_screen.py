#!/usr/bin/env python
"""Phase 1-B: Transition1x stretched-TS wB97X-D/def2-SVP RKS->UKS broken-symmetry
diradical screening with stabilized-UKS coefficient labels (GPU4PySCF end-to-end, A100).

Per-TS-frame pipeline (charge=0, spin=0 dataset caliber; xc string MUST be
"hyb_gga_xc_wb97x_d"):
  1. baseline   : RKS/def2-SVP + DF(def2-universal-jkfit) SCF from the PySCF default
                  minao guess (grids.level=3, conv_tol=1e-8, max_cycle=--max-cycle);
                  e_rks_minao / rks_cycles / s2_rks=0.
  2. seed       : (v4, PRIMARY directed BS-discovery means; FINAL GPU attempt
                  round) from the converged RKS
                  mo_coeff/mo_occ take the HOMO/LUMO frontier (closed-shell frames:
                  alpha-channel occupied frontier, mode "closed_shell_rks"; spin!=0
                  frames fall back to the unconstrained alpha frontier + global
                  LUMO across channels, mode "open_shell_uhf", recorded per frame)
                  and build the directed broken-symmetry densities
                      dm_a = dm_rks + s*(|H><L| + |L><H|),
                      dm_b = dm_rks - s*(|H><L| + |L><H|)
                  for s = SEED_S_VALUES (0.15 / 0.30 / 0.70 / 1.00), one UKS SCF
                  per tier, PLUS the second direction (HOMO-1, LUMO) at the two
                  s >= SEED_SECOND_DIR_S_MIN tiers only -> up to 6 UKS/frame
                  (--seed-max caps the per-frame seed run count, default 6).
                  Every tier records seed_diag measured on the actual cupy arrays
                  BEFORE any SCF: trace_ab = trace(dm_a - dm_b), frobenius_norm =
                  ||s*m_hl||_F, overlap_hl = |<H|L>|, seed_dm0_spin_trace =
                  trace(dm0[0] - dm0[1]). The trace-like quantities are ~0
                  LEGITIMATELY (trace(|H><L| + |L><H|) = 2*Re<H|L> of orthonormal
                  frontier orbitals) - never a bug signal; the ONLY construction-
                  anomaly criterion is frobenius_norm == 0 (silent zero m_hl on
                  the real cupy path - the v4 hunt for the v3 collapse root
                  cause), flagged per tier ("anomaly") and surfaced top-level
                  ("seed_diag_anomaly"); pure diagnostics, never a criterion.
                  v4 motivation (v3 Colab smoke, README_t1x_uks.md): initd=0.0000
                  on all frames (gpu4pyscf UKS init_guess_by_minao initial dm has
                  NO spin polarization, unlike CPU PySCF - important finding) and
                  both v3 seed tiers s=0.15/0.30 collapsed back (e_seed == e_rks,
                  s2sb = 0.000): either the direction/amplitude was too weak (the
                  CPU gate rotates along stability eigenvectors) or the real-cupy
                  seed construction silently degraded; the widened ladder +
                  second direction + per-tier diagnostics discriminate.
                  seed_best = lowest converged tier -> e_uks_seed_best /
                  s2_uks_seed_best / uks_seed_cycles / seed_branch ("s%g:<dir>")
                  / seed_branch_s / seed_branch_dir / seed_runs (per-tier
                  measured detail). Why a directed
                  seed must exist (v2 smoke + decisive cross-check evidence,
                  README_t1x_uks.md): on the chemically identical sid8831 frame
                  (GPU e_rks == CPU gate e_init, |dE| < 1e-8 Eh, 14 == 14 cycles)
                  the CPU gate stability reports 2 rotations and reaches the BS
                  ground state while the GPU stability reports stab=0 (gpu4pyscf
                  stability unreliable on this system), AND the v2 unconstrained
                  minao UKS collapsed back to the closed shell (e_minao == e_rks,
                  <S^2> ~ 0) - without a directed spin perturbation the symmetry
                  breaking is not found from the spin-symmetric RKS density.
                  Iteration budget: v4 is the FINAL GPU attempt round; if these
                  seeds still collapse on the gate positives, the outcome is
                  recorded as-is (rollback decision belongs to the Coordinator,
                  no further GPU iterations).
  3. screen     : UKS/def2-SVP + DF SCF from the PySCF default init guess (UKS
                  init_guess_by_minao), kept ALONGSIDE the seed tier (v2 route;
                  unconstrained-BS scientific record) -> e_uks_minao /
                  s2_uks_minao / uks_minao_cycles. Its initial dm is diagnosed
                  before the SCF: init_diag = trace(dm_alpha - dm_beta) of the UKS
                  minao init guess answers at runtime whether gpu4pyscf's minao
                  init is actually spin-polarized (pure diagnostic, never a
                  criterion; failures recorded in init_diag_error). v1 context: a
                  projection guess built from the converged RKS density alone is
                  spin-symmetric and collapses back to the closed shell.
  4. stability  : quick probe on the converged RKS (internal+external, nroots=1,
                  tol=1e-3, coarse grids level=1), AUXILIARY bookkeeping only
                  (stability_available / stab_rotations / e_uks_from_stab recorded,
                  NOT part of the criterion; GPU stab=0 vs CPU gate contradiction is
                  documented evidence now, see README_t1x_uks.md).
                  External instability -> rotate the
                  external eigenvector to UKS and re-converge (grids.level=3,
                  conv_tol=1e-8); the UKS is then cleaned with internal-only stability
                  cycles (max 3). UKS never uses external=True (complex/GKS spinors).
                  Anything failing on GPU4PySCF is caught -> stability_available=false
                  (the energy criterion over the seed/screen/oracle UKS branches
                  carries the screening).
                  Internal-only RKS instability -> rotate internal, re-converge RKS,
                  single re-check (stays RKS; informational e_rks_stab only).
  5. oracle     : UKS/def2-SVP SCF from the etb:1.5 AO-SAD projection guess
                  (dm0 = D_SAD + reconstruction, Phase-0 gate gpu_aux_coeffs_to_dm0
                  caliber with hybrid_k_mode="atomic_k_corr"; c_tot/c_spin carry the
                  spin branches). Informational: it answers "does our
                  projection guess hold the BS branch" (the ML story); legacy record
                  key e_uks_oracle kept = projection UKS.
                  -> e_uks_oracle / s2_uks_oracle / uks_cycles.
  6. criterion  : over the converged UKS SCF branches only - "uks_seed" (v4
                  directed BS seed ladder, primary discovery means), "uks_minao"
                  (screen)
                  and "uks_proj" (oracle projection); stability excluded:
                  e_best = lowest converged branch energy; diradical iff
                  e_best < e_rks_minao - 1e-5 Eh  OR  <S^2>_best > 0.05.
                  Label = etb:1.5 projection (c_tot, c_spin, float64) of the hit
                  branch (= the e_best branch) terminal dm; only written for
                  diradical frames. AO-SAD subtraction happens before projection
                  (c vectors represent dD = D - D_SAD; c_spin represents the full
                  spin density).
  7. record     : one jsonl line per frame (flush+fsync) with the mandated fields
                  (sample_id, sid, natoms, nao, e_rks_minao, rks_cycles,
                  stability_available, switched_to_uks, e_uks_oracle, uks_cycles,
                  s2_rks, s2_uks, is_diradical, e_ref_wb97x_eV), the v2 fields
                  e_uks_minao / uks_minao_cycles / s2_uks_minao and the v4 fields
                  seed_s_values / seed_max / seed_available / seed_error /
                  seed_homo_lumo_mode / seed_homo_idx / seed_lumo_idx /
                  seed_h1l_available / e_uks_seed_best / s2_uks_seed_best /
                  uks_seed_cycles / seed_branch / seed_branch_s /
                  seed_branch_dir / uks_seed_best_converged / seed_runs /
                  seed_diag / seed_diag_anomaly / init_diag /
                  init_diag_error (+ per-branch converged flags), per-stage
                  wall_s / vram_gb and label bookkeeping. e_ref_wb97x_eV is
                  informational only (dataset reference level, different caliber).

Sharding: shard_XXXXX.npz every --shard-size frames over the canonical TS order
(sid ascending); keys "<sample_id>::c_tot" / "<sample_id>::c_spin" (float64);
shard files are updated per frame via .tmp + os.replace (Colab-kill resilient).
--resume scans records.jsonl and skips finished frames (rows with error, rows with
complete=false, diradical rows whose label claims cannot be verified in the shards,
and rows of a foreign schema_version are recomputed).
--smoke = fixed 6-frame subset: gate-confirmed broken-symmetry positives
(sid 8831/7938/7060/8885) + gate-tested RKS-stable negatives (sid 249/1062).
v4 acceptance: smoke positives must be detected through the directed seed branch
(seed_branch records the winning s:dir tier; the projection branch alone cannot
discover BS by construction) or, should the seed miss on a frame, the minao screen
branch; stability outcomes are auxiliary either way; init_diag / seed_diag are
pure diagnostics (a frobenius_norm==0 anomaly is reported, never compensated).
Acceptance references (measured Phase-0 CPU gate, README annotation only - never
encoded in this script): positives expected s2_uks_seed_best near their gate
s2_gt (+/- 0.1) with e_uks_seed_best < e_rks; negatives expected to collapse back
to e_rks with s2 -> 0 and no label. No predicted numbers anywhere: every numeric
field is measured at runtime.

Red lines: never modify existing /content/work files; upload is the Coordinator's
job; no ssh, no CPU QM locally (this file is syntax-checked with py_compile only).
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

sys.path.insert(0, "/content/work/src")
os.environ.setdefault("PYSCF_MAX_MEMORY", "32000")

import numpy as np
import cupy as cp
from pyscf import dft, gto
from gpu4pyscf.df import int3c2e_bdiv
from gpu4pyscf.dft import numint as gpuni

from dft_scf_flow.aux_projector import aux_int1e1c, build_auxmol
from dft_scf_flow.sad_cache import ElementSADCache

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUXBASIS = "def2-universal-jkfit"
AUXBASIS = "etb:1.5"
GRID_LEVEL = 3
CONV_TOL = 1e-8
STAB_NROOTS = 1
STAB_TOL = 1e-3
STAB_GRID_LEVEL = 1
MAX_STAB_CYCLES = 3
HYBRID_K_MODE = "atomic_k_corr"
DE_BREAK_EH = 1e-5
S2_BREAK = 0.05
SCHEMA_VERSION = "t1x_uks_v4"
# v4 directed BS seed ladder: dm_a/b = dm_rks +/- s*(|H><L| + |L><H|); the two
# strong tiers (s >= SEED_SECOND_DIR_S_MIN) additionally try the second
# direction (HOMO-1, LUMO); per-frame seed run count capped by --seed-max
# (default 6). frobenius_norm(s*m_hl) is the ONLY construction-anomaly
# criterion; the trace-like diagnostics are ~0 legitimately (see docstring).
SEED_S_VALUES = (0.15, 0.30, 0.70, 1.00)
SEED_SECOND_DIR_S_MIN = 0.70
SEED_MAX_DEFAULT = 6

# Phase-0 CPU gate (wB97X-D/def2-SVP, same stability protocol) confirmed these four
# T1x TS frames as RKS->UKS broken-symmetry diradicals (positive smoke controls).
SMOKE_DIRADICAL_SIDS = (8831, 7938, 7060, 8885)
# Gate-tested TS frames whose RKS was internally+externally stable (negative controls).
SMOKE_NORMAL_SIDS = (249, 1062)


# ----------------------------------------------------------------------------- gate-copied GPU primitives
def gpu_enforce_linear_conservation(c_cp, q_int_cp, target):
    q_norm2 = float(cp.dot(q_int_cp, q_int_cp))
    if q_norm2 <= 0.0:
        return c_cp.copy()
    delta = float(target) - float(cp.dot(q_int_cp, c_cp))
    return c_cp + (delta / q_norm2) * q_int_cp


def gpu_dm_to_aux_coeffs(mol, auxmol, dm_cp, dm_sad_cp, s_ao_cp, opt3c=None, reg=1e-10):
    """Pure-GPU int3c2e_bdiv AO-SAD Coulomb projection -> (c_tot, c_spin)."""
    t0 = time.perf_counter()
    if opt3c is None:
        opt3c = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()
    is_uks = dm_cp.ndim == 3 and dm_cp.shape[0] == 2
    if is_uks:
        dm_tot = dm_cp[0] + dm_cp[1]
        dm_spin = dm_cp[0] - dm_cp[1]
    else:
        dm_tot = dm_cp
        dm_spin = None

    ddm_tot = dm_tot - dm_sad_cp
    q_tot_target = float(cp.einsum("ij,ij->", ddm_tot, s_ao_cp))

    m_aux = int3c2e_bdiv.int2c2e(auxmol)
    m_aux[cp.diag_indices(auxmol.nao)] += reg

    rhs_tot = int3c2e_bdiv.contract_int3c2e_dm(mol, auxmol, ddm_tot, hermi=1, int3c2e_opt=opt3c)
    if is_uks:
        q_spin_target = float(cp.einsum("ij,ij->", dm_spin, s_ao_cp))
        rhs_spin = int3c2e_bdiv.contract_int3c2e_dm(mol, auxmol, dm_spin, hermi=1, int3c2e_opt=opt3c)
        rhs_mat = cp.column_stack([rhs_tot, rhs_spin])
        sol_mat = cp.linalg.solve(m_aux, rhs_mat)
        c_tot = sol_mat[:, 0]
        c_spin = sol_mat[:, 1]
    else:
        q_spin_target = 0.0
        c_tot = cp.linalg.solve(m_aux, rhs_tot)
        c_spin = None

    q_int_cp = cp.asarray(aux_int1e1c(auxmol), dtype=cp.float64)
    c_tot = gpu_enforce_linear_conservation(c_tot, q_int_cp, q_tot_target)
    if is_uks and c_spin is not None:
        c_spin = gpu_enforce_linear_conservation(c_spin, q_int_cp, q_spin_target)

    cp.cuda.Stream.null.synchronize()
    return {
        "c_tot": c_tot,
        "c_spin": c_spin,
        "q_tot_target": q_tot_target,
        "q_spin_target": q_spin_target,
        "opt3c": opt3c,
        "proj_s": time.perf_counter() - t0,
    }


def gpu_aux_coeffs_to_dm0(mol, auxmol, c_tot_cp, c_spin_cp, dm_sad_cp, x_orth_cp, opt_mol, mf_ref, xc, is_uks, hybrid_k_mode, opt3c=None):
    """Gate-caliber reconstruction: dm0 = D_SAD + aux-expansion term (UKS 2-spin form)."""
    t0 = time.perf_counter()
    if opt3c is None:
        opt3c = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()

    ni = mf_ref._numint
    is_hyb = bool(ni.libxc.is_hybrid_xc(xc))
    use_atomic_k_corr = hybrid_k_mode == "atomic_k_corr" and is_hyb
    xc_eval = "PBE" if (hybrid_k_mode == "pure_gga" or use_atomic_k_corr) else xc

    vj_cp = int3c2e_bdiv.contract_int3c2e_auxvec(mol, auxmol, c_tot_cp, int3c2e_opt=opt3c)
    vj_sad = mf_ref.get_j(mol, dm_sad_cp, hermi=1)
    if vj_sad.ndim == 3:
        vj_sad = vj_sad[0]
    vj_cp = vj_cp + vj_sad

    opt_aux = gpuni._GDFTOpt.from_mol(auxmol)
    coords_cp = mf_ref.grids.coords
    weights_cp = mf_ref.grids.weights
    ngrids = weights_cp.size
    nao = mol.nao
    bs = 8192 if auxmol.nao > 6000 else 16384

    if is_uks:
        c_a = 0.5 * (c_tot_cp + (c_spin_cp if c_spin_cp is not None else 0.0))
        c_b = 0.5 * (c_tot_cp - (c_spin_cp if c_spin_cp is not None else 0.0))
        va = cp.zeros((nao, nao), dtype=cp.float64)
        vb = cp.zeros((nao, nao), dtype=cp.float64)
    else:
        vr = cp.zeros((nao, nao), dtype=cp.float64)

    for p0 in range(0, ngrids, bs):
        p1 = min(ngrids, p0 + bs)
        c_blk = coords_cp[p0:p1]
        w_blk = weights_cp[p0:p1]
        ao_aux = gpuni.eval_ao(auxmol, c_blk, deriv=1, gdftopt=opt_aux, transpose=False)
        ao_mol = gpuni.eval_ao(mol, c_blk, deriv=1, gdftopt=opt_mol, transpose=False)
        rho_sad = gpuni.eval_rho(mol, ao_mol, dm_sad_cp, xctype="GGA", hermi=1)
        if is_uks:
            rho_a = cp.einsum("xig,i->xg", ao_aux, c_a) + 0.5 * rho_sad
            rho_b = cp.einsum("xig,i->xg", ao_aux, c_b) + 0.5 * rho_sad
            na_neg, nb_neg = rho_a[0] < 0.0, rho_b[0] < 0.0
            if cp.any(na_neg):
                rho_a[:, na_neg] = 0.0
            if cp.any(nb_neg):
                rho_b[:, nb_neg] = 0.0
            rho_blk = cp.stack([rho_a, rho_b], axis=0)
            _, v_eff = ni.eval_xc_eff(xc_eval, rho_blk, deriv=1, xctype="GGA", spin=1)[:2]
            for s_idx, vacc in ((0, va), (1, vb)):
                wv = v_eff[s_idx] * w_blk
                wv[0] *= 0.5
                aow = cp.einsum("xig,xg->ig", ao_mol, wv)
                vacc += ao_mol[0] @ aow.T
        else:
            rho_r = cp.einsum("xig,i->xg", ao_aux, c_tot_cp) + rho_sad
            nr_neg = rho_r[0] < 0.0
            if cp.any(nr_neg):
                rho_r[:, nr_neg] = 0.0
            _, v_eff = ni.eval_xc_eff(xc_eval, rho_r, deriv=1, xctype="GGA", spin=0)[:2]
            wv = v_eff * w_blk
            wv[0] *= 0.5
            aow = cp.einsum("xig,xg->ig", ao_mol, wv)
            vr += ao_mol[0] @ aow.T

    if is_uks:
        vxc_cp = cp.stack([va + va.T, vb + vb.T], axis=0)
    else:
        vxc_cp = vr + vr.T

    vk_cp = None
    if use_atomic_k_corr:
        dm_k_ref = cp.stack([0.5 * dm_sad_cp, 0.5 * dm_sad_cp], axis=0) if is_uks else dm_sad_cp
        if is_uks:
            _, _, vp_s = ni.nr_uks(mol, mf_ref.grids, "PBE", dm_k_ref)
            _, _, vh_s = ni.nr_uks(mol, mf_ref.grids, xc, dm_k_ref)
        else:
            _, _, vp_s = ni.nr_rks(mol, mf_ref.grids, "PBE", dm_k_ref)
            _, _, vh_s = ni.nr_rks(mol, mf_ref.grids, xc, dm_k_ref)
        vxc_cp = vxc_cp - vp_s + vh_s
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
        if abs(omega) < 1e-10:
            vk_cp = mf_ref.get_k(mol, dm_k_ref, hermi=1) * hyb
        elif abs(alpha) < 1e-10:
            vk_cp = mf_ref.get_k(mol, dm_k_ref, hermi=1, omega=-omega) * hyb
        elif abs(hyb) < 1e-10:
            vk_cp = mf_ref.get_k(mol, dm_k_ref, hermi=1, omega=omega) * alpha
        else:
            vk_cp = mf_ref.get_k(mol, dm_k_ref, hermi=1) * hyb + mf_ref.get_k(mol, dm_k_ref, hermi=1, omega=omega) * (alpha - hyb)

    hcore_cp = cp.asarray(mf_ref.get_hcore(), dtype=cp.float64)

    def _diag_fock(fmat_cp, nocc):
        f_orth = x_orth_cp.T @ fmat_cp @ x_orth_cp
        f_orth = 0.5 * (f_orth + f_orth.T)
        _, c_orth = cp.linalg.eigh(f_orth)
        c_ao = x_orth_cp @ c_orth
        return c_ao[:, :nocc] @ c_ao[:, :nocc].T

    if is_uks:
        na, nb = mol.nelec
        fa = hcore_cp + vj_cp + vxc_cp[0] - (vk_cp[0] if vk_cp is not None else 0.0)
        fb = hcore_cp + vj_cp + vxc_cp[1] - (vk_cp[1] if vk_cp is not None else 0.0)
        dm0_cp = cp.stack([_diag_fock(fa, na), _diag_fock(fb, nb)], axis=0)
    else:
        fock_cp = hcore_cp + vj_cp + vxc_cp - (0.5 * vk_cp if vk_cp is not None else 0.0)
        nocc = mol.nelectron // 2
        dm0_cp = 2.0 * _diag_fock(fock_cp, nocc)

    cp.cuda.Stream.null.synchronize()
    return {"dm0_cp": dm0_cp, "recon_s": time.perf_counter() - t0}


def _build_gpu_mf(mol, xc, is_uks, grid_level=GRID_LEVEL, max_cycle=100, conv_tol=CONV_TOL):
    mf = (dft.UKS(mol, xc=xc) if is_uks else dft.RKS(mol, xc=xc)).density_fit(auxbasis=DF_AUXBASIS).to_gpu()
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.verbose = 0
    return mf


def run_gpu_scf_with_metrics(mol, xc, is_uks, dm0_cp=None, max_cycle=100, grid_level=GRID_LEVEL, route=None):
    """One GPU SCF + wall/cycle/s2 metrics. route is a provenance tag only
    ("baseline_rks" | "seed:s<val>:<dir>" | "screen_minao" | "oracle_proj"); the
    GPU path ignores it, the stub-GPU harness uses it to tag synthetic routes."""
    mf = _build_gpu_mf(mol, xc, is_uks, grid_level=grid_level, max_cycle=max_cycle)
    t0 = time.perf_counter()
    e_tot = mf.kernel(dm0_cp)
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    s2 = float(mf.spin_square()[0]) if is_uks else 0.0
    return {
        "converged": bool(mf.converged),
        "cycles": int(mf.cycles),
        "e_tot": float(e_tot),
        "s2": s2,
        "dm_cp": mf.make_rdm1(),
        "wall_s": wall_s,
        "mf": mf,
    }


def _homo_lumo_frontier(mo_occ, mo_ndim):
    """HOMO/LUMO indices from a converged SCF's occupation array.

    Closed-shell RKS (mo_ndim==2): alpha-channel occupied frontier - occupations
    are 2/0, so nocc_a = count(occ>0); HOMO = nocc_a-1, LUMO = nocc_a.
    Open-shell UKS mo layout (mo_ndim==3, spin!=0 defensive fallback; the T1x
    dataset caliber is charge=0 spin=0): unconstrained treatment - alpha
    occupied frontier as HOMO, global lowest unoccupied across both channels
    as LUMO; the mode string records which treatment was used.
    """
    occ = np.asarray(cp.asnumpy(mo_occ))
    if mo_ndim == 2:
        mode = "closed_shell_rks"
        nocc_a = int(np.count_nonzero(occ > 0))
        homo = nocc_a - 1
        lumo = nocc_a if nocc_a < occ.size else None
    else:
        mode = "open_shell_uhf"
        nocc_a = int(np.count_nonzero(occ[0] > 0))
        homo = nocc_a - 1
        cand = [int(i[0]) for i in (np.flatnonzero(occ[0] <= 0), np.flatnonzero(occ[1] <= 0)) if i.size]
        lumo = min(cand) if cand else None
    if homo is None or homo < 0 or lumo is None:
        raise ValueError("no usable HOMO/LUMO frontier (nocc_a=%d, lumo=%s)" % (nocc_a, lumo))
    return int(homo), int(lumo), mode


def build_seed_plan(mf_rks, dm_rks_cp, s_values=SEED_S_VALUES,
                    second_dir_s_min=SEED_SECOND_DIR_S_MIN, seed_max=SEED_MAX_DEFAULT):
    """v4 directed broken-symmetry seed plan from the converged RKS.

    Primary direction ("hl"): dm_a = dm_rks + s*(|H><L| + |L><H|), dm_b =
    dm_rks - s*(|H><L| + |L><H|) for every s tier; second direction ("h1l")
    = same construction from (HOMO-1, LUMO), tried ONLY at tiers with
    s >= second_dir_s_min. One UKS dm0 (shape (2, nao, nao)) per tier.
    trace(dm_a) + trace(dm_b) equals trace(2*dm_rks) = nelectron and
    trace(dm_a) - trace(dm_b) = 0, so the charge/spin constraints hold exactly
    while the channel mixing points the density at a broken-symmetry direction.
    The plan order (hl tiers ascending, then h1l tiers ascending) is also the
    tie-break order and the --seed-max truncation order.

    Per-tier diagnostics (seed_diag, measured HERE on the actual cupy arrays
    BEFORE any SCF): trace_ab = trace(dm_a - dm_b) and seed_dm0_spin_trace =
    trace(dm0[0] - dm0[1]) are ~0 LEGITIMATELY (trace(|H><L| + |L><H|) =
    2*Re<H|L> of orthonormal frontier orbitals) - never a bug signal;
    overlap_hl = |<H|L>| documents frontier quality; frobenius_norm =
    ||s*m_hl||_F is the ONLY anomaly criterion: 0 means the mixing matrix was
    silently constructed as zero on this backend (the v4 real-cupy bug hunt).
    frobenius_norm is linear in s within one direction group (same ||m_hl||),
    so it must also be strictly monotone across the s ladder.

    Returns {"runs": [{"s", "dir", "homo_idx", "lumo_idx", "dm0_cp"}],
             "diag": [...same order as runs...], "mode": str, "homo": i,
             "lumo": j, "h1l_available": bool}; both lists truncated to seed_max.
    """
    mo_coeff = cp.asarray(mf_rks.mo_coeff)
    homo, lumo, mode = _homo_lumo_frontier(mf_rks.mo_occ, mo_coeff.ndim)
    if mo_coeff.ndim == 2:
        c_lumo = mo_coeff[:, lumo]
        c_occ = {"hl": mo_coeff[:, homo],
                 "h1l": (mo_coeff[:, homo - 1] if homo >= 1 else None)}
    else:
        occ_np = np.asarray(cp.asnumpy(mf_rks.mo_occ))
        # global LUMO may sit in the beta channel of an open-shell frame
        c_lumo = mo_coeff[0][:, lumo] if occ_np[0][lumo] <= 0 else mo_coeff[1][:, lumo]
        c_occ = {"hl": mo_coeff[0][:, homo],
                 "h1l": (mo_coeff[0][:, homo - 1] if homo >= 1 else None)}
    h1l_available = c_occ["h1l"] is not None
    runs, diag = [], []

    def _tier(s, dtag, c_homo):
        # |H><L| + |L><H|: trace-free by construction on orthonormal frontier MOs
        m_hl = cp.outer(c_homo, c_lumo) + cp.outer(c_lumo, c_homo)
        dma = dm_rks_cp + s * m_hl
        dmb = dm_rks_cp - s * m_hl
        dm0 = cp.stack([dma, dmb], axis=0)
        frob = float(cp.asnumpy(cp.linalg.norm(s * m_hl)))
        overlap = float(abs(cp.asnumpy(cp.vdot(c_homo, c_lumo))))
        trace_ab = float(cp.asnumpy(cp.trace(dma - dmb)))
        spin_trace = float(cp.asnumpy(cp.trace(dm0[0] - dm0[1])))
        item = {"s": float(s), "dir": dtag,
                "homo_idx": int(homo) if dtag == "hl" else int(homo - 1),
                "lumo_idx": int(lumo),
                "trace_ab": trace_ab, "frobenius_norm": frob,
                "overlap_hl": overlap, "seed_dm0_spin_trace": spin_trace,
                "anomaly": bool(not (frob > 0.0))}
        runs.append({"s": float(s), "dir": dtag, "homo_idx": item["homo_idx"],
                     "lumo_idx": int(lumo), "dm0_cp": dm0})
        diag.append(item)

    for s in s_values:
        _tier(s, "hl", c_occ["hl"])
    if h1l_available:
        for s in s_values:
            if s >= second_dir_s_min:
                _tier(s, "h1l", c_occ["h1l"])
    eff = max(1, min(int(seed_max), len(runs)))
    return {"runs": runs[:eff], "diag": diag[:eff], "mode": mode,
            "homo": int(homo), "lumo": int(lumo), "h1l_available": bool(h1l_available)}


def minao_init_spin_diag(mol):
    """Diagnostic (never a criterion): trace(dm_alpha - dm_beta) of the UKS
    init_guess_by_minao dm, answering at runtime whether gpu4pyscf's minao init
    is actually spin-polarized (v2 smoke: converged s2 ~ 0 on gate positives -
    the diagnostic separates "init was polarized but SCF collapsed" from "init
    was never polarized"). Raises on API incompatibility; the caller records
    init_diag_error and carries on."""
    u = _build_gpu_mf(mol, XC, is_uks=True)
    try:
        dm = u.init_guess_by_minao()
    except TypeError:
        dm = u.init_guess_by_minao(mol)
    dm = cp.asarray(dm)
    if dm.ndim != 3 or dm.shape[0] != 2:
        raise ValueError("init_guess_by_minao returned shape %s, expected (2, nao, nao)" % (dm.shape,))
    return float(cp.asnumpy(cp.trace(dm[0] - dm[1])))


def _vram_used_gb():
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    return float((total_b - free_b) / (1024**3))


def warmup_gpu():
    """GPU JIT warmup on tiny systems so per-frame wall clocks stay clean."""
    print("Running GPU JIT warmup (%s / %s)..." % (XC, BASIS), flush=True)
    m1 = gto.M(atom="O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586", basis=BASIS, verbose=0)
    m2 = gto.M(atom="O 0 0 0; O 0 0 1.21", basis=BASIS, spin=2, verbose=0)
    for m, uks in [(m1, False), (m2, True)]:
        try:
            res = run_gpu_scf_with_metrics(m, XC, uks, max_cycle=20)
            del res
        except Exception as exc:
            print("[warmup] non-fatal failure on %s: %r" % (("UKS" if uks else "RKS"), exc), flush=True)
    cp.get_default_memory_pool().free_all_blocks()


# ----------------------------------------------------------------------------- stability probe (protocol per remote_ref/run_oracle_gate.py)
def _stability_check(mf, internal, external, coarse_grids=None):
    """mf.stability on optional coarse grids, always restoring the exact SCF grids."""
    orig_grids = mf.grids
    try:
        if coarse_grids is not None:
            mf.grids = coarse_grids
        return mf.stability(internal=internal, external=external, return_status=True, nroots=STAB_NROOTS, tol=STAB_TOL)
    finally:
        mf.grids = orig_grids


def stability_probe(mol, mf_rks, grid_level=GRID_LEVEL, max_cycle=100, max_stab_cycles=MAX_STAB_CYCLES):
    """RKS internal+external probe; external-unstable -> UKS rotation + internal-only cleanup.

    Raises on any GPU4PySCF incompatibility (caller catches -> stability_available=false).
    """
    coarse = None
    if STAB_GRID_LEVEL is not None and STAB_GRID_LEVEL < grid_level:
        coarse = dft.gen_grid.Grids(mol)
        coarse.level = STAB_GRID_LEVEL
        coarse.build()

    mo_i, mo_e, stable_i, stable_e = _stability_check(mf_rks, internal=True, external=True, coarse_grids=coarse)

    info = {"switched": False, "rotations": 0, "stable_final": None, "converged": True,
            "e": None, "s2": None, "cycles": None, "dm_cp": None, "mf": None,
            "rks_internal_rotated": False, "e_rks_stab": None, "rks_stable_final": None}

    if stable_i and stable_e:
        info["stable_final"] = True
        info["rks_stable_final"] = True
        return info

    if not stable_e:
        # external instability: spin-rotate the external eigenvector into a UKS start,
        # re-converge at production grids, then UKS internal-only cleanup loop.
        uks = _build_gpu_mf(mol, XC, is_uks=True, grid_level=grid_level, max_cycle=max_cycle)
        dm_rot = uks.make_rdm1(mo_e, (mf_rks.mo_occ * 0.5, mf_rks.mo_occ * 0.5))
        uks.kernel(dm_rot)
        info["switched"] = True
        info["rotations"] += 1
        info["cycles"] = int(uks.cycles)
        info["converged"] = bool(uks.converged)
        for _ in range(max_stab_cycles):
            mo_u, _, stable_u, _ = _stability_check(uks, internal=True, external=False, coarse_grids=coarse)
            if stable_u:
                info["stable_final"] = True
                break
            uks.kernel(uks.make_rdm1(mo_u, uks.mo_occ))
            info["rotations"] += 1
            info["cycles"] += int(uks.cycles)
            if not uks.converged:
                info["stable_final"] = False
                info["converged"] = False
                break
        if info["stable_final"] is None and info["converged"]:
            _, _, stable_u, _ = _stability_check(uks, internal=True, external=False, coarse_grids=coarse)
            info["stable_final"] = bool(stable_u)
        if info["converged"]:
            info["e"] = float(uks.e_tot)
            info["s2"] = float(uks.spin_square()[0])
            info["dm_cp"] = uks.make_rdm1()
            info["mf"] = uks
        return info

    # internal-only RKS instability: rotate internal, re-converge RKS, single re-check.
    mf_rks.kernel(mf_rks.make_rdm1(mo_i, mf_rks.mo_occ))
    info["rotations"] += 1
    info["rks_internal_rotated"] = True
    info["e_rks_stab"] = float(mf_rks.e_tot)
    _, _, stable_i2, stable_e2 = _stability_check(mf_rks, internal=True, external=True, coarse_grids=coarse)
    info["rks_stable_final"] = bool(stable_i2 and stable_e2)
    info["stable_final"] = info["rks_stable_final"]
    return info


# ----------------------------------------------------------------------------- data IO
def load_ts_frames(npz_path):
    """Load frame_role==TS frames from the packed endpoint npz (canonical sid-ascending order)."""
    frames = []
    with np.load(npz_path, allow_pickle=False) as z:
        role = z["frame_role"]
        ts_idx_all = np.flatnonzero(role == "TS")
        sids = z["sid"][ts_idx_all]
        order = np.argsort(sids, kind="stable")
        ts_idx_all = ts_idx_all[order]
        for ts_idx, row in enumerate(ts_idx_all):
            i0, i1 = int(z["atom_offset"][row]), int(z["atom_offset"][row + 1])
            frames.append({
                "ts_idx": ts_idx,
                "sample_id": str(z["sample_id"][row]),
                "sid": int(z["sid"][row]),
                "natoms": int(z["natoms"][row]),
                "symbols": [str(s) for s in z["symbols"][i0:i1]],
                "coords": np.asarray(z["coords"][i0:i1], dtype=np.float64),
                "charge": int(z["charge"][row]),
                "spin": int(z["spin"][row]),
                "endpoint_method": str(z["endpoint_method"][row]),
                "band_len": int(z["band_len"][row]),
                "e_ref_wb97x_eV": float(z["e_ref_wb97x_eV"][row]),
            })
    return frames


def select_frames(frames, args):
    """--smoke overrides --sids; --limit truncates last (canonical order preserved)."""
    if args.smoke:
        keep = set(SMOKE_DIRADICAL_SIDS) | set(SMOKE_NORMAL_SIDS)
        frames = [f for f in frames if f["sid"] in keep]
        missing = keep - {f["sid"] for f in frames}
        if missing:
            print("[smoke] WARNING sids not present in npz TS set: %s" % sorted(missing), flush=True)
    if args.sids:
        want = set(args.sids)
        frames = [f for f in frames if f["sid"] in want]
        missing = want - {f["sid"] for f in frames}
        if missing:
            print("[sids] WARNING sids not present in npz TS set: %s" % sorted(missing), flush=True)
    if args.limit is not None:
        frames = frames[: args.limit]
    return frames


def _array_md5(arrays):
    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def update_shard(out_dir, shard_id, sample_id, c_tot, c_spin):
    """Merge one frame's label keys into shard_XXXXX.npz (.tmp + os.replace)."""
    path = out_dir / ("shard_%05d.npz" % shard_id)
    payload = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            payload = {k: z[k] for k in z.files}
    payload[sample_id + "::c_tot"] = c_tot
    payload[sample_id + "::c_spin"] = c_spin
    tmp = out_dir / ("shard_%05d.npz.tmp" % shard_id)
    with open(tmp, "wb") as f:
        np.savez(f, **payload)
    os.replace(tmp, path)
    return path.name


def resume_scan(records_path, out_dir):
    """Return {sample_id: True} for frames safe to skip (record OK + label data verified)."""
    done = {}
    if not records_path.exists():
        return done
    label_claims = {}
    stale = 0
    with open(records_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("schema_version") != SCHEMA_VERSION:
                # foreign schema (v1 rows whose criterion could not discover BS
                # because the projection guess was spin-symmetric; v2 rows whose
                # unconstrained minao screen collapsed on the gate positives):
                # never trusted as "done", always recomputed under the current schema
                stale += 1
                continue
            if rec.get("error") or not rec.get("complete", True):
                continue
            done[rec["sample_id"]] = True
            if rec.get("label_written"):
                label_claims[rec["sample_id"]] = (int(rec.get("label_shard_id", -1)), rec.get("label_keys") or [])
    bad = 0
    for sample_id, (shard_id, keys) in label_claims.items():
        if shard_id < 0 or not keys:
            done.pop(sample_id, None)
            bad += 1
            continue
        path = out_dir / ("shard_%05d.npz" % shard_id)
        if not path.exists():
            done.pop(sample_id, None)
            bad += 1
            continue
        with np.load(path, allow_pickle=False) as z:
            present = set(z.files)
            if any(k not in present for k in keys):
                done.pop(sample_id, None)
                bad += 1
    if bad:
        print("[resume] dropped %d records with missing/invalid label data; they will be recomputed" % bad, flush=True)
    if stale:
        print("[resume] dropped %d rows of foreign schema_version (expected %s); they will be recomputed" % (stale, SCHEMA_VERSION), flush=True)
    return done


def _acquire_lock(out_dir):
    lock = out_dir / ".runner.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip() or "0")
            os.kill(pid, 0)
            raise SystemExit("Another t1x_uks runner (pid %d) holds %s; refusing to start (double-instance guard)." % (pid, lock))
        except ProcessLookupError:
            pass
    lock.write_text(str(os.getpid()))
    return lock


def _release_lock(lock):
    try:
        if lock is not None and lock.exists():
            lock.unlink()
    except OSError:
        pass


def _fmt_e(v):
    return ("%.8f" % v) if isinstance(v, float) else "NA"


# ----------------------------------------------------------------------------- per-frame pipeline
def process_frame(fr, sad_cache, max_cycle, seed_max=SEED_MAX_DEFAULT):
    """Run the v2 6-stage pipeline (SCF: baseline/screen/oracle) on one TS frame; returns (record, label arrays or None)."""
    rec = {
        "schema_version": SCHEMA_VERSION,
        "xc": XC, "basis": BASIS, "df_auxbasis": DF_AUXBASIS, "auxbasis": AUXBASIS,
        "grid_level": GRID_LEVEL, "conv_tol": CONV_TOL, "max_cycle": int(max_cycle),
        "sample_id": fr["sample_id"], "sid": fr["sid"], "frame_role": "TS",
        "natoms": fr["natoms"], "charge": fr["charge"], "spin": fr["spin"],
        "endpoint_method": fr["endpoint_method"], "band_len": fr["band_len"],
        "e_ref_wb97x_eV": fr["e_ref_wb97x_eV"],
        "nao": None,
        "e_rks_minao": None, "rks_cycles": None, "rks_converged": False, "s2_rks": 0.0,
        "rks_internal_rotated": False, "e_rks_stab": None, "rks_stable_final": None,
        # stability route: auxiliary bookkeeping only (never part of the criterion)
        "stability_available": False, "stability_error": None, "switched_to_uks": False,
        "stab_rotations": None, "e_uks_from_stab": None, "s2_uks_from_stab": None,
        "uks_stab_cycles": None, "uks_stab_converged": False, "uks_stab_stable_final": None,
        # UKS SCF branches: screen (minao guess, BS discovery) + oracle (projection guess,
        # informational; legacy record key e_uks_oracle = projection UKS)
        "e_uks_minao": None, "s2_uks_minao": None, "uks_minao_cycles": None, "uks_minao_converged": False,
        "e_uks_oracle": None, "s2_uks_oracle": None, "uks_cycles": None, "uks_oracle_converged": False,
        # v4 directed BS seed ladder (primary discovery means; needs converged RKS)
        "seed_s_values": [float(s) for s in SEED_S_VALUES],
        "seed_max": int(seed_max),
        "seed_available": False, "seed_error": None,
        "seed_homo_lumo_mode": None, "seed_homo_idx": None, "seed_lumo_idx": None,
        "seed_h1l_available": None,
        "seed_runs": None, "seed_diag": None, "seed_diag_anomaly": False,
        "uks_seed_best_converged": False,
        "e_uks_seed_best": None, "s2_uks_seed_best": None, "uks_seed_cycles": None,
        "seed_branch": None, "seed_branch_s": None, "seed_branch_dir": None,
        # init spin diagnostic of the screen (minao) UKS dm0: pure diagnostic
        "init_diag": None, "init_diag_error": None,
        "is_diradical": False, "diradical_branch": None, "diradical_reason": "",
        # s2_uks / s2_uks_source refer to the e_best criterion branch ("uks_minao" | "uks_proj")
        "s2_uks": None, "s2_uks_source": None,
        "label_written": False, "label_shard": None, "label_shard_id": None,
        "label_keys": None, "naux": None, "label_md5": None, "label_source": None,
        "q_tot_target": None, "q_spin_target": None,
        "oom": False, "error": None, "complete": False,
        "wall_s": {}, "vram_gb": 0.0, "wall_s_total": 0.0,
    }
    t_frame = time.perf_counter()
    vram = [0.0]

    def _stage(name, t0):
        rec["wall_s"][name] = time.perf_counter() - t0
        vram.append(_vram_used_gb())

    label = None
    try:
        mol = gto.M(
            atom=list(zip(fr["symbols"], fr["coords"].tolist())),
            basis=BASIS, charge=fr["charge"], spin=fr["spin"], unit="Angstrom", verbose=0,
        )
        rec["nao"] = int(mol.nao)

        # ---- 1. baseline RKS from default minao guess
        dm_rks_cp = None
        mf_rks = None
        try:
            t_b = time.perf_counter()
            base = run_gpu_scf_with_metrics(mol, XC, is_uks=False, dm0_cp=None, max_cycle=max_cycle, route="baseline_rks")
            rec["e_rks_minao"] = base["e_tot"]
            rec["rks_cycles"] = base["cycles"]
            rec["rks_converged"] = base["converged"]
            rec["s2_rks"] = 0.0
            dm_rks_cp = base["dm_cp"]
            mf_rks = base["mf"]
            _stage("baseline_scf", t_b)
        except cp.cuda.memory.OutOfMemoryError:
            rec["oom"] = True
            rec["error"] = rec["error"] or "baseline_rks_oom"
        except Exception as exc:
            rec["error"] = rec["error"] or ("baseline_rks: %s: %s" % (type(exc).__name__, str(exc)[:300]))
        if not rec["rks_converged"]:
            rec["stability_error"] = "baseline_not_converged"

        # ---- 2. v4 directed BS seed ladder from the converged RKS (primary
        # discovery means). dm_a = dm_rks + s*(|H><L| + |L><H|), dm_b = dm_rks -
        # s*(...) for s in SEED_S_VALUES (0.15/0.30/0.70/1.00), plus the second
        # direction (HOMO-1, LUMO) at s >= 0.70 tiers; UKS per tier (max
        # --seed-max per frame); seed_best = lowest converged tier. Per-tier
        # seed_diag is measured at construction (frobenius_norm == 0 is the only
        # anomaly signal). Why (v2/v3 smoke + decisive cross-check): on the
        # chemically identical sid8831 the CPU gate stability reports 2 rotations
        # and reaches the BS ground state while GPU stability reports stab=0, AND
        # the v2 unconstrained minao UKS collapsed back to the closed shell
        # (e_minao == e_rks, s2m = 0.000) AND the v3 directed tiers 0.15/0.30
        # collapsed too while init_diag measured 0.0000 on every frame - a
        # directed spin perturbation is required, and either the v3 amplitude /
        # direction was insufficient or the real-cupy construction is broken;
        # v4 discriminates. Final GPU attempt round.
        dm_seed_cp = None
        if rec["rks_converged"] and rec["e_rks_minao"] is not None and mf_rks is not None and dm_rks_cp is not None:
            t_sd = time.perf_counter()
            try:
                seeds = build_seed_plan(mf_rks, dm_rks_cp, seed_max=seed_max)
                rec["seed_homo_lumo_mode"] = seeds["mode"]
                rec["seed_homo_idx"] = seeds["homo"]
                rec["seed_lumo_idx"] = seeds["lumo"]
                rec["seed_h1l_available"] = bool(seeds["h1l_available"])
                rec["seed_diag"] = seeds["diag"]
                rec["seed_diag_anomaly"] = bool(any(d["anomaly"] for d in seeds["diag"]))
                rec["seed_available"] = True
                runs_rec, best, total_cycles = [], None, 0
                for run in seeds["runs"]:
                    res = run_gpu_scf_with_metrics(mol, XC, is_uks=True, dm0_cp=run["dm0_cp"],
                                                   max_cycle=max_cycle,
                                                   route="seed:s%g:%s" % (run["s"], run["dir"]))
                    total_cycles += int(res["cycles"])
                    runs_rec.append({"s": float(run["s"]), "dir": str(run["dir"]), "e_tot": float(res["e_tot"]),
                                     "s2": float(res["s2"]), "cycles": int(res["cycles"]),
                                     "converged": bool(res["converged"])})
                    if res["converged"] and (best is None or res["e_tot"] < best["e_tot"]):
                        best = {"s": float(run["s"]), "dir": str(run["dir"]), "e_tot": float(res["e_tot"]),
                                "s2": float(res["s2"]), "dm_cp": res["dm_cp"]}
                rec["seed_runs"] = runs_rec
                rec["uks_seed_cycles"] = total_cycles
                if best is not None:
                    rec["e_uks_seed_best"] = best["e_tot"]
                    rec["s2_uks_seed_best"] = best["s2"]
                    rec["uks_seed_best_converged"] = True
                    rec["seed_branch"] = "s%g:%s" % (best["s"], best["dir"])  # winning tier tag
                    rec["seed_branch_s"] = float(best["s"])                  # machine-readable tier
                    rec["seed_branch_dir"] = best["dir"]                     # "hl" | "h1l"
                    dm_seed_cp = best["dm_cp"]
            except cp.cuda.memory.OutOfMemoryError:
                rec["oom"] = True
                rec["error"] = rec["error"] or "seed_uks_oom"
            except Exception as exc:
                rec["seed_error"] = rec["seed_error"] or ("%s: %s" % (type(exc).__name__, str(exc)[:300]))
                rec["error"] = rec["error"] or ("seed_stage: %s: %s" % (type(exc).__name__, str(exc)[:300]))
            _stage("seed_scf", t_sd)

        # ---- 3. screen UKS from the PySCF default init guess (unconstrained
        # minao route, kept alongside the directed seed for the scientific
        # record). UKS init_guess_by_minao is expected alpha != beta (open-shell
        # atomic densities); init_diag below measures that at runtime. This stage
        # consumes no RKS quantity, so it runs even when the baseline failed.
        # (The oracle projection below starts from the converged RKS density,
        # whose spin density is identically zero -> c_spin == 0 -> spin-symmetric
        # dm0 -> the UKS collapses back to the closed shell; that v1 defect is
        # documented in README_t1x_uks.md.)
        dm_minao_cp = None
        try:
            t_scr = time.perf_counter()
            # init_diag BEFORE the SCF kernel: trace(dm_a - dm_b) of the minao
            # init dm itself; a diag failure never blocks the screen SCF.
            try:
                rec["init_diag"] = minao_init_spin_diag(mol)
            except cp.cuda.memory.OutOfMemoryError:
                rec["oom"] = True
                rec["init_diag_error"] = "oom"
            except Exception as exc:
                rec["init_diag_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
            scr = run_gpu_scf_with_metrics(mol, XC, is_uks=True, dm0_cp=None, max_cycle=max_cycle, route="screen_minao")
            rec["e_uks_minao"] = scr["e_tot"]
            rec["s2_uks_minao"] = scr["s2"]
            rec["uks_minao_cycles"] = scr["cycles"]
            rec["uks_minao_converged"] = scr["converged"]
            dm_minao_cp = scr["dm_cp"] if scr["converged"] else None
            _stage("screen_scf", t_scr)
        except cp.cuda.memory.OutOfMemoryError:
            rec["oom"] = True
            rec["error"] = rec["error"] or "screen_uks_oom"
        except Exception as exc:
            rec["error"] = rec["error"] or ("screen_uks: %s: %s" % (type(exc).__name__, str(exc)[:300]))

        # ---- 4. stability quick probe (external -> UKS; UKS internal-only cleanup);
        # auxiliary record only, never enters the criterion below
        dm_stab_cp = None
        if rec["rks_converged"] and mf_rks is not None:
            t_s = time.perf_counter()
            try:
                stab = stability_probe(mol, mf_rks, grid_level=GRID_LEVEL, max_cycle=max_cycle)
                rec["stability_available"] = True
                rec["switched_to_uks"] = bool(stab["switched"])
                rec["stab_rotations"] = int(stab["rotations"])
                rec["rks_internal_rotated"] = bool(stab["rks_internal_rotated"])
                rec["e_rks_stab"] = stab["e_rks_stab"]
                rec["rks_stable_final"] = stab["rks_stable_final"]
                rec["e_uks_from_stab"] = stab["e"]
                rec["s2_uks_from_stab"] = stab["s2"]
                rec["uks_stab_cycles"] = stab["cycles"]
                rec["uks_stab_converged"] = bool(stab["converged"])
                rec["uks_stab_stable_final"] = stab["stable_final"]
                dm_stab_cp = stab["dm_cp"]
            except cp.cuda.memory.OutOfMemoryError:
                rec["oom"] = True
                rec["stability_error"] = "oom"
            except Exception as exc:
                rec["stability_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
            _stage("stability_probe", t_s)

        # ---- 5. shared projection setup (etb:1.5 auxmol, SAD, overlap, x_orth);
        # hoisted so a diradical label can still be produced from the criterion
        # branches even if the oracle SCF itself fails.
        auxmol = None
        dm_sad_cp = None
        s_ao_cp = None
        proj_setup_ok = False
        try:
            t_p = time.perf_counter()
            dm_sad_cp = cp.asarray(sad_cache.get_dm_sad(mol), dtype=cp.float64)
            auxmol = build_auxmol(mol, auxbasis=AUXBASIS)
            s_ao_cp = cp.asarray(mol.intor("int1e_ovlp"), dtype=cp.float64)
            evals, evecs = cp.linalg.eigh(s_ao_cp)
            mask = evals > 1e-7
            x_orth_cp = evecs[:, mask] / cp.sqrt(evals[mask])
            opt_mol = gpuni._GDFTOpt.from_mol(mol)
            proj_setup_ok = True
            _stage("proj_setup", t_p)
        except cp.cuda.memory.OutOfMemoryError:
            rec["oom"] = True
            rec["error"] = rec["error"] or "proj_setup_oom"
        except Exception as exc:
            rec["error"] = rec["error"] or ("proj_setup: %s: %s" % (type(exc).__name__, str(exc)[:300]))

        # ---- 6. oracle route: UKS from etb:1.5 AO-SAD projection guess
        # (informational in v2: answers "does the projection guess hold the BS
        # branch"; legacy key e_uks_oracle; never the BS-discovery means)
        dm_oracle_cp = None
        if proj_setup_ok and rec["rks_converged"] and dm_rks_cp is not None:
            try:
                t_o = time.perf_counter()
                proj = gpu_dm_to_aux_coeffs(mol, auxmol, dm_rks_cp, dm_sad_cp, s_ao_cp)
                rec["q_tot_target"] = float(proj["q_tot_target"])
                recon = gpu_aux_coeffs_to_dm0(
                    mol=mol, auxmol=auxmol, c_tot_cp=proj["c_tot"], c_spin_cp=proj["c_spin"],
                    dm_sad_cp=dm_sad_cp, x_orth_cp=x_orth_cp, opt_mol=opt_mol, mf_ref=mf_rks,
                    xc=XC, is_uks=True, hybrid_k_mode=HYBRID_K_MODE, opt3c=proj["opt3c"],
                )
                _stage("oracle_proj_recon", t_o)
                t_scf = time.perf_counter()
                ora = run_gpu_scf_with_metrics(mol, XC, is_uks=True, dm0_cp=recon["dm0_cp"], max_cycle=max_cycle, route="oracle_proj")
                rec["e_uks_oracle"] = ora["e_tot"]
                rec["s2_uks_oracle"] = ora["s2"]
                rec["uks_cycles"] = ora["cycles"]
                rec["uks_oracle_converged"] = ora["converged"]
                dm_oracle_cp = ora["dm_cp"] if ora["converged"] else None
                _stage("oracle_scf", t_scf)
            except cp.cuda.memory.OutOfMemoryError:
                rec["oom"] = True
                rec["error"] = rec["error"] or "oracle_route_oom"
            except Exception as exc:
                rec["error"] = rec["error"] or ("oracle_route: %s: %s" % (type(exc).__name__, str(exc)[:300]))

        # ---- 7. diradical criterion + label (lowest converged UKS branch).
        # v4 criterion branches = the three converged UKS SCF routes: "uks_seed"
        # (v4 directed BS seed ladder, PRIMARY discovery means), "uks_minao" (screen,
        # unconstrained minao route) and "uks_proj" (oracle projection; legacy key
        # e_uks_oracle). The stability route is auxiliary bookkeeping and is
        # deliberately excluded (GPU stab=0 vs CPU gate contradiction is
        # documented evidence, see README_t1x_uks.md).
        if proj_setup_ok:
            branches = []
            if rec["uks_seed_best_converged"] and rec["e_uks_seed_best"] is not None:
                branches.append(("uks_seed", rec["e_uks_seed_best"], rec["s2_uks_seed_best"], dm_seed_cp))
            if rec["uks_minao_converged"] and rec["e_uks_minao"] is not None:
                branches.append(("uks_minao", rec["e_uks_minao"], rec["s2_uks_minao"], dm_minao_cp))
            if rec["uks_oracle_converged"] and rec["e_uks_oracle"] is not None:
                branches.append(("uks_proj", rec["e_uks_oracle"], rec["s2_uks_oracle"], dm_oracle_cp))
            if branches and rec["e_rks_minao"] is not None:
                # e_best branch = the reference branch for BOTH criteria: S2_best and
                # the label dm come from this same lowest-energy converged branch
                # (spin-broken solutions are variationally lower, so a hit branch
                # other than e_best is not expected; if it ever occurs it is recorded
                # via s2_uks_source / diradical_branch for audit)
                name, e_best, s2_best, dm_best = min(branches, key=lambda b: b[1])
                rec["s2_uks"] = float(s2_best)
                rec["s2_uks_source"] = name
                broke_e = bool(e_best < rec["e_rks_minao"] - DE_BREAK_EH)
                broke_s2 = bool(s2_best > S2_BREAK)
                rec["is_diradical"] = bool(broke_e or broke_s2)
                rec["diradical_branch"] = name if rec["is_diradical"] else None
                rec["diradical_reason"] = (
                    ("e_drop(%s)=%.3e Eh" % (name, rec["e_rks_minao"] - e_best) if broke_e else "")
                    + (";" if broke_e and broke_s2 else "")
                    + ("s2(%s)=%.3f" % (name, s2_best) if broke_s2 else "")
                )
                if rec["is_diradical"] and dm_best is not None:
                    try:
                        t_l = time.perf_counter()
                        lproj = gpu_dm_to_aux_coeffs(mol, auxmol, dm_best, dm_sad_cp, s_ao_cp)
                        c_tot = cp.asnumpy(lproj["c_tot"]).astype(np.float64)
                        c_spin = cp.asnumpy(lproj["c_spin"]).astype(np.float64)
                        if c_tot.shape != (auxmol.nao,) or c_spin.shape != (auxmol.nao,):
                            raise RuntimeError("label dim mismatch: c_tot=%s c_spin=%s naux=%d" % (c_tot.shape, c_spin.shape, auxmol.nao))
                        rec["naux"] = int(auxmol.nao)
                        rec["q_spin_target"] = float(lproj["q_spin_target"])
                        rec["label_source"] = name
                        rec["label_md5"] = _array_md5([c_tot, c_spin])
                        _stage("label_proj", t_l)
                        label = (c_tot, c_spin)
                    except cp.cuda.memory.OutOfMemoryError:
                        rec["oom"] = True
                        rec["error"] = rec["error"] or "label_proj_oom"
                        label = None
                    except Exception as exc:
                        rec["error"] = rec["error"] or ("label_proj: %s: %s" % (type(exc).__name__, str(exc)[:300]))
                        label = None
            elif not branches:
                rec["diradical_reason"] = "no_converged_uks_branch"
        else:
            rec["diradical_reason"] = "proj_setup_failed"

    except cp.cuda.memory.OutOfMemoryError:
        rec["oom"] = True
        rec["error"] = rec["error"] or "frame_oom"
    except Exception as exc:
        rec["error"] = rec["error"] or ("frame: %s: %s" % (type(exc).__name__, str(exc)[:300]))
    finally:
        rec["vram_gb"] = round(max(vram), 3)
        rec["wall_s_total"] = time.perf_counter() - t_frame
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()

    rec["complete"] = bool(rec["error"] is None and not rec["oom"] and (not rec["is_diradical"] or label is not None))
    return rec, label


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "t1x uks screen runner")
    parser.add_argument("--npz", type=str, default="/content/work/t1x_test_endpoints.npz")
    parser.add_argument("--out-dir", type=str, default="/content/work/t1x_uks")
    parser.add_argument("--shard-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="process only the first N selected frames (after --smoke/--sids)")
    parser.add_argument("--smoke", action="store_true", help="fixed 6-frame subset: gate positives 8831/7938/7060/8885 + gate negatives 249/1062")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sids", type=str, default=None, help="comma-separated reaction sids subset, e.g. 8831,249")
    parser.add_argument("--max-cycle", type=int, default=100)
    parser.add_argument("--seed-max", type=int, default=SEED_MAX_DEFAULT,
                        help="cap on per-frame directed-seed UKS runs (4 hl tiers + up to 2 h1l tiers; default 6)")
    args = parser.parse_args()

    args.sids = [int(x) for x in args.sids.split(",") if x.strip()] if args.sids else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    lock = _acquire_lock(out_dir)

    t_start = time.perf_counter()
    print("=== Phase 1-B T1x TS wB97X-D RKS->UKS diradical screen ===", flush=True)
    print("caliber: xc=%s basis=%s df=%s aux=%s grid=%d conv=%.0e kmode=%s" % (XC, BASIS, DF_AUXBASIS, AUXBASIS, GRID_LEVEL, CONV_TOL, HYBRID_K_MODE), flush=True)
    print("stability(aux): nroots=%d tol=%.0e stab_grid=%d max_stab_cycles=%d | criterion: e_best=min(uks_seed,uks_minao,uks_proj) < e_rks-%.0e Eh or s2_best>%.2f | seed s=%s 2nddir_s>=%g max=%d" % (STAB_NROOTS, STAB_TOL, STAB_GRID_LEVEL, MAX_STAB_CYCLES, DE_BREAK_EH, S2_BREAK, ",".join("%g" % s for s in SEED_S_VALUES), SEED_SECOND_DIR_S_MIN, args.seed_max), flush=True)
    print("npz=%s out=%s shard=%d smoke=%s sids=%s limit=%s resume=%s" % (args.npz, str(out_dir), args.shard_size, args.smoke, args.sids, args.limit, args.resume), flush=True)

    sad_cache = ElementSADCache(method="atom")
    sad_cache.load_npz("/content/work/sad_cache.npz")

    frames_all = load_ts_frames(args.npz)
    frames = select_frames(frames_all, args)
    print("loaded %d TS frames; %d selected by smoke/sids/limit" % (len(frames_all), len(frames)), flush=True)

    done = resume_scan(records_path, out_dir) if args.resume else {}
    pending = [f for f in frames if f["sample_id"] not in done]
    print("resume: done=%d pending=%d (selected=%d)" % (len(done), len(pending), len(frames)), flush=True)
    if not pending:
        print("nothing to do; exiting", flush=True)
        _release_lock(lock)
        return

    warmup_gpu()

    mode = "a" if (args.resume and records_path.exists()) else "w"
    n_done, n_fail, n_label = 0, 0, 0
    with open(records_path, mode, encoding="utf-8") as jf:
        for i, fr in enumerate(pending):
            shard_id = fr["ts_idx"] // args.shard_size
            rec, label = process_frame(fr, sad_cache, args.max_cycle, args.seed_max)
            rec["shard_id"] = shard_id
            try:
                if label is not None:
                    shard_name = update_shard(out_dir, shard_id, fr["sample_id"], label[0], label[1])
                    rec["label_written"] = True
                    rec["label_shard"] = shard_name
                    rec["label_shard_id"] = shard_id
                    rec["label_keys"] = [fr["sample_id"] + "::c_tot", fr["sample_id"] + "::c_spin"]
                    n_label += 1
            except Exception as exc:
                rec["error"] = rec["error"] or ("shard_write: %s: %s" % (type(exc).__name__, str(exc)[:300]))
                rec["complete"] = False
            jf.write(json.dumps(rec) + chr(10))
            jf.flush()
            os.fsync(jf.fileno())

            if rec["error"] or rec["oom"]:
                n_fail += 1
                print("[%d/%d] %-16s ERROR=%s" % (i + 1, len(pending), fr["sample_id"], rec["error"] or "oom"), flush=True)
            else:
                n_done += 1
                print("[%d/%d] %-16s nat=%2d nao=%4d e_rks=%s cyc=%3d e_seed=%s s2sb=%s br=%s sd=%s e_minao=%s s2m=%s initd=%s stab=%d sw=%d e_proj=%s s2=%s %s lbl=%d vram=%.2fGB w=%.1fs" % (
                    i + 1, len(pending), fr["sample_id"], rec["natoms"], rec["nao"] or -1,
                    _fmt_e(rec["e_rks_minao"]), rec["rks_cycles"] if rec["rks_cycles"] is not None else -1,
                    _fmt_e(rec["e_uks_seed_best"]),
                    ("%.3f" % rec["s2_uks_seed_best"]) if rec["s2_uks_seed_best"] is not None else "NA",
                    rec["seed_branch"] if isinstance(rec["seed_branch"], str) else "NA",
                    ("ANOM" if rec["seed_diag_anomaly"] else "ok"),
                    _fmt_e(rec["e_uks_minao"]),
                    ("%.3f" % rec["s2_uks_minao"]) if rec["s2_uks_minao"] is not None else "NA",
                    ("%.4f" % rec["init_diag"]) if rec["init_diag"] is not None else "NA",
                    int(rec["stability_available"]), int(rec["switched_to_uks"]),
                    _fmt_e(rec["e_uks_oracle"]),
                    ("%.3f" % rec["s2_uks"]) if rec["s2_uks"] is not None else "NA",
                    ("DIRAD" if rec["is_diradical"] else "ok"),
                    int(rec["label_written"]), rec["vram_gb"], rec["wall_s_total"]), flush=True)

    _release_lock(lock)
    el = time.perf_counter() - t_start
    print("=== session summary: done=%d failed=%d labels=%d elapsed=%.1f min ===" % (n_done, n_fail, n_label, el / 60.0), flush=True)


if __name__ == "__main__":
    main()
