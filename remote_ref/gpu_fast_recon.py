"""All-GPU fast RSH pseudo-Fock reconstruction module (< 0.2 s target on A100).

Enforces Master Spec v2.0 section 2.1:
  - Standardizes on compact def2-universal-jfit auxiliary basis (rejecting slow etb:*).
  - Evaluates semilocal V_xc in GPU VRAM using grid_level=1 via gpu4pyscf.dft.numint.
  - Reuses cached GPU CDERI / Int3c2eOpt tensors for J and K_RSH without CPU grid eval.
"""

from __future__ import annotations

import time
import numpy as np
from pyscf import dft, gto

from .aux_projector import aux_int1e1c


def enforce_jfit_auxbasis(auxbasis: str, allow_etb: bool = False) -> str:
    """Validate compact auxiliary basis caliber per Master Spec v2.0."""
    if auxbasis.startswith("etb:") and not allow_etb:
        raise ValueError(
            f"Auxiliary basis {auxbasis!r} is deprecated for GPU production; use 'def2-universal-jfit'."
        )
    return auxbasis


def build_gpu_coarse_grids(mol: gto.Mole, grid_level: int = 1):
    """Build GPU-resident coarse DFT grid (level=1 by default) for fast cycle-0 V_xc."""
    import gpu4pyscf.dft.gen_grid as gpug

    grids = gpug.Grids(mol)
    grids.level = grid_level
    grids.build()
    return grids


def gpu_reconstruct_rsh_dm0(
    mol: gto.Mole,
    auxmol: gto.Mole,
    c_tot,
    c_spin=None,
    dm_proj=None,
    mf_gpu=None,
    xc: str = "hyb_gga_xc_wb97x_d",
    sl_xc: str = "PBE",
    k_from_sl: bool = False,
    dm_sad=None,
    s_ao=None,
    x_orth=None,
    opt3c=None,
    opt_mol=None,
    opt_aux=None,
    coarse_grids=None,
    grid_level: int = 1,
    bs_mode: str = "hybrid_proj",
    spin_thresh: float = 1e-3,
    is_uks: bool = False,
    enforce_conservation: bool = True,
    allow_etb: bool = False,
    atomic_k_corr: bool = False,
    spin_zeeman_adapt: bool = True,
) -> dict:
    """GPU4PySCF FP64 fast reconstruction of idempotent cycle-0 density matrix dm0.

    Reuses mf_gpu.with_df cached CDERI for J[dm_sad] and K_RSH[dm_bs], evaluates
    auxmol/mol grids once per block in GPU VRAM for both sl_xc and xc when needed,
    and supports zero-endpoint k_from_sl=True (PBE coarse-grid pre-diag -> K_RSH).
    """
    import cupy as cp
    from gpu4pyscf.df import int3c2e_bdiv
    from gpu4pyscf.dft import numint as gpuni
    from gpu4pyscf.lib.cupy_helper import tag_array

    if getattr(auxmol, "nao", 0) > 4 * mol.nao and not allow_etb:
        raise ValueError(
            f"auxmol.nao={auxmol.nao} exceeds 4*mol.nao={4*mol.nao}; ensure def2-universal-jfit is used."
        )
    if bs_mode not in ("hybrid_proj", "sl_prediag"):
        raise ValueError(f"Unsupported bs_mode: {bs_mode}")

    t_start = time.perf_counter()
    c_tot_cp = cp.asarray(c_tot, dtype=cp.float64).copy()
    c_spin_cp = None if c_spin is None else cp.asarray(c_spin, dtype=cp.float64).copy()
    dm_sad_cp = None if dm_sad is None else cp.asarray(dm_sad, dtype=cp.float64)

    if s_ao is None:
        s_ao_np = mol.intor("int1e_ovlp")
        s_ao_cp = cp.asarray(s_ao_np, dtype=cp.float64)
    else:
        s_ao_cp = cp.asarray(s_ao, dtype=cp.float64)
        s_ao_np = cp.asnumpy(s_ao_cp)

    if x_orth is None:
        s_vals, s_vecs = cp.linalg.eigh(0.5 * (s_ao_cp + s_ao_cp.T))
        s_vals = cp.maximum(s_vals, 1e-12)
        x_orth_cp = s_vecs / cp.sqrt(s_vals)[None, :]
        s_half_cp = (s_vecs * cp.sqrt(s_vals)[None, :]) @ s_vecs.T
        s_inv_half_cp = x_orth_cp @ s_vecs.T
    else:
        x_orth_cp = cp.asarray(x_orth, dtype=cp.float64)
        s_half_cp = None
        s_inv_half_cp = None

    if enforce_conservation:
        q_int_cp = cp.asarray(aux_int1e1c(auxmol), dtype=cp.float64)
        q_norm2 = float(cp.dot(q_int_cp, q_int_cp))
        if q_norm2 > 0.0:
            if dm_sad_cp is not None:
                sad_ne = float(cp.einsum("ij,ij->", dm_sad_cp, s_ao_cp))
                q_tot_target = float(mol.nelectron - sad_ne)
            else:
                q_tot_target = float(mol.nelectron)
            c_tot_cp += ((q_tot_target - float(cp.dot(q_int_cp, c_tot_cp))) / q_norm2) * q_int_cp
            if is_uks and c_spin_cp is not None:
                c_spin_cp += ((float(mol.spin) - float(cp.dot(q_int_cp, c_spin_cp))) / q_norm2) * q_int_cp

    if mf_gpu is None:
        mf_gpu = (dft.UKS(mol, xc=xc) if is_uks else dft.RKS(mol, xc=xc)).density_fit(
            auxbasis="def2-universal-jkfit"
        ).to_gpu()
        mf_gpu.grids.level = grid_level
        mf_gpu.verbose = 0

    if opt3c is None:
        opt3c = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()
    if opt_mol is None:
        opt_mol = gpuni._GDFTOpt.from_mol(mol)
    if opt_aux is None:
        opt_aux = gpuni._GDFTOpt.from_mol(auxmol)
    if coarse_grids is None:
        coarse_grids = build_gpu_coarse_grids(mol, grid_level=grid_level)

    t0 = time.perf_counter()
    vj_cp = int3c2e_bdiv.contract_int3c2e_auxvec(mol, auxmol, c_tot_cp, int3c2e_opt=opt3c)
    if dm_sad_cp is not None:
        vj_sad = mf_gpu.get_j(mol, dm_sad_cp, hermi=1)
        if vj_sad.ndim == 3:
            vj_sad = vj_sad[0]
        vj_cp = vj_cp + vj_sad
    t_j = time.perf_counter() - t0

    t0 = time.perf_counter()
    ni = mf_gpu._numint
    coords_cp = cp.asarray(coarse_grids.coords, dtype=cp.float64)
    weights_cp = cp.asarray(coarse_grids.weights, dtype=cp.float64)
    ngrids = int(weights_cp.size)
    nao = int(mol.nao)
    bs = 16384

    has_spin_field = bool(
        is_uks and c_spin_cp is not None and float(cp.linalg.norm(c_spin_cp)) > spin_thresh
    )
    if dm_proj is None:
        dm_proj_cp = None
        dm_proj_is_sym = True
    else:
        dm_proj_cp = cp.asarray(dm_proj, dtype=cp.float64)
        dm_proj_is_sym = (dm_proj_cp.ndim == 2) or (
            float(cp.linalg.norm(dm_proj_cp[0] - dm_proj_cp[1])) < 1e-6
        )

    pure_semilocal_only = (dm_proj_cp is None) and (not k_from_sl)
    need_sl_prediag = bool(
        k_from_sl
        or pure_semilocal_only
        or (dm_proj_cp is not None and is_uks and has_spin_field and dm_proj_is_sym)
    )
    need_rsh_vxc = not pure_semilocal_only
    is_hyb = bool(ni.libxc.is_hybrid_xc(xc))
    is_mgga_xc = str(ni._xc_type(xc)).upper() == "MGGA"
    vxc_xc_name = sl_xc if is_mgga_xc else xc
    use_atomic_k_corr = bool(
        atomic_k_corr and k_from_sl and dm_sad_cp is not None and is_hyb and not is_mgga_xc
    )

    if is_uks:
        c_a = 0.5 * (c_tot_cp + (c_spin_cp if c_spin_cp is not None else 0.0))
        c_b = 0.5 * (c_tot_cp - (c_spin_cp if c_spin_cp is not None else 0.0))
        va_sl = cp.zeros((nao, nao), dtype=cp.float64) if need_sl_prediag else None
        vb_sl = cp.zeros((nao, nao), dtype=cp.float64) if need_sl_prediag else None
        va_rsh = cp.zeros((nao, nao), dtype=cp.float64) if need_rsh_vxc else None
        vb_rsh = cp.zeros((nao, nao), dtype=cp.float64) if need_rsh_vxc else None
    else:
        vr_sl = cp.zeros((nao, nao), dtype=cp.float64) if need_sl_prediag else None
        vr_rsh = cp.zeros((nao, nao), dtype=cp.float64) if need_rsh_vxc else None

    v_sad_pbe = cp.zeros((nao, nao), dtype=cp.float64) if use_atomic_k_corr else None
    v_sad_rsh = cp.zeros((nao, nao), dtype=cp.float64) if use_atomic_k_corr else None

    def _accum_vxc(ao_m, w_blk, v_eff, target):
        wv = v_eff * w_blk
        wv[0] *= 0.5
        aow = cp.einsum("xig,xg->ig", ao_m, wv)
        target += ao_m[0] @ aow.T

    for p0 in range(0, ngrids, bs):
        p1 = min(ngrids, p0 + bs)
        c_blk = coords_cp[p0:p1]
        w_blk = weights_cp[p0:p1]
        ao_aux = gpuni.eval_ao(auxmol, c_blk, deriv=1, gdftopt=opt_aux, transpose=False)
        ao_mol = gpuni.eval_ao(mol, c_blk, deriv=1, gdftopt=opt_mol, transpose=False)
        rho_sad = (
            gpuni.eval_rho(mol, ao_mol, dm_sad_cp, xctype="GGA", hermi=1)
            if dm_sad_cp is not None
            else None
        )
        if use_atomic_k_corr and rho_sad is not None:
            rho_sad_c = rho_sad.copy()
            ns_neg = rho_sad_c[0] < 0.0
            if cp.any(ns_neg):
                rho_sad_c[:, ns_neg] = 0.0
            _, ve_spbe = ni.eval_xc_eff(sl_xc, rho_sad_c, deriv=1, xctype="GGA", spin=0)[:2]
            _, ve_srsh = ni.eval_xc_eff(vxc_xc_name, rho_sad_c, deriv=1, xctype="GGA", spin=0)[:2]
            _accum_vxc(ao_mol, w_blk, ve_spbe, v_sad_pbe)
            _accum_vxc(ao_mol, w_blk, ve_srsh, v_sad_rsh)
        if is_uks:
            rho_a = cp.einsum("xig,i->xg", ao_aux, c_a)
            rho_b = cp.einsum("xig,i->xg", ao_aux, c_b)
            if rho_sad is not None:
                rho_a = rho_a + 0.5 * rho_sad
                rho_b = rho_b + 0.5 * rho_sad
            na_neg, nb_neg = rho_a[0] < 0.0, rho_b[0] < 0.0
            if cp.any(na_neg):
                rho_a[:, na_neg] = 0.0
            if cp.any(nb_neg):
                rho_b[:, nb_neg] = 0.0
            rho_blk = cp.stack([rho_a, rho_b], axis=0)
            if need_sl_prediag:
                _, veff_sl = ni.eval_xc_eff(sl_xc, rho_blk, deriv=1, xctype="GGA", spin=1)[:2]
                _accum_vxc(ao_mol, w_blk, veff_sl[0], va_sl)
                _accum_vxc(ao_mol, w_blk, veff_sl[1], vb_sl)
            if need_rsh_vxc:
                _, veff_rsh = ni.eval_xc_eff(vxc_xc_name, rho_blk, deriv=1, xctype="GGA", spin=1)[:2]
                _accum_vxc(ao_mol, w_blk, veff_rsh[0], va_rsh)
                _accum_vxc(ao_mol, w_blk, veff_rsh[1], vb_rsh)
        else:
            rho_r = cp.einsum("xig,i->xg", ao_aux, c_tot_cp)
            if rho_sad is not None:
                rho_r = rho_r + rho_sad
            nr_neg = rho_r[0] < 0.0
            if cp.any(nr_neg):
                rho_r[:, nr_neg] = 0.0
            if need_sl_prediag:
                _, veff_sl = ni.eval_xc_eff(sl_xc, rho_r, deriv=1, xctype="GGA", spin=0)[:2]
                _accum_vxc(ao_mol, w_blk, veff_sl, vr_sl)
            if need_rsh_vxc:
                _, veff_rsh = ni.eval_xc_eff(vxc_xc_name, rho_r, deriv=1, xctype="GGA", spin=0)[:2]
                _accum_vxc(ao_mol, w_blk, veff_rsh, vr_rsh)

    vxc_sl_cp = (
        cp.stack([va_sl + va_sl.T, vb_sl + vb_sl.T], axis=0)
        if (is_uks and need_sl_prediag)
        else ((vr_sl + vr_sl.T) if need_sl_prediag else None)
    )
    if pure_semilocal_only:
        vxc_cp = vxc_sl_cp
    else:
        vxc_cp = (
            cp.stack([va_rsh + va_rsh.T, vb_rsh + vb_rsh.T], axis=0)
            if is_uks
            else (vr_rsh + vr_rsh.T)
        )
    t_vxc = time.perf_counter() - t0

    hcore_cp = cp.asarray(mf_gpu.get_hcore(), dtype=cp.float64)

    def _diag_fock(fmat_cp: cp.ndarray, nocc: int):
        f_orth = x_orth_cp.T @ fmat_cp @ x_orth_cp
        f_orth = 0.5 * (f_orth + f_orth.T)
        w, c_orth = cp.linalg.eigh(f_orth)
        c_ao = x_orth_cp @ c_orth
        dm_raw = c_ao[:, :nocc] @ c_ao[:, :nocc].T
        return dm_raw, c_ao, w

    def _purify_single_gpu(dm_s_cp: cp.ndarray, nocc: int):
        nonlocal s_half_cp, s_inv_half_cp
        if s_half_cp is None:
            sv, svec = cp.linalg.eigh(0.5 * (s_ao_cp + s_ao_cp.T))
            sv = cp.maximum(sv, 1e-12)
            s_half_cp = (svec * cp.sqrt(sv)[None, :]) @ svec.T
            s_inv_half_cp = (svec / cp.sqrt(sv)[None, :]) @ svec.T
        p_orth = s_half_cp @ dm_s_cp @ s_half_cp
        p_orth = 0.5 * (p_orth + p_orth.T)
        w, v = cp.linalg.eigh(p_orth)
        v_occ = v[:, ::-1][:, :nocc]
        c_occ = s_inv_half_cp @ v_occ
        return c_occ @ c_occ.T, c_occ

    t0 = time.perf_counter()
    bs_triggered = False
    dm_bs_cp = None

    def _eval_rsh_k(dm_in):
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
        if abs(omega) < 1e-10:
            return mf_gpu.get_k(mol, dm_in, hermi=1) * hyb
        if abs(alpha) < 1e-10:
            return mf_gpu.get_k(mol, dm_in, hermi=1, omega=-omega) * hyb
        if abs(hyb) < 1e-10:
            return mf_gpu.get_k(mol, dm_in, hermi=1, omega=omega) * alpha
        return (
            mf_gpu.get_k(mol, dm_in, hermi=1) * hyb
            + mf_gpu.get_k(mol, dm_in, hermi=1, omega=omega) * (alpha - hyb)
        )

    atomic_k_delta = 0.0
    if use_atomic_k_corr:
        # alpha_x (K[D_SAD] - V_x,PBE[rho_SAD]) correction via full free-atom difference
        # Per-spin exchange on unpolarized D_SAD equals 0.5 * K[D_SAD] for both RKS & UKS.
        v_sad_diff = (v_sad_rsh + v_sad_rsh.T) - (v_sad_pbe + v_sad_pbe.T)
        vk_sad_tot = _eval_rsh_k(dm_sad_cp)
        if vk_sad_tot.ndim == 3:
            vk_sad_tot = vk_sad_tot[0]
        atomic_k_delta = v_sad_diff - 0.5 * vk_sad_tot

    chosen_zeeman_lam = 1.0
    if k_from_sl:
        if is_uks:
            na, nb = mol.nelec
            if spin_zeeman_adapt and mol.spin == 0 and has_spin_field:
                # Zero-Fock Adaptive Spin-Zeeman Pre-Diagonalization:
                # Semilocal PBE underestimates RSH spin-exchange splitting; scan lambda in (1, 2, 3, 5)
                # via cheap eigh (~2 ms) until <S^2>_sl opens cleanly, then evaluate UNSCALED exact RSH Fock.
                favg = hcore_cp + vj_cp + 0.5 * (vxc_sl_cp[0] + vxc_sl_cp[1]) + atomic_k_delta
                fsp = 0.5 * (vxc_sl_cp[0] - vxc_sl_cp[1])
                best_cand = None
                for lam in (1.0, 2.0, 3.0, 5.0):
                    da_c, ca_c, _ = _diag_fock(favg + lam * fsp, na)
                    db_c, cb_c, _ = _diag_fock(favg - lam * fsp, nb)
                    ov_ab = ca_c[:, :na].T @ s_ao_cp @ cb_c[:, :nb]
                    s2_c = float(na - cp.sum(ov_ab * ov_ab))
                    if best_cand is None or (s2_c <= 1.35 and s2_c > best_cand[1]):
                        best_cand = (lam, s2_c, da_c, db_c, ca_c, cb_c)
                    if 0.55 <= s2_c <= 1.35:
                        break
                chosen_zeeman_lam, _, dm_sl_a, dm_sl_b, ca_sl, cb_sl = best_cand
            else:
                dm_sl_a, ca_sl, _ = _diag_fock(hcore_cp + vj_cp + vxc_sl_cp[0] + atomic_k_delta, na)
                dm_sl_b, cb_sl, _ = _diag_fock(hcore_cp + vj_cp + vxc_sl_cp[1] + atomic_k_delta, nb)
            mo_occ_sl = cp.zeros((2, nao), dtype=cp.float64)
            mo_occ_sl[0, :na] = 1.0
            mo_occ_sl[1, :nb] = 1.0
            dm_bs_cp = tag_array(
                cp.stack([dm_sl_a, dm_sl_b], axis=0),
                mo_coeff=cp.stack([ca_sl, cb_sl], axis=0),
                mo_occ=mo_occ_sl,
            )
            bs_triggered = has_spin_field
            if chosen_zeeman_lam > 1.0:
                # Re-evaluate unscaled J + V_xc(target) from symmetry-broken dm_bs_cp on coarse grid
                vj_cp = mf_gpu.get_j(mol, dm_sl_a + dm_sl_b, hermi=1)
                if vj_cp.ndim == 3:
                    vj_cp = vj_cp[0]
                _, _, vxc_cp = ni.nr_uks(mol, coarse_grids, vxc_xc_name, dm_bs_cp)
        else:
            nocc = mol.nelectron // 2
            dm_sl_raw, c_sl, _ = _diag_fock(hcore_cp + vj_cp + vxc_sl_cp + atomic_k_delta, nocc)
            mo_occ_sl = cp.zeros(nao, dtype=cp.float64)
            mo_occ_sl[:nocc] = 2.0
            dm_bs_cp = tag_array(2.0 * dm_sl_raw, mo_coeff=c_sl, mo_occ=mo_occ_sl)
    elif dm_proj_cp is not None:
        if is_uks and has_spin_field and dm_proj_is_sym:
            bs_triggered = True
            na, nb = mol.nelec
            dm_sl_a, ca_sl, _ = _diag_fock(hcore_cp + vj_cp + vxc_sl_cp[0], na)
            dm_sl_b, cb_sl, _ = _diag_fock(hcore_cp + vj_cp + vxc_sl_cp[1], nb)
            mo_occ_sl = cp.zeros((2, nao), dtype=cp.float64)
            mo_occ_sl[0, :na] = 1.0
            mo_occ_sl[1, :nb] = 1.0
            if bs_mode == "sl_prediag":
                dm_bs_cp = tag_array(
                    cp.stack([dm_sl_a, dm_sl_b], axis=0),
                    mo_coeff=cp.stack([ca_sl, cb_sl], axis=0),
                    mo_occ=mo_occ_sl,
                )
            else:
                dm_tot = dm_proj_cp if dm_proj_cp.ndim == 2 else (dm_proj_cp[0] + dm_proj_cp[1])
                d_spin = dm_sl_a - dm_sl_b
                dm_a_bs, ca_bs = _purify_single_gpu(0.5 * dm_tot + 0.5 * d_spin, na)
                dm_b_bs, cb_bs = _purify_single_gpu(0.5 * dm_tot - 0.5 * d_spin, nb)
                if na == nb:
                    c_all_a = cp.pad(ca_bs, ((0, 0), (0, nao - na)))
                    c_all_b = cp.pad(cb_bs, ((0, 0), (0, nao - nb)))
                    dm_bs_cp = tag_array(
                        cp.stack([dm_a_bs, dm_b_bs], axis=0),
                        mo_coeff=cp.stack([c_all_a, c_all_b], axis=0),
                        mo_occ=mo_occ_sl,
                    )
                else:
                    dm_bs_cp = cp.stack([dm_a_bs, dm_b_bs], axis=0)
        elif is_uks:
            dm_bs_cp = (
                cp.stack([0.5 * dm_proj_cp, 0.5 * dm_proj_cp], axis=0)
                if dm_proj_cp.ndim == 2
                else dm_proj_cp
            )
        else:
            dm_bs_cp = dm_proj_cp if dm_proj_cp.ndim == 2 else (dm_proj_cp[0] + dm_proj_cp[1])

    vk_cp = _eval_rsh_k(dm_bs_cp) if (dm_bs_cp is not None and is_hyb) else None
    t_k = time.perf_counter() - t0

    t0 = time.perf_counter()
    if is_uks:
        na, nb = mol.nelec
        fa = hcore_cp + vj_cp + vxc_cp[0] - (vk_cp[0] if vk_cp is not None else 0.0)
        fb = hcore_cp + vj_cp + vxc_cp[1] - (vk_cp[1] if vk_cp is not None else 0.0)
        dma, ca, _ = _diag_fock(fa, na)
        dmb, cb, _ = _diag_fock(fb, nb)
        mo_occ = cp.zeros((2, nao), dtype=cp.float64)
        mo_occ[0, :na] = 1.0
        mo_occ[1, :nb] = 1.0
        dm0_cp = tag_array(cp.stack([dma, dmb], axis=0), mo_coeff=cp.stack([ca, cb], axis=0), mo_occ=mo_occ)
        fock_cp = cp.stack([fa, fb], axis=0)
    else:
        fock_cp = hcore_cp + vj_cp + vxc_cp - (0.5 * vk_cp if vk_cp is not None else 0.0)
        nocc = mol.nelectron // 2
        dm_raw, ca, _ = _diag_fock(fock_cp, nocc)
        mo_occ = cp.zeros(nao, dtype=cp.float64)
        mo_occ[:nocc] = 2.0
        dm0_cp = tag_array(2.0 * dm_raw, mo_coeff=ca, mo_occ=mo_occ)
    cp.cuda.Stream.null.synchronize()
    t_diag = time.perf_counter() - t0

    return {
        "dm0_cp": dm0_cp,
        "fock_cp": fock_cp,
        "bs_triggered": bs_triggered,
        "zeeman_lam": chosen_zeeman_lam,
        "timings": {
            "j_s": t_j,
            "vxc_s": t_vxc,
            "k_s": t_k,
            "diag_s": t_diag,
            "total_s": time.perf_counter() - t_start,
        },
    }


def gpu_dm_to_aux_coeffs(
    mol: gto.Mole,
    auxmol: gto.Mole,
    dm,
    dm_sad=None,
    s_ao=None,
    opt3c=None,
    enforce_conservation: bool = True,
    reg: float = 1e-10,
) -> dict:
    """All-GPU Coulomb-metric projection matching aux_projector.dm_to_aux_coeffs (~100-300x faster on large AOs)."""
    import cupy as cp
    from gpu4pyscf.df import int3c2e_bdiv

    dm_cp = cp.asarray(dm, dtype=cp.float64)
    is_uks = dm_cp.ndim == 3 and dm_cp.shape[0] == 2
    if is_uks:
        dm_tot = dm_cp[0] + dm_cp[1]
        dm_spin = dm_cp[0] - dm_cp[1]
    else:
        if dm_cp.ndim != 2:
            raise ValueError(f"Expected 2D RKS or (2, nao, nao) UKS dm, got {dm_cp.shape}")
        dm_tot = dm_cp
        dm_spin = None

    s_ao_cp = cp.asarray(mol.intor("int1e_ovlp") if s_ao is None else s_ao, dtype=cp.float64)
    nelec_tot = float(cp.einsum("ij,ij->", dm_tot, s_ao_cp))
    if dm_sad is not None:
        ddm_tot = dm_tot - cp.asarray(dm_sad, dtype=cp.float64)
        q_tot_target = float(cp.einsum("ij,ij->", ddm_tot, s_ao_cp))
    else:
        ddm_tot = dm_tot
        q_tot_target = nelec_tot

    if opt3c is None:
        opt3c = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()

    m_aux = int3c2e_bdiv.int2c2e(auxmol)
    m_aux[cp.diag_indices(auxmol.nao)] += reg
    rhs_tot = int3c2e_bdiv.contract_int3c2e_dm(mol, auxmol, ddm_tot, hermi=1, int3c2e_opt=opt3c)

    if is_uks:
        q_spin_target = float(cp.einsum("ij,ij->", dm_spin, s_ao_cp))
        rhs_spin = int3c2e_bdiv.contract_int3c2e_dm(mol, auxmol, dm_spin, hermi=1, int3c2e_opt=opt3c)
        sol_mat = cp.linalg.solve(m_aux, cp.column_stack([rhs_tot, rhs_spin]))
        c_tot_cp = sol_mat[:, 0]
        c_spin_cp = sol_mat[:, 1]
    else:
        q_spin_target = 0.0
        c_tot_cp = cp.linalg.solve(m_aux, rhs_tot)
        c_spin_cp = None

    if enforce_conservation:
        q_int_cp = cp.asarray(aux_int1e1c(auxmol), dtype=cp.float64)
        q_norm2 = float(cp.dot(q_int_cp, q_int_cp))
        if q_norm2 > 0.0:
            c_tot_cp = c_tot_cp + ((q_tot_target - float(cp.dot(q_int_cp, c_tot_cp))) / q_norm2) * q_int_cp
            if is_uks and c_spin_cp is not None:
                c_spin_cp = c_spin_cp + ((q_spin_target - float(cp.dot(q_int_cp, c_spin_cp))) / q_norm2) * q_int_cp

    return {
        "c_tot": cp.asnumpy(c_tot_cp).astype(np.float64),
        "c_spin": cp.asnumpy(c_spin_cp).astype(np.float64) if c_spin_cp is not None else None,
        "c_tot_cp": c_tot_cp,
        "c_spin_cp": c_spin_cp,
        "q_tot_target": q_tot_target,
        "q_spin_target": q_spin_target,
        "nelec_tot": nelec_tot,
        "is_uks": is_uks,
        "used_sad": dm_sad is not None,
        "metric": "coulomb",
    }
