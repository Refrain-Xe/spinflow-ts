"""Dual-spin auxiliary-basis projector with AO-space SAD subtraction and exact conservation."""

from __future__ import annotations

import time
from typing import Sequence
import numpy as np
import scipy.linalg
from pyscf import dft, gto, lib
from pyscf.df import addons, aug_etb, incore
from pyscf.dft.numint import eval_ao, eval_rho

from .virtual_nodes import DEFAULT_VIRTUAL_BASIS_STR, parse_virtual_basis


def build_auxmol(
    mol: gto.Mole,
    auxbasis: str = "def2-universal-jfit",
    virtual_coords: Sequence[Sequence[float]] | np.ndarray | None = None,
    virtual_basis_str: str = DEFAULT_VIRTUAL_BASIS_STR,
) -> gto.Mole:
    """Build auxiliary gto.Mole, supporting 'etb:<beta>' and optional ghost midpoint nodes."""
    if auxbasis.startswith("etb:"):
        beta = float(auxbasis.split(":", 1)[1])
        base_basis = aug_etb(mol, beta)
    else:
        base_basis = auxbasis

    base_aux = addons.make_auxmol(mol, auxbasis=base_basis)
    if virtual_coords is None or len(virtual_coords) == 0:
        return base_aux

    vcoords = np.asarray(virtual_coords, dtype=np.float64)
    atoms: list[tuple[str, list[float]]] = [
        (base_aux.atom_symbol(i), base_aux.atom_coord(i, unit="Angstrom").tolist())
        for i in range(base_aux.natm)
    ]
    basis_dict = dict(base_aux._basis)
    basis_dict["X"] = parse_virtual_basis(virtual_basis_str)
    for pt in vcoords:
        atoms.append(("X", [float(pt[0]), float(pt[1]), float(pt[2])]))

    aux_ghost = gto.Mole()
    aux_ghost.atom = atoms
    aux_ghost.basis = basis_dict
    aux_ghost.unit = "Angstrom"
    aux_ghost.charge = base_aux.charge
    aux_ghost.spin = base_aux.spin
    aux_ghost.cart = base_aux.cart
    if base_aux.ecp:
        aux_ghost.ecp = base_aux.ecp
    aux_ghost.verbose = 0
    aux_ghost.build()
    return aux_ghost


def aux_int1e1c(auxmol: gto.Mole) -> np.ndarray:
    r"""Analytical integral \int \chi_p(r) d^3r for every spherical GTO in auxmol."""
    if auxmol.cart:
        raise NotImplementedError("aux_int1e1c supports spherical GTOs only")
    vals: list[float] = []
    inv_sqrt4pi = 1.0 / np.sqrt(4.0 * np.pi)
    for ib in range(auxmol.nbas):
        l = auxmol.bas_angular(ib)
        nctr = auxmol.bas_nctr(ib)
        if l == 0:
            exps = auxmol.bas_exp(ib)
            coeffs = auxmol.bas_ctr_coeff(ib)
            norms = gto.mole.gto_norm(0, exps)
            raw_int = (np.pi / exps) ** 1.5
            for ic in range(nctr):
                vals.append(float(np.sum(coeffs[:, ic] * norms * raw_int) * inv_sqrt4pi))
        else:
            vals.extend([0.0] * (nctr * (2 * l + 1)))
    return np.asarray(vals, dtype=np.float64)


def enforce_linear_conservation(
    coeffs: np.ndarray,
    q_int: np.ndarray,
    target_integral: float,
) -> np.ndarray:
    """Project coeffs onto {c : q_int @ c == target_integral} adjusting l=0 channels only."""
    q_norm2 = float(np.dot(q_int, q_int))
    if q_norm2 <= 0.0:
        return coeffs.copy()
    delta = float(target_integral) - float(np.dot(q_int, coeffs))
    return coeffs + (delta / q_norm2) * q_int


def _pack_sym_dm_for_s2ij(dm_sym: np.ndarray) -> np.ndarray:
    dm_s = 0.5 * (dm_sym + dm_sym.T)
    nao = dm_s.shape[0]
    packed = lib.pack_tril(2.0 * dm_s)
    diag_idx = np.arange(nao)
    packed[diag_idx * (diag_idx + 3) // 2] *= 0.5
    return packed


def _chunked_3c_rhs(
    mol: gto.Mole,
    auxmol: gto.Mole,
    dm_list: list[np.ndarray],
    intor: str,
    aux_shell_chunk: int = 64,
) -> list[np.ndarray]:
    """Contract (ij|P) with symmetric density matrices in memory-bounded aux-shell chunks."""
    packed_dms = [_pack_sym_dm_for_s2ij(dm) for dm in dm_list]
    rhs_chunks: list[list[np.ndarray]] = [[] for _ in dm_list]
    for sh0 in range(0, auxmol.nbas, aux_shell_chunk):
        sh1 = min(auxmol.nbas, sh0 + aux_shell_chunk)
        eri3c = incore.aux_e2(
            mol,
            auxmol,
            intor=intor,
            aosym="s2ij",
            shls_slice=(0, mol.nbas, 0, mol.nbas, sh0, sh1),
        )
        for k, dm_p in enumerate(packed_dms):
            rhs_chunks[k].append(dm_p @ eri3c)
    return [np.concatenate(chunks, axis=0) for chunks in rhs_chunks]


def _chunked_3c_jmat(
    mol: gto.Mole,
    auxmol: gto.Mole,
    c_tot: np.ndarray,
    aux_shell_chunk: int = 64,
) -> np.ndarray:
    """Contract J_ij = sum_P (ij|P) c_P without allocating full (nao^2, naux)."""
    ao_loc = auxmol.ao_loc_nr()
    nao = mol.nao
    vj_tril = np.zeros(nao * (nao + 1) // 2, dtype=np.float64)
    for sh0 in range(0, auxmol.nbas, aux_shell_chunk):
        sh1 = min(auxmol.nbas, sh0 + aux_shell_chunk)
        p0, p1 = int(ao_loc[sh0]), int(ao_loc[sh1])
        eri3c = incore.aux_e2(
            mol,
            auxmol,
            intor="int3c2e",
            aosym="s2ij",
            shls_slice=(0, mol.nbas, 0, mol.nbas, sh0, sh1),
        )
        vj_tril += eri3c @ c_tot[p0:p1]
    return lib.unpack_tril(vj_tril)


def _solve_spd_regularized(
    mat: np.ndarray,
    rhs: np.ndarray,
    reg: float = 1e-10,
) -> np.ndarray:
    """Solve regularized positive-(semi)definite linear system with lstsq fallback."""
    n = mat.shape[0]
    mat_reg = mat.copy()
    mat_reg[np.diag_indices(n)] += reg
    try:
        return scipy.linalg.solve(mat_reg, rhs, assume_a="pos")
    except scipy.linalg.LinAlgError:
        sol, _, _, _ = np.linalg.lstsq(mat_reg, rhs, rcond=1e-10)
        return sol


def dm_to_aux_coeffs(
    mol: gto.Mole,
    auxmol: gto.Mole,
    dm: np.ndarray | tuple[np.ndarray, np.ndarray],
    dm_sad: np.ndarray | None = None,
    metric: str = "coulomb",
    enforce_conservation: bool = True,
    reg: float = 1e-10,
) -> dict:
    """Project RKS or UKS density matrix onto auxiliary basis (using AO-space SAD subtraction)."""
    dm_arr = np.asarray(dm, dtype=np.float64)
    is_uks = dm_arr.ndim == 3 and dm_arr.shape[0] == 2
    if is_uks:
        dm_a, dm_b = dm_arr[0], dm_arr[1]
        dm_tot = dm_a + dm_b
        dm_spin = dm_a - dm_b
    else:
        if dm_arr.ndim != 2:
            raise ValueError(f"Expected 2D RKS or (2, nao, nao) UKS dm, got {dm_arr.shape}")
        dm_tot = dm_arr
        dm_spin = None

    s_ao = mol.intor("int1e_ovlp")
    nelec_tot = float(np.einsum("ij,ij->", dm_tot, s_ao))
    if dm_sad is not None:
        ddm_tot = dm_tot - np.asarray(dm_sad, dtype=np.float64)
        q_tot_target = float(np.einsum("ij,ij->", ddm_tot, s_ao))
    else:
        ddm_tot = dm_tot
        q_tot_target = nelec_tot

    if metric == "coulomb":
        intor3 = "int3c2e"
        m_aux = auxmol.intor("int2c2e")
    elif metric == "overlap":
        intor3 = "int3c1e"
        m_aux = auxmol.intor("int1e_ovlp")
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    dm_list = [ddm_tot] + ([dm_spin] if is_uks else [])
    rhs_list = _chunked_3c_rhs(mol, auxmol, dm_list, intor=intor3)
    rhs_mat = np.column_stack(rhs_list)
    sol_mat = _solve_spd_regularized(m_aux, rhs_mat, reg=reg)

    q_int = aux_int1e1c(auxmol)
    c_tot = sol_mat[:, 0]
    if enforce_conservation:
        c_tot = enforce_linear_conservation(c_tot, q_int, q_tot_target)

    c_spin = None
    q_spin_target = 0.0
    if is_uks:
        q_spin_target = float(np.einsum("ij,ij->", dm_spin, s_ao))
        c_spin = sol_mat[:, 1]
        if enforce_conservation:
            c_spin = enforce_linear_conservation(c_spin, q_int, q_spin_target)

    return {
        "c_tot": c_tot,
        "c_spin": c_spin,
        "q_tot_target": q_tot_target,
        "q_spin_target": q_spin_target,
        "nelec_tot": nelec_tot,
        "is_uks": is_uks,
        "used_sad": dm_sad is not None,
        "metric": metric,
    }


def _build_target_mf(
    mol: gto.Mole,
    xc: str,
    is_uks: bool,
    with_df: bool,
    df_auxbasis: str,
    grid_level: int,
):
    mf = dft.UKS(mol, xc=xc) if is_uks else dft.RKS(mol, xc=xc)
    if with_df:
        mf = mf.density_fit(auxbasis=df_auxbasis)
    mf.grids.level = grid_level
    mf.grids.build()
    mf.verbose = 0
    return mf


def _eval_vxc_from_aux(
    mol: gto.Mole,
    auxmol: gto.Mole,
    mf,
    xc_eval: str,
    c_tot: np.ndarray,
    c_spin: np.ndarray | None,
    dm_sad: np.ndarray | None,
    is_uks: bool,
    block_size: int = 20000,
):
    ni = mf._numint
    xctype = ni._xc_type(xc_eval)
    if xctype not in ("LDA", "GGA"):
        raise NotImplementedError(f"Phase 0 projector currently supports LDA/GGA/hybrid-GGA, got {xctype}")
    ao_deriv = 0 if xctype == "LDA" else 1

    coords = mf.grids.coords
    weights = mf.grids.weights
    ngrids = weights.size
    nao = mol.nao

    if is_uks:
        c_a = 0.5 * (c_tot + (c_spin if c_spin is not None else 0.0))
        c_b = 0.5 * (c_tot - (c_spin if c_spin is not None else 0.0))
        vxc_a = np.zeros((nao, nao), dtype=np.float64)
        vxc_b = np.zeros((nao, nao), dtype=np.float64)
    else:
        vxc_r = np.zeros((nao, nao), dtype=np.float64)

    nelec_grid = 0.0
    for p0 in range(0, ngrids, block_size):
        p1 = min(ngrids, p0 + block_size)
        c_blk = coords[p0:p1]
        w_blk = weights[p0:p1]

        ao_aux = eval_ao(auxmol, c_blk, deriv=ao_deriv)
        ao_mol = eval_ao(mol, c_blk, deriv=ao_deriv)

        if dm_sad is not None:
            rho_sad = eval_rho(mol, ao_mol, dm_sad, xctype=xctype, hermi=1)
        else:
            rho_sad = None

        if is_uks:
            if ao_deriv == 0:
                rho_a = ao_aux @ c_a
                rho_b = ao_aux @ c_b
                if rho_sad is not None:
                    rho_a = rho_a + 0.5 * rho_sad
                    rho_b = rho_b + 0.5 * rho_sad
                rho_a = np.clip(rho_a, 0.0, None)
                rho_b = np.clip(rho_b, 0.0, None)
                nelec_grid += float((rho_a + rho_b) @ w_blk)
                rho_blk = np.stack([rho_a[None, :], rho_b[None, :]], axis=0)
            else:
                rho_a = np.einsum("xgi,i->xg", ao_aux, c_a)
                rho_b = np.einsum("xgi,i->xg", ao_aux, c_b)
                if rho_sad is not None:
                    rho_a = rho_a + 0.5 * rho_sad
                    rho_b = rho_b + 0.5 * rho_sad
                neg_a = rho_a[0] < 0.0
                neg_b = rho_b[0] < 0.0
                if np.any(neg_a):
                    rho_a[:, neg_a] = 0.0
                if np.any(neg_b):
                    rho_b[:, neg_b] = 0.0
                nelec_grid += float((rho_a[0] + rho_b[0]) @ w_blk)
                rho_blk = np.stack([rho_a, rho_b], axis=0)

            _, v_eff = ni.eval_xc_eff(xc_eval, rho_blk, deriv=1, xctype=xctype, spin=1)[:2]
            if ao_deriv == 0:
                wv_a = v_eff[0, 0] * w_blk
                wv_b = v_eff[1, 0] * w_blk
                vxc_a += ao_mol.T @ (ao_mol * wv_a[:, None])
                vxc_b += ao_mol.T @ (ao_mol * wv_b[:, None])
            else:
                for s_idx, vacc in ((0, vxc_a), (1, vxc_b)):
                    wv = v_eff[s_idx] * w_blk
                    wv[0] *= 0.5
                    aow = np.einsum("xgi,xg->gi", ao_mol, wv)
                    vacc += ao_mol[0].T @ aow
        else:
            if ao_deriv == 0:
                rho_r = ao_aux @ c_tot
                if rho_sad is not None:
                    rho_r = rho_r + rho_sad
                rho_r = np.clip(rho_r, 0.0, None)
                nelec_grid += float(rho_r @ w_blk)
                rho_blk = rho_r[None, :]
            else:
                rho_r = np.einsum("xgi,i->xg", ao_aux, c_tot)
                if rho_sad is not None:
                    rho_r = rho_r + rho_sad
                neg_r = rho_r[0] < 0.0
                if np.any(neg_r):
                    rho_r[:, neg_r] = 0.0
                nelec_grid += float(rho_r[0] @ w_blk)
                rho_blk = rho_r

            _, v_eff = ni.eval_xc_eff(xc_eval, rho_blk, deriv=1, xctype=xctype, spin=0)[:2]
            if ao_deriv == 0:
                wv = v_eff[0] * w_blk
                vxc_r += ao_mol.T @ (ao_mol * wv[:, None])
            else:
                wv = v_eff * w_blk
                wv[0] *= 0.5
                aow = np.einsum("xgi,xg->gi", ao_mol, wv)
                vxc_r += ao_mol[0].T @ aow

    if is_uks:
        if ao_deriv > 0:
            vxc_a = vxc_a + vxc_a.T
            vxc_b = vxc_b + vxc_b.T
        else:
            vxc_a = 0.5 * (vxc_a + vxc_a.T)
            vxc_b = 0.5 * (vxc_b + vxc_b.T)
        return np.stack([vxc_a, vxc_b], axis=0), nelec_grid
    else:
        if ao_deriv > 0:
            vxc_r = vxc_r + vxc_r.T
        else:
            vxc_r = 0.5 * (vxc_r + vxc_r.T)
        return vxc_r, nelec_grid


def aux_coeffs_to_dm0(
    mol: gto.Mole,
    auxmol: gto.Mole,
    c_tot: np.ndarray,
    c_spin: np.ndarray | None = None,
    xc: str = "hyb_gga_xc_wb97x_d",
    dm_sad: np.ndarray | None = None,
    is_uks: bool = False,
    hybrid_k_mode: str = "sad_k",
    with_df: bool = True,
    df_auxbasis: str = "def2-universal-jfit",
    grid_level: int = 3,
    block_size: int = 20000,
    enforce_conservation: bool = True,
    q_tot_target: float | None = None,
    q_spin_target: float | None = None,
) -> dict:
    """Reconstruct idempotent dm0 from auxiliary coefficients via single pseudo-Fock solve."""
    t_start = time.perf_counter()
    c_tot = np.asarray(c_tot, dtype=np.float64).copy()
    c_spin_arr = None if c_spin is None else np.asarray(c_spin, dtype=np.float64).copy()

    s_ao = mol.intor("int1e_ovlp")
    if enforce_conservation:
        q_int = aux_int1e1c(auxmol)
        if q_tot_target is None:
            if dm_sad is not None:
                sad_ne = float(np.einsum("ij,ij->", dm_sad, s_ao))
                q_tot_target = float(mol.nelectron - sad_ne)
            else:
                q_tot_target = float(mol.nelectron)
        c_tot = enforce_linear_conservation(c_tot, q_int, q_tot_target)
        if is_uks and c_spin_arr is not None:
            if q_spin_target is None:
                q_spin_target = float(mol.spin)
            c_spin_arr = enforce_linear_conservation(c_spin_arr, q_int, q_spin_target)

    mf = _build_target_mf(mol, xc=xc, is_uks=is_uks, with_df=with_df, df_auxbasis=df_auxbasis, grid_level=grid_level)
    ni = mf._numint

    t0 = time.perf_counter()
    vj = _chunked_3c_jmat(mol, auxmol, c_tot)
    if dm_sad is not None:
        vj = vj + mf.get_j(mol, np.asarray(dm_sad, dtype=np.float64), hermi=1)
    t_j = time.perf_counter() - t0

    if hybrid_k_mode not in ("pure_gga", "sad_k", "atomic_k_corr", "none"):
        raise ValueError(f"Unknown hybrid_k_mode: {hybrid_k_mode}")

    is_hyb = bool(ni.libxc.is_hybrid_xc(xc))
    use_pure_gga = hybrid_k_mode == "pure_gga"
    use_atomic_k_corr = hybrid_k_mode == "atomic_k_corr" and is_hyb
    xc_eval = "PBE" if (use_pure_gga or use_atomic_k_corr) else xc

    t0 = time.perf_counter()
    vxc, nelec_grid = _eval_vxc_from_aux(
        mol=mol,
        auxmol=auxmol,
        mf=mf,
        xc_eval=xc_eval,
        c_tot=c_tot,
        c_spin=c_spin_arr,
        dm_sad=dm_sad,
        is_uks=is_uks,
        block_size=block_size,
    )
    t_vxc = time.perf_counter() - t0

    t0 = time.perf_counter()
    vk = None
    if (not use_pure_gga) and is_hyb:
        if hybrid_k_mode == "sad_k":
            if dm_sad is not None:
                dm_base = np.asarray(dm_sad, dtype=np.float64)
            else:
                dm_base = np.asarray(mf.init_guess_by_minao(mol), dtype=np.float64)
                if dm_base.ndim == 3:
                    dm_base = dm_base[0] + dm_base[1]
            dm_k_ref = np.stack([0.5 * dm_base, 0.5 * dm_base], axis=0) if is_uks else dm_base
        elif hybrid_k_mode == "atomic_k_corr":
            if dm_sad is not None:
                dm_base = np.asarray(dm_sad, dtype=np.float64)
            else:
                dm_base = np.asarray(mf.init_guess_by_atom(mol), dtype=np.float64)
                if dm_base.ndim == 3:
                    dm_base = dm_base[0] + dm_base[1]
            dm_k_ref = np.stack([0.5 * dm_base, 0.5 * dm_base], axis=0) if is_uks else dm_base
            if is_uks:
                _, _, vxc_pbe_sad = ni.nr_uks(mol, mf.grids, "PBE", dm_k_ref)
                _, _, vxc_hyb_sad = ni.nr_uks(mol, mf.grids, xc, dm_k_ref)
            else:
                _, _, vxc_pbe_sad = ni.nr_rks(mol, mf.grids, "PBE", dm_k_ref)
                _, _, vxc_hyb_sad = ni.nr_rks(mol, mf.grids, xc, dm_k_ref)
            vxc = vxc - vxc_pbe_sad + vxc_hyb_sad
        else:
            dm_k_ref = None

        if dm_k_ref is not None:
            omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
            if abs(omega) < 1e-10:
                vk = mf.get_k(mol, dm_k_ref, hermi=1) * hyb
            elif abs(alpha) < 1e-10:
                vk = mf.get_k(mol, dm_k_ref, hermi=1, omega=-omega) * hyb
            elif abs(hyb) < 1e-10:
                vk = mf.get_k(mol, dm_k_ref, hermi=1, omega=omega) * alpha
            else:
                vk = mf.get_k(mol, dm_k_ref, hermi=1) * hyb
                vk = vk + mf.get_k(mol, dm_k_ref, hermi=1, omega=omega) * (alpha - hyb)
    t_k = time.perf_counter() - t0

    t0 = time.perf_counter()
    hcore = mf.get_hcore()
    if is_uks:
        fock_a = hcore + vj + vxc[0] - (vk[0] if vk is not None else 0.0)
        fock_b = hcore + vj + vxc[1] - (vk[1] if vk is not None else 0.0)
        n_a, n_b = mol.nelec
        ea, ca = scipy.linalg.eigh(fock_a, s_ao)
        eb, cb = scipy.linalg.eigh(fock_b, s_ao)
        dm0_a = ca[:, :n_a] @ ca[:, :n_a].T
        dm0_b = cb[:, :n_b] @ cb[:, :n_b].T
        dm0 = np.stack([dm0_a, dm0_b], axis=0)
        fock = np.stack([fock_a, fock_b], axis=0)
        mo_energy = np.stack([ea, eb], axis=0)
        mo_coeff = np.stack([ca, cb], axis=0)
    else:
        fock = hcore + vj + vxc - (0.5 * vk if vk is not None else 0.0)
        nocc = mol.nelectron // 2
        e, c = scipy.linalg.eigh(fock, s_ao)
        dm0 = 2.0 * (c[:, :nocc] @ c[:, :nocc].T)
        mo_energy = e
        mo_coeff = c
    t_diag = time.perf_counter() - t0

    return {
        "dm0": dm0,
        "fock": fock,
        "mo_energy": mo_energy,
        "mo_coeff": mo_coeff,
        "nelec_grid": nelec_grid,
        "timings": {
            "j_s": t_j,
            "vxc_s": t_vxc,
            "k_s": t_k,
            "diag_s": t_diag,
            "total_s": time.perf_counter() - t_start,
        },
    }
