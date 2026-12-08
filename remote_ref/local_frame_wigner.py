"""Local-frame Kabsch alignment, PySCF native Wigner-D rotation, Lowdin purification, and RSH pseudo-Fock reconstruction."""

from __future__ import annotations

import time
import warnings
from typing import Sequence
import numpy as np
import scipy.linalg
from scipy.spatial.transform import Rotation
from pyscf import dft, gto, lib
from pyscf.data import nist, radii
from pyscf.symm import Dmatrix

from .aux_projector import (
    _build_target_mf,
    _chunked_3c_jmat,
    _eval_vxc_from_aux,
    aux_int1e1c,
    enforce_linear_conservation,
)


def _covalent_radii_ang(symbols: Sequence[str]) -> np.ndarray:
    """Return covalent radii in Angstrom from PySCF's elemental radius table."""
    vals = []
    for sym in symbols:
        z = gto.charge(sym)
        vals.append(float(radii.COVALENT[z]) * float(nist.BOHR))
    return np.asarray(vals, dtype=np.float64)


def kabsch_global_rotation(
    coords_src: np.ndarray,
    coords_tgt: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute proper global rotation Q_global in SO(3) aligning coords_src to coords_tgt.

    Uses convention tgt ~ (src - mean_src) @ Q_global.T + mean_tgt, i.e., active
    column-vector rotation Q_global @ dr_src ~ dr_tgt. Returns (Q_global, max_disp).
    """
    src = np.asarray(coords_src, dtype=np.float64)
    tgt = np.asarray(coords_tgt, dtype=np.float64)
    if src.shape != tgt.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) coords, got {src.shape} vs {tgt.shape}")
    nat = src.shape[0]
    if nat <= 1:
        return np.eye(3, dtype=np.float64), 0.0

    x = src - np.mean(src, axis=0, keepdims=True)
    y = tgt - np.mean(tgt, axis=0, keepdims=True)
    if np.allclose(x, y, atol=1e-14, rtol=0.0):
        q_global = np.eye(3, dtype=np.float64)
    else:
        h_cov = y.T @ x
        u, _, vt = np.linalg.svd(h_cov)
        d = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
        q_global = u @ np.diag([1.0, 1.0, d]) @ vt

    disp = np.linalg.norm(x @ q_global.T - y, axis=1)
    max_disp = float(np.max(disp)) if disp.size else 0.0
    return np.asarray(q_global, dtype=np.float64), max_disp


def kabsch_rmsd(coords_src: np.ndarray, coords_tgt: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (Q_global, max_disp, rmsd) after global Kabsch alignment."""
    src = np.asarray(coords_src, dtype=np.float64)
    tgt = np.asarray(coords_tgt, dtype=np.float64)
    q_global, max_disp = kabsch_global_rotation(src, tgt)
    if src.shape[0] <= 1:
        return q_global, max_disp, 0.0
    x = src - np.mean(src, axis=0, keepdims=True)
    y = tgt - np.mean(tgt, axis=0, keepdims=True)
    rmsd = float(np.sqrt(np.mean(np.sum((x @ q_global.T - y) ** 2, axis=1))))
    return q_global, max_disp, rmsd


def _adjacency_from_coords(
    coords: np.ndarray,
    cov_rad: np.ndarray,
    scale: float,
) -> list[set[int]]:
    nat = len(cov_rad)
    adj: list[set[int]] = [set() for _ in range(nat)]
    if nat < 2:
        return adj
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    cutoff = scale * (cov_rad[:, None] + cov_rad[None, :])
    ii, jj = np.where((dist <= cutoff) & (np.triu(np.ones((nat, nat), dtype=bool), k=1)))
    for i, j in zip(ii.tolist(), jj.tolist()):
        adj[i].add(j)
        adj[j].add(i)
    return adj


def build_hop_neighbors(
    symbols: Sequence[str],
    coords_a: np.ndarray,
    coords_b: np.ndarray | None = None,
    scale: float = 1.25,
) -> list[list[tuple[int, float]]]:
    """Build fixed topological 1-hop (w=1.0) and 2-hop (w=0.25) neighbor lists per atom."""
    ca = np.asarray(coords_a, dtype=np.float64)
    nat = len(symbols)
    if ca.shape[0] != nat:
        raise ValueError(f"symbols length {nat} != coords_a rows {ca.shape[0]}")
    cov_rad = _covalent_radii_ang(symbols)
    adj = _adjacency_from_coords(ca, cov_rad, scale=scale)
    if coords_b is not None:
        cb = np.asarray(coords_b, dtype=np.float64)
        adj_b = _adjacency_from_coords(cb, cov_rad, scale=scale)
        for i in range(nat):
            adj[i].update(adj_b[i])

    neighbors: list[list[tuple[int, float]]] = []
    for i in range(nat):
        n1 = sorted(adj[i])
        n2_set: set[int] = set()
        for j in n1:
            n2_set.update(adj[j])
        n2_set.discard(i)
        n2_set.difference_update(adj[i])
        n2 = sorted(n2_set)

        entries: list[tuple[int, float]] = [(j, 1.0) for j in n1] + [(k, 0.25) for k in n2]
        if not entries and nat > 1:
            dists = np.linalg.norm(ca - ca[i], axis=1)
            order = [int(k) for k in np.argsort(dists) if int(k) != i]
            entries = [(k, 0.25) for k in order[: min(3, len(order))]]
        neighbors.append(entries)
    return neighbors


def compute_local_rotations(
    symbols: Sequence[str],
    coords_src: np.ndarray,
    coords_tgt: np.ndarray,
    reg: float = 1e-3,
    neighbors: list[list[tuple[int, float]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute global-regularized local Kabsch SO(3) frames Q_i for every atom.

    H_i^reg = sum_{j in N_i} w_ij (dr_ij^tgt)(dr_ij^src)^T + reg * Q_global
    followed by polar SVD projection with det(Q_i) = +1.
    """
    src = np.asarray(coords_src, dtype=np.float64)
    tgt = np.asarray(coords_tgt, dtype=np.float64)
    nat = len(symbols)
    q_global, max_disp = kabsch_global_rotation(src, tgt)
    if nat == 0:
        return np.zeros((0, 3, 3), dtype=np.float64), q_global, max_disp

    if neighbors is None:
        neighbors = build_hop_neighbors(symbols, src, tgt)

    q_locals = np.empty((nat, 3, 3), dtype=np.float64)
    for i in range(nat):
        h_i = reg * q_global.copy()
        for j, w in neighbors[i]:
            dr_src = src[j] - src[i]
            dr_tgt = tgt[j] - tgt[i]
            h_i += float(w) * np.outer(dr_tgt, dr_src)
        u, _, vt = np.linalg.svd(h_i)
        d = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
        q_locals[i] = u @ np.diag([1.0, 1.0, d]) @ vt

    return q_locals, q_global, max_disp


def wigner_d_block(l: int, Q: np.ndarray) -> np.ndarray:
    """Return real spherical harmonic active rotation matrix D^{(l)}(Q) for l=0..6."""
    if l < 0 or l > 6:
        raise ValueError(f"Supported angular momentum l in [0, 6], got {l}")
    if l == 0:
        return np.ones((1, 1), dtype=np.float64)
    q_arr = np.asarray(Q, dtype=np.float64)
    if q_arr.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got {q_arr.shape}")
    # Project tiny floating drift back onto SO(3) cleanly if needed, then extract ZYZ Euler angles.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
        alpha, beta, gamma = Rotation.from_matrix(q_arr).as_euler("ZYZ", degrees=False)
    blk = Dmatrix.Dmatrix(l, float(alpha), float(beta), float(gamma), reorder_p=True)
    return np.asarray(blk, dtype=np.float64)


def build_ao_rotation_matrix(mol: gto.Mole, Q_locals: np.ndarray) -> np.ndarray:
    """Build block-diagonal AO transformation U for spherical GTOs under per-atom rotations."""
    if mol.cart:
        raise NotImplementedError("build_ao_rotation_matrix supports spherical GTOs only (mol.cart=False)")
    q_arr = np.asarray(Q_locals, dtype=np.float64)
    if q_arr.shape != (mol.natm, 3, 3):
        raise ValueError(f"Expected Q_locals shape {(mol.natm, 3, 3)}, got {q_arr.shape}")

    nao = int(mol.nao)
    u_mat = np.zeros((nao, nao), dtype=np.float64)
    ao_loc = mol.ao_loc_nr()
    cache: dict[tuple[int, int], np.ndarray] = {}

    for ib in range(mol.nbas):
        atom_id = int(mol.bas_atom(ib))
        l = int(mol.bas_angular(ib))
        nctr = int(mol.bas_nctr(ib))
        key = (atom_id, l)
        if key not in cache:
            cache[key] = wigner_d_block(l, q_arr[atom_id])
        d_blk = cache[key]
        dim = 2 * l + 1
        p0 = int(ao_loc[ib])
        for ic in range(nctr):
            s = p0 + ic * dim
            u_mat[s : s + dim, s : s + dim] = d_blk
    return u_mat


def rotate_dm(dm: np.ndarray, u_mat: np.ndarray) -> np.ndarray:
    """Apply AO rotation U @ D @ U^T to 2D RKS or (2, nao, nao) UKS density matrix."""
    dm_arr = np.asarray(dm, dtype=np.float64)
    if dm_arr.ndim == 2:
        return u_mat @ dm_arr @ u_mat.T
    if dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
        return np.stack([u_mat @ dm_arr[0] @ u_mat.T, u_mat @ dm_arr[1] @ u_mat.T], axis=0)
    raise ValueError(f"Expected 2D or (2, nao, nao) dm, got {dm_arr.shape}")


def lowdin_purify_dm(
    dm: np.ndarray,
    s_mat: np.ndarray,
    nelec: int | tuple[int, int],
    eig_floor: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Purify transported density matrix into an exact idempotent density matrix in metric S.

    Diagonalizes S^{1/2} D^sigma S^{1/2} and occupies the top n_occ natural orbitals,
    returning (dm_purified, mo_occ_coeff, nat_occ).
    """
    dm_arr = np.asarray(dm, dtype=np.float64)
    s_sym = 0.5 * (np.asarray(s_mat, dtype=np.float64) + np.asarray(s_mat, dtype=np.float64).T)
    s_vals, s_vecs = scipy.linalg.eigh(s_sym)
    s_vals = np.maximum(s_vals, eig_floor)
    s_half = (s_vecs * np.sqrt(s_vals)) @ s_vecs.T
    s_inv_half = (s_vecs / np.sqrt(s_vals)) @ s_vecs.T

    def _purify_single(dm_s: np.ndarray, n_occ: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_orth = s_half @ dm_s @ s_half
        p_orth = 0.5 * (p_orth + p_orth.T)
        w, v = scipy.linalg.eigh(p_orth)
        order = np.argsort(w)[::-1]
        w_desc = w[order]
        v_desc = v[:, order]
        v_occ = v_desc[:, :n_occ]
        c_occ = s_inv_half @ v_occ
        dm_p = c_occ @ c_occ.T
        dm_p = 0.5 * (dm_p + dm_p.T)
        return dm_p, c_occ, w_desc

    if isinstance(nelec, (tuple, list, np.ndarray)):
        n_a, n_b = int(nelec[0]), int(nelec[1])
        if dm_arr.ndim == 2:
            dm_a_in = 0.5 * dm_arr
            dm_b_in = 0.5 * dm_arr
        elif dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
            dm_a_in, dm_b_in = dm_arr[0], dm_arr[1]
        else:
            raise ValueError(f"Unexpected dm shape {dm_arr.shape} for tuple nelec={nelec}")
        dm_a, ca, wa = _purify_single(dm_a_in, n_a)
        dm_b, cb, wb = _purify_single(dm_b_in, n_b)
        return (
            np.stack([dm_a, dm_b], axis=0),
            np.stack([ca, cb], axis=0) if n_a == n_b else np.empty((2,), dtype=object),
            np.stack([wa, wb], axis=0),
        )

    n_tot = int(nelec)
    if n_tot % 2 != 0:
        raise ValueError(f"RKS purification requires even nelec, got {n_tot}; pass tuple (n_a, n_b) for UKS")
    n_occ = n_tot // 2
    if dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
        dm_in = dm_arr[0] + dm_arr[1]
    elif dm_arr.ndim == 2:
        dm_in = dm_arr
    else:
        raise ValueError(f"Unexpected dm shape {dm_arr.shape}")
    dm_half, c_occ, w_desc = _purify_single(0.5 * dm_in, n_occ)
    return 2.0 * dm_half, c_occ, 2.0 * w_desc


def project_dual_endpoint_dm(
    mol_ts: gto.Mole,
    mol_r: gto.Mole,
    dm_r: np.ndarray,
    mol_p: gto.Mole,
    dm_p: np.ndarray,
    weight_s: float | None = None,
    use_local_frames: bool = True,
    reg: float = 1e-3,
) -> dict:
    """Transport reactant and product densities into TS AO frame, purify, mix, and re-purify."""
    if mol_r.natm != mol_ts.natm or mol_p.natm != mol_ts.natm:
        raise ValueError("mol_r, mol_ts, and mol_p must share identical atom count and ordering")
    if mol_r.nao != mol_ts.nao or mol_p.nao != mol_ts.nao:
        raise ValueError("mol_r, mol_ts, and mol_p must share identical AO dimension")

    symbols = [mol_ts.atom_pure_symbol(i) for i in range(mol_ts.natm)]
    coords_r = mol_r.atom_coords(unit="Angstrom")
    coords_ts = mol_ts.atom_coords(unit="Angstrom")
    coords_p = mol_p.atom_coords(unit="Angstrom")

    neighbors = build_hop_neighbors(symbols, coords_r, coords_p)

    q_locals_r, q_global_r, max_disp_r = compute_local_rotations(
        symbols, coords_r, coords_ts, reg=reg, neighbors=neighbors
    )
    q_locals_p, q_global_p, max_disp_p = compute_local_rotations(
        symbols, coords_p, coords_ts, reg=reg, neighbors=neighbors
    )
    _, _, rmsd_r = kabsch_rmsd(coords_r, coords_ts)
    _, _, rmsd_p = kabsch_rmsd(coords_p, coords_ts)

    if not use_local_frames:
        q_locals_r = np.broadcast_to(q_global_r[None, :, :], (mol_ts.natm, 3, 3)).copy()
        q_locals_p = np.broadcast_to(q_global_p[None, :, :], (mol_ts.natm, 3, 3)).copy()

    u_r = build_ao_rotation_matrix(mol_r, q_locals_r)
    u_p = build_ao_rotation_matrix(mol_p, q_locals_p)

    dm_r_rot = rotate_dm(dm_r, u_r)
    dm_p_rot = rotate_dm(dm_p, u_p)

    s_ts = mol_ts.intor("int1e_ovlp")
    is_open = (mol_ts.spin != 0) or (dm_r_rot.ndim == 3) or (dm_p_rot.ndim == 3)
    nelec_arg: int | tuple[int, int] = mol_ts.nelec if is_open else int(mol_ts.nelectron)

    dm_proj_r, _, _ = lowdin_purify_dm(dm_r_rot, s_ts, nelec_arg)
    dm_proj_p, _, _ = lowdin_purify_dm(dm_p_rot, s_ts, nelec_arg)

    if weight_s is None:
        denom = rmsd_r + rmsd_p
        weight_val = float(rmsd_r / denom) if denom > 1e-12 else 0.5
    else:
        weight_val = float(np.clip(weight_s, 0.0, 1.0))

    dm_mix = (1.0 - weight_val) * dm_proj_r + weight_val * dm_proj_p
    dm_proj, mo_occ_coeff, nat_occ = lowdin_purify_dm(dm_mix, s_ts, nelec_arg)

    return {
        "dm_proj": dm_proj,
        "dm_mix": dm_mix,
        "dm_proj_r": dm_proj_r,
        "dm_proj_p": dm_proj_p,
        "mo_occ_coeff": mo_occ_coeff,
        "nat_occ": nat_occ,
        "weight_s": weight_val,
        "rmsd_r": rmsd_r,
        "rmsd_p": rmsd_p,
        "max_disp_r": max_disp_r,
        "max_disp_p": max_disp_p,
        "q_global_r": q_global_r,
        "q_global_p": q_global_p,
    }


def _eval_rsh_k(mf, mol: gto.Mole, dm_k: np.ndarray, xc: str) -> np.ndarray | None:
    """Evaluate range-separated exact exchange operator K_RSH[dm_k] using mf.get_k."""
    ni = mf._numint
    if not ni.libxc.is_hybrid_xc(xc):
        return None
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
    if abs(omega) < 1e-10:
        return mf.get_k(mol, dm_k, hermi=1) * hyb
    if abs(alpha) < 1e-10:
        return mf.get_k(mol, dm_k, hermi=1, omega=-omega) * hyb
    if abs(hyb) < 1e-10:
        return mf.get_k(mol, dm_k, hermi=1, omega=omega) * alpha
    vk = mf.get_k(mol, dm_k, hermi=1) * hyb
    vk = vk + mf.get_k(mol, dm_k, hermi=1, omega=omega) * (alpha - hyb)
    return vk


def _diagonalize_fock_to_dm(
    fock: np.ndarray,
    s_ao: np.ndarray,
    nelec: int | tuple[int, int],
    is_uks: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Diagonalize RKS or UKS Fock in s_ao and build PySCF-tagged idempotent density."""
    if is_uks:
        n_a, n_b = int(nelec[0]), int(nelec[1])
        ea, ca = scipy.linalg.eigh(0.5 * (fock[0] + fock[0].T), s_ao)
        eb, cb = scipy.linalg.eigh(0.5 * (fock[1] + fock[1].T), s_ao)
        dma = ca[:, :n_a] @ ca[:, :n_a].T
        dmb = cb[:, :n_b] @ cb[:, :n_b].T
        nao = s_ao.shape[0]
        mo_occ = np.zeros((2, nao), dtype=np.float64)
        mo_occ[0, :n_a] = 1.0
        mo_occ[1, :n_b] = 1.0
        mo_coeff = np.stack([ca, cb], axis=0)
        mo_energy = np.stack([ea, eb], axis=0)
        dm0 = lib.tag_array(np.stack([dma, dmb], axis=0), mo_coeff=mo_coeff, mo_occ=mo_occ)
        return dm0, mo_energy, mo_coeff, mo_occ

    nocc = int(nelec) // 2
    e, c = scipy.linalg.eigh(0.5 * (fock + fock.T), s_ao)
    dm0_raw = 2.0 * (c[:, :nocc] @ c[:, :nocc].T)
    nao = s_ao.shape[0]
    mo_occ = np.zeros(nao, dtype=np.float64)
    mo_occ[:nocc] = 2.0
    dm0 = lib.tag_array(dm0_raw, mo_coeff=c, mo_occ=mo_occ)
    return dm0, e, c, mo_occ


def reconstruct_rsh_dm0(
    mol: gto.Mole,
    auxmol: gto.Mole,
    c_tot: np.ndarray,
    c_spin: np.ndarray | None = None,
    dm_proj: np.ndarray | None = None,
    xc: str = "hyb_gga_xc_wb97x_d",
    sl_xc: str = "PBE",
    k_from_sl: bool = False,
    dm_sad: np.ndarray | None = None,
    is_uks: bool = False,
    with_df: bool = True,
    df_auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 1,
    bs_mode: str = "hybrid_proj",
    spin_thresh: float = 1e-3,
    block_size: int = 20000,
    enforce_conservation: bool = True,
    q_tot_target: float | None = None,
    q_spin_target: float | None = None,
    mf=None,
    coarse_grids=None,
) -> dict:
    """Reconstruct idempotent dm0 via single RSH pseudo-Fock using coarse-grid XC + K_RSH.

    Modes:
      - dm_proj is None and not k_from_sl: pure semilocal pseudo-Fock evaluated with
        sl_xc (default "PBE", avoiding range-separated DFT-only long-range omission).
      - k_from_sl=True: solve 1 coarse-grid semilocal pseudo-Fock with sl_xc to obtain
        in-phase D_bs (RKS or UKS BS diradical) with zero R/P endpoints, then evaluate
        RSH V_xc and K_RSH[D_bs].
      - dm_proj provided (not k_from_sl): evaluate RSH V_xc and K_RSH[D_bs]; when
        dm_proj is spin-symmetric while is_uks and ||c_spin|| > spin_thresh, run an
        in-phase semilocal pre-diag with sl_xc first to break symmetry without collapse.
    """
    t_start = time.perf_counter()
    if bs_mode not in ("hybrid_proj", "sl_prediag"):
        raise ValueError(f"Unsupported bs_mode: {bs_mode}")

    c_tot_arr = np.asarray(c_tot, dtype=np.float64).copy()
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
        c_tot_arr = enforce_linear_conservation(c_tot_arr, q_int, q_tot_target)
        if is_uks and c_spin_arr is not None:
            if q_spin_target is None:
                q_spin_target = float(mol.spin)
            c_spin_arr = enforce_linear_conservation(c_spin_arr, q_int, q_spin_target)

    mf_work = mf
    orig_grids = None
    if mf_work is None:
        mf_work = _build_target_mf(
            mol,
            xc=xc,
            is_uks=is_uks,
            with_df=with_df,
            df_auxbasis=df_auxbasis,
            grid_level=grid_level,
        )
    else:
        orig_grids = mf_work.grids
        if coarse_grids is not None:
            mf_work.grids = coarse_grids
        elif getattr(orig_grids, "level", None) != grid_level or orig_grids.coords is None:
            tmp_grids = dft.gen_grid.Grids(mol)
            tmp_grids.level = grid_level
            tmp_grids.build()
            mf_work.grids = tmp_grids

    try:
        ni = mf_work._numint
        is_hyb = bool(ni.libxc.is_hybrid_xc(xc))

        t0 = time.perf_counter()
        vj = _chunked_3c_jmat(mol, auxmol, c_tot_arr)
        if dm_sad is not None:
            vj_sad = mf_work.get_j(mol, np.asarray(dm_sad, dtype=np.float64), hermi=1)
            if vj_sad.ndim == 3:
                vj_sad = vj_sad[0]
            vj = vj + vj_sad
        t_j = time.perf_counter() - t0

        has_spin_field = bool(
            is_uks and c_spin_arr is not None and float(np.linalg.norm(c_spin_arr)) > spin_thresh
        )
        if dm_proj is None:
            dm_proj_arr = None
            dm_proj_is_sym = True
        else:
            dm_proj_arr = np.asarray(dm_proj, dtype=np.float64)
            dm_proj_is_sym = (dm_proj_arr.ndim == 2) or (
                float(np.linalg.norm(dm_proj_arr[0] - dm_proj_arr[1])) < 1e-6
            )

        need_sl_prediag = bool(
            k_from_sl
            or (dm_proj_arr is None)
            or (dm_proj_arr is not None and is_uks and has_spin_field and dm_proj_is_sym)
        )
        pure_semilocal_only = (dm_proj_arr is None) and (not k_from_sl)

        t0 = time.perf_counter()
        vxc_sl = None
        if need_sl_prediag:
            vxc_sl, nelec_grid = _eval_vxc_from_aux(
                mol=mol,
                auxmol=auxmol,
                mf=mf_work,
                xc_eval=sl_xc,
                c_tot=c_tot_arr,
                c_spin=c_spin_arr,
                dm_sad=dm_sad,
                is_uks=is_uks,
                block_size=block_size,
            )

        if pure_semilocal_only:
            vxc = vxc_sl
        else:
            vxc, nelec_grid = _eval_vxc_from_aux(
                mol=mol,
                auxmol=auxmol,
                mf=mf_work,
                xc_eval=xc,
                c_tot=c_tot_arr,
                c_spin=c_spin_arr,
                dm_sad=dm_sad,
                is_uks=is_uks,
                block_size=block_size,
            )
        t_vxc = time.perf_counter() - t0

        hcore = mf_work.get_hcore()

        t0 = time.perf_counter()
        bs_triggered = False
        dm_bs = None
        if k_from_sl:
            f_sl = (
                np.stack([hcore + vj + vxc_sl[0], hcore + vj + vxc_sl[1]], axis=0)
                if is_uks
                else (hcore + vj + vxc_sl)
            )
            dm_sl, _, _, _ = _diagonalize_fock_to_dm(
                f_sl, s_ao, mol.nelec if is_uks else mol.nelectron, is_uks=is_uks
            )
            dm_bs = dm_sl
            bs_triggered = bool(is_uks and has_spin_field)
        elif dm_proj_arr is not None:
            if is_uks and has_spin_field and dm_proj_is_sym:
                bs_triggered = True
                f_sl = np.stack([hcore + vj + vxc_sl[0], hcore + vj + vxc_sl[1]], axis=0)
                dm_sl, _, _, _ = _diagonalize_fock_to_dm(f_sl, s_ao, mol.nelec, is_uks=True)
                if bs_mode == "sl_prediag":
                    dm_bs = dm_sl
                else:
                    dm_tot_proj = dm_proj_arr if dm_proj_arr.ndim == 2 else (dm_proj_arr[0] + dm_proj_arr[1])
                    d_spin_sl = dm_sl[0] - dm_sl[1]
                    dm_bs_raw = np.stack(
                        [0.5 * dm_tot_proj + 0.5 * d_spin_sl, 0.5 * dm_tot_proj - 0.5 * d_spin_sl],
                        axis=0,
                    )
                    dm_bs, _, _ = lowdin_purify_dm(dm_bs_raw, s_ao, mol.nelec)
            elif is_uks:
                if dm_proj_arr.ndim == 2:
                    if mol.spin != 0:
                        dm_bs, _, _ = lowdin_purify_dm(dm_proj_arr, s_ao, mol.nelec)
                    else:
                        dm_bs = np.stack([0.5 * dm_proj_arr, 0.5 * dm_proj_arr], axis=0)
                else:
                    dm_bs = dm_proj_arr
            else:
                dm_bs = dm_proj_arr if dm_proj_arr.ndim == 2 else (dm_proj_arr[0] + dm_proj_arr[1])

        vk = None
        if dm_bs is not None and is_hyb:
            vk = _eval_rsh_k(mf_work, mol, dm_bs, xc)
        t_k = time.perf_counter() - t0

        t0 = time.perf_counter()
        if is_uks:
            fock_a = hcore + vj + vxc[0] - (vk[0] if vk is not None else 0.0)
            fock_b = hcore + vj + vxc[1] - (vk[1] if vk is not None else 0.0)
            fock = np.stack([fock_a, fock_b], axis=0)
            dm0, mo_energy, mo_coeff, mo_occ = _diagonalize_fock_to_dm(fock, s_ao, mol.nelec, is_uks=True)
        else:
            fock = hcore + vj + vxc - (0.5 * vk if vk is not None else 0.0)
            dm0, mo_energy, mo_coeff, mo_occ = _diagonalize_fock_to_dm(fock, s_ao, mol.nelectron, is_uks=False)
        t_diag = time.perf_counter() - t0
    finally:
        if orig_grids is not None:
            mf_work.grids = orig_grids

    return {
        "dm0": dm0,
        "dm_bs": dm_bs,
        "fock": fock,
        "mo_energy": mo_energy,
        "mo_coeff": mo_coeff,
        "mo_occ": mo_occ,
        "nelec_grid": nelec_grid,
        "bs_triggered": bs_triggered,
        "timings": {
            "j_s": t_j,
            "vxc_s": t_vxc,
            "k_s": t_k,
            "diag_s": t_diag,
            "total_s": time.perf_counter() - t_start,
        },
    }
