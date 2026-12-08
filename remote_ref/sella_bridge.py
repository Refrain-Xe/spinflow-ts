"""ASE Calculator bridge coupling Sella (RS-PRFO + IRC) on CPU-only JAX to GPU4PySCF
with:
  - 4-slot LRU Local-Frame Wigner-D + all-GPU Lowdin density-matrix transport pool
  - Grassmann subspace extrapolation baseline (mode="g_ext_diis")
  - Coulson-Fischer absorbing-wall stability probe & rescue (enable_cf_guard=True)
  - Bidirectional Sella.IRC runner (run_bidirectional_irc)
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import gc
import time
import warnings
from collections import OrderedDict
from typing import Any

import numpy as np

try:
    import cupy as cp
except ImportError:  # pragma: no cover - CPU-only unit test environments
    cp = None  # type: ignore[assignment]

try:
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
except ImportError:  # pragma: no cover
    Atoms = Any  # type: ignore[misc,assignment]
    all_changes = ["positions"]

    class Calculator:  # type: ignore[no-redef]
        implemented_properties: list[str] = []

        def __init__(self, **kwargs):
            self.results: dict[str, Any] = {}

        def calculate(self, atoms=None, properties=None, system_changes=None):
            pass

try:
    from pyscf import dft, gto
    from pyscf.hessian import thermo as pyscf_thermo
    from .local_frame_wigner import (
        build_ao_rotation_matrix,
        compute_local_rotations,
        kabsch_global_rotation,
        kabsch_rmsd,
    )
except ImportError:  # pragma: no cover
    dft = gto = pyscf_thermo = None  # type: ignore[assignment]
    build_ao_rotation_matrix = compute_local_rotations = None  # type: ignore[assignment]

    def kabsch_global_rotation(coords_src: np.ndarray, coords_tgt: np.ndarray) -> tuple[np.ndarray, float]:
        src = np.asarray(coords_src, dtype=np.float64)
        tgt = np.asarray(coords_tgt, dtype=np.float64)
        if src.shape != tgt.shape or src.ndim != 2 or src.shape[1] != 3:
            raise ValueError(f"Expected matching (N, 3) coords, got {src.shape} vs {tgt.shape}")
        if src.shape[0] <= 1:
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
        return np.asarray(q_global, dtype=np.float64), float(np.max(disp)) if disp.size else 0.0

    def kabsch_rmsd(coords_src: np.ndarray, coords_tgt: np.ndarray) -> tuple[np.ndarray, float, float]:
        q_global, max_disp = kabsch_global_rotation(coords_src, coords_tgt)
        src = np.asarray(coords_src, dtype=np.float64)
        tgt = np.asarray(coords_tgt, dtype=np.float64)
        if src.shape[0] <= 1:
            return q_global, max_disp, 0.0
        x = src - np.mean(src, axis=0, keepdims=True)
        y = tgt - np.mean(tgt, axis=0, keepdims=True)
        rmsd = float(np.sqrt(np.mean(np.sum((x @ q_global.T - y) ** 2, axis=1))))
        return q_global, max_disp, rmsd


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
HA_TO_KCAL = 627.509474

_DEF2_ECP_SYMBOLS = frozenset(
    {
        "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
        "In", "Sn", "Sb", "Te", "I", "Xe",
        "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
        "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt",
        "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    }
)


def needs_def2_ecp(symbols: list[str]) -> bool:
    """Return True if any atom has Z > 36 and requires def2-ECP under def2-* basis sets."""
    return any(str(s).strip() in _DEF2_ECP_SYMBOLS for s in symbols)


def compute_free_fmax(
    forces: np.ndarray,
    free_indices: list[int] | np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute strict Euclidean max atomic force norm and max abs component on free atoms (eV/A)."""
    f = np.asarray(forces, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"Expected forces shape (N, 3), got {f.shape}")
    if free_indices is not None and len(free_indices) > 0:
        f = f[np.asarray(free_indices, dtype=np.int64)]
    if f.size == 0:
        return 0.0, 0.0
    f_euclid = float(np.max(np.linalg.norm(f, axis=1)))
    f_comp = float(np.max(np.abs(f)))
    return f_euclid, f_comp


def verify_strict_convergence(
    sella_converged: bool,
    fmax_free_eV_A: float | None,
    fmax_thresh: float = 0.05,
    error: str | None = None,
) -> bool:
    """Strict FixAtoms convergence gate (B4 fix): reject false trust-radius convergence unless
    error is None AND true Euclidean free-atom force norm fmax_free_eV_A < fmax_thresh!"""
    if error is not None or fmax_free_eV_A is None:
        return False
    val = float(fmax_free_eV_A)
    if not np.isfinite(val):
        return False
    return bool(val < float(fmax_thresh))


def should_use_g_ext_diis(
    max_disp: float,
    pool_size: int,
    max_disp_guard: float = 0.05,
) -> bool:
    """Tightened G-Ext-DIIS large-step guard (B4 fix): fall back to nearest-anchor lru_lowdin
    whenever max_disp >= max_disp_guard (default 0.05 A) or pool has < 2 anchors."""
    return bool(int(pool_size) >= 2 and np.isfinite(max_disp) and float(max_disp) < float(max_disp_guard))


def filter_spin_consistent_anchors(
    entries: list[dict[str, Any]],
    ref_s2: float,
    max_s2_diff: float = 0.15,
) -> list[dict[str, Any]]:
    """Keep only anchors on the same electronic spin branch (|<S^2> - ref_s2| <= max_s2_diff)
    so G-Ext-DIIS never extrapolates across closed-shell vs broken-symmetry states."""
    return [e for e in entries if abs(float(e.get("s2", 0.0)) - float(ref_s2)) <= float(max_s2_diff)]


def aspc_predictor_weights(n_hist: int, max_order: int = 4) -> np.ndarray:
    """Kolafa (2004) Always Stable Predictor-Corrector (ASPC) predictor weights.

    Returns weights [B_1, ..., B_m] ordered most-recent first (multiplying
    [P_n, P_{n-1}, ..., P_{n-m+1}]), satisfying sum(B) == 1 and exact linear
    extrapolation for m >= 2:
      m=1: [1.0]
      m=2 (k=0): [2.0, -1.0]
      m=3 (k=1): [2.5, -2.0, 0.5]
      m=4 (k=2): [2.8, -2.8, 1.2, -0.2]
    """
    m = min(max(1, int(n_hist)), max(1, min(4, int(max_order))))
    table = {
        1: [1.0],
        2: [2.0, -1.0],
        3: [2.5, -2.0, 0.5],
        4: [2.8, -2.8, 1.2, -0.2],
    }
    return np.asarray(table[m], dtype=np.float64)


def _cleanup_gpu() -> None:
    gc.collect()
    if cp is not None:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()


def _vram_gb() -> float:
    if cp is None:
        return 0.0
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    return float((total_b - free_b) / (1024**3))


def _lowdin_purify_and_tag_gpu(
    dm_in: Any,
    mol: Any,
    is_uks: bool,
    eig_floor: float = 1e-12,
    max_eig_dev: float | None = None,
) -> Any:
    """Perform all-GPU Lowdin idempotent purification (cp.linalg.eigh) and attach
    padded mo_coeff / mo_occ tags directly in VRAM without CPU scipy.linalg.eigh.

    When max_eig_dev is given and an orthonormalized natural occupation eigenvalue falls
    outside [-max_eig_dev, 1 + max_eig_dev], returns None without constructing MOs."""
    if cp is None:
        raise RuntimeError("CuPy is required for GPU Lowdin purification.")
    from gpu4pyscf.lib.cupy_helper import tag_array

    nao = int(mol.nao)
    s_ao_cp = cp.asarray(mol.intor("int1e_ovlp"), dtype=cp.float64)
    s_sym_cp = 0.5 * (s_ao_cp + s_ao_cp.T)
    sv, svec = cp.linalg.eigh(s_sym_cp)
    sv = cp.maximum(sv, float(eig_floor))
    sqrt_sv = cp.sqrt(sv)
    s_half_cp = (svec * sqrt_sv[None, :]) @ svec.T
    s_inv_half_cp = (svec / sqrt_sv[None, :]) @ svec.T

    def _purify_one(dm_s_cp: cp.ndarray, n_occ: int) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray | None]:
        p_orth = s_half_cp @ dm_s_cp @ s_half_cp
        p_orth = 0.5 * (p_orth + p_orth.T)
        if n_occ <= 0:
            z = cp.zeros((nao, nao), dtype=cp.float64)
            return z, cp.zeros((nao, 0), dtype=cp.float64), None
        ev, v = cp.linalg.eigh(p_orth)
        if max_eig_dev is not None:
            if float(cp.min(ev)) < -float(max_eig_dev) or float(cp.max(ev)) > 1.0 + float(max_eig_dev):
                z = cp.zeros((nao, nao), dtype=cp.float64)
                return z, cp.zeros((nao, 0), dtype=cp.float64), ev
        v_occ = v[:, -n_occ:][:, ::-1]
        c_occ = s_inv_half_cp @ v_occ
        dm_p = c_occ @ c_occ.T
        dm_p = 0.5 * (dm_p + dm_p.T)
        return dm_p, c_occ, ev

    def _violates(ev: cp.ndarray | None) -> bool:
        if max_eig_dev is None or ev is None:
            return False
        return bool(float(cp.min(ev)) < -float(max_eig_dev) or float(cp.max(ev)) > 1.0 + float(max_eig_dev))

    dm_cp = cp.asarray(dm_in, dtype=cp.float64)
    if is_uks:
        na, nb = int(mol.nelec[0]), int(mol.nelec[1])
        if dm_cp.ndim == 2:
            dm_a_in, dm_b_in = 0.5 * dm_cp, 0.5 * dm_cp
        else:
            dm_a_in, dm_b_in = dm_cp[0], dm_cp[1]
        dm_a, ca, eva = _purify_one(dm_a_in, na)
        if _violates(eva):
            return None
        dm_b, cb, evb = _purify_one(dm_b_in, nb)
        if _violates(evb):
            return None
        dm_out = cp.stack([dm_a, dm_b], axis=0)
        mo_coeff = cp.zeros((2, nao, nao), dtype=cp.float64)
        mo_occ = cp.zeros((2, nao), dtype=cp.float64)
        if na > 0:
            mo_coeff[0, :, :na] = ca
            mo_occ[0, :na] = 1.0
        if nb > 0:
            mo_coeff[1, :, :nb] = cb
            mo_occ[1, :nb] = 1.0
        return tag_array(dm_out, mo_coeff=mo_coeff, mo_occ=mo_occ)

    nocc = int(mol.nelectron) // 2
    dm_r_in = (dm_cp[0] + dm_cp[1]) if dm_cp.ndim == 3 else dm_cp
    dm_s, c_occ, evr = _purify_one(0.5 * dm_r_in, nocc)
    if _violates(evr):
        return None
    dm_out = 2.0 * dm_s
    mo_coeff = cp.zeros((nao, nao), dtype=cp.float64)
    mo_occ = cp.zeros(nao, dtype=cp.float64)
    if nocc > 0:
        mo_coeff[:, :nocc] = c_occ
        mo_occ[:nocc] = 2.0
    return tag_array(dm_out, mo_coeff=mo_coeff, mo_occ=mo_occ)


def make_homo_lumo_mix_dm0_gpu(
    mol: Any,
    xc: str,
    df_auxbasis: str,
    grid_level: int = 3,
    with_df: Any = None,
    from_rks_converged: bool = False,
) -> tuple[Any, int]:
    """Generate a 45-degree HOMO-LUMO broken-symmetry UKS guess on GPU (PySCF guess='mix' analog)."""
    assert dft is not None and cp is not None
    mf_r = dft.RKS(mol, xc=xc).density_fit(auxbasis=df_auxbasis).to_gpu()
    mf_r.grids.level = int(grid_level)
    mf_r.conv_tol = 1e-8
    mf_r.max_cycle = 80
    mf_r.verbose = 0
    owns_df = with_df is None
    if with_df is not None:
        mf_r.with_df = with_df
    else:
        mf_r.with_df.build()
    try:
        if from_rks_converged:
            mf_r.kernel()
            cp.cuda.Stream.null.synchronize()
            extra_fock = max(1, int(mf_r.cycles))
            mo_c = cp.asnumpy(mf_r.mo_coeff)
        else:
            dm_minao = mf_r.init_guess_by_minao(mol)
            fock = mf_r.get_fock(dm=dm_minao)
            s_ao = mf_r.get_ovlp()
            _, mo_c_gpu = mf_r.eig(fock, s_ao)
            cp.cuda.Stream.null.synchronize()
            mo_c = cp.asnumpy(mo_c_gpu)
            extra_fock = 1

        nocc = int(mol.nelectron) // 2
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
            nao = int(mol.nao)
            dm_a = np.zeros((nao, nao), dtype=np.float64)
            dm_b = dm_a.copy()

        dm_mix = np.stack([dm_a, dm_b], axis=0)
        return _lowdin_purify_and_tag_gpu(dm_mix, mol, is_uks=True), int(extra_fock)
    finally:
        if owns_df and getattr(mf_r, "with_df", None) is not None:
            try:
                mf_r.with_df.reset()
            except Exception:
                pass
        mf_r = None


def _rotate_dm_gpu(dm_in: Any, u_mat_np: np.ndarray) -> Any:
    """Apply AO rotation U @ D @ U^T directly in GPU VRAM."""
    if cp is None:
        raise RuntimeError("CuPy is required for GPU density rotation.")
    dm_cp = cp.asarray(dm_in, dtype=cp.float64)
    u_cp = cp.asarray(u_mat_np, dtype=cp.float64)
    if dm_cp.ndim == 2:
        return u_cp @ dm_cp @ u_cp.T
    if dm_cp.ndim == 3 and dm_cp.shape[0] == 2:
        return cp.stack([u_cp @ dm_cp[0] @ u_cp.T, u_cp @ dm_cp[1] @ u_cp.T], axis=0)
    raise ValueError(f"Expected 2D or (2, nao, nao) dm, got {dm_cp.shape}")


def transport_dm_to_mol(
    src_mol: Any,
    src_coords: np.ndarray,
    src_dm: Any,
    tgt_mol: Any,
    tgt_coords: np.ndarray,
    is_uks: bool,
    reg: float = 1e-3,
    use_local_frames: bool = False,
) -> tuple[Any, float]:
    """Rotate density matrix in GPU VRAM (local-frame Wigner-D on large moves or global
    Kabsch / identity on small moves) and run all-GPU Lowdin purification + MO tagging."""
    if cp is None:
        raise RuntimeError("CuPy is required for transport_dm_to_mol.")
    symbols = [tgt_mol.atom_pure_symbol(i) for i in range(tgt_mol.natm)]
    q_global, max_disp = kabsch_global_rotation(src_coords, tgt_coords)
    if use_local_frames:
        assert compute_local_rotations is not None and build_ao_rotation_matrix is not None
        q_locals, _, max_disp = compute_local_rotations(symbols, src_coords, tgt_coords, reg=reg)
        u_mat = build_ao_rotation_matrix(src_mol, q_locals)
        dm_rot_cp = _rotate_dm_gpu(src_dm, u_mat)
    elif float(np.linalg.norm(q_global - np.eye(3))) > 1e-6:
        assert build_ao_rotation_matrix is not None
        q_bcast = np.broadcast_to(q_global[None, :, :], (src_mol.natm, 3, 3)).copy()
        u_mat = build_ao_rotation_matrix(src_mol, q_bcast)
        dm_rot_cp = _rotate_dm_gpu(src_dm, u_mat)
    else:
        dm_rot_cp = cp.asarray(src_dm, dtype=cp.float64)

    dm_tagged_cp = _lowdin_purify_and_tag_gpu(dm_rot_cp, tgt_mol, is_uks=is_uks)
    return dm_tagged_cp, float(max_disp)


def solve_g_ext_diis_weights(
    coords_pool: list[np.ndarray],
    coords_tgt: np.ndarray,
    reg: float = 1e-4,
    max_l1: float = 3.0,
    min_weight: float | None = None,
    max_res_ratio: float | None = None,
) -> np.ndarray | None:
    """Solve Kabsch-aligned regularized affine G-Ext-DIIS extrapolation weights sum_k w_k = 1.

    Returns weight array of shape (K,) or None if degenerate / ||w||_1 > max_l1 /
    min(w) < min_weight / residual reduction insufficient.
    """
    k_cnt = len(coords_pool)
    if k_cnt == 0:
        return None
    if k_cnt == 1:
        return np.array([1.0], dtype=np.float64)

    tgt = np.asarray(coords_tgt, dtype=np.float64)
    y_c = tgt - np.mean(tgt, axis=0, keepdims=True)
    res_rows = []
    for ck in coords_pool:
        src = np.asarray(ck, dtype=np.float64)
        q_k, _ = kabsch_global_rotation(src, tgt)
        x_c = src - np.mean(src, axis=0, keepdims=True)
        res_rows.append((x_c @ q_k.T - y_c).ravel())

    x_mat = np.stack(res_rows, axis=0)  # (K, 3N)
    b_mat = x_mat @ x_mat.T + float(reg) * np.eye(k_cnt, dtype=np.float64)
    a_mat = np.zeros((k_cnt + 1, k_cnt + 1), dtype=np.float64)
    a_mat[:k_cnt, :k_cnt] = b_mat
    a_mat[:k_cnt, k_cnt] = 1.0
    a_mat[k_cnt, :k_cnt] = 1.0
    rhs = np.zeros(k_cnt + 1, dtype=np.float64)
    rhs[k_cnt] = 1.0

    try:
        sol = np.linalg.solve(a_mat, rhs)
    except np.linalg.LinAlgError:
        return None
    w = sol[:k_cnt]
    if not np.all(np.isfinite(w)) or float(np.sum(np.abs(w))) > float(max_l1):
        return None
    if min_weight is not None and float(np.min(w)) < float(min_weight):
        return None
    if max_res_ratio is not None:
        ext_res = float(np.linalg.norm(w @ x_mat))
        min_anchor_res = float(np.min(np.linalg.norm(x_mat, axis=1)))
        if min_anchor_res > 1e-12 and ext_res > float(max_res_ratio) * min_anchor_res:
            return None
    return np.asarray(w, dtype=np.float64)


class LRUAnchorPool:
    """4-slot LRU density-matrix anchor cache indexed by minimal Kabsch max_disp."""

    def __init__(self, max_slots: int = 4) -> None:
        self.max_slots = int(max_slots)
        self._slots: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._next_id = 0

    def __len__(self) -> int:
        return len(self._slots)

    def entries(self) -> list[dict[str, Any]]:
        return list(self._slots.values())

    def select_nearest(self, coords_tgt: np.ndarray) -> tuple[dict[str, Any] | None, float]:
        if not self._slots:
            return None, float("inf")
        best_key = None
        best_disp = float("inf")
        for key, entry in self._slots.items():
            _, md = kabsch_global_rotation(entry["coords"], coords_tgt)
            if md < best_disp:
                best_disp = float(md)
                best_key = key
        assert best_key is not None
        self._slots.move_to_end(best_key, last=True)
        return self._slots[best_key], best_disp

    def writeback(self, entry: dict[str, Any]) -> None:
        key = self._next_id
        self._next_id += 1
        self._slots[key] = dict(entry)
        self._slots.move_to_end(key, last=True)
        while len(self._slots) > self.max_slots:
            self._slots.popitem(last=False)


def _extract_freqs_cm1(freq_raw) -> list[float]:
    """Normalize PySCF thermo harmonic_analysis frequencies so imaginary modes are negative floats."""
    out: list[float] = []
    for v in np.asarray(freq_raw).ravel().tolist():
        if isinstance(v, complex):
            if abs(v.imag) > abs(v.real):
                out.append(-float(abs(v.imag)))
            else:
                out.append(float(v.real))
        else:
            out.append(float(v))
    return sorted(out)


class BridgedPySCFCalculator(Calculator):
    """ASE Calculator for Sella optimization backed by GPU4PySCF + all-GPU LRU/G-Ext-DIIS
    transport + optional Coulson-Fischer absorbing-wall guard."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        basis: str = "def2-SVP",
        xc: str = "hyb_gga_xc_wb97x_d",
        df_auxbasis: str = "def2-universal-jkfit",
        charge: int = 0,
        spin: int = 0,
        is_uks: bool | None = None,
        mode: str = "lru_lowdin",
        conv_tol: float = 1e-10,
        conv_tol_grad: float = 3e-6,
        grid_level: int = 3,
        max_cycle: int = 100,
        max_lru_slots: int = 4,
        lane_a_cutoff: float = 0.005,
        lane_b_cutoff: float = 0.05,
        step0_dm: np.ndarray | None = None,
        step0_coords: np.ndarray | None = None,
        step0_mol: Any = None,
        step0_extra_fock: int = 0,
        cleanup_every: int = 10,
        vram_cleanup_gb: float = 20.0,
        hessian_natoms_cutoff: int = 30,
        always_compute_forces: bool = True,
        enable_cf_guard: bool = False,
        cf_probe_every: int = 3,
        enable_rks_gap_cf_trigger: bool = False,
        cf_gap_thresh_ev: float = 5.5,
        allow_cpu_cf_fallback: bool = True,
        max_evals: int | None = None,
        g_ext_max_disp: float = 0.05,
        g_ext_max_eig_dev: float = 0.10,
        g_ext_max_l1: float = 1.6,
        g_ext_min_weight: float = -0.25,
        g_ext_max_res_ratio: float = 0.80,
        use_local_frames_on_lane_c: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if mode not in (
            "minao",
            "prev_naive",
            "aspc",
            "lru_lowdin",
            "g_ext_diis",
            "uks_mix_cold",
            "uks_mix_step0_prev",
        ):
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.basis = basis
        self.xc = xc
        self.df_auxbasis = df_auxbasis
        self.charge = int(charge)
        self.spin = int(spin)
        self.is_uks = (self.spin != 0) if is_uks is None else bool(is_uks)
        self.mode = mode
        self.conv_tol = float(conv_tol)
        self.conv_tol_grad = float(conv_tol_grad)
        self.grid_level = int(grid_level)
        self.max_cycle = int(max_cycle)
        self.lane_a_cutoff = float(lane_a_cutoff)
        self.lane_b_cutoff = float(lane_b_cutoff)
        self.step0_dm = None if step0_dm is None else np.asarray(step0_dm, dtype=np.float64)
        self.step0_coords = None if step0_coords is None else np.asarray(step0_coords, dtype=np.float64)
        self.step0_mol = step0_mol
        self.step0_extra_fock = int(step0_extra_fock)
        self.cleanup_every = int(cleanup_every)
        self.vram_cleanup_gb = float(vram_cleanup_gb)
        self.hessian_natoms_cutoff = int(hessian_natoms_cutoff)
        self.always_compute_forces = bool(always_compute_forces)
        self.enable_cf_guard = bool(enable_cf_guard)
        self.cf_probe_every = max(1, int(cf_probe_every))
        self.enable_rks_gap_cf_trigger = bool(enable_rks_gap_cf_trigger)
        self.cf_gap_thresh_ev = float(cf_gap_thresh_ev)
        self.allow_cpu_cf_fallback = bool(allow_cpu_cf_fallback)
        self.max_evals = None if max_evals is None else int(max_evals)
        self.g_ext_max_disp = float(g_ext_max_disp)
        self.g_ext_max_eig_dev = float(g_ext_max_eig_dev)
        self.g_ext_max_l1 = float(g_ext_max_l1)
        self.g_ext_min_weight = float(g_ext_min_weight)
        self.g_ext_max_res_ratio = float(g_ext_max_res_ratio)
        self.use_local_frames_on_lane_c = bool(use_local_frames_on_lane_c)

        self.pool = LRUAnchorPool(max_slots=max_lru_slots)
        self.eval_history: list[dict[str, Any]] = []
        self._step_candidates: list[dict[str, Any]] = []
        self._prev_dm: np.ndarray | None = None
        self._prev_coords: np.ndarray | None = None
        self._aspc_history: list[np.ndarray] = []
        self._last_converged_dm: np.ndarray | None = None
        self._last_converged_coords: np.ndarray | None = None
        self._last_converged_mol: Any = None
        self._best_bs_anchor: dict[str, Any] | None = None
        self._non_lane_a_count: int = 0
        self.cf_rescue_count: int = 0
        self.cf_stage2_cpu_count: int = 0
        self.rks_to_uks_promotions: int = 0
        self.g_ext_fallbacks: int = 0
        self._consecutive_cf_stable: int = 0
        self._last_cf_probe_coords: np.ndarray | None = None
        self._evals_since_cf_probe: int = 0

    def _build_mol(self, symbols: list[str], coords: np.ndarray):
        assert gto is not None
        kw: dict[str, Any] = {
            "atom": list(zip(symbols, np.asarray(coords, dtype=np.float64).tolist())),
            "basis": self.basis,
            "charge": self.charge,
            "spin": self.spin,
            "unit": "Angstrom",
            "verbose": 0,
        }
        if self.basis.lower().startswith("def2") and needs_def2_ecp(symbols):
            kw["ecp"] = self.basis
        return gto.M(**kw)

    def _new_mf(self, mol, with_df=None, max_cycle: int | None = None, force_uks: bool | None = None):
        assert dft is not None
        use_uks = self.is_uks if force_uks is None else bool(force_uks)
        mf = (dft.UKS(mol, xc=self.xc) if use_uks else dft.RKS(mol, xc=self.xc)).density_fit(
            auxbasis=self.df_auxbasis
        ).to_gpu()
        mf.grids.level = self.grid_level
        mf.conv_tol = self.conv_tol
        if hasattr(mf, "conv_tol_grad"):
            mf.conv_tol_grad = self.conv_tol_grad
        mf.max_cycle = self.max_cycle if max_cycle is None else int(max_cycle)
        mf.verbose = 0
        if with_df is not None:
            mf.with_df = with_df
        return mf

    def _select_best_anchor(self, coords: np.ndarray, lane_check_bs: bool = False) -> tuple[dict[str, Any] | None, float]:
        """Select nearest anchor across the 4-slot accepted LRU pool and current step candidates."""
        anchor, md = self.pool.select_nearest(coords)
        for cand in self._step_candidates:
            _, cand_md = kabsch_global_rotation(cand["coords"], coords)
            if cand_md < md:
                md = float(cand_md)
                anchor = cand
        if (
            self.enable_cf_guard
            and lane_check_bs
            and anchor is not None
            and md >= self.lane_a_cutoff
            and float(anchor.get("s2", 0.0)) < 1e-4
            and self._best_bs_anchor is not None
        ):
            _, bs_md = kabsch_global_rotation(self._best_bs_anchor["coords"], coords)
            if bs_md < 0.15:
                return self._best_bs_anchor, float(bs_md)
        return anchor, float(md)

    def _choose_dm0(self, mol, coords: np.ndarray) -> tuple[Any, str, float, int]:
        assert cp is not None
        eval_idx = len(self.eval_history)
        if eval_idx == 0 and self.step0_dm is not None:
            src_coords = self.step0_coords if self.step0_coords is not None else coords
            src_mol = self.step0_mol if self.step0_mol is not None else mol
            _, md = kabsch_global_rotation(src_coords, coords)
            if md > 1e-6:
                dm0_cp, md_t = transport_dm_to_mol(src_mol, src_coords, self.step0_dm, mol, coords, self.is_uks)
                return dm0_cp, "STEP0", md_t, self.step0_extra_fock
            dm0_cp = _lowdin_purify_and_tag_gpu(self.step0_dm, mol, is_uks=self.is_uks)
            return dm0_cp, "STEP0", 0.0, self.step0_extra_fock

        if self.mode == "minao":
            return None, "COLD", float("inf"), 0

        if self.mode == "uks_mix_cold":
            return None, "MIX_COLD", float("inf"), 0

        if self.mode == "uks_mix_step0_prev":
            if self._prev_dm is None or self._prev_coords is None:
                return None, "MIX_STEP0", float("inf"), 0
            _, md = kabsch_global_rotation(self._prev_coords, coords)
            lane = "A" if md < self.lane_a_cutoff else ("B" if md < self.lane_b_cutoff else "C")
            return cp.asarray(self._prev_dm, dtype=cp.float64), lane, float(md), 0

        if self.mode == "prev_naive":
            if self._prev_dm is None or self._prev_coords is None:
                return None, "COLD", float("inf"), 0
            _, md = kabsch_global_rotation(self._prev_coords, coords)
            lane = "A" if md < self.lane_a_cutoff else ("B" if md < self.lane_b_cutoff else "C")
            return cp.asarray(self._prev_dm, dtype=cp.float64), lane, float(md), 0

        if self.mode == "aspc":
            if not self._aspc_history or self._prev_coords is None:
                return None, "COLD", float("inf"), 0
            _, md = kabsch_global_rotation(self._prev_coords, coords)
            lane = "A" if md < self.lane_a_cutoff else ("B" if md < self.lane_b_cutoff else "C")
            hist = self._aspc_history[-4:][::-1]
            w = aspc_predictor_weights(len(hist), max_order=4)
            dm_pred_np = np.zeros_like(hist[0], dtype=np.float64)
            for wk, dm_k in zip(w.tolist(), hist):
                dm_pred_np += float(wk) * dm_k
            dm_pur_cp = _lowdin_purify_and_tag_gpu(dm_pred_np, mol, is_uks=self.is_uks)
            return dm_pur_cp, lane, float(md), 0

        anchor, md = self._select_best_anchor(coords, lane_check_bs=True)
        if anchor is None:
            return None, "COLD", float("inf"), 0
        lane = "A" if md < self.lane_a_cutoff else ("B" if md < self.lane_b_cutoff else "C")

        if self.mode == "g_ext_diis" and should_use_g_ext_diis(md, len(self.pool), self.g_ext_max_disp):
            entries = filter_spin_consistent_anchors(
                self.pool.entries(), float(anchor.get("s2", 0.0)), max_s2_diff=0.15
            )
            w = (
                solve_g_ext_diis_weights(
                    [e["coords"] for e in entries],
                    coords,
                    reg=1e-3,
                    max_l1=self.g_ext_max_l1,
                    min_weight=self.g_ext_min_weight,
                    max_res_ratio=self.g_ext_max_res_ratio,
                )
                if len(entries) >= 2
                else None
            )
            if w is not None:
                dm_ext_cp = None
                for wk, ent in zip(w.tolist(), entries):
                    if abs(wk) < 1e-8:
                        continue
                    qk, _ = kabsch_global_rotation(ent["coords"], coords)
                    if float(np.linalg.norm(qk - np.eye(3))) > 1e-6:
                        assert build_ao_rotation_matrix is not None
                        q_b = np.broadcast_to(qk[None, :, :], (mol.natm, 3, 3)).copy()
                        u_mat = build_ao_rotation_matrix(ent["mol"], q_b)
                        dm_rk = _rotate_dm_gpu(ent["dm"], u_mat)
                    else:
                        dm_rk = cp.asarray(ent["dm"], dtype=cp.float64)
                    term = float(wk) * dm_rk
                    dm_ext_cp = term if dm_ext_cp is None else (dm_ext_cp + term)
                if dm_ext_cp is not None:
                    dm_ext_pur = _lowdin_purify_and_tag_gpu(
                        dm_ext_cp, mol, is_uks=self.is_uks, max_eig_dev=self.g_ext_max_eig_dev
                    )
                    if dm_ext_pur is not None:
                        return dm_ext_pur, lane, float(md), 0
                    self.g_ext_fallbacks += 1
            else:
                self.g_ext_fallbacks += 1

        dm0_cp, md_exact = transport_dm_to_mol(
            anchor["mol"],
            anchor["coords"],
            anchor["dm"],
            mol,
            coords,
            is_uks=self.is_uks,
            use_local_frames=(lane == "C" and self.use_local_frames_on_lane_c),
        )
        return dm0_cp, lane, float(md_exact), 0

    def _probe_and_rescue_cf(self, mol, mf_gpu, e_ha: float) -> tuple[Any, float, float, int, bool]:
        """Two-stage GPU-first coarse-grid RKS external stability probe + UKS BS rescue."""
        assert dft is not None and cp is not None
        mo_c_raw = cp.asnumpy(mf_gpu.mo_coeff)
        mo_occ_raw = cp.asnumpy(mf_gpu.mo_occ)
        mo_e_raw = cp.asnumpy(mf_gpu.mo_energy)
        if mo_c_raw.ndim == 2:
            mo_c_r = np.asarray(mo_c_raw, dtype=np.float64)
            mo_occ_r = np.asarray(mo_occ_raw, dtype=np.float64)
            mo_e_r = np.asarray(mo_e_raw, dtype=np.float64)
        else:
            mo_c_r = np.asarray(mo_c_raw[0], dtype=np.float64)
            mo_occ_r = np.asarray(mo_occ_raw[0], dtype=np.float64) * 2.0
            mo_e_r = np.asarray(mo_e_raw[0], dtype=np.float64)

        def _to_np(x):
            if isinstance(x, (tuple, list)):
                return tuple(cp.asnumpy(v) if hasattr(v, "get") else np.asarray(v) for v in x)
            return cp.asnumpy(x) if hasattr(x, "get") else np.asarray(x)

        # Stage 1: GPU-resident external stability check (reusing mf_gpu.with_df; ~0.3s vs >100s CPU HDF5)
        stage1_ran_unstable = False
        gpu_cycles = 0
        try:
            rks_gpu = dft.RKS(mol, xc=self.xc).density_fit(auxbasis=self.df_auxbasis).to_gpu()
            rks_gpu.grids.level = 1
            rks_gpu.verbose = 0
            rks_gpu.with_df = mf_gpu.with_df
            rks_gpu.mo_coeff = cp.asarray(mo_c_r, dtype=cp.float64)
            rks_gpu.mo_occ = cp.asarray(mo_occ_r, dtype=cp.float64)
            rks_gpu.mo_energy = cp.asarray(mo_e_r, dtype=cp.float64)
            rks_gpu.e_tot = float(e_ha)
            _, mo_ext_g, _, stable_g = rks_gpu.stability(
                internal=False, external=True, return_status=True, nroots=1, tol=1e-3
            )
            if bool(stable_g):
                self._consecutive_cf_stable += 1
                return mf_gpu, float(e_ha), 0.0, 1, False

            stage1_ran_unstable = True
            self._consecutive_cf_stable = 0
            mo_gnp = _to_np(mo_ext_g)
            dm_rot_g = np.asarray(
                rks_gpu.to_cpu().to_uks().make_rdm1(mo_gnp, (mo_occ_r * 0.5, mo_occ_r * 0.5)),
                dtype=np.float64,
            )
            dm_rot_cp = _lowdin_purify_and_tag_gpu(dm_rot_g, mol, is_uks=True)
            mf_rescue = self._new_mf(mol, with_df=mf_gpu.with_df, force_uks=True)
            e_r = float(mf_rescue.kernel(dm_rot_cp))
            cp.cuda.Stream.null.synchronize()
            gpu_cycles += int(mf_rescue.cycles)
            s2_r = float(mf_rescue.spin_square()[0])
            if mf_rescue.converged and s2_r > 1e-3 and e_r <= e_ha + 1e-6:
                self.cf_rescue_count += 1
                self._consecutive_cf_stable = 0
                return mf_rescue, e_r, s2_r, gpu_cycles + 1, True

            # One damped GPU rescue attempt before touching Stage 2 CPU
            mf_damp = self._new_mf(mol, with_df=mf_gpu.with_df, max_cycle=20, force_uks=True)
            mf_damp.damp = 0.25
            mf_damp.level_shift = 0.15
            mf_damp.kernel(dm_rot_cp)
            cp.cuda.Stream.null.synchronize()
            gpu_cycles += int(mf_damp.cycles)

            mf_pol = self._new_mf(mol, with_df=mf_gpu.with_df, max_cycle=80, force_uks=True)
            e_p = float(mf_pol.kernel(mf_damp.make_rdm1()))
            cp.cuda.Stream.null.synchronize()
            gpu_cycles += int(mf_pol.cycles)
            s2_p = float(mf_pol.spin_square()[0])
            if mf_pol.converged and s2_p > 1e-3 and e_p <= e_ha + 1e-6:
                self.cf_rescue_count += 1
                self._consecutive_cf_stable = 0
                return mf_pol, e_p, s2_p, gpu_cycles + 1, True
        except Exception:
            stage1_ran_unstable = False

        if not (self.allow_cpu_cf_fallback and int(mol.natm) <= 25):
            return mf_gpu, float(e_ha), 0.0, 1 + gpu_cycles, False

        # Stage 2: Exact CPU RKS external stability fallback ONLY if Stage 1 failed or unstable GPU rescue failed
        self.cf_stage2_cpu_count += 1
        rks_probe = None
        try:
            rks_probe = dft.RKS(mol, xc=self.xc).density_fit(auxbasis=self.df_auxbasis)
            rks_probe.grids.level = 1
            rks_probe.grids.build()
            rks_probe.verbose = 0
            rks_probe.mo_coeff = mo_c_r
            rks_probe.mo_occ = mo_occ_r
            rks_probe.mo_energy = mo_e_r
            rks_probe.e_tot = float(e_ha)

            _, mo_ext, _, stable_e = rks_probe.stability(
                internal=False, external=True, return_status=True, nroots=1, tol=1e-3
            )
            if stable_e:
                self._consecutive_cf_stable += 1
                return mf_gpu, float(e_ha), 0.0, 2 + gpu_cycles, False

            self._consecutive_cf_stable = 0
            dm_rot = np.asarray(
                rks_probe.to_uks().make_rdm1(mo_ext, (mo_occ_r * 0.5, mo_occ_r * 0.5)),
                dtype=np.float64,
            )
            dm_rot_cp = _lowdin_purify_and_tag_gpu(dm_rot, mol, is_uks=True)
            mf_rescue = self._new_mf(mol, with_df=mf_gpu.with_df, force_uks=True)
            e_r = float(mf_rescue.kernel(dm_rot_cp))
            cp.cuda.Stream.null.synchronize()
            s2_r = float(mf_rescue.spin_square()[0])
            total_cf_cyc = int(mf_rescue.cycles) + 2 + gpu_cycles
            if mf_rescue.converged and s2_r > 1e-3 and e_r <= e_ha + 1e-6:
                self.cf_rescue_count += 1
                self._consecutive_cf_stable = 0
                return mf_rescue, e_r, s2_r, total_cf_cyc, True
            return mf_gpu, float(e_ha), 0.0, total_cf_cyc, False
        finally:
            try:
                if rks_probe is not None and getattr(rks_probe, "with_df", None) is not None:
                    rks_probe.with_df.reset()
            except Exception:
                pass
            rks_probe = None

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if self.max_evals is not None and len(self.eval_history) >= self.max_evals:
            raise RuntimeError(f"max_evals_exceeded:{self.max_evals}")
        assert cp is not None and Calculator is not object
        super().calculate(atoms, list(properties), system_changes)
        assert atoms is not None
        t0 = time.perf_counter()
        symbols = list(atoms.get_chemical_symbols())
        coords = np.asarray(atoms.get_positions(), dtype=np.float64).copy()
        mol = self._build_mol(symbols, coords)

        dm0_cp, lane, max_disp, extra_fock = self._choose_dm0(mol, coords)
        if lane != "A" and len(self.eval_history) > 0:
            self._non_lane_a_count += 1
        mf = grad_obj = None
        cf_rescued = False
        try:
            mf = self._new_mf(mol)
            if dm0_cp is None and lane in ("MIX_COLD", "MIX_STEP0") and self.spin == 0:
                mf.with_df.build()
                dm0_cp, mix_ef = make_homo_lumo_mix_dm0_gpu(
                    mol,
                    self.xc,
                    self.df_auxbasis,
                    grid_level=self.grid_level,
                    with_df=mf.with_df,
                    from_rks_converged=(lane == "MIX_STEP0"),
                )
                extra_fock += int(mix_ef)
            e_ha = float(mf.kernel(dm0_cp))
            cp.cuda.Stream.null.synchronize()
            cycles = int(mf.cycles)
            used_fallback = False

            if not mf.converged:
                used_fallback = True
                mf_ls = self._new_mf(mol, with_df=mf.with_df, max_cycle=80)
                mf_ls.level_shift = 0.2
                mf_ls.damp = 0.2
                mf_ls.kernel(mf.make_rdm1())
                cp.cuda.Stream.null.synchronize()
                cycles += int(mf_ls.cycles)

                mf_pol = self._new_mf(mol, with_df=mf.with_df, max_cycle=60)
                e_ha = float(mf_pol.kernel(mf_ls.make_rdm1()))
                cp.cuda.Stream.null.synchronize()
                cycles += int(mf_pol.cycles)
                mf = mf_pol

                if not mf.converged:
                    mf_n = mf.newton()
                    mf_n.grids.level = self.grid_level
                    mf_n.conv_tol = self.conv_tol
                    mf_n.max_cycle = 60
                    mf_n.verbose = 0
                    e_ha = float(mf_n.kernel(mf.make_rdm1()))
                    cp.cuda.Stream.null.synchronize()
                    cycles += int(mf_n.cycles)
                    mf = mf_n

            converged = bool(mf.converged)
            s2 = float(mf.spin_square()[0]) if self.is_uks else 0.0

            homo_lumo_gap_ev = 99.0
            if converged:
                try:
                    mo_e_g = cp.asnumpy(mf.mo_energy)
                    mo_occ_g = cp.asnumpy(mf.mo_occ)
                    if mo_e_g.ndim == 2:
                        mo_e_c = np.asarray(mo_e_g[0], dtype=np.float64)
                        mo_occ_c = np.asarray(mo_occ_g[0], dtype=np.float64)
                    else:
                        mo_e_c = np.asarray(mo_e_g, dtype=np.float64)
                        mo_occ_c = np.asarray(mo_occ_g, dtype=np.float64)
                    occ_mask = mo_occ_c > 0.5
                    virt_mask = mo_occ_c <= 0.5
                    if np.any(occ_mask) and np.any(virt_mask):
                        homo_lumo_gap_ev = float((np.min(mo_e_c[virt_mask]) - np.max(mo_e_c[occ_mask])) * HA_TO_EV)
                except Exception:
                    homo_lumo_gap_ev = 99.0

            if s2 < 1e-4:
                self._evals_since_cf_probe += 1
            else:
                self._evals_since_cf_probe = 0
                self._consecutive_cf_stable = 0
            dist_from_last_probe = (
                float("inf")
                if self._last_cf_probe_coords is None
                else float(kabsch_global_rotation(self._last_cf_probe_coords, coords)[1])
            )
            eff_cf_every = self.cf_probe_every * min(4, 2 ** self._consecutive_cf_stable)
            should_probe_cf = bool(
                self.enable_cf_guard
                and self.is_uks
                and self.spin == 0
                and converged
                and (s2 < 1e-4)
                and (
                    (len(self.eval_history) == 0)
                    or (
                        lane != "A"
                        and dist_from_last_probe >= 0.02
                        and (
                            (self._evals_since_cf_probe >= eff_cf_every)
                            or (self._non_lane_a_count % eff_cf_every == 0)
                        )
                    )
                )
            )
            should_probe_rks_gap = bool(
                (not self.is_uks)
                and self.enable_rks_gap_cf_trigger
                and self.spin == 0
                and converged
                and (homo_lumo_gap_ev < self.cf_gap_thresh_ev)
                and (
                    (len(self.eval_history) == 0)
                    or (
                        lane != "A"
                        and dist_from_last_probe >= 0.05
                        and (self._evals_since_cf_probe >= eff_cf_every)
                    )
                )
            )
            if should_probe_cf or should_probe_rks_gap:
                self._last_cf_probe_coords = coords.copy()
                self._evals_since_cf_probe = 0
                mf, e_ha, s2_new, cf_cyc, cf_rescued = self._probe_and_rescue_cf(mol, mf, e_ha)
                extra_fock += int(cf_cyc)
                if cf_rescued:
                    s2 = s2_new
                    if not self.is_uks:
                        self.is_uks = True
                        self.enable_cf_guard = True
                        self.rks_to_uks_promotions += 1
                        self.pool = LRUAnchorPool(max_slots=self.pool.max_slots)
                        self._step_candidates.clear()

            dm_out_np = cp.asnumpy(mf.make_rdm1()).astype(np.float64)

            if self.always_compute_forces or ("forces" in properties):
                grad_obj = mf.nuc_grad_method()
                grad_obj.grid_response = True
                grad_ha_bohr = np.asarray(grad_obj.kernel(), dtype=np.float64)
                cp.cuda.Stream.null.synchronize()
                self.results["forces"] = -grad_ha_bohr * (HA_TO_EV / BOHR_TO_ANG)

            self.results["energy"] = e_ha * HA_TO_EV
            wall_s = time.perf_counter() - t0

            if converged:
                self._last_converged_dm = dm_out_np
                self._last_converged_coords = coords
                self._last_converged_mol = mol

                if self.is_uks and s2 > 0.01:
                    self._best_bs_anchor = {
                        "eval_idx": len(self.eval_history),
                        "coords": coords,
                        "dm": dm_out_np,
                        "mol": mol,
                        "e_ha": e_ha,
                        "s2": s2,
                        "lane": lane,
                    }

                if self.mode in ("prev_naive", "uks_mix_step0_prev"):
                    self._prev_dm = dm_out_np
                    self._prev_coords = coords
                elif self.mode == "aspc":
                    self._prev_dm = dm_out_np
                    self._prev_coords = coords
                    self._aspc_history.append(dm_out_np)
                    if len(self._aspc_history) > 4:
                        self._aspc_history = self._aspc_history[-4:]
                elif self.mode in ("lru_lowdin", "g_ext_diis"):
                    anchor_entry = {
                        "eval_idx": len(self.eval_history),
                        "coords": coords,
                        "dm": dm_out_np,
                        "mol": mol,
                        "e_ha": e_ha,
                        "s2": s2,
                        "lane": lane,
                    }
                    if len(self.pool) == 0:
                        self.pool.writeback(anchor_entry)
                        self._step_candidates.clear()
                    elif lane != "A":
                        self._step_candidates.append(anchor_entry)
                        if len(self._step_candidates) > 6:
                            self._step_candidates = self._step_candidates[-6:]

            self.eval_history.append(
                {
                    "eval_idx": len(self.eval_history),
                    "lane": lane,
                    "max_disp": None if not np.isfinite(max_disp) else float(max_disp),
                    "cycles": cycles,
                    "extra_fock": int(extra_fock),
                    "fock_evals": int(cycles + extra_fock),
                    "e_ha": e_ha,
                    "s2": s2,
                    "converged": converged,
                    "used_fallback": used_fallback,
                    "cf_rescued": cf_rescued,
                    "wall_s": float(wall_s),
                }
            )
        finally:
            try:
                if mf is not None and getattr(mf, "with_df", None) is not None:
                    mf.with_df.reset()
            except Exception:
                pass
            mf = grad_obj = None
            if (len(self.eval_history) % self.cleanup_every == 0) or (_vram_gb() > self.vram_cleanup_gb):
                _cleanup_gpu()

    def on_sella_step(self, opt) -> None:
        """Observer registered via opt.attach(): promotes accepted candidate only when rho > 0."""
        rho = getattr(opt, "rho", None)
        accepted = (rho is None) or (float(rho) > 0.0)
        if accepted and self._step_candidates and self.mode in ("lru_lowdin", "g_ext_diis"):
            cur_pos = np.asarray(opt.atoms.get_positions(), dtype=np.float64)
            for cand in reversed(self._step_candidates):
                if cur_pos.shape == cand["coords"].shape and np.allclose(
                    cur_pos, cand["coords"], atol=1e-6, rtol=0.0
                ):
                    self.pool.writeback(cand)
                    break
        self._step_candidates.clear()

    def attach_to_sella(self, opt) -> None:
        """Register step-acceptance observer onto a Sella optimizer instance."""
        opt.attach(lambda: self.on_sella_step(opt))

    def certify_saddle_hessian(
        self,
        atoms,
        imag_thresh_cm1: float = -50.0,
        loose_thresh_cm1: float = -10.0,
    ) -> dict[str, Any]:
        """Run analytical GPU Hessian reusing last converged electronic state (with CF guard check)."""
        assert cp is not None and pyscf_thermo is not None
        if len(atoms) > self.hessian_natoms_cutoff:
            raise ValueError(
                f"natoms={len(atoms)} > analytical Hessian cutoff {self.hessian_natoms_cutoff}; use Lane-A 6N FD."
            )
        symbols = list(atoms.get_chemical_symbols())
        coords = np.asarray(atoms.get_positions(), dtype=np.float64)
        mol = self._build_mol(symbols, coords)
        t0 = time.perf_counter()
        mf = hess_obj = None
        cf_rescued = False
        try:
            mf = self._new_mf(mol)
            dm0_cp = None
            if self._last_converged_dm is not None and self._last_converged_mol is not None and self._last_converged_coords is not None:
                dm0_cp, _ = transport_dm_to_mol(
                    self._last_converged_mol,
                    self._last_converged_coords,
                    self._last_converged_dm,
                    mol,
                    coords,
                    is_uks=self.is_uks,
                )
            e_ha = float(mf.kernel(dm0_cp))
            cp.cuda.Stream.null.synchronize()
            s2 = float(mf.spin_square()[0]) if self.is_uks else 0.0
            gap_cert_ev = 99.0
            if (not self.is_uks) and self.enable_rks_gap_cf_trigger and mf.converged:
                try:
                    me = np.asarray(cp.asnumpy(mf.mo_energy), dtype=np.float64)
                    mo = np.asarray(cp.asnumpy(mf.mo_occ), dtype=np.float64)
                    if np.any(mo > 0.5) and np.any(mo <= 0.5):
                        gap_cert_ev = float((np.min(me[mo <= 0.5]) - np.max(me[mo > 0.5])) * HA_TO_EV)
                except Exception:
                    gap_cert_ev = 99.0
            need_cert_probe = bool(
                (self.enable_cf_guard and self.is_uks)
                or ((not self.is_uks) and self.enable_rks_gap_cf_trigger and gap_cert_ev < self.cf_gap_thresh_ev)
            )
            if need_cert_probe and self.spin == 0 and mf.converged and s2 < 1e-4:
                mf, e_ha, s2_new, _, cf_rescued = self._probe_and_rescue_cf(mol, mf, e_ha)
                if cf_rescued:
                    s2 = s2_new
                    if not self.is_uks:
                        self.is_uks = True
                        self.enable_cf_guard = True
                        self.rks_to_uks_promotions += 1
                    self._last_converged_dm = cp.asnumpy(mf.make_rdm1()).astype(np.float64)
                    self._last_converged_coords = coords.copy()
                    self._last_converged_mol = mol

            hess_obj = mf.Hessian()
            hess_raw = hess_obj.kernel()
            cp.cuda.Stream.null.synchronize()
            hess_np = cp.asnumpy(hess_raw) if hasattr(hess_raw, "get") else np.asarray(hess_raw, dtype=np.float64)
            n = mol.natm
            h3n = hess_np.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
            hess_sym_err = float(np.max(np.abs(h3n - h3n.T)))
            thermo = pyscf_thermo.harmonic_analysis(mol, hess_np)
            freqs_cm1 = _extract_freqs_cm1(thermo["freq_wavenumber"])
            imag_strict = [f for f in freqs_cm1 if f < imag_thresh_cm1]
            imag_loose = [f for f in freqs_cm1 if f < loose_thresh_cm1]
            return {
                "n_imag": len(imag_strict),
                "n_imag_loose": len(imag_loose),
                "imag_freqs_cm1": imag_strict,
                "imag_freqs_loose_cm1": imag_loose,
                "lowest_6_freqs_cm1": freqs_cm1[:6],
                "hess_sym_err": hess_sym_err,
                "e_ha": e_ha,
                "s2": s2,
                "scf_converged": bool(mf.converged),
                "cf_rescued_at_cert": cf_rescued,
                "hess_s": float(time.perf_counter() - t0),
                "peak_vram_gb": _vram_gb(),
            }
        finally:
            try:
                if mf is not None and getattr(mf, "with_df", None) is not None:
                    mf.with_df.reset()
            except Exception:
                pass
            mf = hess_obj = None
            _cleanup_gpu()

    def summary_stats(self) -> dict[str, Any]:
        h = self.eval_history
        by_lane: dict[str, list[int]] = {}
        strat: dict[str, dict[str, int]] = {
            "init": {"count": 0, "fock": 0},
            "small_lt_0.01A": {"count": 0, "fock": 0},
            "med_0.01_0.05A": {"count": 0, "fock": 0},
            "large_ge_0.05A": {"count": 0, "fock": 0},
            "spin_jump": {"count": 0, "fock": 0},
        }
        prev_s2: float | None = None
        for idx, row in enumerate(h):
            by_lane.setdefault(row["lane"], []).append(int(row["cycles"]))
            f_ev = int(row["fock_evals"])
            md = row.get("max_disp")
            cur_s2 = float(row.get("s2", 0.0))
            is_spin_jump = (prev_s2 is not None) and (abs(cur_s2 - prev_s2) > 0.1)
            prev_s2 = cur_s2
            if idx == 0 or md is None:
                bkey = "init"
            elif is_spin_jump:
                bkey = "spin_jump"
            elif float(md) < 0.01:
                bkey = "small_lt_0.01A"
            elif float(md) < 0.05:
                bkey = "med_0.01_0.05A"
            else:
                bkey = "large_ge_0.05A"
            strat[bkey]["count"] += 1
            strat[bkey]["fock"] += f_ev
        return {
            "mode": self.mode,
            "total_evals": len(h),
            "total_scf_cycles": int(sum(r["cycles"] for r in h)),
            "total_fock_evals": int(sum(r["fock_evals"] for r in h)),
            "total_fallback_evals": int(sum(1 for r in h if r["used_fallback"])),
            "cf_rescue_count": int(self.cf_rescue_count),
            "cf_stage2_cpu_count": int(self.cf_stage2_cpu_count),
            "rks_to_uks_promotions": int(self.rks_to_uks_promotions),
            "g_ext_fallbacks": int(self.g_ext_fallbacks),
            "final_is_uks": bool(self.is_uks),
            "last_s2": float(h[-1]["s2"]) if h else None,
            "all_converged": all(r["converged"] for r in h),
            "step_stratified_fock": strat,
            "total_wall_s": float(sum(r["wall_s"] for r in h)),
            "scf_wall_s": float(sum(r["wall_s"] for r in h)),
            "lane_counts": {k: len(v) for k, v in by_lane.items()},
            "lane_mean_cycles": {k: float(np.mean(v)) for k, v in by_lane.items()},
        }


def run_bidirectional_irc(
    atoms_ts,
    calc: BridgedPySCFCalculator,
    dx: float = 0.05,
    fmax: float = 0.05,
    max_steps: int = 40,
    ref_r_coords: np.ndarray | None = None,
    ref_p_coords: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run forward and reverse Sella.IRC paths from a converged TS geometry,
    reusing calc's LRU density transport pool and recording endpoint energies, s2,
    reaction barriers, and Kabsch RMSD to reference reactant/product geometries."""
    from sella import IRC

    t0 = time.perf_counter()
    saved_cf_guard = bool(calc.enable_cf_guard)
    saved_rks_gap_trigger = bool(calc.enable_rks_gap_cf_trigger)
    atoms_irc = atoms_ts.copy()
    atoms_irc.calc = calc

    try:
        # Ensure TS energy is anchored
        ts_e_ha = float(atoms_irc.get_potential_energy() / HA_TO_EV)
        ts_s2 = float(calc.eval_history[-1]["s2"]) if calc.eval_history else 0.0
        n_evals_before = len(calc.eval_history)
        n_fock_before = sum(int(r["fock_evals"]) for r in calc.eval_history)

        # Disable CF stability probes while descending IRC toward closed-shell R/P valleys
        calc.enable_cf_guard = False
        calc.enable_rks_gap_cf_trigger = False
        irc = IRC(atoms_irc, dx=float(dx), logfile=None, trajectory=None)
        fwd_conv = bool(irc.run(fmax=float(fmax), steps=int(max_steps), direction="forward"))
        fwd_coords = np.asarray(atoms_irc.get_positions(), dtype=np.float64).copy()
        fwd_e_ha = float(calc.eval_history[-1]["e_ha"]) if calc.eval_history else float("nan")
        fwd_s2 = float(calc.eval_history[-1]["s2"]) if calc.eval_history else 0.0
        fwd_steps = int(getattr(irc, "nsteps", 0))

        rev_conv = bool(irc.run(fmax=float(fmax), steps=int(max_steps), direction="reverse"))
        rev_coords = np.asarray(atoms_irc.get_positions(), dtype=np.float64).copy()
        rev_e_ha = float(calc.eval_history[-1]["e_ha"]) if calc.eval_history else float("nan")
        rev_s2 = float(calc.eval_history[-1]["s2"]) if calc.eval_history else 0.0
        rev_steps = int(getattr(irc, "nsteps", 0))
    finally:
        calc.enable_cf_guard = saved_cf_guard
        calc.enable_rks_gap_cf_trigger = saved_rks_gap_trigger

    n_fock_after = sum(int(r["fock_evals"]) for r in calc.eval_history)
    out: dict[str, Any] = {
        "ts_e_ha": ts_e_ha,
        "ts_s2": ts_s2,
        "fwd_converged": fwd_conv,
        "fwd_steps": fwd_steps,
        "fwd_e_ha": fwd_e_ha,
        "fwd_s2": fwd_s2,
        "fwd_barrier_kcal": float((ts_e_ha - fwd_e_ha) * HA_TO_KCAL),
        "rev_converged": rev_conv,
        "rev_steps": rev_steps,
        "rev_e_ha": rev_e_ha,
        "rev_s2": rev_s2,
        "rev_barrier_kcal": float((ts_e_ha - rev_e_ha) * HA_TO_KCAL),
        "irc_evals": int(len(calc.eval_history) - n_evals_before),
        "irc_fock_evals": int(n_fock_after - n_fock_before),
        "irc_wall_s": float(time.perf_counter() - t0),
    }

    if ref_r_coords is not None and ref_p_coords is not None:
        _, _, r_fwd = kabsch_rmsd(fwd_coords, ref_r_coords)
        _, _, p_fwd = kabsch_rmsd(fwd_coords, ref_p_coords)
        _, _, r_rev = kabsch_rmsd(rev_coords, ref_r_coords)
        _, _, p_rev = kabsch_rmsd(rev_coords, ref_p_coords)
        pair_a = max(r_fwd, p_rev)
        pair_b = max(p_fwd, r_rev)
        out["rmsd_fwd_to_r"] = float(r_fwd)
        out["rmsd_fwd_to_p"] = float(p_fwd)
        out["rmsd_rev_to_r"] = float(r_rev)
        out["rmsd_rev_to_p"] = float(p_rev)
        out["best_endpoint_max_rmsd"] = float(min(pair_a, pair_b))
    return out
