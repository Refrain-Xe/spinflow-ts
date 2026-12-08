"""Tiered unit tests for Phase 0.5 local-frame Kabsch + PySCF Dmatrix + RSH reconstruction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("pyscf")
from pyscf import dft, gto, scf

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from dft_scf_flow import (
        ElementSADCache,
        build_ao_rotation_matrix,
        build_auxmol,
        compute_local_rotations,
        dm_to_aux_coeffs,
        lowdin_purify_dm,
        project_dual_endpoint_dm,
        reconstruct_rsh_dm0,
        rotate_dm,
        wigner_d_block,
    )
    from dft_scf_flow.gpu_fast_recon import enforce_jfit_auxbasis
except ImportError:
    from remote_ref import (
        ElementSADCache,
        build_ao_rotation_matrix,
        build_auxmol,
        compute_local_rotations,
        dm_to_aux_coeffs,
        lowdin_purify_dm,
        project_dual_endpoint_dm,
        reconstruct_rsh_dm0,
        rotate_dm,
        wigner_d_block,
    )
    from remote_ref.gpu_fast_recon import enforce_jfit_auxbasis


def test_wigner_l1_equals_active_Q():
    """Verify l=1 Dmatrix block matches active Q in SO(3) to <1e-12 and check l=0..6 orthogonality."""
    rng = np.random.default_rng(2026)
    rotations = [Rotation.random(random_state=rng).as_matrix() for _ in range(10)]
    rotations.extend(
        [
            np.eye(3, dtype=np.float64),
            np.diag([1.0, -1.0, -1.0]),
            np.diag([-1.0, 1.0, -1.0]),
            np.diag([-1.0, -1.0, 1.0]),
        ]
    )
    for q in rotations:
        d1 = wigner_d_block(1, q)
        assert np.allclose(d1, q, atol=1e-12, rtol=0.0)
        for l in range(0, 7):
            dl = wigner_d_block(l, q)
            assert dl.shape == (2 * l + 1, 2 * l + 1)
            assert np.allclose(dl.T @ dl, np.eye(2 * l + 1), atol=1e-12, rtol=0.0)
            assert abs(np.linalg.det(dl) - 1.0) < 1e-11


def test_collinear_local_kabsch_no_singularity():
    """Verify linear C2H2, HCN, and H-H-H avoid collinear singularities and match Q_global."""
    rng = np.random.default_rng(7)
    linear_mols = [
        (["H", "C", "C", "H"], np.array([[0.0, 0.0, -1.66], [0.0, 0.0, -0.60], [0.0, 0.0, 0.60], [0.0, 0.0, 1.66]])),
        (["H", "C", "N"], np.array([[0.0, 0.0, -1.06], [0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])),
        (["H", "H", "H"], np.array([[-0.9, 0.0, 0.0], [0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])),
    ]
    for syms, coords_src in linear_mols:
        for _ in range(3):
            q_true = Rotation.random(random_state=rng).as_matrix()
            shift = rng.normal(0.0, 2.0, size=(1, 3))
            coords_tgt = coords_src @ q_true.T + shift
            q_locals, q_global, max_disp = compute_local_rotations(syms, coords_src, coords_tgt, reg=1e-3)
            assert max_disp < 1e-13
            for i in range(len(syms)):
                assert np.max(np.abs(q_locals[i] - q_global)) < 1e-13
                assert abs(np.linalg.det(q_locals[i]) - 1.0) < 1e-14


def test_hf_rigid_rotation_invariance_spdf():
    """Verify exact HF density & energy invariance on spdf SO2 (RHF) and O2 (UHF) in def2-TZVP."""
    rng = np.random.default_rng(99)
    q = Rotation.random(random_state=rng).as_matrix()
    shift = np.array([[0.4, -0.7, 1.2]])

    # Closed-shell SO2/def2-TZVP (angular momenta s, p, d, f)
    syms_so2 = ["S", "O", "O"]
    r_src = np.array([[0.0, 0.0, 0.0], [0.0, 1.432, 0.0], [1.240, -0.716, 0.0]])
    r_tgt = r_src @ q.T + shift
    mol_src = gto.M(atom=list(zip(syms_so2, r_src.tolist())), basis="def2-TZVP", unit="Angstrom", verbose=0)
    mol_tgt = gto.M(atom=list(zip(syms_so2, r_tgt.tolist())), basis="def2-TZVP", unit="Angstrom", verbose=0)
    mf_src = scf.RHF(mol_src).set(conv_tol=1e-13, conv_tol_grad=1e-10, verbose=0).run()
    mf_tgt = scf.RHF(mol_tgt).set(conv_tol=1e-13, conv_tol_grad=1e-10, verbose=0).run()
    q_locals, q_global, max_disp = compute_local_rotations(syms_so2, r_src, r_tgt, reg=1e-3)
    assert max_disp < 1e-13
    assert np.max(np.abs(q_global - q)) < 1e-12
    u_ao = build_ao_rotation_matrix(mol_src, q_locals)
    dm_rot = rotate_dm(mf_src.make_rdm1(), u_ao)
    assert np.max(np.abs(dm_rot - mf_tgt.make_rdm1())) < 1e-10
    assert abs(mf_tgt.energy_tot(dm=dm_rot) - mf_src.e_tot) < 1e-10
    assert np.max(np.abs(mf_tgt.get_grad(mf_tgt.mo_coeff, mf_tgt.mo_occ, fock=mf_tgt.get_fock(dm=dm_rot)))) < 1e-9

    # Open-shell triplet O2/def2-TZVP (UHF, linear molecule)
    syms_o2 = ["O", "O"]
    o_src = np.array([[0.0, 0.0, -0.605], [0.0, 0.0, 0.605]])
    o_tgt = o_src @ q.T + shift
    mol_o_src = gto.M(atom=list(zip(syms_o2, o_src.tolist())), basis="def2-TZVP", spin=2, unit="Angstrom", verbose=0)
    mol_o_tgt = gto.M(atom=list(zip(syms_o2, o_tgt.tolist())), basis="def2-TZVP", spin=2, unit="Angstrom", verbose=0)
    mf_o_src = scf.UHF(mol_o_src).set(conv_tol=1e-13, conv_tol_grad=1e-10, verbose=0).run()
    mf_o_tgt = scf.UHF(mol_o_tgt).set(conv_tol=1e-13, conv_tol_grad=1e-10, verbose=0).run()
    q_loc_o, _, disp_o = compute_local_rotations(syms_o2, o_src, o_tgt, reg=1e-3)
    assert disp_o < 1e-13
    u_o = build_ao_rotation_matrix(mol_o_src, q_loc_o)
    dm_o_rot = rotate_dm(mf_o_src.make_rdm1(), u_o)
    assert abs(mf_o_tgt.energy_tot(dm=dm_o_rot) - mf_o_src.e_tot) < 1e-10
    assert np.max(np.abs(dm_o_rot[0] + dm_o_rot[1] - (mf_o_tgt.make_rdm1()[0] + mf_o_tgt.make_rdm1()[1]))) < 1e-10


def test_hybrid_dft_rigid_rotation_invariance():
    """Verify wB97X-D/def2-SVP (grid_level=3) energy residual <1e-5 Ha under rigid rotation."""
    rng = np.random.default_rng(17)
    q = Rotation.random(random_state=rng).as_matrix()
    shift = np.array([[1.1, -0.3, 0.5]])

    # H2O: checks total DFT rigid-rotation energy residual < 1e-5 Ha including grid_level=3 anisotropy
    syms_h2o = ["O", "H", "H"]
    r_h2o = np.array([[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]])
    r_h2o_tgt = r_h2o @ q.T + shift
    mol_h1 = gto.M(atom=list(zip(syms_h2o, r_h2o.tolist())), basis="def2-SVP", unit="Angstrom", verbose=0)
    mol_h2 = gto.M(atom=list(zip(syms_h2o, r_h2o_tgt.tolist())), basis="def2-SVP", unit="Angstrom", verbose=0)
    mf_h1 = dft.RKS(mol_h1, xc="hyb_gga_xc_wb97x_d").set(conv_tol=1e-11, conv_tol_grad=1e-9, verbose=0)
    mf_h1.grids.level = 3
    mf_h1.kernel()
    mf_h2 = dft.RKS(mol_h2, xc="hyb_gga_xc_wb97x_d").set(conv_tol=1e-11, conv_tol_grad=1e-9, verbose=0)
    mf_h2.grids.level = 3
    mf_h2.grids.build()
    q_loc_h, _, _ = compute_local_rotations(syms_h2o, r_h2o, r_h2o_tgt, reg=1e-3)
    dm_h_rot = rotate_dm(mf_h1.make_rdm1(), build_ao_rotation_matrix(mol_h1, q_loc_h))
    assert abs(float(mf_h2.energy_tot(dm=dm_h_rot)) - mf_h1.e_tot) < 1e-5

    # CH2O: checks target-frame variational consistency |E(D_rot) - E(D_tgt)| < 1e-6 Ha
    syms = ["O", "C", "H", "H"]
    r_src = np.array([[0.0, 0.0, 1.21], [0.0, 0.0, 0.0], [0.0, 0.94, -0.58], [0.0, -0.94, -0.58]])
    r_tgt = r_src @ q.T + shift
    mol_src = gto.M(atom=list(zip(syms, r_src.tolist())), basis="def2-SVP", unit="Angstrom", verbose=0)
    mol_tgt = gto.M(atom=list(zip(syms, r_tgt.tolist())), basis="def2-SVP", unit="Angstrom", verbose=0)
    mf_src = dft.RKS(mol_src, xc="hyb_gga_xc_wb97x_d").set(conv_tol=1e-11, conv_tol_grad=1e-9, verbose=0)
    mf_src.grids.level = 3
    mf_src.kernel()
    mf_tgt = dft.RKS(mol_tgt, xc="hyb_gga_xc_wb97x_d").set(conv_tol=1e-11, conv_tol_grad=1e-9, verbose=0)
    mf_tgt.grids.level = 3
    mf_tgt.kernel()
    q_locals, _, _ = compute_local_rotations(syms, r_src, r_tgt, reg=1e-3)
    dm_rot = rotate_dm(mf_src.make_rdm1(), build_ao_rotation_matrix(mol_src, q_locals))
    assert abs(float(mf_tgt.energy_tot(dm=dm_rot)) - mf_tgt.e_tot) < 1e-6


def test_dual_endpoint_purification_idempotency():
    """Verify per-spin idempotency ||D_s S D_s - D_s||_F < 1e-12 and exact electron conservation."""
    # Distorted H3O+ style H2O proton shift reaction
    syms = ["O", "H", "H"]
    r_coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.76, 0.59], [0.0, -0.76, 0.59]])
    ts_coords = np.array([[0.0, 0.0, 0.05], [0.15, 0.92, 0.64], [0.0, -0.78, 0.58]])
    p_coords = np.array([[0.0, 0.0, 0.12], [0.35, 1.15, 0.72], [0.0, -0.80, 0.56]])

    mol_r = gto.M(atom=list(zip(syms, r_coords.tolist())), basis="def2-SVP", unit="Angstrom", verbose=0)
    mol_ts = gto.M(atom=list(zip(syms, ts_coords.tolist())), basis="def2-SVP", unit="Angstrom", verbose=0)
    mol_p = gto.M(atom=list(zip(syms, p_coords.tolist())), basis="def2-SVP", unit="Angstrom", verbose=0)

    dm_r = scf.RHF(mol_r).set(verbose=0).run().make_rdm1()
    dm_p = scf.RHF(mol_p).set(verbose=0).run().make_rdm1()
    res = project_dual_endpoint_dm(mol_ts, mol_r, dm_r, mol_p, dm_p)
    s_ts = mol_ts.intor("int1e_ovlp")
    d_spin = 0.5 * res["dm_proj"]
    idem_err = np.linalg.norm(d_spin @ s_ts @ d_spin - d_spin)
    elec_err = abs(float(np.einsum("ij,ij->", res["dm_proj"], s_ts)) - mol_ts.nelectron)
    assert idem_err < 1e-12
    assert elec_err < 1e-12

    # Open-shell UKS verification (doublet CH2/OH style H2O+)
    mol_ur = gto.M(atom=list(zip(syms, r_coords.tolist())), basis="def2-SVP", charge=1, spin=1, unit="Angstrom", verbose=0)
    mol_uts = gto.M(atom=list(zip(syms, ts_coords.tolist())), basis="def2-SVP", charge=1, spin=1, unit="Angstrom", verbose=0)
    mol_up = gto.M(atom=list(zip(syms, p_coords.tolist())), basis="def2-SVP", charge=1, spin=1, unit="Angstrom", verbose=0)
    dm_ur = scf.UHF(mol_ur).set(verbose=0).run().make_rdm1()
    dm_up = scf.UHF(mol_up).set(verbose=0).run().make_rdm1()
    res_u = project_dual_endpoint_dm(mol_uts, mol_ur, dm_ur, mol_up, dm_up)
    s_uts = mol_uts.intor("int1e_ovlp")
    for s_idx, ne_s in enumerate(mol_uts.nelec):
        ds = res_u["dm_proj"][s_idx]
        assert np.linalg.norm(ds @ s_uts @ ds - ds) < 1e-12
        assert abs(float(np.einsum("ij,ij->", ds, s_uts)) - ne_s) < 1e-12

    # Guardrail test: etb:* blocked unless explicit override
    try:
        enforce_jfit_auxbasis("etb:1.5")
        raise AssertionError("Expected ValueError for deprecated etb:1.5")
    except ValueError:
        pass
    assert enforce_jfit_auxbasis("def2-universal-jfit") == "def2-universal-jfit"


def test_reconstruct_rsh_fock_sign_and_parity():
    """Verify exact minus sign of K_RSH and near-exact Fock parity on wB97X-D RKS and UKS."""
    sad = ElementSADCache(method="atom")

    # 1. RKS H2O
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-SVP", unit="Angstrom", verbose=0)
    mf = dft.RKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 3
    mf.conv_tol = 1e-10
    mf.verbose = 0
    mf.kernel()
    dm_gt = mf.make_rdm1()
    fock_gt = mf.get_fock(dm=dm_gt)

    dm_sad = sad.get_dm_sad(mol)
    aux_etb = build_auxmol(mol, auxbasis="etb:1.5")
    proj = dm_to_aux_coeffs(mol, aux_etb, dm_gt, dm_sad=dm_sad, metric="coulomb", enforce_conservation=True)
    rec_exact = reconstruct_rsh_dm0(
        mol,
        aux_etb,
        proj["c_tot"],
        dm_proj=dm_gt,
        xc="hyb_gga_xc_wb97x_d",
        dm_sad=dm_sad,
        is_uks=False,
        grid_level=3,
        mf=mf,
    )
    assert np.max(np.abs(rec_exact["fock"] - fock_gt)) < 5e-4
    assert np.max(np.abs(rec_exact["dm0"] - dm_gt)) < 5e-4

    # Compact jfit + coarse grid_level=1 fast caliber must remain well below 1e-2 Ha energy err at cycle 0
    aux_jfit = build_auxmol(mol, auxbasis="def2-universal-jfit")
    proj_j = dm_to_aux_coeffs(mol, aux_jfit, dm_gt, dm_sad=dm_sad, metric="coulomb", enforce_conservation=True)
    rec_j = reconstruct_rsh_dm0(
        mol,
        aux_jfit,
        proj_j["c_tot"],
        dm_proj=dm_gt,
        xc="hyb_gga_xc_wb97x_d",
        dm_sad=dm_sad,
        is_uks=False,
        grid_level=1,
        mf=mf,
    )
    e_j0 = float(mf.energy_tot(dm=rec_j["dm0"]))
    assert abs(e_j0 - mf.e_tot) < 5e-3
    import scipy.linalg
    # Verify exact minus sign vs wrong +K_RSH sign on H2O
    vk_exact = mf.get_k(mol, dm_gt, hermi=1) * 0.222036 + mf.get_k(mol, dm_gt, hermi=1, omega=0.2) * (1.0 - 0.222036)
    fock_wrong = rec_exact["fock"] + vk_exact
    s_h2o = mol.intor("int1e_ovlp")
    _, cw = scipy.linalg.eigh(fock_wrong, s_h2o)
    nocc = mol.nelectron // 2
    dm_wrong = 2.0 * (cw[:, :nocc] @ cw[:, :nocc].T)
    assert abs(float(mf.energy_tot(dm=rec_exact["dm0"])) - mf.e_tot) * 100.0 < abs(float(mf.energy_tot(dm=dm_wrong)) - mf.e_tot)
    assert mf.grids.level == 3

    # 2. UKS triplet O2
    mol_u = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="def2-SVP", spin=2, unit="Angstrom", verbose=0)
    mf_u = dft.UKS(mol_u, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
    mf_u.grids.level = 3
    mf_u.conv_tol = 1e-10
    mf_u.verbose = 0
    mf_u.kernel()
    dm_u_gt = mf_u.make_rdm1()
    dm_u_sad = sad.get_dm_sad(mol_u)
    aux_u_etb = build_auxmol(mol_u, auxbasis="etb:1.5")
    proj_u = dm_to_aux_coeffs(mol_u, aux_u_etb, dm_u_gt, dm_sad=dm_u_sad, metric="coulomb", enforce_conservation=True)
    rec_u = reconstruct_rsh_dm0(
        mol_u,
        aux_u_etb,
        proj_u["c_tot"],
        c_spin=proj_u["c_spin"],
        dm_proj=dm_u_gt,
        xc="hyb_gga_xc_wb97x_d",
        dm_sad=dm_u_sad,
        is_uks=True,
        grid_level=3,
        mf=mf_u,
    )
    assert np.max(np.abs(rec_u["fock"] - mf_u.get_fock(dm=dm_u_gt))) < 5e-4
    assert abs(float(mf_u.energy_tot(dm=rec_u["dm0"])) - mf_u.e_tot) < 1e-4
    assert mf_u.grids.level == 3


def test_reconstruct_rsh_k_from_sl_and_pbe_fallback():
    """Verify dm_proj=None uses sl_xc='PBE' and k_from_sl=True hits <5e-3 Ha variational error."""
    sad = ElementSADCache(method="atom")

    # 1. Closed-shell H2O (RKS)
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-SVP", unit="Angstrom", verbose=0)
    mf = dft.RKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 3
    mf.conv_tol = 1e-10
    mf.verbose = 0
    mf.kernel()
    dm_gt = mf.make_rdm1()
    dm_sad = sad.get_dm_sad(mol)
    aux_jfit = build_auxmol(mol, auxbasis="def2-universal-jfit")
    pj = dm_to_aux_coeffs(mol, aux_jfit, dm_gt, dm_sad=dm_sad, metric="coulomb", enforce_conservation=True)

    rec_pbe = reconstruct_rsh_dm0(
        mol,
        aux_jfit,
        pj["c_tot"],
        dm_proj=None,
        k_from_sl=False,
        sl_xc="PBE",
        xc="hyb_gga_xc_wb97x_d",
        dm_sad=dm_sad,
        is_uks=False,
        grid_level=1,
        mf=mf,
    )
    assert abs(float(mf.energy_tot(dm=rec_pbe["dm0"])) - mf.e_tot) < 2e-2
    assert mf.grids.level == 3

    rec_kpbe = reconstruct_rsh_dm0(
        mol,
        aux_jfit,
        pj["c_tot"],
        dm_proj=None,
        k_from_sl=True,
        sl_xc="PBE",
        xc="hyb_gga_xc_wb97x_d",
        dm_sad=dm_sad,
        is_uks=False,
        grid_level=1,
        mf=mf,
    )
    assert abs(float(mf.energy_tot(dm=rec_kpbe["dm0"])) - mf.e_tot) < 5e-3
    assert mf.grids.level == 3

    # 2. Open-shell O2 triplet (UKS)
    mol_u = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="def2-SVP", spin=2, unit="Angstrom", verbose=0)
    mf_u = dft.UKS(mol_u, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
    mf_u.grids.level = 3
    mf_u.conv_tol = 1e-10
    mf_u.verbose = 0
    mf_u.kernel()
    dm_u_gt = mf_u.make_rdm1()
    dm_u_sad = sad.get_dm_sad(mol_u)
    aux_uj = build_auxmol(mol_u, auxbasis="def2-universal-jfit")
    pju = dm_to_aux_coeffs(mol_u, aux_uj, dm_u_gt, dm_sad=dm_u_sad, metric="coulomb", enforce_conservation=True)

    rec_u_kpbe = reconstruct_rsh_dm0(
        mol_u,
        aux_uj,
        pju["c_tot"],
        c_spin=pju["c_spin"],
        dm_proj=None,
        k_from_sl=True,
        sl_xc="PBE",
        xc="hyb_gga_xc_wb97x_d",
        dm_sad=dm_u_sad,
        is_uks=True,
        grid_level=1,
        mf=mf_u,
    )
    assert abs(float(mf_u.energy_tot(dm=rec_u_kpbe["dm0"])) - mf_u.e_tot) < 5e-3
    assert mf_u.grids.level == 3
