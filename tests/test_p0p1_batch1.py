"""Unit tests for P0+P1 Batch 1 fixes:
  - [P1-1 + B9] Diagonal-free atomic+LR Coulomb plan, exact weight 1.0, exact neighbor-pair J_AB blocks,
                1-bit source_level conditioning with real V3 checkpoint zero-init parity, BS 25% oversampling.
  - [P0-2 + B5 + B6] Semi-canonicalized BS-UNO active-space selection (prevents sigma/2p' intruder),
                pure closed-shell RKS barrier (B5), Cs symmetry projection & Classic-16 TS validation.
  - [P0-3 + B3 + P1-2] RGD1 diverse spin branch selector, Top-30 reactant loader & barrier delta-delta-E,
                OMol25-Large-OOD 45-120a radical filter & B9 ionic f_add=3 accounting.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "remote_ref", WORKSPACE / "remote_scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from equivariant_jfit_net import (
    HA_TO_KCAL,
    JFitEquivariantNet,
    _compute_spd_lr_gamma,
    _coulomb_metric_loss,
    _eval_atomic_coulomb_plan,
    _prepare_atomic_coulomb_plan,
    build_bs_oversample_indices,
    collate_jfit_batch,
    compute_v2_flow_loss,
    extract_neighbor_pair_blocks_from_j2c,
    group_neighbor_pair_blocks_by_element,
    infer_source_level_from_sample_id,
    load_jfit_schema,
)
from bench_apuks_uno_casscf import compute_uno_orbitals
from bench_wave3a_classic16 import (
    build_classic16_reactions,
    compute_classic16_dft_barriers,
    symmetrize_cs_mirror_x,
    validate_classic16_ts_geometry,
)
from bench_audit_1000_reactions import select_diverse_spin_branch_index
from bench_omol25_large_ood import compute_recon_f_add, select_locked_ood_samples
from bench_rgd1_top30_wb97mv_tzvpd import compute_rgd1_barrier_metrics, load_rgd1_reactants


def test_b9_coulomb_zero_diagonal_exact_weight_and_pair_blocks():
    """Verify B9 fixes:
    1. k_lr_pad has strictly 0.0 on diagonal i==i (no double-counting with J_AA).
    2. Inter-atomic monopole Coulomb has exact physical weight 1.0 inside e_quad (0.5 in e_kcal).
    3. Exact neighbor-pair blocks J_AB recover full molecular d^T J d to <1e-11 and zero covered k_lr entries.
    """
    # 2-atom analytical test at R = 6.0 Angstrom (beyond typical pair cutoff)
    z_atoms = torch.tensor([1, 1], dtype=torch.long)
    pos = torch.tensor([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=torch.float64)
    q_atom = torch.tensor([1.0, 0.0], dtype=torch.float64)
    q_int_mols = [torch.cat([q_atom, q_atom], dim=0)]
    # Physically scaled J_AA with self-hardness eta = 2.0 Ha >> 2*0.40/sqrt(pi) = 0.451 Ha
    j_aa = torch.tensor([[2.0, 0.1], [0.1, 1.5]], dtype=torch.float64)
    atomic_j2c = {1: j_aa}
    z_naux_map = {1: 2}

    plan = _prepare_atomic_coulomb_plan(
        z_atoms, pos, [[0, 1]], q_int_mols, atomic_j2c, z_naux_map, lr_gamma=0.40
    )
    k_lr = plan["k_lr_pad"][0]
    # 1. Zero diagonal!
    assert abs(float(k_lr[0, 0])) < 1e-15
    assert abs(float(k_lr[1, 1])) < 1e-15
    # 2. Exact weight 1.0 in e_quad for off-diagonal erf(gamma*R)/R
    r_bohr = 6.0 * 1.8897259886
    k_01_expected = math.erf(0.40 * r_bohr) / r_bohr
    assert abs(float(k_lr[0, 1]) - k_01_expected) < 1e-12
    assert abs(float(k_lr[1, 0]) - k_01_expected) < 1e-12

    d = torch.tensor([0.5, -0.2, -0.3, 0.4], dtype=torch.float64)
    e_quad_plan = float(_eval_atomic_coulomb_plan(plan, d)[0])
    d0, d1 = d[:2], d[2:]
    expected_e_quad = (
        float(d0 @ j_aa @ d0)
        + float(d1 @ j_aa @ d1)
        + 2.0 * float(d0[0] * d1[0]) * k_01_expected  # exact weight 1.0 in double sum (i!=j)
    )
    assert abs(e_quad_plan - expected_e_quad) < 1e-12

    # Check _coulomb_metric_loss matches batched plan identically
    loss_s, ek_s = _coulomb_metric_loss(
        d, None, natoms=2, mse_reg=0.0,
        atomic_j2c=atomic_j2c, z_mol=z_atoms, pos_mol=pos, q_int_mol=q_int_mols[0], z_naux_map=z_naux_map,
    )
    assert abs(float(loss_s) - expected_e_quad / 2.0) < 1e-12
    assert abs(ek_s - 0.5 * expected_e_quad * HA_TO_KCAL) < 1e-10

    # 3. Neighbor-pair exact J_AB blocks: 3-atom molecule where all pairs are < 4.0 A -> EXACT d^T J_full d!
    rng = np.random.default_rng(2026)
    z3 = np.array([6, 1, 1], dtype=np.int64)
    pos3 = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-0.5, 0.9, 0.0]], dtype=np.float64)
    naux_map3 = {6: 4, 1: 2}
    tot_na = 4 + 2 + 2
    a_mat = rng.normal(size=(tot_na, tot_na))
    j_full = a_mat @ a_mat.T + 3.0 * np.eye(tot_na)
    atomic3 = {
        6: torch.tensor(j_full[:4, :4], dtype=torch.float64),
        1: torch.tensor(j_full[4:6, 4:6], dtype=torch.float64),
    }
    # Make H2 have identical on-site block to H1 as in real atomic_j2c
    j_full[6:8, 6:8] = j_full[4:6, 4:6]
    # Re-symmetrize
    j_full = 0.5 * (j_full + j_full.T)

    pblocks_np = extract_neighbor_pair_blocks_from_j2c(
        j_full, z3, pos3, naux_map3, pair_cutoff_ang=4.0, store_dtype=np.float64
    )
    assert len(pblocks_np) == 3  # (0,1), (0,2), (1,2)
    pblocks_t = [[(i, j, torch.tensor(blk, dtype=torch.float64)) for i, j, blk in pblocks_np]]
    q3 = [torch.ones(tot_na, dtype=torch.float64)]
    plan_p = _prepare_atomic_coulomb_plan(
        torch.tensor(z3), torch.tensor(pos3), [[0, 1, 2]], q3, atomic3, naux_map3, pair_blocks=pblocks_t
    )
    # All 3 pairs covered -> k_lr_pad must be identically zero!
    assert float(torch.max(torch.abs(plan_p["k_lr_pad"]))) == 0.0
    vec3 = torch.tensor(rng.normal(size=(tot_na,)), dtype=torch.float64, requires_grad=True)
    e_pred = _eval_atomic_coulomb_plan(plan_p, vec3)[0]
    e_exact = float(vec3.detach().numpy() @ j_full @ vec3.detach().numpy())
    assert abs(float(e_pred.detach()) - e_exact) < 1e-11
    e_pred.backward()
    grad_exact = 2.0 * (j_full @ vec3.detach().numpy())
    assert np.allclose(vec3.grad.numpy(), grad_exact, atol=1e-10)

    # Also verify fast pre-grouped dict format matches exact d^T J_full d to <1e-11!
    grp_dict = group_neighbor_pair_blocks_by_element(pblocks_np, z3)
    plan_g = _prepare_atomic_coulomb_plan(
        torch.tensor(z3), torch.tensor(pos3), [[0, 1, 2]], q3, atomic3, naux_map3, pair_blocks=[grp_dict]
    )
    assert float(torch.max(torch.abs(plan_g["k_lr_pad"]))) == 0.0
    e_pred_g = float(_eval_atomic_coulomb_plan(plan_g, vec3.detach())[0])
    assert abs(e_pred_g - e_exact) < 1e-11


def test_p1_source_level_conditioning_v3_ckpt_zero_init_parity_and_oversampling():
    """Verify V3.1 1-bit source_level conditioning:
    1. Existing V3 checkpoint loads cleanly via strict=False with only cond_level_proj.weight missing.
    2. At epoch 0 (zero-init cond_level_proj), source_level=0 and source_level=1 match V3 bit-for-bit!
    3. Gradients flow into cond_level_proj.weight when source_level=1.
    4. infer_source_level_from_sample_id & build_bs_oversample_indices hit ~25% tier1_ms0_bs!
    """
    assert infer_source_level_from_sample_id("OMol25_pmechdb_1234") == 1.0
    assert infer_source_level_from_sample_id("T1x_sid4522_TS") == 0.0
    assert infer_source_level_from_sample_id("custom_id", {"source_level": 1}) == 1.0

    # Oversampling ratio test: 5% raw BS -> ~25% per epoch
    samples = [
        {"spin": 0, "is_diradical": (i < 50)}
        for i in range(1000)
    ]
    rng = np.random.default_rng(42)
    idx = build_bs_oversample_indices(samples, target_bs_ratio=0.25, rng=rng)
    assert len(idx) == 1000
    realized_bs_frac = sum(1 for k in idx if samples[int(k)]["is_diradical"]) / len(idx)
    assert 0.21 <= realized_bs_frac <= 0.29, f"Expected ~0.25 BS fraction, got {realized_bs_frac:.3f}"

    # Real V3 checkpoint compatibility test (if present in repo)
    v3_ckpt = WORKSPACE / "results" / "jfit_v3_48k_seed2026" / "best_model.pt"
    v3_schema = WORKSPACE / "remote_ref" / "jfit_element_schema_v3.json"
    if v3_ckpt.exists() and v3_schema.exists():
        ckpt = torch.load(v3_ckpt, map_location="cpu", weights_only=False)
        cargs = ckpt["args"]
        net = JFitEquivariantNet(
            schema_path=v3_schema,
            hidden_s=int(cargs["hidden_s"]),
            n_layers=int(cargs["n_layers"]),
            use_spin_flow=bool(cargs["use_spin_flow"]),
        )
        inc = net.load_state_dict(ckpt["model"], strict=False)
        assert list(inc.unexpected_keys) == []
        assert list(inc.missing_keys) == ["cond_level_proj.weight"]
        assert float(torch.max(torch.abs(net.cond_level_proj.weight.detach()))) == 0.0

        z_t = torch.tensor([6, 6, 1, 1], dtype=torch.long)
        pos_t = torch.tensor([[-0.7, 0.0, 0.0], [0.7, 0.0, 0.0], [-1.3, 0.8, 0.0], [1.3, -0.8, 0.0]])
        b_t = torch.zeros(4, dtype=torch.long)
        chg = torch.tensor([0.0])
        spn = torch.tensor([0], dtype=torch.long)
        net.eval()
        with torch.no_grad():
            bb_none = net.forward_backbone(z_t, pos_t, b_t, chg, spn, source_level=None)
            bb_0 = net.forward_backbone(z_t, pos_t, b_t, chg, spn, source_level=torch.tensor([0.0]))
            bb_1 = net.forward_backbone(z_t, pos_t, b_t, chg, spn, source_level=torch.tensor([1.0]))
        assert torch.allclose(bb_none["c_tot"][0], bb_0["c_tot"][0], atol=1e-7)
        assert torch.allclose(bb_none["c_tot"][0], bb_1["c_tot"][0], atol=1e-7)
        assert torch.allclose(bb_none["dirad_logits"], bb_1["dirad_logits"], atol=1e-7)

        # Verify gradient flows immediately into cond_level_proj.weight for source_level=1
        net.train()
        net.zero_grad()
        bb_tr = net.forward_backbone(z_t, pos_t, b_t, chg, spn, source_level=torch.tensor([1.0]))
        loss = (bb_tr["c_tot"][0] ** 2).sum()
        loss.backward()
        assert net.cond_level_proj.weight.grad is not None
        assert float(torch.linalg.norm(net.cond_level_proj.weight.grad)) > 1e-6


def test_b6_semi_canonical_uno_selects_valence_frontier_and_preserves_orthonormality():
    """Verify B6 fix: when n_frac=2 < target_ncas=6 (like pxylylene_twist (8,8)),
    semi-canonicalization with spin-averaged Fock matrix selects highest-energy doubly-occupied
    and lowest-energy virtual frontier orbitals instead of high-energy sigma/2p' spin-polarized intruders!
    """
    rng = np.random.default_rng(101)
    nao = 10
    nocc = 5
    raw = rng.normal(size=(nao, nao))
    s_ao = raw @ raw.T + 1.5 * np.eye(nao)
    sv, svec = np.linalg.eigh(s_ao)
    s_inv_half = (svec / np.sqrt(sv)[None, :]) @ svec.T
    q_orth, _ = np.linalg.qr(rng.normal(size=(nao, nao)))
    c_can = s_inv_half @ q_orth  # exact S-orthonormal canonical basis (0..4 occ, 5..9 virt)

    # Canonical orbital energies:
    # Occupied 0..3: deep sigma at [-2.0, -1.8] and frontier valence pi at [-0.35, -0.25]
    # Diradical core (4, 5): [-0.10, +0.10]
    # Virtuals 6..9: frontier valence pi* at [+0.20, +0.30] and high Rydberg/2p' at [+2.5, +3.0]
    eps = np.array([-2.0, -1.8, -0.35, -0.25, -0.10, +0.10, +0.20, +0.30, +2.5, +3.0])
    fock_avg = s_ao @ c_can @ np.diag(eps) @ c_can.T @ s_ao

    # Construct BS density where UHF spin-polarization slightly depresses deep sigma (0,1: occ=1.995)
    # and populates Rydberg/2p' (8,9: occ=0.005), while true valence pi (2,3: occ=1.9999) and pi* (6,7: occ=0.0001)
    # are closer to 2.0/0.0 — EXACTLY the failure mode of un-semicanonicalized UNO on pxylylene_twist!
    occs_bs = np.array([1.995, 1.996, 1.9999, 1.9998, 1.03, 0.97, 0.0001, 0.0002, 0.004, 0.005])
    dm_bs = c_can @ np.diag(occs_bs) @ c_can.T

    # Without semi-canonicalization: naive occ-sorted UNO puts deep sigma (0,1) & Rydberg (8,9) into active (6,6)!
    uno_naive = compute_uno_orbitals(dm_bs, s_ao, min_ncas=6, max_ncas=6, fock_avg=None)
    assert uno_naive["semi_canonicalized"] is False
    naive_act = uno_naive["mo_uno"][:, uno_naive["active_indices"]]
    naive_fock_e = np.sort(np.diag(naive_act.T @ fock_avg @ naive_act))
    # Naive active space accidentally grabs the -2.0/-1.8 deep sigma and +2.5/+3.0 Rydberg orbitals!
    assert naive_fock_e[0] < -1.5 and naive_fock_e[-1] > 2.0

    # WITH semi-canonicalization: exact S-orthonormality AND selects the exact [-0.35, -0.25, -0.10, +0.10, +0.20, +0.30] valence pi/pi*!
    uno_sc = compute_uno_orbitals(dm_bs, s_ao, min_ncas=6, max_ncas=6, fock_avg=fock_avg)
    assert uno_sc["semi_canonicalized"] is True
    assert uno_sc["ncas"] == 6 and uno_sc["nelecas"] == 6
    assert np.allclose(uno_sc["mo_uno"].T @ s_ao @ uno_sc["mo_uno"], np.eye(nao), atol=1e-11)
    sc_act = uno_sc["mo_uno"][:, uno_sc["active_indices"]]
    sc_fock_e = np.sort(np.diag(sc_act.T @ fock_avg @ sc_act))
    assert np.allclose(sc_fock_e, [-0.35, -0.25, -0.10, 0.10, 0.20, 0.30], atol=1e-10)


def test_b5_classic16_pure_rks_barrier_cs_symmetry_and_ts_validation():
    """Verify B5 barrier fix, Cs symmetry enforcement, and updated cyclobutene_disrot & tfe_2p2_dimer TS geoms."""
    # B5: TME-like open-shell reactant where E_R(BS) is 21 kcal lower than E_R(RKS)
    e_r_rks = -100.000
    e_r_bs = -100.034  # ~21.3 kcal lower than RKS
    e_ts_rks = -99.995
    e_ts_bs = -100.030
    e_ts_ap = -100.031
    e_r_ap = -100.035
    bars = compute_classic16_dft_barriers(
        e_r_rks=e_r_rks, e_r_bs=e_r_bs, s2_r_bs=1.02,
        e_ts_rks=e_ts_rks, e_ts_bs=e_ts_bs, e_ts_ap=e_ts_ap, e_r_ap=e_r_ap,
    )
    # Pure RKS barrier MUST be (e_ts_rks - e_r_rks)*627.51 = +3.14 kcal, NOT +24.5 kcal!
    assert abs(bars["barrier_rks_dft_kcal"] - (e_ts_rks - e_r_rks) * HA_TO_KCAL) < 1e-9
    assert abs(bars["barrier_bs_dft_kcal"] - (e_ts_bs - e_r_bs) * HA_TO_KCAL) < 1e-9
    assert abs(bars["barrier_ap_dft_kcal"] - (e_ts_ap - e_r_ap) * HA_TO_KCAL) < 1e-9

    rxns = {r.rxn_id: r for r in build_classic16_reactions()}
    cb = rxns["cyclobutene_disrot"]
    assert np.allclose(cb.coords_ts_init, symmetrize_cs_mirror_x(cb.coords_ts_init), atol=1e-12)
    assert validate_classic16_ts_geometry("cyclobutene_disrot", cb.coords_ts_init, n_imag=1)[0] is True
    # Collapsed 1,3-butadiene (C3-C4 = 3.05 A) must be rejected!
    bad_cb = cb.coords_ts_init.copy()
    bad_cb[2, 0] = +1.53
    bad_cb[3, 0] = -1.53
    assert validate_classic16_ts_geometry("cyclobutene_disrot", bad_cb, n_imag=1)[0] is False

    tfe = rxns["tfe_2p2_dimer"]
    assert validate_classic16_ts_geometry("tfe_2p2_dimer", tfe.coords_ts_init, n_imag=1)[0] is True
    # vdW complex (C2-C3 = 3.40 A) must be rejected!
    bad_tfe = tfe.coords_ts_init.copy()
    bad_tfe[2, 2] = 2.50
    assert validate_classic16_ts_geometry("tfe_2p2_dimer", bad_tfe, n_imag=1)[0] is False


def test_p03_p12_rgd1_reactants_diverse_branch_and_omol25_ood_filters():
    """Verify RGD1 diverse branch selection, Top-30 reactant loading/barriers, OOD 45-120a rad filter & B9 f_add."""
    branches = np.array([
        [1.0, 0.0, 0.0],
        [-0.99, 0.01, 0.0],  # nearly collinear (-Z2 flip)
        [0.05, 0.99, 0.0],   # orthogonal diverse branch!
    ])
    assert select_diverse_spin_branch_index(branches, 0) == 2

    # B9 f_add exact accounting
    assert compute_recon_f_add(k_from_sl=False, charge=0) == 1
    assert compute_recon_f_add(k_from_sl=False, charge=1) == 1
    assert compute_recon_f_add(k_from_sl=True, charge=0) == 2
    assert compute_recon_f_add(k_from_sl=True, charge=1) == 3
    assert compute_recon_f_add(k_from_sl=True, charge=-1) == 3

    # OOD 45-120a filter rejects 10-atom radical from large_rad
    recs = [
        {"sample_id": "rad_small", "symbols": ["C"] * 10, "coords": np.zeros((10, 3)), "charge": 0, "spin": 1, "is_unrestricted": True, "s2_actual": 0.75},
        {"sample_id": "rad_large", "symbols": ["C"] * 55, "coords": np.zeros((55, 3)), "charge": 0, "spin": 1, "is_unrestricted": True, "s2_actual": 0.75},
        {"sample_id": "cl_large", "symbols": ["C"] * 60, "coords": np.zeros((60, 3)), "charge": 0, "spin": 0, "is_unrestricted": False, "s2_actual": 0.0},
    ]
    sel_strict = select_locked_ood_samples(recs, n_closed=1, n_rad=2, n_ms0=0, min_rad_nat=45, allow_rad_fallback=False)
    assert [r["sample_id"] for r in sel_strict] == ["cl_large", "rad_large"]
    sel_fb = select_locked_ood_samples(recs, n_closed=1, n_rad=2, n_ms0=0, min_rad_nat=45, allow_rad_fallback=True)
    assert [(r["sample_id"], r["stratum"]) for r in sel_fb] == [
        ("cl_large", "large_closed_45_120a"),
        ("rad_large", "large_rad"),
        ("rad_small", "rad_lt45_fallback"),
    ]

    # RGD1 Top-30 reactants JSON loader (real file staged by v100-ops) + barrier metrics
    r_json = WORKSPACE / "data_local" / "rgd1_top30_reactants.json"
    if r_json.exists():
        loaded = load_rgd1_reactants(["MR_573405_1"], reactants_json=r_json)
        assert "MR_573405_1" in loaded
        assert loaded["MR_573405_1"]["r_coords"].ndim == 2 and loaded["MR_573405_1"]["r_coords"].shape[1] == 3

    bm = compute_rgd1_barrier_metrics(
        e_ts_rks=-200.00, e_ts_uks=-200.05, s2_ts_uks=0.85,
        e_r_rks=-200.10, e_r_uks=-200.10, s2_r_uks=0.0,
    )
    assert bm["r_is_closed"] is True
    assert abs(bm["barrier_err_delta_delta_e_kcal"] - 0.05 * HA_TO_KCAL) < 1e-8


def test_bochner_spd_atomic_coulomb_vs_indefinite_truncated_pairs():
    """Verify exact spectral SPD guarantee of Bochner-capped B9 atomic+LR Coulomb metric:
      1. On multi-atom molecules with realistic def2-universal-jfit Gaussian exponents,
         BOTH uncapped erf(0.40*R)/R AND hard-truncated R<4.0A pair-block hybrid matrices are indefinite (lambda_min < 0).
      2. Pure B9 atomic+LR with _compute_spd_lr_gamma is strictly SPD (0 negative eigenvalues,
         lambda_min >= 0.05 * min_Z lambda_min(J_ZZ) > 0) and matches _eval_atomic_coulomb_plan to <1e-10.
      3. Packed Cholesky L (fp16) evaluated as ||L^T d||^2 stays strictly SPD even when raw J_fp16 goes negative.
    """
    from scipy.special import erf as sp_erf

    exps = {
        1: np.array([0.12, 0.35, 1.1, 3.8, 15.0]),
        6: np.array([0.08, 0.22, 0.65, 2.0, 6.5, 22.0, 85.0]),
    }
    # 12-atom C4H8-like chain spanning >5 Angstrom so R<4.0A truncation splits bonded vs non-bonded pairs
    z_list = [6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1]
    pos_ang = np.array([
        [0.0, 0.0, 0.0],
        [1.52, 0.0, 0.0],
        [2.30, 1.28, 0.0],
        [3.82, 1.28, 0.20],
        [-0.36, -0.52, 0.89],
        [-0.36, -0.52, -0.89],
        [1.88, -0.52, 0.89],
        [1.88, -0.52, -0.89],
        [1.94, 1.80, 0.89],
        [1.94, 1.80, -0.89],
        [4.18, 1.80, 1.09],
        [4.18, 1.80, -0.69],
    ], dtype=np.float64)
    ang2bohr = 1.8897259886
    pos_b = pos_ang * ang2bohr

    exps_all, centers, slices = [], [], []
    off = 0
    for i, zi in enumerate(z_list):
        e = exps[zi]
        exps_all.append(e)
        centers.append(np.repeat(pos_b[i : i + 1], len(e), axis=0))
        slices.append((off, off + len(e)))
        off += len(e)
    exps_all = np.concatenate(exps_all)
    centers = np.concatenate(centers, axis=0)
    mu = np.sqrt((exps_all[:, None] * exps_all[None, :]) / (exps_all[:, None] + exps_all[None, :]))
    r_mat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    j_exact = np.where(
        r_mat > 1e-10,
        sp_erf(mu * np.maximum(r_mat, 1e-10)) / np.maximum(r_mat, 1e-10),
        (2.0 / math.sqrt(math.pi)) * mu,
    )

    atomic_j2c = {}
    z_naux_map = {}
    elem_jq = []
    for i, zi in enumerate(z_list):
        if zi not in atomic_j2c:
            s0, s1 = slices[i]
            jm = torch.tensor(j_exact[s0:s1, s0:s1], dtype=torch.float64)
            atomic_j2c[zi] = jm
            z_naux_map[zi] = s1 - s0
            elem_jq.append((jm, torch.ones(s1 - s0, dtype=torch.float64)))

    gamma_spd = _compute_spd_lr_gamma(elem_jq, 0.40)
    assert 0.0 < gamma_spd < 0.40

    nat = len(z_list)
    r_ang = np.linalg.norm(pos_ang[:, None, :] - pos_ang[None, :, :], axis=-1)
    r_bohr = r_ang * ang2bohr
    j_at_spd = np.zeros_like(j_exact)
    j_at_040 = np.zeros_like(j_exact)
    j_hyb4 = np.zeros_like(j_exact)
    for i in range(nat):
        si0, si1 = slices[i]
        j_at_spd[si0:si1, si0:si1] = j_exact[si0:si1, si0:si1]
        j_at_040[si0:si1, si0:si1] = j_exact[si0:si1, si0:si1]
        j_hyb4[si0:si1, si0:si1] = j_exact[si0:si1, si0:si1]
        for j in range(nat):
            if i == j:
                continue
            sj0, sj1 = slices[j]
            rb = r_bohr[i, j]
            j_at_spd[si0:si1, sj0:sj1] = math.erf(gamma_spd * rb) / rb
            j_at_040[si0:si1, sj0:sj1] = math.erf(0.40 * rb) / rb
            j_hyb4[si0:si1, sj0:sj1] = j_exact[si0:si1, sj0:sj1] if r_ang[i, j] < 4.0 else (math.erf(0.40 * rb) / rb)

    ev_exact = np.linalg.eigvalsh(j_exact)
    ev_spd = np.linalg.eigvalsh(j_at_spd)
    ev_040 = np.linalg.eigvalsh(j_at_040)
    ev_hyb4 = np.linalg.eigvalsh(j_hyb4)
    min_atom_ev = min(float(torch.linalg.eigvalsh(m)[0].item()) for m in atomic_j2c.values())

    assert ev_exact[0] > 0.0
    assert ev_040[0] < -1e-2, f"Expected uncapped atomic+LR to be indefinite, got {ev_040[0]}"
    assert ev_hyb4[0] < -1e-4, f"Expected truncated R<4A hybrid to be indefinite, got {ev_hyb4[0]}"
    assert ev_spd[0] >= 0.05 * min_atom_ev, f"Bochner SPD lower bound violated: {ev_spd[0]} vs {0.05 * min_atom_ev}"

    # Verify _prepare_atomic_coulomb_plan + _eval_atomic_coulomb_plan matches exact M_AT_SPD quadratic form
    plan = _prepare_atomic_coulomb_plan(
        torch.tensor(z_list, dtype=torch.long),
        torch.tensor(pos_ang, dtype=torch.float64),
        [list(range(nat))],
        [torch.ones(j_exact.shape[0], dtype=torch.float64)],
        atomic_j2c,
        z_naux_map,
        pair_blocks=None,
        lr_gamma=0.40,
    )
    assert abs(plan["lr_gamma_eff"] - gamma_spd) < 1e-12
    rng = np.random.default_rng(7)
    d = rng.normal(0.0, 0.05, size=j_exact.shape[0])
    e_plan = float(_eval_atomic_coulomb_plan(plan, torch.tensor(d, dtype=torch.float64))[0].item())
    e_ref = float(d @ j_at_spd @ d)
    assert e_ref > 0.0
    assert abs(e_plan - e_ref) < 1e-10

    # Verify fp16 packed Cholesky stays strictly SPD whereas raw fp16 J2c can lose definiteness
    l16 = np.linalg.cholesky(j_exact + 1e-6 * np.eye(j_exact.shape[0])).astype(np.float16).astype(np.float64)
    assert np.linalg.eigvalsh(l16 @ l16.T)[0] > 0.0

