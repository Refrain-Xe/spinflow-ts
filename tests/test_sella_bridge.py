"""Lightweight CPU unit tests for sella_bridge utilities, G-Ext-DIIS weights, and kinematics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
try:
    from dft_scf_flow.sella_bridge import (
        BridgedPySCFCalculator,
        LRUAnchorPool,
        _extract_freqs_cm1,
        aspc_predictor_weights,
        needs_def2_ecp,
        solve_g_ext_diis_weights,
    )
except ImportError:
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))
    from sella_bridge import (
        BridgedPySCFCalculator,
        LRUAnchorPool,
        _extract_freqs_cm1,
        aspc_predictor_weights,
        needs_def2_ecp,
        solve_g_ext_diis_weights,
    )


def test_lru_anchor_pool_4_slots_and_eviction():
    pool = LRUAnchorPool(max_slots=4)
    # Stretch internal coordinate of atom 1 so Kabsch COM-centered displacements differ per slot
    for k in range(5):
        coords_k = np.array([[0.0, 0.0, 0.0], [1.0 + k * 0.04, 0.0, 0.0]], dtype=np.float64)
        pool.writeback({"eval_idx": k, "coords": coords_k, "dm": None})
    assert len(pool) == 4
    tgt = np.array([[0.0, 0.0, 0.0], [1.08, 0.0, 0.0]], dtype=np.float64)
    entry, md = pool.select_nearest(tgt)
    assert entry is not None and entry["eval_idx"] == 2
    assert md < 1e-12
    # Slot k=0 was evicted; selecting k=2 refreshed it to MRU so slot k=1 is evicted next
    pool.writeback({"eval_idx": 5, "coords": np.array([[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]]), "dm": None})
    entry2, md2 = pool.select_nearest(tgt)
    assert entry2 is not None and entry2["eval_idx"] == 2 and md2 < 1e-12


def test_extract_freqs_cm1_real_and_complex():
    raw = np.array([3800.1, 1650.2, 0.0 + 420.5j, -310.7, 15.0], dtype=object)
    freqs = _extract_freqs_cm1(raw)
    assert freqs[0] == -420.5
    assert freqs[1] == -310.7
    assert freqs[-1] == 3800.1


def test_hessian_3n_transpose_reshape():
    rng = np.random.default_rng(42)
    n = 4
    a = rng.normal(size=(3 * n, 3 * n))
    h_sym = 0.5 * (a + a.T)
    hess_4d = h_sym.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    recovered = hess_4d.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    assert np.allclose(recovered, h_sym, atol=1e-15, rtol=0.0)


def test_g_ext_diis_affine_interpolation_and_guard():
    # Pure internal stretch without rotation or COM drift; target at s = 1.5 between s = 0, 1, 2
    r0 = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [-1.2, 0.0, 0.0]], dtype=np.float64)
    delta = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [-0.05, 0.0, 0.0]], dtype=np.float64)
    c_pool = [r0 + 0.0 * delta, r0 + 1.0 * delta, r0 + 2.0 * delta]
    c_tgt = r0 + 1.5 * delta
    w = solve_g_ext_diis_weights(c_pool, c_tgt, reg=1e-12, max_l1=3.0)
    assert w is not None
    assert abs(float(np.sum(w)) - 1.0) < 1e-8
    interp = sum(float(wi) * ci for wi, ci in zip(w, c_pool))
    assert np.max(np.abs(interp - c_tgt)) < 1e-8

    # Near-duplicate points forcing extreme cancellation beyond max_l1 triggers None fallback
    c_dup = [r0 + 0.0 * delta, r0 + 1e-7 * delta]
    w_bad = solve_g_ext_diis_weights(c_dup, r0 + 5.0 * delta, reg=1e-12, max_l1=1.5)
    assert w_bad is None


def test_cf_guard_anchor_selection_respects_lane_a_and_cutoff():
    calc = BridgedPySCFCalculator(mode="lru_lowdin", is_uks=True, enable_cf_guard=True)
    c0 = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64)
    closed_anchor = {"eval_idx": 1, "coords": c0.copy(), "dm": None, "s2": 0.0}
    calc.pool.writeback(closed_anchor)

    # Case 1: Nearest closed-shell anchor at md=0.001 A (< lane_a_cutoff=0.005) is NOT overridden
    c_bs_near = np.array([[0.0, 0.0, 0.0], [1.28, 0.0, 0.0]], dtype=np.float64)
    calc._best_bs_anchor = {"eval_idx": 0, "coords": c_bs_near, "dm": None, "s2": 0.25}
    c_tgt_lane_a = np.array([[0.0, 0.0, 0.0], [1.201, 0.0, 0.0]], dtype=np.float64)
    sel1, md1 = calc._select_best_anchor(c_tgt_lane_a, lane_check_bs=True)
    assert sel1 is not None and sel1["eval_idx"] == 1 and md1 < 0.005

    # Case 2: Nearest closed-shell anchor at md=0.03 A (>= lane_a_cutoff) IS overridden when bs_md < 0.15 A
    c_tgt_lane_b = np.array([[0.0, 0.0, 0.0], [1.23, 0.0, 0.0]], dtype=np.float64)
    c_bs_10 = np.array([[0.0, 0.0, 0.0], [1.33, 0.0, 0.0]], dtype=np.float64)
    calc._best_bs_anchor = {"eval_idx": 0, "coords": c_bs_10, "dm": None, "s2": 0.25}
    sel2, md2 = calc._select_best_anchor(c_tgt_lane_b, lane_check_bs=True)
    assert sel2 is not None and sel2["eval_idx"] == 0 and abs(md2 - 0.05) < 1e-6

    # Case 3: Nearest closed-shell anchor at md=0.03 A is NOT overridden when bs_md >= 0.15 A
    c_bs_far = np.array([[0.0, 0.0, 0.0], [1.73, 0.0, 0.0]], dtype=np.float64)
    calc._best_bs_anchor = {"eval_idx": 0, "coords": c_bs_far, "dm": None, "s2": 0.25}
    sel3, md3 = calc._select_best_anchor(c_tgt_lane_b, lane_check_bs=True)
    assert sel3 is not None and sel3["eval_idx"] == 1 and md3 < 0.05


def test_max_evals_budget_guard():
    import pytest

    calc = BridgedPySCFCalculator(mode="minao", max_evals=2)
    calc.eval_history.extend([{"eval_idx": 0}, {"eval_idx": 1}])
    with pytest.raises(RuntimeError, match="max_evals_exceeded:2"):
        calc.calculate()


def test_g_ext_diis_min_weight_and_res_ratio_guards():
    r0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    delta = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [-0.05, 0.0, 0.0]], dtype=np.float64)
    c_pool = [r0 + 0.0 * delta, r0 + 1.0 * delta]
    # Extrapolation far ahead gives weights [-1.0, 2.0] -> rejected by min_weight=-0.5
    c_far = r0 + 2.0 * delta
    assert solve_g_ext_diis_weights(c_pool, c_far, reg=1e-12, max_l1=3.5) is not None
    assert solve_g_ext_diis_weights(c_pool, c_far, reg=1e-12, max_l1=3.5, min_weight=-0.5) is None

    # Orthogonal target relative to anchors: extrapolation cannot cut displacement residual -> max_res_ratio rejects
    ortho_tgt = r0 + np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, -0.5, 0.0]], dtype=np.float64)
    assert (
        solve_g_ext_diis_weights(c_pool, ortho_tgt, reg=1e-6, max_l1=3.0, min_weight=-0.5, max_res_ratio=0.85)
        is None
    )


def test_calculator_mix_modes_and_summary_stats_keys():
    for mode_name in ("uks_mix_cold", "uks_mix_step0_prev"):
        calc = BridgedPySCFCalculator(
            mode=mode_name,
            is_uks=True,
            enable_rks_gap_cf_trigger=True,
            cf_gap_thresh_ev=5.5,
        )
        assert calc.mode == mode_name
        stats = calc.summary_stats()
        for req in ("cf_stage2_cpu_count", "rks_to_uks_promotions", "g_ext_fallbacks", "final_is_uks"):
            assert req in stats
        assert stats["final_is_uks"] is True


def test_zero_oracle_route_from_step0():
    scripts_dir = WORKSPACE / "scripts"
    remote_scripts_dir = WORKSPACE / "remote_scripts"
    for p in (scripts_dir, remote_scripts_dir):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from sella_bench_common import zero_oracle_route_from_step0

    # Confident closed shell -> RKS + dynamic gap CF trigger enabled
    assert zero_oracle_route_from_step0({"pred_is_uks": False, "dirad_prob": 0.02}, spin=0) == (False, False, True)
    # Borderline risk (p >= 0.15) even if funnel picked closed -> UKS + CF-guard enabled
    assert zero_oracle_route_from_step0({"pred_is_uks": False, "dirad_prob": 0.20}, spin=0) == (True, True, False)
    # Variational funnel chose BS branch -> UKS + CF-guard enabled
    assert zero_oracle_route_from_step0({"pred_is_uks": True, "dirad_prob": 0.99}, spin=0) == (True, True, False)
    # Open-shell triplet -> UKS without external singlet CF-guard
    assert zero_oracle_route_from_step0({"pred_is_uks": True, "dirad_prob": 0.0}, spin=2) == (True, False, False)


def test_aspc_weights_exact_linear_and_symmetry_locking():
    for m in (1, 2, 3, 4):
        w = aspc_predictor_weights(m, max_order=4)
        assert len(w) == m
        assert abs(float(np.sum(w)) - 1.0) < 1e-12
        if m >= 2:
            # Exact linear extrapolation f(t) = 3.0 + 2.5 * t evaluated at t = 0, -1, ..., -(m-1) -> f(1) = 5.5
            vals = np.array([3.0 + 2.5 * (-j) for j in range(m)], dtype=np.float64)
            assert abs(float(np.dot(w, vals)) - 5.5) < 1e-12

    # Algebraic symmetry-locking theorem: closed history (P_a == P_b) => ASPC prediction strictly closed
    rng = np.random.default_rng(7)
    hist = []
    for _ in range(4):
        p = rng.normal(size=(8, 8))
        p = 0.5 * (p + p.T)
        hist.append(np.stack([p, p], axis=0))
    w4 = aspc_predictor_weights(4, max_order=4)
    p_pred = sum(float(wk) * hk for wk, hk in zip(w4, hist))
    assert np.max(np.abs(p_pred[0] - p_pred[1])) < 1e-14


def test_needs_def2_ecp_and_aspc_mode_and_stratified_stats():
    assert not needs_def2_ecp(["C", "H", "N", "O", "Fe", "Cu", "Zn", "Br"])
    assert needs_def2_ecp(["C", "H", "O", "W"])
    assert needs_def2_ecp(["C", "H", "I"])
    assert needs_def2_ecp(["Mo", "Cu", "S"])

    calc = BridgedPySCFCalculator(mode="aspc", is_uks=False)
    calc.eval_history = [
        {"eval_idx": 0, "lane": "COLD", "max_disp": None, "cycles": 15, "extra_fock": 0, "fock_evals": 15, "s2": 0.0, "converged": True, "used_fallback": False, "wall_s": 1.0},
        {"eval_idx": 1, "lane": "A", "max_disp": 0.004, "cycles": 4, "extra_fock": 0, "fock_evals": 4, "s2": 0.0, "converged": True, "used_fallback": False, "wall_s": 0.3},
        {"eval_idx": 2, "lane": "B", "max_disp": 0.03, "cycles": 6, "extra_fock": 0, "fock_evals": 6, "s2": 0.0, "converged": True, "used_fallback": False, "wall_s": 0.4},
        {"eval_idx": 3, "lane": "C", "max_disp": 0.09, "cycles": 9, "extra_fock": 0, "fock_evals": 9, "s2": 0.0, "converged": True, "used_fallback": False, "wall_s": 0.6},
        {"eval_idx": 4, "lane": "B", "max_disp": 0.02, "cycles": 11, "extra_fock": 2, "fock_evals": 13, "s2": 0.65, "converged": True, "used_fallback": False, "wall_s": 0.8},
    ]
    st = calc.summary_stats()
    strat = st["step_stratified_fock"]
    assert strat["init"] == {"count": 1, "fock": 15}
    assert strat["small_lt_0.01A"] == {"count": 1, "fock": 4}
    assert strat["med_0.01_0.05A"] == {"count": 1, "fock": 6}
    assert strat["large_ge_0.05A"] == {"count": 1, "fock": 9}
    assert strat["spin_jump"] == {"count": 1, "fock": 13}
