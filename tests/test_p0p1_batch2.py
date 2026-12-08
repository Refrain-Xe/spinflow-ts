"""Unit tests for P0+P1 Batch 2 fixes:
  - [P1-3] OMol25 10k-frame pure-NN pre-screening & official .gbw hunt:
           stretched-bond ratio, closed-shell reactive pool filtering, batched backbone pre-screening.
  - [P0-4 + B4] MME55 Carbon-9 FixAtoms convergence verification:
           strict Euclidean free-atom fmax_free_eV_A gate rejecting false trust-radius convergence,
           FixAtoms rigid-body rotation/translation disabling in Sella kwargs,
           tightened G-Ext-DIIS large-step guard (max_disp >= 0.05 A -> lru_lowdin) & spin-consistent anchors,
           and MME55 Carbon-9 DLPNO-CCSD(T) barrier MAE calculator.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "remote_ref", WORKSPACE / "remote_scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema
from sella_bridge import (
    BridgedPySCFCalculator,
    compute_free_fmax,
    filter_spin_consistent_anchors,
    should_use_g_ext_diis,
    verify_strict_convergence,
)
from bench_mme55_clusters import (
    CARBON9_REACTANT_MAP,
    HA_TO_KCAL,
    build_sella_fixatoms_kwargs,
    compute_mme55_barrier_mae,
)
from bench_omol25_10k_prescreen_hunt import (
    compute_max_stretched_bond_ratio,
    filter_hunt_candidates,
    load_hunt_pool_records,
    prescreen_batch_backbone,
)


def test_p13_omol25_10k_prescreen_filter_and_batched_backbone(tmp_path):
    """Verify P1-3 candidate filtering, stretched-bond detection, JSON loader, and batched GPU/CPU backbone ranking."""
    # Stretched C-C bond at 2.10 A vs 2*0.75=1.50 A -> ratio = 1.40
    r_str = compute_max_stretched_bond_ratio(["C", "C"], np.array([[0.0, 0.0, 0.0], [2.10, 0.0, 0.0]]))
    assert abs(r_str - 1.40) < 1e-6
    # Normal equilibrium C-C bond at 1.50 A -> ratio = 1.00 (outside [1.15, 2.00] -> 0.0)
    r_eq = compute_max_stretched_bond_ratio(["C", "C"], np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0]]))
    assert r_eq == 0.0

    pool = [
        # Valid pmechdb closed-shell stretched singlet
        {
            "sample_id": "pmechdb_0001",
            "source": "pmechdb/rxn1",
            "symbols": ["C", "C", "H", "H"],
            "coords": [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0], [-0.9, 0.6, 0.0], [3.0, -0.6, 0.0]],
            "charge": 0,
            "spin": 0,
            "orca_is_uks": False,
            "orca_s2": 0.0,
            "orca_energy_ha": -77.1234,
        },
        # Valid ani1xbb closed-shell singlet
        {
            "sample_id": "ani1xbb_0002",
            "source": "ani1xbb/f2",
            "symbols": ["C", "O", "H", "H"],
            "coords": [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.9, 0.6, 0.0], [-0.9, -0.6, 0.0]],
            "charge": 0,
            "spin": 0,
            "orca_is_uks": True,
            "orca_s2": 0.0001,  # converged closed-shell despite UKS flag!
            "orca_energy_ha": -114.5,
        },
        # Excluded: already broken-symmetry in official ORCA
        {
            "sample_id": "pmechdb_already_bs",
            "source": "pmechdb/rxn2",
            "symbols": ["C", "C", "H", "H"],
            "coords": [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [-0.9, 0.6, 0.0], [3.1, -0.6, 0.0]],
            "charge": 0,
            "spin": 0,
            "orca_is_uks": True,
            "orca_s2": 0.65,
            "orca_energy_ha": -77.15,
        },
        # Excluded: rgd_uks subset
        {
            "sample_id": "rgd_uks_0003",
            "source": "rgd_uks/rxn3",
            "symbols": ["C", "C", "H", "H"],
            "coords": [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0], [-0.9, 0.6, 0.0], [3.0, -0.6, 0.0]],
            "charge": 0,
            "spin": 0,
            "orca_is_uks": False,
            "orca_s2": 0.0,
            "orca_energy_ha": -77.10,
        },
        # Excluded: spin > 0 radical
        {
            "sample_id": "pmechdb_rad",
            "source": "pmechdb/rad",
            "symbols": ["C", "H", "H", "H"],
            "coords": [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-0.5, 0.9, 0.0], [-0.5, -0.9, 0.0]],
            "charge": 0,
            "spin": 1,
            "orca_is_uks": True,
            "orca_s2": 0.75,
            "orca_energy_ha": -39.8,
        },
        # Excluded: in exclude_ids
        {
            "sample_id": "pmechdb_in_train",
            "source": "pmechdb/tr",
            "symbols": ["C", "C", "H", "H"],
            "coords": [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0], [-0.9, 0.6, 0.0], [3.0, -0.6, 0.0]],
            "charge": 0,
            "spin": 0,
            "orca_is_uks": False,
            "orca_s2": 0.0,
            "orca_energy_ha": -77.12,
        },
    ]
    jp = tmp_path / "hunt_pool.json"
    jp.write_text(json.dumps(pool), encoding="utf-8")

    loaded = load_hunt_pool_records(input_jsons=[jp])
    assert len(loaded) == 6
    cands = filter_hunt_candidates(
        loaded,
        include_subsets={"pmechdb", "ani1xbb", "orbnet_denali", "rmechdb"},
        exclude_subsets={"rgd_uks"},
        exclude_ids={"pmechdb_in_train"},
        require_orca_closed=True,
    )
    assert {c["sample_id"] for c in cands} == {"pmechdb_0001", "ani1xbb_0002"}

    # Batched pure-NN backbone pre-screening runs cleanly and returns descending dirad_prob
    torch.manual_seed(7)
    schema_p = WORKSPACE / "remote_ref" / "jfit_element_schema_v3.json"
    schema = load_jfit_schema(schema_p)
    sym_to_z = {sym: int(m["Z"]) for sym, m in schema["elements"].items()}
    net = JFitEquivariantNet(schema_path=schema_p, hidden_s=32, hidden_l={1: 8, 2: 6, 3: 4, 4: 2}, n_layers=2, use_spin_flow=True)
    ranked, wall_s = prescreen_batch_backbone(net, sym_to_z, cands, batch_size=2, device="cpu", source_level=1.0)
    assert len(ranked) == 2
    assert wall_s >= 0.0
    assert 0.0 <= ranked[1]["dirad_prob"] <= ranked[0]["dirad_prob"] <= 1.0


def test_b4_mme55_strict_fixatoms_convergence_gext_guard_and_barrier_mae():
    """Verify B4 & P0-4 fixes:
    1. compute_free_fmax ignores frozen outer shell forces and computes strict Euclidean norm on free core.
    2. verify_strict_convergence rejects false Sella trust-radius convergence (e.g. Hc_3_TS1 fmax=0.5182 eV/A!).
    3. build_sella_fixatoms_kwargs disables rigid-body rotation/translation projection when FixAtoms is active.
    4. Tightened G-Ext-DIIS large-step guard rejects max_disp >= 0.05 A & spin-inconsistent anchors.
    5. compute_mme55_barrier_mae computes exact wB97X-D vs Himo DLPNO-CCSD(T)/CBS MAE.
    """
    # 1. Free-core force norm vs huge frozen-shell force
    forces = np.array([
        [0.02, 0.02, 0.02],   # atom 0 (free): norm = 0.0346 < 0.05
        [0.03, 0.03, 0.00],   # atom 1 (free): norm = 0.0424 < 0.05
        [5.00, 0.00, 0.00],   # atom 2 (frozen): ignored!
    ])
    f_euclid, f_comp = compute_free_fmax(forces, free_indices=[0, 1])
    assert abs(f_euclid - np.sqrt(0.03**2 + 0.03**2)) < 1e-12
    assert abs(f_comp - 0.03) < 1e-12
    assert verify_strict_convergence(True, f_euclid, fmax_thresh=0.05) is True

    # 2. Reject false trust-radius convergence (Hc_3_TS1 had sella_conv=True, fmax=0.5182 eV/A!)
    assert verify_strict_convergence(True, 0.5182, fmax_thresh=0.05) is False
    assert verify_strict_convergence(True, 0.1874, fmax_thresh=0.05) is False
    assert verify_strict_convergence(True, 0.0589, fmax_thresh=0.05) is False  # WFOR_ts1 Euclidean > 0.05
    assert verify_strict_convergence(True, None, fmax_thresh=0.05) is False
    assert verify_strict_convergence(True, 0.02, fmax_thresh=0.05, error="TimeoutError") is False

    # 3. FixAtoms Sella kwargs disable conflicting rigid-body rotation/translation projections
    class _FakeSella:
        def __init__(self, atoms, order=0, internal=False, rotations=True, proj_rot=True, proj_trans=True,
                     use_TRICs=True, delta0=0.1, H0=None, trajectory=None, logfile=None):
            pass

    h0 = np.eye(9)
    kw_fix, used_h = build_sella_fixatoms_kwargs(_FakeSella, sella_order=1, has_fixatoms=True, init_hessian_ev_a2=h0, delta0=0.035)
    assert used_h is True
    assert kw_fix["order"] == 1
    assert kw_fix["internal"] is False
    assert kw_fix["rotations"] is False
    assert kw_fix["proj_rot"] is False
    assert kw_fix["proj_trans"] is False
    assert kw_fix["use_TRICs"] is False
    assert kw_fix["delta0"] == 0.035

    kw_free, _ = build_sella_fixatoms_kwargs(_FakeSella, sella_order=1, has_fixatoms=False)
    assert "rotations" not in kw_free

    # 3b. Sella >= 2.6 forwards proj_rot/proj_trans through **kwargs -> PES.__init__
    class _FakeSellaVarKwargs:
        def __init__(self, atoms, order=0, internal=False, trajectory=None, logfile=None, **kwargs):
            pass

    kw_var, _ = build_sella_fixatoms_kwargs(_FakeSellaVarKwargs, sella_order=1, has_fixatoms=True)
    assert kw_var["proj_rot"] is False
    assert kw_var["proj_trans"] is False

    # 4. Tightened G-Ext-DIIS large-step guard & spin-consistent anchor filter
    assert should_use_g_ext_diis(0.049, pool_size=3, max_disp_guard=0.05) is True
    assert should_use_g_ext_diis(0.050, pool_size=3, max_disp_guard=0.05) is False  # >= 0.05 A falls back to lru_lowdin!
    assert should_use_g_ext_diis(0.090, pool_size=4, max_disp_guard=0.05) is False
    assert should_use_g_ext_diis(0.010, pool_size=1, max_disp_guard=0.05) is False

    anchors = [
        {"eval_idx": 0, "s2": 0.00},
        {"eval_idx": 1, "s2": 0.95},
        {"eval_idx": 2, "s2": 1.02},
    ]
    bs_only = filter_spin_consistent_anchors(anchors, ref_s2=1.00, max_s2_diff=0.15)
    assert [a["eval_idx"] for a in bs_only] == [1, 2]

    calc = BridgedPySCFCalculator(mode="g_ext_diis", is_uks=True)
    assert calc.g_ext_max_disp == 0.05
    assert calc.g_ext_max_eig_dev == 0.10
    assert "last_s2" in calc.summary_stats() and "scf_wall_s" in calc.summary_stats()

    # 5. MME55 Carbon-9 barrier MAE vs Himo DLPNO-CCSD(T)/CBS
    r_e = {m["reactant_id"]: -1000.0 for m in CARBON9_REACTANT_MAP.values()}
    # Exact ref barriers + 1.0 kcal/mol uniform shift -> MAE must be 1.000 kcal/mol on the 8 ref reactions!
    ts_e = {}
    for ts_id, meta in CARBON9_REACTANT_MAP.items():
        ref_b = meta["ref_barrier_kcal"]
        ts_e[ts_id] = -1000.0 + ((ref_b + 1.0) if ref_b is not None else 5.0) / HA_TO_KCAL
    bm = compute_mme55_barrier_mae(ts_e, r_e)
    assert bm["n_paired"] == 9
    assert bm["n_with_dlpno_ref"] == 8
    assert abs(bm["mae_kcal"] - 1.0) < 1e-9
    assert abs(bm["me_kcal"] - 1.0) < 1e-9
