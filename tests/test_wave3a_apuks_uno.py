"""CPU unit tests for Wave 3A Yamaguchi AP-UKS and UNO active-space selection."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = WORKSPACE / ("remote_scripts" if (WORKSPACE / "remote_scripts").is_dir() else "scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bench_apuks_uno_casscf import compute_uno_orbitals, yamaguchi_ap_energy
from bench_mme55_clusters import (
    discover_mme55_clusters,
    load_mme55_cluster,
    perturb_free_core,
    select_himo_active_core,
)


def test_yamaguchi_ap_energy_limits():
    # Closed-shell guard: <S^2>_BS < 1e-4 -> weight 0, E_AP == E_BS
    e_ap0, w0 = yamaguchi_ap_energy(-100.0, 0.0, -99.8, 2.0)
    assert w0 == 0.0 and np.isclose(e_ap0, -100.0)

    # Ideal open-shell diradical: <S^2>_BS = 1.0, <S^2>_HS = 2.0 -> w = 1.0, E_AP = 2*E_BS - E_HS
    e_ap1, w1 = yamaguchi_ap_energy(-100.0, 1.0, -99.9, 2.0)
    assert np.isclose(w1, 1.0)
    assert np.isclose(e_ap1, -100.1)

    # Partial diradical: <S^2>_BS = 0.5, <S^2>_HS = 2.0 -> w = 1/3
    e_ap2, w2 = yamaguchi_ap_energy(-100.0, 0.5, -99.7, 2.0)
    assert np.isclose(w2, 1.0 / 3.0)
    assert np.isclose(e_ap2, -100.1)


def test_compute_uno_orbitals_rks_vs_bs():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(4, 4))
    # Strictly positive-definite non-orthogonal overlap matrix S
    s_ao = raw @ raw.T + 0.5 * np.eye(4)

    # Build S-orthonormal MO basis C (C^T S C = I) via Lowdin S^{-1/2}
    sv, svec = np.linalg.eigh(s_ao)
    s_inv_half = (svec / np.sqrt(sv)[None, :]) @ svec.T
    q_orth, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    c_mo = s_inv_half @ q_orth
    assert np.allclose(c_mo.T @ s_ao @ c_mo, np.eye(4), atol=1e-12)

    # 1. Closed-shell RKS density (2 doubly occupied orbitals -> 4 electrons, zero fractional UNOs)
    dm_rks = 2.0 * (c_mo[:, :2] @ c_mo[:, :2].T)
    uno_rks = compute_uno_orbitals(dm_rks, s_ao, min_ncas=2, max_ncas=6)
    assert uno_rks["n_frac"] == 0
    assert np.allclose(uno_rks["occ_uno"], [2.0, 2.0, 0.0, 0.0], atol=1e-10)
    assert np.allclose(uno_rks["mo_uno"].T @ s_ao @ uno_rks["mo_uno"], np.eye(4), atol=1e-10)

    # 2. Broken-symmetry diradical density (HOMO/LUMO localized +/-45 deg -> 2 UNOs with occ=1.0)
    inv_s2 = 1.0 / np.sqrt(2.0)
    c_a = c_mo[:, :2].copy()
    c_b = c_mo[:, :2].copy()
    c_a[:, 1] = inv_s2 * (c_mo[:, 1] + c_mo[:, 2])
    c_b[:, 1] = inv_s2 * (c_mo[:, 1] - c_mo[:, 2])
    dm_bs = (c_a @ c_a.T) + (c_b @ c_b.T)
    uno_bs = compute_uno_orbitals(dm_bs, s_ao, min_ncas=2, max_ncas=6)
    assert uno_bs["n_frac"] == 2
    assert uno_bs["ncas"] == 2 and uno_bs["nelecas"] == 2
    assert uno_bs["active_indices"] == [1, 2]
    assert np.allclose(uno_bs["occ_uno"], [2.0, 1.0, 1.0, 0.0], atol=1e-10)
    assert np.allclose(uno_bs["mo_uno"].T @ s_ao @ uno_bs["mo_uno"], np.eye(4), atol=1e-10)


def test_mme55_himo_core_and_frozen_perturbation():
    mme_fixture = WORKSPACE / "tests" / "fixtures" / "MME55"
    mme_local = WORKSPACE / "stage_pkg" / "mme55_sel" / "MME55"
    mme_remote = WORKSPACE / "data" / "MME55"
    mme_root = next((p for p in (mme_fixture, mme_local, mme_remote) if p.is_dir()), mme_remote)
    clusters = discover_mme55_clusters(mme_root)
    assert [c.sample_id for c in clusters] == [
        "Hc_3_TS1",
        "NiSOD_TS4",
        "CDO_5A",
        "DMML_REACT",
        "CoNHase_INT1",
    ]
    assert [len(c.symbols) for c in clusters] == [58, 59, 81, 96, 116]
    # NiSOD_TS4 omits .CHRG -> 0; CoNHase_INT1 omits .UHF -> 0
    assert [c.charge for c in clusters] == [2, 0, 1, -1, 1]
    assert [c.spin for c in clusters] == [2, 2, 4, 5, 0]

    single = load_mme55_cluster(mme_root / "Hc_3_TS1")
    assert [single.symbols[i] for i in single.metal_indices] == ["Cu", "Cu"]

    for idx, cl in enumerate(clusters):
        nat = len(cl.symbols)
        core = select_himo_active_core(cl.symbols, cl.coords, target_free=24, max_free_frac=0.45)
        free_idx = core["free_indices"]
        frozen_idx = core["frozen_indices"]
        assert len(free_idx) == 24
        assert len(frozen_idx) == nat - 24
        assert sorted(free_idx + frozen_idx) == list(range(nat))
        assert set(cl.metal_indices).issubset(set(free_idx))
        assert core["core_radius_a"] > 0.0

        perturbed, realized_rmsd = perturb_free_core(
            cl.coords,
            free_idx,
            seed=9000 + idx,
            target_rmsd=0.08,
        )
        assert np.isclose(realized_rmsd, 0.08, atol=1e-10)
        free_disp = perturbed[free_idx] - cl.coords[free_idx]
        assert np.isclose(np.sqrt(np.mean(np.sum(free_disp * free_disp, axis=1))), 0.08, atol=1e-10)
        assert np.array_equal(perturbed[frozen_idx], cl.coords[frozen_idx])

