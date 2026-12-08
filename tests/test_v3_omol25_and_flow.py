"""CPU unit tests for Sprint 2.0 (ORCA 6.0 -> PySCF AO converter & OMol25 filters)
and Sprint 2.1 (V3 decoupled spin-flow loss, verified-only dirad_head mask, and R/P dropout).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE / "remote_ref") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))

from equivariant_jfit_net import (
    JFitEquivariantNet,
    apply_rp_dropout,
    collate_jfit_batch,
    compute_v2_flow_loss,
    load_jfit_schema,
)
from orca_density_converter import (
    build_orca_to_pyscf_ao_map_from_shells,
    convert_orca_dm_to_pyscf,
    filter_omol25_sample,
    inflate_upper_tri,
    orca_to_pyscf_shell_perm_and_signs,
    parse_orca_out_metadata,
)


def test_orca_to_pyscf_shell_permutations_and_fg_sign_flips():
    # l=0: [0] -> [0]
    assert orca_to_pyscf_shell_perm_and_signs(0) == ([0], [1.0])
    # l=1: ORCA [0,+1,-1] -> PySCF [+1,-1,0] = [px, py, pz]
    assert orca_to_pyscf_shell_perm_and_signs(1) == ([1, 2, 0], [1.0, 1.0, 1.0])
    # l=2: ORCA [0,+1,-1,+2,-2] -> PySCF [-2,-1,0,+1,+2]
    assert orca_to_pyscf_shell_perm_and_signs(2) == ([4, 2, 0, 1, 3], [1.0, 1.0, 1.0, 1.0, 1.0])
    # l=3 (f): f(±3) flipped by -1
    assert orca_to_pyscf_shell_perm_and_signs(3) == (
        [6, 4, 2, 0, 1, 3, 5],
        [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0],
    )
    # l=4 (g): g(±3, ±4) flipped by -1
    assert orca_to_pyscf_shell_perm_and_signs(4) == (
        [8, 6, 4, 2, 0, 1, 3, 5, 7],
        [-1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
    )


def test_orca_dm_conversion_orthogonality_and_upper_tri_roundtrip():
    rng = np.random.default_rng(123)
    shells = [(0, 2), (1, 2), (2, 1), (3, 1), (4, 1)]  # 2 + 6 + 5 + 7 + 9 = 29 AOs
    perm, signs = build_orca_to_pyscf_ao_map_from_shells(shells)
    nao = len(perm)
    assert nao == 29

    a = rng.normal(size=(nao, nao))
    dm_sym = 0.5 * (a + a.T)
    vec = dm_sym[np.triu_indices(nao)]
    dm_inf = inflate_upper_tri(vec)
    assert np.allclose(dm_inf, dm_sym, atol=1e-15)

    dm_py = convert_orca_dm_to_pyscf(dm_inf, perm, signs)
    assert np.allclose(dm_py, dm_py.T, atol=1e-15)
    # Orthogonal similarity transform preserves trace, eigenvalues, and Frobenius norm
    assert abs(float(np.trace(dm_py)) - float(np.trace(dm_sym))) < 1e-12
    assert np.allclose(np.linalg.eigvalsh(dm_py), np.linalg.eigvalsh(dm_sym), atol=1e-12)
    assert abs(np.linalg.norm(dm_py) - np.linalg.norm(dm_sym)) < 1e-12

    # Explicitly verify sign flip on off-diagonal f(-3) (pyscf idx 13, sign -1) x s(0) (idx 0, sign +1)
    # Shells: (0,2)->0..1, (1,2)->2..7, (2,1)->8..12, (3,1)->13..19
    assert signs[13] == -1.0 and signs[0] == 1.0
    assert abs(dm_py[13, 0] - (-dm_sym[perm[13], perm[0]])) < 1e-14


def test_omol25_metadata_parser_and_hard_filters():
    sample_out = """
    Total Charge           Charge          ....    0
    Multiplicity           Mult            ....    1
    Hartree-Fock type      HFTyp           ....    UHF
    SCF CONVERGED AFTER  24 CYCLES
    Expectation value of <S**2>     :     0.624100
    Ideal value                     :     0.000000
    FINAL SINGLE POINT ENERGY      -345.123456789012
    """
    m = parse_orca_out_metadata(sample_out)
    assert m["charge"] == 0 and m["multiplicity"] == 1 and m["spin"] == 0
    assert m["is_unrestricted"] is True
    assert m["scf_cycles"] == 24
    assert abs(m["s2_actual"] - 0.6241) < 1e-6
    assert abs(m["orca_energy_ha"] - (-345.123456789012)) < 1e-9

    base_meta = {
        "symbols": ["C", "H", "N", "O", "F", "B", "Si"],
        "charge": -1,
        "spin": 0,
        "scf_cycles": 35,
        "s2_dev": 0.45,
    }
    assert filter_omol25_sample(base_meta, source_path="rgd_uks/rxn_1")[0] is True
    # Reject Q = -2 bare dianion
    assert filter_omol25_sample({**base_meta, "charge": -2})[0] is False
    # Reject slow-converging metastable noise (>120 cycles)
    assert filter_omol25_sample({**base_meta, "scf_cycles": 140})[0] is False
    # Reject severe spin contamination (>1.05)
    assert filter_omol25_sample({**base_meta, "s2_dev": 1.20})[0] is False
    # Reject water droplet subset & pure water cluster
    assert filter_omol25_sample(base_meta, source_path="droplet/w_1")[0] is False
    assert filter_omol25_sample({**base_meta, "symbols": ["O", "H", "H"] * 4})[0] is False
    # Reject unsupported heavy metal in V3 main-group filter
    assert filter_omol25_sample({**base_meta, "symbols": ["Fe", "C", "O"]})[0] is False


def _make_dummy_item(sample_id: str, spin: int, is_dirad: bool, dirad_verified: bool, has_rp: bool):
    schema = load_jfit_schema()
    naux_c = schema["elements"]["C"]["naux"]
    naux_h = schema["elements"]["H"]["naux"]
    naux = naux_c + 2 * naux_h
    rng = np.random.default_rng(abs(hash(sample_id)) % (2**31))
    pos = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-0.5, 0.9, 0.0]], dtype=np.float32)
    return {
        "sample_id": sample_id,
        "formula": "CH2",
        "z": np.array([6, 1, 1], dtype=np.int64),
        "pos": pos,
        "pos_r": (pos + 0.15) if has_rp else None,
        "pos_p": (pos - 0.15) if has_rp else None,
        "has_rp": has_rp,
        "j2c_L": None,
        "charge": 0,
        "spin": spin,
        "q_tot_target": 0.0,
        "q_spin_target": float(spin),
        "is_diradical": is_dirad,
        "dirad_verified": dirad_verified,
        "c_tot": rng.normal(scale=0.05, size=(naux,)).astype(np.float32),
        "c_spin": rng.normal(scale=0.05, size=(naux,)).astype(np.float32) if (spin != 0 or is_dirad) else np.zeros(naux, dtype=np.float32),
    }


def test_v3_decoupled_flow_loss_isolated_dirad_and_rp_dropout():
    torch.manual_seed(42)
    net = JFitEquivariantNet(hidden_s=32, n_layers=2, use_spin_flow=True)

    # Batch: 1 verified M_S=0 BS diradical, 1 unverified M_S=0 closed, 2 S=1/2 radicals (spin=1)
    items = [
        _make_dummy_item("ms0_bs", spin=0, is_dirad=True, dirad_verified=True, has_rp=True),
        _make_dummy_item("ms0_unv", spin=0, is_dirad=False, dirad_verified=False, has_rp=True),
        _make_dummy_item("rad_1", spin=1, is_dirad=False, dirad_verified=True, has_rp=False),
        _make_dummy_item("rad_2", spin=1, is_dirad=False, dirad_verified=True, has_rp=False),
    ]
    batch = collate_jfit_batch(items, device="cpu")
    bb = net.forward_backbone(
        batch["z_atoms"], batch["pos"], batch["batch_idx"],
        batch["charge"], batch["spin"], batch["q_tot_target"], batch["q_spin_target"],
        pos_r=batch["pos_r"], pos_p=batch["pos_p"], has_rp=batch["has_rp"],
    )
    gen = torch.Generator().manual_seed(99)
    loss, st = compute_v2_flow_loss(
        net, bb, batch,
        coulomb_weight=0.0, spin_weight=1.0, dirad_weight=1.0,
        generator=gen,
        decouple_spin_flow=True, ms0_flow_weight=2.0, spos_flow_weight=1.0,
        isolate_dirad_ms0=True,
    )
    assert st["n_open_ms0"] == 1 and st["n_open_spos"] == 2
    assert abs(st["loss_spin"] - (2.0 * st["loss_spin_ms0"] + 1.0 * st["loss_spin_spos"])) < 1e-6

    # Verify dirad_logits gets zero gradient for spin>0 and dirad_verified=False samples!
    bb["dirad_logits"].retain_grad()
    loss_d_only = compute_v2_flow_loss(
        net, bb, batch,
        coulomb_weight=0.0, spin_weight=0.0, dirad_weight=1.0,
        decouple_spin_flow=True, isolate_dirad_ms0=True,
    )[0]
    net.zero_grad()
    loss_d_only.backward()
    grads = bb["dirad_logits"].grad.detach().cpu().numpy()
    assert abs(grads[0]) > 1e-6        # verified spin==0 receives gradient
    assert abs(grads[1]) < 1e-12       # dirad_verified=False masked out
    assert abs(grads[2]) < 1e-12       # spin==1 isolated out
    assert abs(grads[3]) < 1e-12       # spin==1 isolated out

    # Verify R/P dropout p=1.0 produces exact parity with has_rp=None (no R/P)
    batch_drop = apply_rp_dropout(batch, rp_dropout=1.0, generator=torch.Generator().manual_seed(7))
    assert float(batch_drop["has_rp"].sum().item()) == 0.0
    net.eval()
    with torch.no_grad():
        bb_drop = net.forward_backbone(
            batch_drop["z_atoms"], batch_drop["pos"], batch_drop["batch_idx"],
            batch_drop["charge"], batch_drop["spin"], batch_drop["q_tot_target"], batch_drop["q_spin_target"],
            pos_r=batch_drop["pos_r"], pos_p=batch_drop["pos_p"], has_rp=batch_drop["has_rp"],
        )
        bb_norp = net.forward_backbone(
            batch["z_atoms"], batch["pos"], batch["batch_idx"],
            batch["charge"], batch["spin"], batch["q_tot_target"], batch["q_spin_target"],
            pos_r=None, pos_p=None, has_rp=None,
        )
    assert torch.allclose(bb_drop["dirad_logits"], bb_norp["dirad_logits"], atol=1e-6)
    assert torch.allclose(bb_drop["c_tot"][0], bb_norp["c_tot"][0], atol=1e-6)


def test_orca_inline_xyz_parsing_and_classic16_geometries(tmp_path):
    from orca_density_converter import _parse_orca_inp_xyz

    inp = """! wB97M-V def2-TZVPD EnGrad
*xyz 1 1
C   0.0 0.0 0.0
H   1.09 0.0 0.0
*
"""
    syms, coords = _parse_orca_inp_xyz(inp)
    assert syms == ["C", "H"]
    assert coords.shape == (2, 3)
    assert abs(coords[1, 0] - 1.09) < 1e-12

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "remote_scripts"))
    from bench_wave3a_classic16 import build_classic16_reactions
    from bench_mme55_clusters import CARBON9_TRUE_TS_IDS, discover_mme55_clusters

    rxns = build_classic16_reactions()
    assert len(rxns) == 16
    assert len({r.rxn_id for r in rxns}) == 16
    for r in rxns:
        assert r.target_ncas in (4, 6, 8)
        for pts in (r.coords_r_init, r.coords_ts_init):
            d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            np.fill_diagonal(d, 99.0)
            assert float(np.min(d)) > 0.90, f"Steric clash in {r.rxn_id}"

    # Verify MME55 carbon9 synthesizes Hc_1_BS_TS1 (spin=0 BS singlet) when Hc_3_TS1 exists
    hc3_dir = tmp_path / "Hc_3_TS1"
    hc3_dir.mkdir()
    (hc3_dir / "mol.xyz").write_text("2\n\nCu 0.0 0.0 0.0\nCu 3.0 0.0 0.0\n", encoding="utf-8")
    (hc3_dir / ".CHRG").write_text("2\n", encoding="utf-8")
    (hc3_dir / ".UHF").write_text("2\n", encoding="utf-8")
    sel = discover_mme55_clusters(tmp_path, targets=["carbon9"])
    assert [c.sample_id for c in sel] == ["Hc_3_TS1", "Hc_1_BS_TS1"]
    assert sel[1].spin == 0 and sel[1].is_bs_singlet is True and sel[1].charge == 2
    assert len(CARBON9_TRUE_TS_IDS) == 9


def test_atomic_lr_coulomb_metric_loss_and_grad():
    torch.manual_seed(17)
    schema = load_jfit_schema()
    atomic_j2c = {}
    z_naux_map = {}
    for sym, meta in schema["elements"].items():
        z = int(meta["Z"])
        na = int(meta["naux"])
        rng_m = np.random.default_rng(z + 11)
        a = rng_m.normal(size=(na, na)).astype(np.float32) * 0.1
        atomic_j2c[z] = torch.as_tensor(a @ a.T + np.eye(na, dtype=np.float32))
        z_naux_map[z] = na

    items = [
        _make_dummy_item("m_bs", spin=0, is_dirad=True, dirad_verified=True, has_rp=False),
        _make_dummy_item("m_rad", spin=1, is_dirad=False, dirad_verified=False, has_rp=False),
    ]
    batch = collate_jfit_batch(items, device="cpu")
    net = JFitEquivariantNet(hidden_s=32, n_layers=2, use_spin_flow=True)
    bb = net.forward_backbone(
        batch["z_atoms"], batch["pos"], batch["batch_idx"],
        batch["charge"], batch["spin"], batch["q_tot_target"], batch["q_spin_target"],
    )
    loss, stats = compute_v2_flow_loss(
        net, bb, batch,
        decouple_spin_flow=True,
        isolate_dirad_ms0=True,
        atomic_j2c=atomic_j2c,
        z_naux_map=z_naux_map,
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert stats["coulomb_kcal_mean"] > 0.0
    loss.backward()
