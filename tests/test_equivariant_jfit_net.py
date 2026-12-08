"""Unit tests for JFitEquivariantNet (PySCF l=0..4 SH parity, SO(3)/O(3) equivariance,
translation invariance, l=0 conservation, and real T1x validation overfit).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

WORKSPACE = Path(__file__).resolve().parents[1]
try:
    from dft_scf_flow.equivariant_jfit_net import (
        DEFAULT_SCHEMA_PATH,
        JFitCoeffDataset,
        JFitEquivariantNet,
        collate_jfit_batch,
        compute_equivariant_loss,
        real_spherical_harmonics_l0_to_l4,
    )
except ImportError:
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))
    from equivariant_jfit_net import (
        DEFAULT_SCHEMA_PATH,
        JFitCoeffDataset,
        JFitEquivariantNet,
        collate_jfit_batch,
        compute_equivariant_loss,
        real_spherical_harmonics_l0_to_l4,
    )


def _build_aux_u_torch(z_list: list[int], q_mat: np.ndarray, schema: dict) -> np.ndarray:
    """Build block-diagonal auxiliary SO(3) rotation U_aux(Q) for predicted jfit vectors."""
    by_z = {int(v["Z"]): v for v in schema["elements"].values()}
    d_blocks: dict[int, np.ndarray] = {0: np.ones((1, 1), dtype=np.float64)}
    # Recover exact Dmatrix(Q) from real_spherical_harmonics_l0_to_l4 rotation law
    rng = np.random.default_rng(12345)
    pts = rng.normal(size=(24, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    y_ref = real_spherical_harmonics_l0_to_l4(torch.tensor(pts, dtype=torch.float64))
    y_rot = real_spherical_harmonics_l0_to_l4(torch.tensor(pts @ q_mat.T, dtype=torch.float64))
    for l in range(1, 5):
        yr = y_ref[l].numpy()
        yt = y_rot[l].numpy()
        d_l, _, _, _ = np.linalg.lstsq(yr, yt, rcond=None)
        d_blocks[l] = d_l.T  # y_rot = y_ref @ d_l.T

    blocks = []
    for z in z_list:
        for sh in by_z[z]["shells"]:
            d_l = d_blocks[sh["l"]]
            for _ in range(sh["nctr"]):
                blocks.append(d_l)
    naux = sum(b.shape[0] for b in blocks)
    u = np.zeros((naux, naux), dtype=np.float64)
    p = 0
    for b in blocks:
        k = b.shape[0]
        u[p : p + k, p : p + k] = b
        p += k
    return u


def test_spherical_harmonics_match_pyscf_dmatrix():
    sch = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    pts = torch.tensor(sch["sph_calibration"]["coords_unit_bohr"], dtype=torch.float64)
    sh = real_spherical_harmonics_l0_to_l4(pts)
    for l in range(5):
        v = torch.tensor(sch["sph_calibration"]["by_l"][str(l)]["gto_vals_unit_sphere"], dtype=torch.float64)
        vn = v / torch.linalg.norm(v, dim=1, keepdim=True)
        sn = sh[l] / torch.linalg.norm(sh[l], dim=1, keepdim=True)
        assert torch.max(torch.abs(vn - sn)).item() < 1e-12
        for ri in range(3):
            q = torch.tensor(sch["sph_calibration"]["by_l"][str(l)]["rotations"][ri], dtype=torch.float64)
            dm = torch.tensor(sch["sph_calibration"]["by_l"][str(l)]["dmatrices"][ri], dtype=torch.float64)
            sh_rot = real_spherical_harmonics_l0_to_l4(pts @ q.T)[l]
            pred = sh[l] @ dm.T
            assert torch.max(torch.abs(sh_rot - pred)).item() < 1e-12


def test_net_so3_o3_equivariance_translation_and_conservation():
    torch.manual_seed(7)
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    net = JFitEquivariantNet(hidden_s=48, hidden_l={1: 12, 2: 10, 3: 6, 4: 4}, n_layers=3).double()
    net.eval()

    # Molecule with H, C, N, O, Fe (tests l=0..4 across transition metal + organic!)
    z_list = [26, 6, 7, 8, 1, 1]
    pos0 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.9, 0.2, -0.1],
            [-1.7, 0.5, 0.4],
            [0.3, -1.8, 0.2],
            [2.4, 1.1, 0.1],
            [-2.2, 0.9, -0.4],
        ],
        dtype=np.float64,
    )
    z_t = torch.tensor(z_list, dtype=torch.long)
    b_t = torch.zeros(len(z_list), dtype=torch.long)
    chrg = torch.tensor([0.0], dtype=torch.float64)
    spn = torch.tensor([4], dtype=torch.long)
    qt = torch.tensor([0.05], dtype=torch.float64)
    qs = torch.tensor([4.0], dtype=torch.float64)

    with torch.no_grad():
        out0 = net(z_t, torch.tensor(pos0, dtype=torch.float64), b_t, chrg, spn, qt, qs)
    ct0 = out0["c_tot"][0].numpy()
    cs0 = out0["c_spin"][0].numpy()

    # Exact l=0 electron & spin conservation check
    by_z = {int(v["Z"]): v["q_int"] for v in schema["elements"].values()}
    q_int_mol = np.concatenate([np.array(by_z[z], dtype=np.float64) for z in z_list])
    assert abs(float(np.dot(q_int_mol, ct0)) - 0.05) < 1e-10
    assert abs(float(np.dot(q_int_mol, cs0)) - 4.0) < 1e-10

    # Translation invariance check
    pos_tr = pos0 + np.array([12.3, -7.8, 4.1])
    with torch.no_grad():
        out_tr = net(z_t, torch.tensor(pos_tr, dtype=torch.float64), b_t, chrg, spn, qt, qs)
    assert np.max(np.abs(out_tr["c_tot"][0].numpy() - ct0)) < 1e-10
    assert np.max(np.abs(out_tr["c_spin"][0].numpy() - cs0)) < 1e-10

    # SO(3) + O(3) equivariance across 5 random rotations (including 1 improper reflection det=-1)
    rng = np.random.default_rng(2026)
    rots = [Rotation.random(random_state=rng).as_matrix() for _ in range(4)]
    rots.append(-Rotation.random(random_state=rng).as_matrix())
    for q in rots:
        pos_rot = pos0 @ q.T + np.array([-3.0, 2.5, 1.0])
        u_aux = _build_aux_u_torch(z_list, q, schema)
        with torch.no_grad():
            out_r = net(z_t, torch.tensor(pos_rot, dtype=torch.float64), b_t, chrg, spn, qt, qs)
        ct_r = out_r["c_tot"][0].numpy()
        cs_r = out_r["c_spin"][0].numpy()
        assert np.max(np.abs(ct_r - u_aux @ ct0)) < 1e-9
        assert np.max(np.abs(cs_r - u_aux @ cs0)) < 1e-9


def test_real_t1x_val_8_sample_overfit():
    val_dir = WORKSPACE / "data_local" / "t1x_uks_cpu_val_jfit"
    ep_npz = WORKSPACE / "data_local" / "t1x_all_endpoints.npz"
    if not val_dir.exists() or not ep_npz.exists():
        return
    ds = JFitCoeffDataset([val_dir], ep_npz, limit=8)
    assert len(ds) == 8

    torch.manual_seed(0)
    net = JFitEquivariantNet(hidden_s=48, hidden_l={1: 12, 2: 8, 3: 4, 4: 4}, n_layers=2)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    batch = collate_jfit_batch([ds[i] for i in range(8)], device="cpu")

    net.train()
    losses = []
    for _ in range(25):
        opt.zero_grad()
        preds = net(
            batch["z_atoms"], batch["pos"], batch["batch_idx"],
            batch["charge"], batch["spin"], batch["q_tot_target"], batch["q_spin_target"],
        )
        loss, stats = compute_equivariant_loss(preds, batch)
        loss.backward()
        opt.step()
        losses.append(stats["loss_tot"])
    assert losses[-1] < losses[0] * 0.25, f"Expected >4x overfit drop, got {losses[0]:.5f} -> {losses[-1]:.5f}"


def test_v2_rp_gaunt_spin_flow_o3_equivariance():
    torch.manual_seed(17)
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    net = JFitEquivariantNet(
        hidden_s=48, hidden_l={1: 12, 2: 10, 3: 6, 4: 4}, n_layers=3, use_spin_flow=True, n_flow_layers=2
    ).double()
    net.eval()

    z_list = [26, 6, 7, 8, 1, 1]
    pos0 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.9, 0.2, -0.1],
            [-1.7, 0.5, 0.4],
            [0.3, -1.8, 0.2],
            [2.4, 1.1, 0.1],
            [-2.2, 0.9, -0.4],
        ],
        dtype=np.float64,
    )
    pos_r0 = pos0 + np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [-0.2, 0.1, 0.0], [0.0, -0.3, 0.0], [0.25, 0.0, 0.0], [-0.2, 0.1, 0.0]]
    )
    pos_p0 = pos0 + np.array(
        [[0.0, 0.0, 0.0], [-0.2, 0.0, 0.1], [0.3, -0.1, 0.0], [0.1, 0.25, 0.0], [-0.2, 0.0, 0.1], [0.3, -0.1, 0.0]]
    )
    z_t = torch.tensor(z_list, dtype=torch.long)
    b_t = torch.zeros(len(z_list), dtype=torch.long)
    chrg = torch.tensor([0.0], dtype=torch.float64)
    spn = torch.tensor([0], dtype=torch.long)
    qt = torch.tensor([0.0], dtype=torch.float64)
    qs = torch.tensor([0.0], dtype=torch.float64)

    with torch.no_grad():
        bb0 = net.forward_backbone(
            z_t, torch.tensor(pos0), b_t, chrg, spn, qt, qs,
            pos_r=torch.tensor(pos_r0), pos_p=torch.tensor(pos_p0),
        )
        ct_rand = torch.randn_like(bb0["c_tot"][0])
        q_int_mol = bb0["q_int_mols"][0]
        ct_rand = ct_rand - (torch.dot(q_int_mol, ct_rand) / torch.dot(q_int_mol, q_int_mol)) * q_int_mol
        flow0 = net.forward_spin_flow(bb0, [ct_rand], torch.tensor([0.35], dtype=torch.float64))[0].numpy()

    ct0 = bb0["c_tot"][0].numpy()
    dirad0 = float(bb0["dirad_logits"][0].item())

    # Strictly O(3) + translation equivariant, plus R <-> P permutation invariant
    rng = np.random.default_rng(99)
    rots = [Rotation.random(random_state=rng).as_matrix(), -Rotation.random(random_state=rng).as_matrix()]
    shift = np.array([-4.5, 1.7, 2.3])
    for idx_r, q in enumerate(rots):
        pr_use, pp_use = (pos_p0, pos_r0) if idx_r == 1 else (pos_r0, pos_p0)
        u_aux = _build_aux_u_torch(z_list, q, schema)
        ct_rot_in = torch.tensor(u_aux @ ct_rand.numpy(), dtype=torch.float64)
        with torch.no_grad():
            bbr = net.forward_backbone(
                z_t, torch.tensor(pos0 @ q.T + shift), b_t, chrg, spn, qt, qs,
                pos_r=torch.tensor(pr_use @ q.T + shift), pos_p=torch.tensor(pp_use @ q.T + shift),
            )
            flow_r = net.forward_spin_flow(bbr, [ct_rot_in], torch.tensor([0.35], dtype=torch.float64))[0].numpy()
        assert abs(float(bbr["dirad_logits"][0].item()) - dirad0) < 1e-10
        assert np.max(np.abs(bbr["c_tot"][0].numpy() - u_aux @ ct0)) < 1e-9
        assert np.max(np.abs(flow_r - u_aux @ flow0)) < 1e-8


def test_v2_c2_symmetry_breaking_flow():
    torch.manual_seed(31)
    net = JFitEquivariantNet(
        hidden_s=32, hidden_l={1: 8, 2: 6, 3: 4, 4: 2}, n_layers=2, use_spin_flow=True, n_flow_layers=2
    )
    net.eval()

    # Exact C2-symmetric stretched ethylene-like system along x axis
    z_list = [6, 6, 1, 1]
    pos = np.array([[-1.4, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.9, 0.8, 0.0], [1.9, -0.8, 0.0]], dtype=np.float32)
    z_t = torch.tensor(z_list, dtype=torch.long)
    pos_t = torch.tensor(pos)
    b_t = torch.zeros(len(z_list), dtype=torch.long)
    chrg = torch.tensor([0.0], dtype=torch.float32)
    spn = torch.tensor([0], dtype=torch.long)

    res = net.sample_spin_branches(z_t, pos_t, b_t, chrg, spn, n_branches=2, n_steps=4, noise_std=0.10, seed=123)
    branches = res["c_spin_branches"][0].numpy()
    assert branches.shape[0] == 2
    assert float(np.linalg.norm(branches[0])) > 1e-3
    assert float(np.linalg.norm(branches[1])) > 1e-3
    assert float(np.linalg.norm(branches[0] - branches[1])) > 1e-4
