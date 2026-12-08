"""P0.2 unit tests: verify exact Z2 oddness and monopole conservation of forward_spin_flow_odd."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[1]
if str(WS / "remote_ref") not in sys.path:
    sys.path.insert(0, str(WS / "remote_ref"))

from equivariant_jfit_net import JFitEquivariantNet  # noqa: E402


def test_z2_odd_velocity_exact_symmetry() -> None:
    torch.manual_seed(2026)
    schema = WS / "remote_ref" / "jfit_element_schema_v3.json"
    net = JFitEquivariantNet(schema_path=schema, hidden_s=32, n_layers=2, use_spin_flow=True)
    net.eval()

    z_atoms = torch.tensor([6, 6, 1, 1, 1, 1], dtype=torch.long)
    pos = torch.tensor(
        [
            [-1.10, 0.0, 0.0],
            [1.10, 0.0, 0.0],
            [-1.55, 0.92, 0.10],
            [-1.55, -0.92, -0.10],
            [1.55, 0.92, -0.10],
            [1.55, -0.92, 0.10],
        ],
        dtype=torch.float32,
    )
    batch_idx = torch.zeros(6, dtype=torch.long)
    charge = torch.zeros(1, dtype=torch.float32)
    spin = torch.zeros(1, dtype=torch.long)

    with torch.no_grad():
        bb = net.forward_backbone(
            z_atoms, pos, batch_idx, charge, spin,
            pos_r=pos, pos_p=pos, has_rp=torch.zeros(1), source_level=torch.zeros(1),
        )
        gen = torch.Generator().manual_seed(42)
        c_t = [net.sample_conserved_prior(q, torch.tensor(0.0), noise_std=0.06, generator=gen) for q in bb["q_int_mols"]]
        t_mol = torch.tensor([0.37], dtype=torch.float32)

        v_pos = net.forward_spin_flow_odd(bb, c_t, t_mol)[0]
        v_neg = net.forward_spin_flow_odd(bb, [-c for c in c_t], t_mol)[0]
        odd_err = float(torch.max(torch.abs(v_pos + v_neg)).item())
        mono_err = float(torch.abs(torch.dot(bb["q_int_mols"][0], v_pos)).item())

        # Verify ODE trajectory sign-flip equivariance: seed -> -seed gives -m(T)
        c_plus = c_t[0].clone()
        c_minus = (-c_t[0]).clone()
        dt = 1.0 / 6.0
        for step in range(6):
            tv = step / 6.0
            tm = torch.tensor([tv], dtype=torch.float32)
            denom = max(1.0 - tv, 0.05)
            h_p = net.forward_spin_flow_odd(bb, [c_plus], tm)[0]
            h_m = net.forward_spin_flow_odd(bb, [c_minus], tm)[0]
            c_plus = c_plus + dt * (h_p - c_plus) / denom
            c_minus = c_minus + dt * (h_m - c_minus) / denom
        traj_err = float(torch.max(torch.abs(c_plus + c_minus)).item())

    assert odd_err < 1e-6, f"Expected exact Z2 oddness, got max|v(m)+v(-m)|={odd_err}"
    assert mono_err < 1e-5, f"Expected spin monopole conservation, got {mono_err}"
    assert traj_err < 1e-5, f"Expected exact trajectory Z2 sign equivariance, got {traj_err}"
