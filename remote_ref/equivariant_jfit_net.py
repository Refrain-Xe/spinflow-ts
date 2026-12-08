"""Pure-PyTorch O(3)/SO(3)-Equivariant Tensor-Field Network & Z_2-OT Conditional Flow
for def2-universal-jfit electronic density and spin-density auxiliary basis prediction
(c_tot, c_spin).

V2 upgrades (backward-compatible with V1 signatures/tests):
  - Parity-even Gaunt/CG tensor couplings: 1x1->2, 1x2->3, 2x2->2, 2x2->4
  - Pre-LayerNorm scalar updates preserving atom-level magnitude contrast
  - Strictly O(3)/translation & R<->P-symmetric reactant/product reaction-path
    edge/node conditioning (breaking chemical-formula shortcuts)
  - Two-center Coulomb metric loss Delta c^T J_aux Delta c via Cholesky factor L
  - Z_2-OT Equivariant Conditional Flow Matching (c_spin flow branch) trained
    exclusively on open-shell / diradical states with multi-branch ODE sampling
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "jfit_element_schema.json"
MAX_L = 4
HA_TO_KCAL = 627.509474

# Single-bond Pyykko covalent radii (Angstrom) keyed by atomic number Z.
COVALENT_RADII_BY_Z: dict[int, float] = {
    1: 0.32,
    5: 0.85,
    6: 0.75,
    7: 0.71,
    8: 0.63,
    9: 0.64,
    14: 1.16,
    15: 1.11,
    16: 1.03,
    17: 0.99,
    21: 1.48,
    22: 1.36,
    23: 1.34,
    24: 1.22,
    25: 1.19,
    26: 1.16,
    27: 1.11,
    28: 1.10,
    29: 1.12,
    30: 1.18,
    35: 1.14,
    53: 1.33,
}


def load_jfit_schema(schema_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def hill_formula_from_symbols(symbols: list[str] | np.ndarray) -> str:
    cnt = Counter(str(s) for s in symbols)
    order = (["C"] if "C" in cnt else []) + (["H"] if "C" in cnt and "H" in cnt else [])
    rest = sorted(k for k in cnt if k not in order)
    return "".join(f"{k}{cnt[k]}" if cnt[k] > 1 else k for k in (order + rest))


def real_spherical_harmonics_l0_to_l4(r_hat: torch.Tensor) -> dict[int, torch.Tensor]:
    """Compute real spherical harmonics Y_l(r_hat) for l=0..4 matching PySCF GTOval_sph.

    r_hat: shape (..., 3) unit vectors.
    Returns dict {l: tensor of shape (..., 2l+1)}.
    """
    x, y, z = r_hat[..., 0], r_hat[..., 1], r_hat[..., 2]
    x2, y2, z2 = x * x, y * y, z * z
    r2 = x2 + y2 + z2

    c0 = math.sqrt(1.0 / (4.0 * math.pi))
    sh0 = torch.full_like(x, c0).unsqueeze(-1)

    c1 = math.sqrt(3.0 / (4.0 * math.pi))
    sh1 = torch.stack([c1 * x, c1 * y, c1 * z], dim=-1)

    s2_xy = math.sqrt(15.0 / (4.0 * math.pi))
    s2_z2 = math.sqrt(5.0 / (16.0 * math.pi))
    s2_x2y2 = math.sqrt(15.0 / (16.0 * math.pi))
    sh2 = torch.stack(
        [
            s2_xy * (x * y),
            s2_xy * (y * z),
            s2_z2 * (3.0 * z2 - r2),
            s2_xy * (x * z),
            s2_x2y2 * (x2 - y2),
        ],
        dim=-1,
    )

    p33 = math.sqrt(35.0 / (32.0 * math.pi))
    p32 = math.sqrt(105.0 / (4.0 * math.pi))
    p31 = math.sqrt(21.0 / (32.0 * math.pi))
    p30 = math.sqrt(7.0 / (16.0 * math.pi))
    sh3 = torch.stack(
        [
            p33 * (3.0 * x2 * y - y * y2),
            p32 * (x * y * z),
            p31 * y * (5.0 * z2 - r2),
            p30 * z * (5.0 * z2 - 3.0 * r2),
            p31 * x * (5.0 * z2 - r2),
            0.5 * p32 * (x2 - y2) * z,
            p33 * (x * x2 - 3.0 * x * y2),
        ],
        dim=-1,
    )

    p44 = (3.0 / 16.0) * math.sqrt(35.0 / math.pi)
    p43 = (3.0 / 8.0) * math.sqrt(70.0 / math.pi)
    p42 = (3.0 / 8.0) * math.sqrt(5.0 / math.pi)
    p41 = (3.0 / 8.0) * math.sqrt(10.0 / math.pi)
    p40 = (3.0 / 16.0) * math.sqrt(1.0 / math.pi)
    sh4 = torch.stack(
        [
            p44 * 4.0 * x * y * (x2 - y2),
            p43 * (3.0 * x2 * y - y * y2) * z,
            p42 * 2.0 * x * y * (7.0 * z2 - r2),
            p41 * y * z * (7.0 * z2 - 3.0 * r2),
            p40 * (35.0 * z2 * z2 - 30.0 * z2 * r2 + 3.0 * r2 * r2),
            p41 * x * z * (7.0 * z2 - 3.0 * r2),
            p42 * (x2 - y2) * (7.0 * z2 - r2),
            p43 * (x * x2 - 3.0 * x * y2) * z,
            p44 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2),
        ],
        dim=-1,
    )
    return {0: sh0, 1: sh1, 2: sh2, 3: sh3, 4: sh4}


def build_gaunt_tensor(l1: int, l2: int, l3: int) -> torch.Tensor:
    """Compute exact normalized parity-even Gaunt coupling tensor on S^2 for real SH:
    G_{abc} proportional to int_{S^2} Y_{l1,a}(r) Y_{l2,b}(r) Y_{l3,c}(r) dOmega.

    Exact on 16-pt Gauss-Legendre x 32-pt uniform phi quadrature for l1+l2+l3 <= 8,
    matching PySCF GTOval_sph / Dmatrix conventions and strict O(3) parity.
    """
    if (l1 + l2 + l3) % 2 != 0:
        raise ValueError(f"Parity-odd Gaunt coupling ({l1}, {l2}, {l3}) is identically zero.")
    u, wu = np.polynomial.legendre.leggauss(16)
    phis = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    dphi = 2.0 * math.pi / 32.0

    uu, pp = np.meshgrid(u, phis, indexing="ij")
    ww, _ = np.meshgrid(wu, phis, indexing="ij")
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - uu * uu))
    xyz = np.stack([sin_t * np.cos(pp), sin_t * np.sin(pp), uu], axis=-1).reshape(-1, 3)
    weights = (ww * dphi).reshape(-1)

    sh = real_spherical_harmonics_l0_to_l4(torch.tensor(xyz, dtype=torch.float64))
    w_t = torch.tensor(weights, dtype=torch.float64)
    y1, y2, y3 = sh[l1], sh[l2], sh[l3]
    g = torch.einsum("g,ga,gb,gc->abc", w_t, y1, y2, y3)
    # Zero numerical quadrature noise and normalize Frobenius norm to sqrt(2*l3 + 1)
    g = torch.where(g.abs() < 1e-12, torch.zeros_like(g), g)
    frob = torch.linalg.norm(g).clamp(min=1e-12)
    g = g * (math.sqrt(float(2 * l3 + 1)) / frob)
    return g.to(dtype=torch.float32)


def bilinear_l1_to_l2(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact O(3)-equivariant symmetric traceless (l=1) x (l=1) -> (l=2) contraction."""
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    s2_xy = math.sqrt(15.0 / (4.0 * math.pi))
    s2_z2 = math.sqrt(5.0 / (16.0 * math.pi))
    s2_x2y2 = math.sqrt(15.0 / (16.0 * math.pi))
    dot = ux * vx + uy * vy + uz * vz
    return torch.stack(
        [
            0.5 * s2_xy * (ux * vy + uy * vx),
            0.5 * s2_xy * (uy * vz + uz * vy),
            s2_z2 * (3.0 * uz * vz - dot),
            0.5 * s2_xy * (ux * vz + uz * vx),
            s2_x2y2 * (ux * vx - uy * vy),
        ],
        dim=-1,
    )


def _scatter_add(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out_shape = (dim_size,) + src.shape[1:]
    out = src.new_zeros(out_shape)
    idx_view = index.view((-1,) + (1,) * (src.ndim - 1)).expand_as(src)
    return out.scatter_add_(0, idx_view, src)


def _scatter_max(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    if src.numel() == 0:
        return src.new_zeros((dim_size,) + src.shape[1:])
    out = src.new_full((dim_size,) + src.shape[1:], -1e9)
    has_nbr = torch.zeros((dim_size,), dtype=torch.bool, device=src.device)
    has_nbr.scatter_(0, index, True)
    idx_view = index.view((-1,) + (1,) * (src.ndim - 1)).expand_as(src)
    out.scatter_reduce_(0, idx_view, src, reduce="amax", include_self=True)
    return torch.where(has_nbr.view((-1,) + (1,) * (src.ndim - 1)), out, out.new_zeros(out.shape))


def _fourier_time_embed(t: torch.Tensor, n_freq: int = 8) -> torch.Tensor:
    freqs = torch.arange(1, n_freq + 1, device=t.device, dtype=t.dtype) * (2.0 * math.pi)
    ang = t.unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([t.unsqueeze(-1), 1.0 - t.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)


class CosineGaussianRBF(nn.Module):
    """Smooth Gaussian radial basis multiplied by C^1 cosine cutoff envelope."""

    def __init__(self, n_rbf: int = 32, r_min: float = 0.35, r_cut: float = 6.0) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        centers = torch.linspace(r_min, r_cut, n_rbf)
        step = (r_cut - r_min) / max(1, n_rbf - 1)
        gamma = 1.0 / max(1e-6, step * step)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(gamma, dtype=torch.float32))

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        env = 0.5 * (torch.cos(math.pi * torch.clamp(dist / self.r_cut, max=1.0)) + 1.0)
        env = torch.where(dist < self.r_cut, env, torch.zeros_like(env))
        diff = dist.unsqueeze(-1) - self.centers
        return env.unsqueeze(-1) * torch.exp(-self.gamma * (diff * diff))


class EquivariantTensorLayer(nn.Module):
    """Pre-LN O(3)-equivariant tensor-field message-passing + Gaunt CG coupling layer."""

    def __init__(
        self,
        hidden_s: int,
        hidden_l: dict[int, int],
        n_rbf: int,
        n_edge_extra: int = 9,
    ) -> None:
        super().__init__()
        self.hidden_s = int(hidden_s)
        self.hidden_l = {int(k): int(v) for k, v in hidden_l.items()}
        self.ls = sorted(self.hidden_l.keys())
        self.n_edge_extra = int(n_edge_extra)
        sum_hl = sum(self.hidden_l[l] for l in self.ls)

        edge_in = 2 * hidden_s + n_rbf + self.n_edge_extra + 4 * sum_hl
        n_edge_weights = sum(2 * self.hidden_l[l] for l in self.ls)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in, hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, hidden_s + n_edge_weights),
        )

        self.nbr_mix = nn.ModuleDict(
            {str(l): nn.Linear(self.hidden_l[l], self.hidden_l[l], bias=False) for l in self.ls}
        )
        self.self_mix = nn.ModuleDict(
            {str(l): nn.Linear(self.hidden_l[l], self.hidden_l[l], bias=False) for l in self.ls}
        )

        # Parity-even O(3) Gaunt/CG tensor couplings: 1x1->2, 1x2->3, 2x2->2, 2x2->4
        self.register_buffer("cg_112", build_gaunt_tensor(1, 1, 2))
        self.register_buffer("cg_123", build_gaunt_tensor(1, 2, 3))
        self.register_buffer("cg_222", build_gaunt_tensor(2, 2, 2))
        self.register_buffer("cg_224", build_gaunt_tensor(2, 2, 4))

        self.l1_to_l2_u = nn.Linear(self.hidden_l[1], self.hidden_l[2], bias=False)
        self.l1_to_l2_v = nn.Linear(self.hidden_l[1], self.hidden_l[2], bias=False)
        self.l2_to_l2_u = nn.Linear(self.hidden_l[2], self.hidden_l[2], bias=False)
        self.l2_to_l2_v = nn.Linear(self.hidden_l[2], self.hidden_l[2], bias=False)
        if 3 in self.hidden_l:
            self.l12_to_l3_u = nn.Linear(self.hidden_l[1], self.hidden_l[3], bias=False)
            self.l12_to_l3_v = nn.Linear(self.hidden_l[2], self.hidden_l[3], bias=False)
        if 4 in self.hidden_l:
            self.l22_to_l4_u = nn.Linear(self.hidden_l[2], self.hidden_l[4], bias=False)
            self.l22_to_l4_v = nn.Linear(self.hidden_l[2], self.hidden_l[4], bias=False)

        self.scalar_norm = nn.LayerNorm(hidden_s)
        self.scalar_upd = nn.Sequential(
            nn.Linear(2 * hidden_s + sum_hl, hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, hidden_s),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_s + sum_hl, hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, sum_hl),
        )

    def forward(
        self,
        s: torch.Tensor,
        tensors: dict[int, torch.Tensor],
        src: torch.Tensor,
        dst: torch.Tensor,
        rbf: torch.Tensor,
        ylm: dict[int, torch.Tensor],
        edge_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        n_nodes = s.shape[0]
        s_norm = self.scalar_norm(s)
        norms_node = [torch.sqrt(torch.sum(tensors[l] * tensors[l], dim=-1) + 1e-8) for l in self.ls]
        norm_cat = torch.cat(norms_node, dim=-1) if norms_node else s.new_zeros((n_nodes, 0))

        if edge_extra is None:
            edge_extra = s.new_zeros((src.shape[0], self.n_edge_extra))

        inv_parts = [s_norm[src], s_norm[dst], rbf, edge_extra, norm_cat[dst]]
        for l in self.ls:
            t_s = tensors[l][src]
            t_d = tensors[l][dst]
            y_e = ylm[l].unsqueeze(1)
            inv_parts.append(torch.sum(t_s * y_e, dim=-1))
            inv_parts.append(torch.sum(t_d * y_e, dim=-1))
            inv_parts.append(torch.sum(t_s * t_d, dim=-1))

        edge_out = self.edge_mlp(torch.cat(inv_parts, dim=-1))
        m_s = edge_out[:, : self.hidden_s]
        agg_s = _scatter_add(m_s, dst, n_nodes) / 6.0

        pos_w = self.hidden_s
        new_tensors: dict[int, torch.Tensor] = {}
        norms_after = []
        for l in self.ls:
            hl = self.hidden_l[l]
            w_yl = edge_out[:, pos_w : pos_w + hl]
            w_nbr = edge_out[:, pos_w + hl : pos_w + 2 * hl]
            pos_w += 2 * hl

            t_s_mixed = torch.einsum("ecm,dc->edm", tensors[l][src], self.nbr_mix[str(l)].weight)
            m_t = w_yl.unsqueeze(-1) * ylm[l].unsqueeze(1) + w_nbr.unsqueeze(-1) * t_s_mixed
            agg_t = _scatter_add(m_t, dst, n_nodes) / 6.0
            t_self = torch.einsum("ncm,dc->ndm", tensors[l], self.self_mix[str(l)].weight)
            comb = agg_t + t_self

            if l == 2:
                u1 = torch.einsum("ncm,dc->ndm", tensors[1], self.l1_to_l2_u.weight)
                v1 = torch.einsum("ncm,dc->ndm", tensors[1], self.l1_to_l2_v.weight)
                comb = comb + torch.einsum("nka,nkb,abc->nkc", u1, v1, self.cg_112)
                u2 = torch.einsum("ncm,dc->ndm", tensors[2], self.l2_to_l2_u.weight)
                v2 = torch.einsum("ncm,dc->ndm", tensors[2], self.l2_to_l2_v.weight)
                comb = comb + torch.einsum("nka,nkb,abc->nkc", u2, v2, self.cg_222)
            elif l == 3 and hasattr(self, "l12_to_l3_u"):
                u1 = torch.einsum("ncm,dc->ndm", tensors[1], self.l12_to_l3_u.weight)
                v2 = torch.einsum("ncm,dc->ndm", tensors[2], self.l12_to_l3_v.weight)
                comb = comb + torch.einsum("nka,nkb,abc->nkc", u1, v2, self.cg_123)
            elif l == 4 and hasattr(self, "l22_to_l4_u"):
                u2a = torch.einsum("ncm,dc->ndm", tensors[2], self.l22_to_l4_u.weight)
                u2b = torch.einsum("ncm,dc->ndm", tensors[2], self.l22_to_l4_v.weight)
                comb = comb + torch.einsum("nka,nkb,abc->nkc", u2a, u2b, self.cg_224)

            new_tensors[l] = comb
            norms_after.append(torch.sqrt(torch.sum(comb * comb, dim=-1) + 1e-8))

        norm_after_cat = torch.cat(norms_after, dim=-1)
        # Pre-LN residual preserves atom-to-atom and molecule-to-molecule magnitude contrast
        s_upd = s + self.scalar_upd(torch.cat([s_norm, agg_s, norm_after_cat], dim=-1))

        gates = torch.sigmoid(self.gate_mlp(torch.cat([self.scalar_norm(s_upd), norm_after_cat], dim=-1)))
        g_pos = 0
        out_tensors: dict[int, torch.Tensor] = {}
        for l, nrm in zip(self.ls, norms_after):
            hl = self.hidden_l[l]
            g_l = gates[:, g_pos : g_pos + hl]
            g_pos += hl
            scale = (g_l / (1.0 + nrm)).unsqueeze(-1)
            out_tensors[l] = tensors[l] + scale * new_tensors[l]

        return s_upd, out_tensors


class JFitEquivariantNet(nn.Module):
    """Equivariant architecture + optional Z_2-OT conditional spin-density flow."""

    def __init__(
        self,
        schema_path: str | Path | None = None,
        hidden_s: int = 96,
        hidden_l: dict[int, int] | None = None,
        n_layers: int = 4,
        n_rbf: int = 32,
        r_cut: float = 6.0,
        use_spin_flow: bool = False,
        n_flow_layers: int = 2,
    ) -> None:
        super().__init__()
        schema = load_jfit_schema(schema_path)
        self.elements_meta: dict[str, Any] = schema["elements"]
        self.elem_symbols = sorted(self.elements_meta.keys(), key=lambda s: int(self.elements_meta[s]["Z"]))
        self.z_to_idx = {int(self.elements_meta[sym]["Z"]): idx for idx, sym in enumerate(self.elem_symbols)}
        self.sym_to_idx = {sym: idx for idx, sym in enumerate(self.elem_symbols)}

        if hidden_l is None:
            hidden_l = {1: 24, 2: 20, 3: 10, 4: 8}
        self.hidden_s = int(hidden_s)
        self.hidden_l = {int(k): int(v) for k, v in hidden_l.items()}
        self.r_cut = float(r_cut)
        self.use_spin_flow = bool(use_spin_flow)

        cov_r = torch.zeros(120, dtype=torch.float32) + 1.40
        for z_num, r_val in COVALENT_RADII_BY_Z.items():
            cov_r[z_num] = float(r_val)
        self.register_buffer("cov_radii_by_z", cov_r)

        self.atom_emb = nn.Embedding(len(self.elem_symbols) + 1, hidden_s)
        self.cond_mlp = nn.Sequential(
            nn.Linear(3, hidden_s // 2),
            nn.SiLU(),
            nn.Linear(hidden_s // 2, hidden_s),
        )
        # V3.1 1-bit source_level conditioning (0 = wB97X-D/def2-SVP, 1 = wB97M-V/def2-TZVPD).
        # Injected pre-activation inside cond_mlp (exact mathematical equivalent of 4D input)
        # while keeping cond_mlp.0.weight shape (hidden_s//2, 3) so V3 checkpoints load with strict=False!
        self.cond_level_proj = nn.Linear(1, hidden_s // 2, bias=False)
        nn.init.zeros_(self.cond_level_proj.weight)
        self.rp_node_mlp = nn.Sequential(
            nn.Linear(6, hidden_s // 2),
            nn.SiLU(),
            nn.Linear(hidden_s // 2, hidden_s),
        )
        self.rbf = CosineGaussianRBF(n_rbf=n_rbf, r_min=0.35, r_cut=r_cut)
        self.layers = nn.ModuleList(
            [EquivariantTensorLayer(hidden_s, self.hidden_l, n_rbf, n_edge_extra=9) for _ in range(n_layers)]
        )

        # Element-specific auxiliary shell readouts and conserved q_int buffers
        self.head_tot_s = nn.ModuleList()
        self.head_spin_s = nn.ModuleList()
        self.head_tot_l = nn.ModuleList()
        self.head_spin_l = nn.ModuleList()
        self.elem_layouts: list[dict[str, Any]] = []

        if self.use_spin_flow:
            self.flow_enc_s = nn.ModuleList()
            self.flow_enc_l = nn.ModuleList()

        for e_idx, sym in enumerate(self.elem_symbols):
            meta = self.elements_meta[sym]
            shells = meta["shells"]
            n_s_tot = sum(sh["nctr"] for sh in shells if sh["l"] == 0)
            self.head_tot_s.append(
                nn.Sequential(nn.Linear(hidden_s, hidden_s), nn.SiLU(), nn.Linear(hidden_s, n_s_tot))
            )
            self.head_spin_s.append(
                nn.Sequential(nn.Linear(hidden_s, hidden_s), nn.SiLU(), nn.Linear(hidden_s, n_s_tot))
            )
            mod_tot_l = nn.ModuleDict()
            mod_spin_l = nn.ModuleDict()
            mod_enc_l = nn.ModuleDict()
            l_nctr: dict[int, int] = {}
            n_high_nctr = 0
            for l in (1, 2, 3, 4):
                nctr_l = sum(sh["nctr"] for sh in shells if sh["l"] == l)
                l_nctr[l] = nctr_l
                if nctr_l > 0:
                    mod_tot_l[str(l)] = nn.Linear(self.hidden_l[l], nctr_l, bias=False)
                    mod_spin_l[str(l)] = nn.Linear(self.hidden_l[l], nctr_l, bias=False)
                    if self.use_spin_flow:
                        mod_enc_l[str(l)] = nn.Linear(nctr_l, self.hidden_l[l], bias=False)
                        n_high_nctr += nctr_l
            self.head_tot_l.append(mod_tot_l)
            self.head_spin_l.append(mod_spin_l)
            if self.use_spin_flow:
                self.flow_enc_s.append(
                    nn.Sequential(
                        nn.Linear(n_s_tot + n_high_nctr, hidden_s),
                        nn.SiLU(),
                        nn.Linear(hidden_s, hidden_s),
                    )
                )
                self.flow_enc_l.append(mod_enc_l)

            self.register_buffer(f"q_int_{e_idx}", torch.tensor(meta["q_int"], dtype=torch.float32))
            self.elem_layouts.append({"naux": int(meta["naux"]), "shells": shells, "l_nctr": l_nctr})

        if self.use_spin_flow:
            self.time_mlp = nn.Sequential(
                nn.Linear(18, hidden_s),
                nn.SiLU(),
                nn.Linear(hidden_s, hidden_s),
            )
            self.flow_layers = nn.ModuleList(
                [EquivariantTensorLayer(hidden_s, self.hidden_l, n_rbf, n_edge_extra=9) for _ in range(n_flow_layers)]
            )

        # Global attention + top2 + max + mean + explicit bond-dissociation invariants
        self.dirad_attn = nn.Sequential(
            nn.Linear(hidden_s + 6, hidden_s // 2),
            nn.SiLU(),
            nn.Linear(hidden_s // 2, 1),
        )
        self.dirad_head = nn.Sequential(
            nn.Linear(4 * hidden_s + 7, hidden_s),
            nn.SiLU(),
            nn.Linear(hidden_s, hidden_s // 2),
            nn.SiLU(),
            nn.Linear(hidden_s // 2, 1),
        )

    def double(self):
        super().double()
        for e_idx, sym in enumerate(self.elem_symbols):
            dev = getattr(self, f"q_int_{e_idx}").device
            self.register_buffer(
                f"q_int_{e_idx}",
                torch.tensor(self.elements_meta[sym]["q_int"], dtype=torch.float64, device=dev),
            )
        return self

    def elem_indices_from_z(self, z_arr: torch.Tensor) -> torch.Tensor:
        out = [self.z_to_idx[int(z)] for z in z_arr.detach().cpu().tolist()]
        return torch.tensor(out, dtype=torch.long, device=z_arr.device)

    @staticmethod
    def _build_edges(pos: torch.Tensor, batch_idx: torch.Tensor, r_cut: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        same_mol = batch_idx.unsqueeze(1) == batch_idx.unsqueeze(0)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        dist = torch.linalg.norm(diff, dim=-1)
        valid = same_mol & (dist > 1e-6) & (dist < r_cut)
        dst, src = torch.where(valid)
        d_e = dist[dst, src]
        r_hat = diff[dst, src] / d_e.unsqueeze(-1).clamp(min=1e-6)
        return src, dst, d_e, r_hat

    def _compute_rp_features(
        self,
        z_atoms: torch.Tensor,
        pos: torch.Tensor,
        batch_idx: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        d_ts: torch.Tensor,
        pos_r: torch.Tensor | None = None,
        pos_p: torch.Tensor | None = None,
        has_rp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute O(3)/translation & R<->P-symmetric edge (9D) and node (6D) reaction features."""
        n_nodes = z_atoms.shape[0]
        n_mols = int(batch_idx.max().item()) + 1 if n_nodes > 0 else 0
        if has_rp is None:
            has_rp_val = 1.0 if (pos_r is not None and pos_p is not None) else 0.0
            has_rp_mol = pos.new_full((n_mols,), has_rp_val)
        else:
            has_rp_mol = has_rp.to(dtype=pos.dtype, device=pos.device)

        has_rp_node = has_rp_mol[batch_idx]
        if src.numel() == 0:
            edge_feat = pos.new_zeros((0, 9))
            node_feat = torch.stack(
                [pos.new_zeros(n_nodes)] * 5 + [has_rp_node],
                dim=-1,
            )
            return edge_feat, node_feat

        has_rp_e = has_rp_node[dst]
        r_atom = self.cov_radii_by_z[z_atoms].to(dtype=pos.dtype)
        r_cov_e = (r_atom[src] + r_atom[dst]).clamp(min=0.4)

        if pos_r is not None:
            d_r_raw = torch.linalg.norm(pos_r[dst] - pos_r[src], dim=-1)
            d_r = torch.where(has_rp_e > 0.5, d_r_raw, d_ts)
        else:
            d_r = d_ts
        if pos_p is not None:
            d_p_raw = torch.linalg.norm(pos_p[dst] - pos_p[src], dim=-1)
            d_p = torch.where(has_rp_e > 0.5, d_p_raw, d_ts)
        else:
            d_p = d_ts

        b_ts = torch.exp(-torch.clamp(d_ts - r_cov_e, min=0.0) / 0.35)
        b_r = torch.exp(-torch.clamp(d_r - r_cov_e, min=0.0) / 0.35)
        b_p = torch.exp(-torch.clamp(d_p - r_cov_e, min=0.0) / 0.35)

        b_max_rp = torch.maximum(b_r, b_p)
        b_min_rp = torch.minimum(b_r, b_p)
        t_dr = torch.tanh(d_ts - d_r)
        t_dp = torch.tanh(d_ts - d_p)
        d_mean_rp = 0.5 * (t_dr + t_dp)
        d_asym_rp = torch.abs(t_dr - t_dp)
        bond_break = b_max_rp - b_ts

        edge_feat = torch.stack(
            [
                d_ts / r_cov_e,
                d_mean_rp,
                d_asym_rp,
                b_max_rp,
                b_min_rp,
                b_ts,
                bond_break,
                b_max_rp - b_min_rp,
                has_rp_e,
            ],
            dim=-1,
        )

        v_ts = _scatter_add(b_ts, dst, n_nodes)
        v_r = _scatter_add(b_r, dst, n_nodes)
        v_p = _scatter_add(b_p, dst, n_nodes)
        v_max_rp = torch.maximum(v_r, v_p)
        max_bb_node = _scatter_max(bond_break, dst, n_nodes)
        node_feat = torch.stack(
            [
                v_ts,
                0.5 * (v_r + v_p),
                torch.abs(v_r - v_p),
                v_max_rp - v_ts,
                max_bb_node,
                has_rp_node,
            ],
            dim=-1,
        )
        return edge_feat, node_feat

    def _decode_element_coeffs(
        self,
        e_idx: int,
        s_el: torch.Tensor,
        t_el: dict[int, torch.Tensor],
        spin_mode: bool = False,
    ) -> torch.Tensor:
        layout = self.elem_layouts[e_idx]
        n_el = s_el.shape[0]
        naux = layout["naux"]
        out = s_el.new_zeros((n_el, naux))

        s_out = (self.head_spin_s if spin_mode else self.head_tot_s)[e_idx](s_el)
        l_heads = (self.head_spin_l if spin_mode else self.head_tot_l)[e_idx]
        l_outs: dict[int, torch.Tensor] = {}
        for l in (1, 2, 3, 4):
            if str(l) in l_heads:
                w = l_heads[str(l)].weight
                l_outs[l] = torch.einsum("ncm,kc->nkm", t_el[l], w)

        s_ptr = 0
        l_ptr = {1: 0, 2: 0, 3: 0, 4: 0}
        for sh in layout["shells"]:
            l = sh["l"]
            nctr = sh["nctr"]
            dim = sh["dim"]
            p0, p1 = sh["ao_start"], sh["ao_end"]
            if l == 0:
                out[:, p0:p1] = s_out[:, s_ptr : s_ptr + nctr]
                s_ptr += nctr
            else:
                blk = l_outs[l][:, l_ptr[l] : l_ptr[l] + nctr, :].reshape(n_el, nctr * dim)
                out[:, p0:p1] = blk
                l_ptr[l] += nctr
        return out

    def _encode_element_coeffs(
        self,
        e_idx: int,
        c_el: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Encode per-atom noisy spin auxiliary vector into strictly O(3)-equivariant (s_ct, t_ct)."""
        layout = self.elem_layouts[e_idx]
        n_el = c_el.shape[0]
        s_parts: list[torch.Tensor] = []
        norm_parts: list[torch.Tensor] = []
        l_chunks: dict[int, list[torch.Tensor]] = {1: [], 2: [], 3: [], 4: []}

        for sh in layout["shells"]:
            l = sh["l"]
            nctr = sh["nctr"]
            dim = sh["dim"]
            p0, p1 = sh["ao_start"], sh["ao_end"]
            seg = c_el[:, p0:p1]
            if l == 0:
                s_parts.append(seg)
            else:
                blk = seg.reshape(n_el, nctr, dim)
                l_chunks[l].append(blk)
                norm_parts.append(torch.sqrt(torch.sum(blk * blk, dim=-1) + 1e-10))

        s_in = torch.cat(s_parts + norm_parts, dim=-1)
        s_ct = self.flow_enc_s[e_idx](s_in)

        enc_l = self.flow_enc_l[e_idx]
        t_ct: dict[int, torch.Tensor] = {}
        for l in (1, 2, 3, 4):
            hl = self.hidden_l[l]
            if str(l) in enc_l and l_chunks[l]:
                cat_l = torch.cat(l_chunks[l], dim=1)  # (n_el, nctr_l, 2l+1)
                w = enc_l[str(l)].weight  # (hl, nctr_l)
                t_ct[l] = torch.einsum("ncm,dc->ndm", cat_l, w)
            else:
                t_ct[l] = c_el.new_zeros((n_el, hl, 2 * l + 1))
        return s_ct, t_ct

    def forward_backbone(
        self,
        z_atoms: torch.Tensor,
        pos: torch.Tensor,
        batch_idx: torch.Tensor,
        charge: torch.Tensor,
        spin: torch.Tensor,
        q_tot_target: torch.Tensor | None = None,
        q_spin_target: torch.Tensor | None = None,
        pos_r: torch.Tensor | None = None,
        pos_p: torch.Tensor | None = None,
        has_rp: torch.Tensor | None = None,
        source_level: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run equivariant R/P-conditioned backbone and return c_tot, dirad_logits, and graph state."""
        n_nodes = z_atoms.shape[0]
        n_mols = int(charge.shape[0])
        elem_idx = self.elem_indices_from_z(z_atoms)

        src, dst, d_e, r_hat = self._build_edges(pos, batch_idx, self.r_cut)
        edge_extra_e, rp_node = self._compute_rp_features(
            z_atoms, pos, batch_idx, src, dst, d_e, pos_r=pos_r, pos_p=pos_p, has_rp=has_rp
        )

        cond_feat = torch.stack(
            [charge.to(pos.dtype), spin.to(pos.dtype), (spin != 0).to(pos.dtype)], dim=-1
        )
        h_cond = self.cond_mlp[0](cond_feat)
        if source_level is not None:
            sl = source_level.to(dtype=pos.dtype, device=pos.device).reshape(n_mols, 1)
            h_cond = h_cond + self.cond_level_proj(sl)
        cond_emb = self.cond_mlp[2](self.cond_mlp[1](h_cond))
        s = self.atom_emb(elem_idx) + cond_emb[batch_idx] + self.rp_node_mlp(rp_node)
        tensors = {
            l: pos.new_zeros((n_nodes, hl, 2 * l + 1)) for l, hl in self.hidden_l.items()
        }

        rbf_e = self.rbf(d_e) if src.numel() > 0 else pos.new_zeros((0, len(self.rbf.centers)))
        ylm_e = (
            real_spherical_harmonics_l0_to_l4(r_hat)
            if src.numel() > 0
            else {l: pos.new_zeros((0, 2 * l + 1)) for l in range(5)}
        )
        if src.numel() > 0:
            for layer in self.layers:
                s, tensors = layer(s, tensors, src, dst, rbf_e, ylm_e, edge_extra=edge_extra_e)

        batch_cpu = batch_idx.detach().cpu().tolist()
        mol_atom_indices: list[list[int]] = [[] for _ in range(n_mols)]
        for a_i, b_i in enumerate(batch_cpu):
            mol_atom_indices[b_i].append(a_i)

        mol_feats = []
        attn_inputs = torch.cat([s, rp_node], dim=-1)
        attn_logits = self.dirad_attn(attn_inputs).squeeze(-1)
        for b_i, idxs in enumerate(mol_atom_indices):
            s_m = s[idxs]
            rp_m = rp_node[idxs]
            w_m = torch.softmax(attn_logits[idxs], dim=0).unsqueeze(-1)
            s_attn = torch.sum(w_m * s_m, dim=0)
            s_mean = s_m.mean(dim=0)
            s_max = s_m.max(dim=0).values
            k = min(2, len(idxs))
            s_top2 = torch.topk(s_m, k, dim=0).values.mean(dim=0)

            vd = rp_m[:, 3]
            bb = rp_m[:, 4]
            inv_mol = torch.stack(
                [
                    vd.max(),
                    torch.relu(vd).sum(),
                    vd.mean(),
                    bb.max(),
                    rp_m[:, 5].mean(),
                    charge[b_i].to(pos.dtype),
                    spin[b_i].to(pos.dtype),
                ]
            )
            mol_feats.append(torch.cat([s_attn, s_top2, s_max, s_mean, inv_mol], dim=-1))
        dirad_logits = self.dirad_head(torch.stack(mol_feats, dim=0)).squeeze(-1)

        atom_tot_list: list[torch.Tensor] = [None] * n_nodes  # type: ignore
        atom_qint_list: list[torch.Tensor] = [None] * n_nodes  # type: ignore
        unique_elems = torch.unique(elem_idx).tolist()
        per_elem_tot = {}
        for e_i in unique_elems:
            mask = elem_idx == e_i
            s_sub = s[mask]
            t_sub = {l: tensors[l][mask] for l in self.hidden_l}
            per_elem_tot[e_i] = self._decode_element_coeffs(e_i, s_sub, t_sub, spin_mode=False)

        counters = {e_i: 0 for e_i in unique_elems}
        elem_idx_cpu = elem_idx.detach().cpu().tolist()
        for a_i, e_i in enumerate(elem_idx_cpu):
            k = counters[e_i]
            counters[e_i] = k + 1
            atom_tot_list[a_i] = per_elem_tot[e_i][k]
            atom_qint_list[a_i] = getattr(self, f"q_int_{e_i}")

        c_tot_mols: list[torch.Tensor] = []
        q_int_mols: list[torch.Tensor] = []
        for b_i in range(n_mols):
            idxs = mol_atom_indices[b_i]
            c_tot_raw = torch.cat([atom_tot_list[a] for a in idxs], dim=0)
            q_int_mol = torch.cat([atom_qint_list[a] for a in idxs], dim=0).to(dtype=pos.dtype)
            qn2 = torch.dot(q_int_mol, q_int_mol).clamp(min=1e-12)
            qt_tgt = (
                q_tot_target[b_i].to(dtype=pos.dtype)
                if q_tot_target is not None
                else pos.new_tensor(-float(charge[b_i].item()))
            )
            c_tot_cons = c_tot_raw + ((qt_tgt - torch.dot(q_int_mol, c_tot_raw)) / qn2) * q_int_mol
            c_tot_mols.append(c_tot_cons)
            q_int_mols.append(q_int_mol)

        return {
            "s": s,
            "tensors": tensors,
            "src": src,
            "dst": dst,
            "rbf_e": rbf_e,
            "ylm_e": ylm_e,
            "edge_extra_e": edge_extra_e,
            "batch_idx": batch_idx,
            "elem_idx": elem_idx,
            "unique_elems": unique_elems,
            "elem_idx_cpu": elem_idx_cpu,
            "mol_atom_indices": mol_atom_indices,
            "atom_qint_list": atom_qint_list,
            "q_int_mols": q_int_mols,
            "spin": spin,
            "q_spin_target": q_spin_target,
            "c_tot": c_tot_mols,
            "dirad_logits": dirad_logits,
        }

    def forward_spin_flow(
        self,
        backbone_out: dict[str, Any],
        c_t_list: list[torch.Tensor],
        t_mol: torch.Tensor,
        q_spin_target: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Equivariant conditional flow prediction of clean c_spin_1 given noisy c_t and time t."""
        if not self.use_spin_flow:
            raise RuntimeError("forward_spin_flow called on model with use_spin_flow=False.")

        mol_atom_indices = backbone_out["mol_atom_indices"]
        atom_qint_list = backbone_out["atom_qint_list"]
        elem_idx = backbone_out["elem_idx"]
        elem_idx_cpu = backbone_out["elem_idx_cpu"]
        unique_elems = backbone_out["unique_elems"]
        batch_idx = backbone_out["batch_idx"]
        q_int_mols = backbone_out["q_int_mols"]
        spin = backbone_out["spin"]
        q_spin_tgt_all = q_spin_target if q_spin_target is not None else backbone_out["q_spin_target"]
        s_base = backbone_out["s"]
        n_nodes = s_base.shape[0]
        n_mols = len(mol_atom_indices)

        # Split molecular c_t tensors back to per-atom slices aligned with node indices
        atom_ct_list: list[torch.Tensor] = [None] * n_nodes  # type: ignore
        for b_i, idxs in enumerate(mol_atom_indices):
            sizes = [int(atom_qint_list[a].numel()) for a in idxs]
            chunks = torch.split(c_t_list[b_i], sizes, dim=0)
            for a_i, chk in zip(idxs, chunks):
                atom_ct_list[a_i] = chk

        s_ct = s_base.new_zeros((n_nodes, self.hidden_s))
        t_ct = {l: s_base.new_zeros((n_nodes, hl, 2 * l + 1)) for l, hl in self.hidden_l.items()}
        for e_i in unique_elems:
            mask = elem_idx == e_i
            e_indices = [a_i for a_i, e_v in enumerate(elem_idx_cpu) if e_v == e_i]
            c_el = torch.stack([atom_ct_list[a_i] for a_i in e_indices], dim=0)
            s_el, t_el = self._encode_element_coeffs(e_i, c_el)
            s_ct[mask] = s_el
            for l in self.hidden_l:
                t_ct[l][mask] = t_el[l]

        t_emb = self.time_mlp(_fourier_time_embed(t_mol.to(dtype=s_base.dtype)))
        s_flow = s_base + s_ct + t_emb[batch_idx]
        t_flow = {l: backbone_out["tensors"][l] + t_ct[l] for l in self.hidden_l}

        if backbone_out["src"].numel() > 0:
            for layer in self.flow_layers:
                s_flow, t_flow = layer(
                    s_flow,
                    t_flow,
                    backbone_out["src"],
                    backbone_out["dst"],
                    backbone_out["rbf_e"],
                    backbone_out["ylm_e"],
                    edge_extra=backbone_out["edge_extra_e"],
                )

        per_elem_spin = {}
        for e_i in unique_elems:
            mask = elem_idx == e_i
            per_elem_spin[e_i] = self._decode_element_coeffs(
                e_i, s_flow[mask], {l: t_flow[l][mask] for l in self.hidden_l}, spin_mode=True
            )

        atom_spin_list: list[torch.Tensor] = [None] * n_nodes  # type: ignore
        counters = {e_i: 0 for e_i in unique_elems}
        for a_i, e_i in enumerate(elem_idx_cpu):
            k = counters[e_i]
            counters[e_i] = k + 1
            atom_spin_list[a_i] = per_elem_spin[e_i][k]

        c_spin_mols: list[torch.Tensor] = []
        for b_i in range(n_mols):
            idxs = mol_atom_indices[b_i]
            c_spin_raw = torch.cat([atom_spin_list[a] for a in idxs], dim=0)
            q_int_mol = q_int_mols[b_i]
            qn2 = torch.dot(q_int_mol, q_int_mol).clamp(min=1e-12)
            qs_tgt = (
                q_spin_tgt_all[b_i].to(dtype=s_base.dtype)
                if q_spin_tgt_all is not None
                else s_base.new_tensor(float(spin[b_i].item()))
            )
            c_spin_cons = c_spin_raw + ((qs_tgt - torch.dot(q_int_mol, c_spin_raw)) / qn2) * q_int_mol
            c_spin_mols.append(c_spin_cons)
        return c_spin_mols

    def forward_spin_flow_odd(
        self,
        backbone_out: dict[str, Any],
        c_t_list: list[torch.Tensor],
        t_mol: torch.Tensor,
        q_spin_target: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Strictly Z2-antisymmetrized velocity endpoint for M_S = 0:
        c1_odd(c_t, t) = 0.5 * [c1(c_t, t) - c1(-c_t, t)], ensuring v_theta(-m, t) = -v_theta(m, t) exactly."""
        c1_pos = self.forward_spin_flow(backbone_out, c_t_list, t_mol, q_spin_target=q_spin_target)
        spins = backbone_out["spin"]
        if not torch.any(spins == 0):
            return c1_pos
        c1_neg = self.forward_spin_flow(
            backbone_out, [-ct for ct in c_t_list], t_mol, q_spin_target=q_spin_target
        )
        return [
            0.5 * (cp_i - cn_i) if int(spins[b_i].item()) == 0 else cp_i
            for b_i, (cp_i, cn_i) in enumerate(zip(c1_pos, c1_neg))
        ]

    @staticmethod
    def sample_conserved_prior(
        q_int: torch.Tensor,
        qs_tgt: torch.Tensor,
        noise_std: float = 0.06,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw O(3)-isotropic dimension-scaled Gaussian prior projected onto q_int @ eps = qs_tgt."""
        naux = int(q_int.numel())
        scale = float(noise_std) * (2.5 / math.sqrt(max(1, naux)))
        raw = torch.randn(q_int.shape, generator=generator, device=q_int.device, dtype=q_int.dtype) * scale
        qn2 = torch.dot(q_int, q_int).clamp(min=1e-12)
        return raw + ((qs_tgt - torch.dot(q_int, raw)) / qn2) * q_int

    @torch.no_grad()
    def sample_spin_branches(
        self,
        z_atoms: torch.Tensor,
        pos: torch.Tensor,
        batch_idx: torch.Tensor,
        charge: torch.Tensor,
        spin: torch.Tensor,
        q_tot_target: torch.Tensor | None = None,
        q_spin_target: torch.Tensor | None = None,
        pos_r: torch.Tensor | None = None,
        pos_p: torch.Tensor | None = None,
        has_rp: torch.Tensor | None = None,
        n_branches: int = 4,
        n_steps: int = 6,
        noise_std: float = 0.06,
        seed: int = 2026,
        source_level: torch.Tensor | None = None,
        antisymmetrize_ms0: bool = True,
    ) -> dict[str, Any]:
        """Integrate rectified flow ODE from M independent priors to obtain multi-branch spin proposals."""
        bb = self.forward_backbone(
            z_atoms,
            pos,
            batch_idx,
            charge,
            spin,
            q_tot_target=q_tot_target,
            q_spin_target=q_spin_target,
            pos_r=pos_r,
            pos_p=pos_p,
            has_rp=has_rp,
            source_level=source_level,
        )
        n_mols = len(bb["c_tot"])
        if not self.use_spin_flow:
            # Deterministic fallback: single decoded vector broadcast cleanly
            out = self.forward(
                z_atoms,
                pos,
                batch_idx,
                charge,
                spin,
                q_tot_target=q_tot_target,
                q_spin_target=q_spin_target,
                pos_r=pos_r,
                pos_p=pos_p,
                has_rp=has_rp,
                source_level=source_level,
            )
            branches = [cs.unsqueeze(0).expand(n_branches, -1).clone() for cs in out["c_spin"]]
            return {
                "c_tot": out["c_tot"],
                "c_spin": out["c_spin"],
                "c_spin_branches": branches,
                "dirad_logits": out["dirad_logits"],
            }

        gen = torch.Generator(device=pos.device)
        gen.manual_seed(int(seed))
        per_mol_branches: list[list[torch.Tensor]] = [[] for _ in range(n_mols)]
        dt = 1.0 / float(max(1, n_steps))

        for _ in range(n_branches):
            c_curr = []
            for b_i in range(n_mols):
                q_int = bb["q_int_mols"][b_i]
                qs_tgt = (
                    q_spin_target[b_i].to(dtype=pos.dtype)
                    if q_spin_target is not None
                    else pos.new_tensor(float(spin[b_i].item()))
                )
                c_curr.append(self.sample_conserved_prior(q_int, qs_tgt, noise_std=noise_std, generator=gen))

            for k_step in range(n_steps):
                t_val = float(k_step) / float(n_steps)
                t_mol = pos.new_full((n_mols,), t_val)
                if antisymmetrize_ms0:
                    c_hat1 = self.forward_spin_flow_odd(bb, c_curr, t_mol, q_spin_target=q_spin_target)
                else:
                    c_hat1 = self.forward_spin_flow(bb, c_curr, t_mol, q_spin_target=q_spin_target)
                denom = max(1.0 - t_val, 0.05)
                c_next = []
                for b_i in range(n_mols):
                    q_int = bb["q_int_mols"][b_i]
                    qn2 = torch.dot(q_int, q_int).clamp(min=1e-12)
                    qs_tgt = (
                        q_spin_target[b_i].to(dtype=pos.dtype)
                        if q_spin_target is not None
                        else pos.new_tensor(float(spin[b_i].item()))
                    )
                    c_u = c_curr[b_i] + dt * (c_hat1[b_i] - c_curr[b_i]) / denom
                    c_u = c_u + ((qs_tgt - torch.dot(q_int, c_u)) / qn2) * q_int
                    c_next.append(c_u)
                c_curr = c_next

            for b_i in range(n_mols):
                per_mol_branches[b_i].append(c_curr[b_i])

        stacked_branches = [torch.stack(b_list, dim=0) for b_list in per_mol_branches]
        return {
            "c_tot": bb["c_tot"],
            "c_spin": [sb[0] for sb in stacked_branches],
            "c_spin_branches": stacked_branches,
            "dirad_logits": bb["dirad_logits"],
        }

    def forward(
        self,
        z_atoms: torch.Tensor,
        pos: torch.Tensor,
        batch_idx: torch.Tensor,
        charge: torch.Tensor,
        spin: torch.Tensor,
        q_tot_target: torch.Tensor | None = None,
        q_spin_target: torch.Tensor | None = None,
        pos_r: torch.Tensor | None = None,
        pos_p: torch.Tensor | None = None,
        has_rp: torch.Tensor | None = None,
        source_level: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass returning c_tot, c_spin (conserved), and dirad_logits."""
        bb = self.forward_backbone(
            z_atoms,
            pos,
            batch_idx,
            charge,
            spin,
            q_tot_target=q_tot_target,
            q_spin_target=q_spin_target,
            pos_r=pos_r,
            pos_p=pos_p,
            has_rp=has_rp,
            source_level=source_level,
        )
        n_mols = len(bb["c_tot"])

        if self.use_spin_flow:
            # Conserved zero prior at t=0 preserves strict O(3) equivariance
            c0_list = []
            for b_i in range(n_mols):
                q_int = bb["q_int_mols"][b_i]
                qn2 = torch.dot(q_int, q_int).clamp(min=1e-12)
                qs_tgt = (
                    q_spin_target[b_i].to(dtype=pos.dtype)
                    if q_spin_target is not None
                    else pos.new_tensor(float(spin[b_i].item()))
                )
                c0_list.append((qs_tgt / qn2) * q_int)
            t0 = pos.new_zeros((n_mols,))
            c_spin_mols = self.forward_spin_flow(bb, c0_list, t0, q_spin_target=q_spin_target)
            return {
                "c_tot": bb["c_tot"],
                "c_spin": c_spin_mols,
                "dirad_logits": bb["dirad_logits"],
            }

        unique_elems = bb["unique_elems"]
        elem_idx = bb["elem_idx"]
        elem_idx_cpu = bb["elem_idx_cpu"]
        s = bb["s"]
        tensors = bb["tensors"]
        n_nodes = s.shape[0]
        per_elem_spin = {}
        for e_i in unique_elems:
            mask = elem_idx == e_i
            per_elem_spin[e_i] = self._decode_element_coeffs(
                e_i, s[mask], {l: tensors[l][mask] for l in self.hidden_l}, spin_mode=True
            )
        atom_spin_list: list[torch.Tensor] = [None] * n_nodes  # type: ignore
        counters = {e_i: 0 for e_i in unique_elems}
        for a_i, e_i in enumerate(elem_idx_cpu):
            k = counters[e_i]
            counters[e_i] = k + 1
            atom_spin_list[a_i] = per_elem_spin[e_i][k]

        c_spin_mols = []
        for b_i in range(n_mols):
            idxs = bb["mol_atom_indices"][b_i]
            c_spin_raw = torch.cat([atom_spin_list[a] for a in idxs], dim=0)
            q_int_mol = bb["q_int_mols"][b_i]
            qn2 = torch.dot(q_int_mol, q_int_mol).clamp(min=1e-12)
            qs_tgt = (
                q_spin_target[b_i].to(dtype=pos.dtype)
                if q_spin_target is not None
                else pos.new_tensor(float(spin[b_i].item()))
            )
            c_spin_cons = c_spin_raw + ((qs_tgt - torch.dot(q_int_mol, c_spin_raw)) / qn2) * q_int_mol
            c_spin_mols.append(c_spin_cons)

        return {
            "c_tot": bb["c_tot"],
            "c_spin": c_spin_mols,
            "dirad_logits": bb["dirad_logits"],
        }


def infer_source_level_from_sample_id(
    sample_id: str,
    record: dict[str, Any] | None = None,
) -> float:
    """Infer 1-bit DFT level-of-theory conditioning flag from sample_id or record metadata.

    Convention (V3.1):
      0.0 = wB97X-D / def2-SVP  (Transition1x / T1x_* / RGD1 SVP)
      1.0 = wB97M-V / def2-TZVPD (OMol25_* / high-tier TZVPD)
    """
    if record is not None and record.get("source_level") is not None:
        return float(record["source_level"])
    sid_low = str(sample_id).lower()
    if sid_low.startswith("omol25") or "omol25_" in sid_low:
        return 1.0
    return 0.0


def build_bs_oversample_indices(
    samples: list[dict[str, Any]],
    target_bs_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw epoch sample indices via weighted random sampling so tier1_ms0_bs (spin==0 & is_diradical)
    reaches exact expected fraction `target_bs_ratio` per epoch (e.g. 0.25).
    """
    n = len(samples)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    ratio = float(target_bs_ratio)
    if ratio <= 0.0:
        return rng.permutation(n).astype(np.int64)
    ratio = min(0.95, max(0.0, ratio))
    is_bs = np.array(
        [(int(s.get("spin", 0)) == 0) and bool(s.get("is_diradical", False)) for s in samples],
        dtype=bool,
    )
    n_bs = int(np.sum(is_bs))
    n_other = n - n_bs
    if n_bs == 0 or n_other == 0 or (n_bs / float(n)) >= ratio:
        return rng.permutation(n).astype(np.int64)
    bs_idx = np.flatnonzero(is_bs)
    other_idx = np.flatnonzero(~is_bs)
    n_bs_draw = int(round(n * ratio))
    n_other_draw = n - n_bs_draw
    draw_bs = rng.choice(bs_idx, size=n_bs_draw, replace=(n_bs_draw > n_bs))
    draw_other = rng.choice(other_idx, size=n_other_draw, replace=(n_other_draw > n_other))
    comb = np.concatenate([draw_bs, draw_other], axis=0).astype(np.int64)
    rng.shuffle(comb)
    return comb


def _compute_spd_lr_gamma(
    elem_j_q: list[tuple[torch.Tensor, torch.Tensor]],
    requested_gamma: float,
) -> float:
    """Cap erf LR screening gamma so diag(J_AA) + offdiag(erf(gamma*R)/R * q_A q_B^T) is provably SPD.

    Sufficient condition by Bochner's theorem:
        2 * gamma / sqrt(pi) <= min_Z (q_Z^T J_ZZ^{-1} q_Z)^{-1}.
    On real PySCF def2-universal-jfit matrices this yields gamma_eff ~ 0.27-0.31; on physically
    scaled analytical matrices with large hardness it preserves requested_gamma exactly.
    """
    eta_min = float("inf")
    for j_mat, q_vec in elem_j_q:
        q64 = q_vec.detach().to(dtype=torch.float64)
        if float(torch.linalg.norm(q64).item()) < 1e-12:
            continue
        j64 = j_mat.detach().to(dtype=torch.float64)
        j64 = 0.5 * (j64 + j64.t())
        try:
            sol = torch.linalg.solve(j64, q64.unsqueeze(-1)).squeeze(-1)
            denom = float(torch.dot(q64, sol).item())
            if denom > 1e-12:
                eta_min = min(eta_min, 1.0 / denom)
        except Exception:
            continue
    if not math.isfinite(eta_min):
        return float(requested_gamma)
    gamma_max = 0.95 * 0.5 * math.sqrt(math.pi) * eta_min
    return float(min(float(requested_gamma), max(1e-4, gamma_max)))


def _prepare_atomic_coulomb_plan(
    z_atoms: torch.Tensor,
    pos: torch.Tensor,
    mol_atom_indices: list[list[int]],
    q_int_mols: list[torch.Tensor],
    atomic_j2c: dict[int, torch.Tensor],
    z_naux_map: dict[int, int],
    pair_blocks: list[list[tuple[int, int, torch.Tensor]] | None] | None = None,
    lr_gamma: float = 0.40,
) -> dict[str, Any]:
    """Precompute element-grouped gather indices, optional exact neighbor-pair J_AB blocks,
    and diagonal-free LR monopole kernel once per batch (fixes B9 diagonal double-count & 0.5x bug)."""
    device = pos.device
    dtype = pos.dtype
    n_mols = len(mol_atom_indices)
    max_nat = max((len(idxs) for idxs in mol_atom_indices), default=1)
    z_cpu = z_atoms.detach().cpu().tolist()

    # Batched padded coordinates & masks for single-kernel erf LR monopole Coulomb
    p_pad = pos.new_zeros((n_mols, max_nat, 3))
    nat_list: list[int] = []
    mol_node_offs: list[int] = []
    mol_atom_flat_offs: list[list[int]] = []
    mol_atom_z: list[list[int]] = []
    elem_flat_idx: dict[int, list[int]] = {}
    elem_mol_idx: dict[int, list[int]] = {}
    elem_loc_idx: dict[int, list[int]] = {}
    q_int_cat = torch.cat(q_int_mols, dim=0)

    flat_off = 0
    for b, idxs in enumerate(mol_atom_indices):
        nat = len(idxs)
        nat_list.append(nat)
        mol_node_offs.append(flat_off)
        a_offs_b: list[int] = []
        a_z_b: list[int] = []
        if nat > 0:
            p_pad[b, :nat] = pos[idxs]
        for loc_i, a_i in enumerate(idxs):
            zv = int(z_cpu[a_i])
            na = int(z_naux_map[zv])
            a_offs_b.append(flat_off)
            a_z_b.append(zv)
            elem_flat_idx.setdefault(zv, []).append(flat_off)
            elem_mol_idx.setdefault(zv, []).append(b)
            elem_loc_idx.setdefault(zv, []).append(loc_i)
            flat_off += na
        mol_atom_flat_offs.append(a_offs_b)
        mol_atom_z.append(a_z_b)

    # Precompute per-element GPU index tensors + cached Q_Z slices
    elem_groups: list[dict[str, Any]] = []
    elem_j_q: list[tuple[torch.Tensor, torch.Tensor]] = []
    for zv, offs in elem_flat_idx.items():
        na = int(z_naux_map[zv])
        offs_t = torch.tensor(offs, device=device, dtype=torch.long)
        gather_2d = offs_t.unsqueeze(1) + torch.arange(na, device=device, dtype=torch.long).unsqueeze(0)
        mol_t = torch.tensor(elem_mol_idx[zv], device=device, dtype=torch.long)
        loc_t = torch.tensor(elem_loc_idx[zv], device=device, dtype=torch.long)
        q_z = q_int_cat[gather_2d]
        j_mat = atomic_j2c[zv].to(device=device, dtype=dtype)
        elem_j_q.append((j_mat, q_z[0]))
        elem_groups.append(
            {
                "z": zv,
                "j_mat": j_mat,
                "gather_2d": gather_2d,
                "mol_t": mol_t,
                "loc_t": loc_t,
                "q_z": q_z,
            }
        )

    ang_to_bohr = 1.8897259886
    p_b = p_pad.to(dtype=dtype) * ang_to_bohr
    dist = torch.cdist(p_b, p_b)
    safe_r = torch.where(dist > 1e-6, dist, torch.ones_like(dist))

    nat_long = torch.tensor(nat_list, device=device, dtype=torch.long)
    valid_atom = torch.arange(max_nat, device=device).unsqueeze(0) < nat_long.unsqueeze(1)
    pair_mask = valid_atom.unsqueeze(2) & valid_atom.unsqueeze(1)
    eye_mask = torch.eye(max_nat, dtype=torch.bool, device=device).unsqueeze(0)
    # Strictly zero out diagonal i==i and padded entries so on-site monopole self-energy is NOT double-counted!
    off_diag_mask = pair_mask & (~eye_mask) & (dist > 1e-6)

    # Optional exact two-center neighbor-pair blocks J_AB grouped by (z_i, z_j) with z_i <= z_j.
    # Supports BOTH pre-grouped dict entries (zero per-pair Python loop, vectorized numpy concat -> single GPU upload)
    # and legacy list[(i, j, j_ab)] entries, with a single vectorized GPU mask write for off_diag_mask!
    has_any_pairs = False
    pair_groups: list[dict[str, Any]] = []
    if pair_blocks is not None:
        # Fast vectorized buckets (numpy arrays) & legacy tensor buckets
        np_buckets: dict[tuple[int, int], tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {}
        t_buckets: dict[tuple[int, int], tuple[list[int], list[int], list[int], list[torch.Tensor]]] = {}
        mask_b_np: list[np.ndarray] = []
        mask_i_np: list[np.ndarray] = []
        mask_j_np: list[np.ndarray] = []
        mask_b_list: list[int] = []
        mask_i_list: list[int] = []
        mask_j_list: list[int] = []

        for b, pb_entry in enumerate(pair_blocks):
            if not pb_entry:
                continue
            has_any_pairs = True
            offs_b = mol_atom_flat_offs[b]
            if isinstance(pb_entry, dict):
                offs_arr = np.asarray(offs_b, dtype=np.int64)
                for key, (i_arr, j_arr, j_arr_stack) in pb_entry.items():
                    p_cnt = int(i_arr.shape[0])
                    if p_cnt == 0:
                        continue
                    mask_b_np.append(np.full((p_cnt,), b, dtype=np.int64))
                    mask_i_np.append(i_arr.astype(np.int64, copy=False))
                    mask_j_np.append(j_arr.astype(np.int64, copy=False))
                    bkt = np_buckets.get(key)
                    if bkt is None:
                        bkt = ([], [], [], [])
                        np_buckets[key] = bkt
                    bkt[0].append(np.full((p_cnt,), b, dtype=np.int64))
                    bkt[1].append(offs_arr[i_arr])
                    bkt[2].append(offs_arr[j_arr])
                    bkt[3].append(j_arr_stack)
            else:
                zs_b = mol_atom_z[b]
                for i_loc, j_loc, j_ab in pb_entry:
                    ii, jj = int(i_loc), int(j_loc)
                    if ii == jj:
                        continue
                    mask_b_list.append(b)
                    mask_i_list.append(ii)
                    mask_j_list.append(jj)
                    zi, zj = zs_b[ii], zs_b[jj]
                    t_ab = torch.as_tensor(j_ab)
                    if zi > zj:
                        ii, jj = jj, ii
                        zi, zj = zj, zi
                        t_ab = t_ab.t().contiguous()
                    key = (zi, zj)
                    bkt_t = t_buckets.get(key)
                    if bkt_t is None:
                        bkt_t = ([], [], [], [])
                        t_buckets[key] = bkt_t
                    bkt_t[0].append(b)
                    bkt_t[1].append(offs_b[ii])
                    bkt_t[2].append(offs_b[jj])
                    bkt_t[3].append(t_ab)

        # Single vectorized GPU write to zero out all pair-block-covered entries in off_diag_mask!
        if mask_b_np:
            mb_t = torch.from_numpy(np.concatenate(mask_b_np, axis=0)).to(device=device, non_blocking=True)
            mi_t = torch.from_numpy(np.concatenate(mask_i_np, axis=0)).to(device=device, non_blocking=True)
            mj_t = torch.from_numpy(np.concatenate(mask_j_np, axis=0)).to(device=device, non_blocking=True)
            off_diag_mask[mb_t, mi_t, mj_t] = False
            off_diag_mask[mb_t, mj_t, mi_t] = False
        if mask_b_list:
            mb_t = torch.tensor(mask_b_list, device=device, dtype=torch.long)
            mi_t = torch.tensor(mask_i_list, device=device, dtype=torch.long)
            mj_t = torch.tensor(mask_j_list, device=device, dtype=torch.long)
            off_diag_mask[mb_t, mi_t, mj_t] = False
            off_diag_mask[mb_t, mj_t, mi_t] = False

        for (zi, zj), (b_mols_l, b_oi_l, b_oj_l, b_mats_l) in np_buckets.items():
            na_i = int(z_naux_map[zi])
            na_j = int(z_naux_map[zj])
            oi_t = torch.from_numpy(np.concatenate(b_oi_l, axis=0)).to(device=device, non_blocking=True)
            oj_t = torch.from_numpy(np.concatenate(b_oj_l, axis=0)).to(device=device, non_blocking=True)
            mol_t = torch.from_numpy(np.concatenate(b_mols_l, axis=0)).to(device=device, non_blocking=True)
            gather_i = oi_t.unsqueeze(1) + torch.arange(na_i, device=device, dtype=torch.long).unsqueeze(0)
            gather_j = oj_t.unsqueeze(1) + torch.arange(na_j, device=device, dtype=torch.long).unsqueeze(0)
            # Transfer fp16 over PCIe first, then cast to target dtype ON GPU (2x less PCIe traffic!)
            j_cat_np = np.concatenate(b_mats_l, axis=0)
            j_stack = torch.from_numpy(j_cat_np).to(device=device, non_blocking=True).to(dtype=dtype)
            pair_groups.append(
                {
                    "z_pair": (zi, zj),
                    "gather_i": gather_i,
                    "gather_j": gather_j,
                    "mol_t": mol_t,
                    "j_ab": j_stack,
                }
            )

        for (zi, zj), (b_mols, b_oi, b_oj, b_mats) in t_buckets.items():
            na_i = int(z_naux_map[zi])
            na_j = int(z_naux_map[zj])
            oi_t = torch.tensor(b_oi, device=device, dtype=torch.long)
            oj_t = torch.tensor(b_oj, device=device, dtype=torch.long)
            gather_i = oi_t.unsqueeze(1) + torch.arange(na_i, device=device, dtype=torch.long).unsqueeze(0)
            gather_j = oj_t.unsqueeze(1) + torch.arange(na_j, device=device, dtype=torch.long).unsqueeze(0)
            mol_t = torch.tensor(b_mols, device=device, dtype=torch.long)
            j_stack = torch.stack(b_mats, dim=0).to(device=device, non_blocking=True).to(dtype=dtype)
            pair_groups.append(
                {
                    "z_pair": (zi, zj),
                    "gather_i": gather_i,
                    "gather_j": gather_j,
                    "mol_t": mol_t,
                    "j_ab": j_stack,
                }
            )

    gamma_eff = float(lr_gamma) if has_any_pairs else _compute_spd_lr_gamma(elem_j_q, lr_gamma)
    k_lr_pad = torch.where(
        off_diag_mask,
        torch.erf(gamma_eff * safe_r) / safe_r,
        torch.zeros_like(dist),
    )

    return {
        "n_mols": n_mols,
        "max_nat": max_nat,
        "nat_t": torch.tensor([max(1, n) for n in nat_list], device=device, dtype=dtype),
        "k_lr_pad": k_lr_pad,
        "lr_gamma_eff": gamma_eff,
        "elem_groups": elem_groups,
        "pair_groups": pair_groups,
        "device": device,
        "dtype": dtype,
    }


def _eval_atomic_coulomb_plan(plan: dict[str, Any], vec_cat: torch.Tensor) -> torch.Tensor:
    """Evaluate exact per-molecule atomic + optional exact neighbor-pair J_AB + diagonal-free LR
    Coulomb quadratic forms d^T J d (n_mols,) in O(#elements + #element-pairs) batched GPU GEMMs."""
    n_mols = plan["n_mols"]
    max_nat = plan["max_nat"]
    e_mol = vec_cat.new_zeros((n_mols,))
    dq_pad = vec_cat.new_zeros((n_mols, max_nat))
    for grp in plan["elem_groups"]:
        d_z = vec_cat[grp["gather_2d"]]  # (N_Z, naux_Z)
        e_z = ((d_z @ grp["j_mat"]) * d_z).sum(dim=-1)
        e_mol.index_add_(0, grp["mol_t"], e_z)
        dq_z = (grp["q_z"] * d_z).sum(dim=-1)
        dq_pad[grp["mol_t"], grp["loc_t"]] = dq_z
    for pgrp in plan.get("pair_groups", ()):
        d_i = vec_cat[pgrp["gather_i"]]  # (P, na_i)
        d_j = vec_cat[pgrp["gather_j"]]  # (P, na_j)
        # Unordered pair (i < j) contributes both d_i^T J_ij d_j and d_j^T J_ji d_i = 2 * d_i^T J_ij d_j
        e_p = 2.0 * torch.einsum("pi,pij,pj->p", d_i, pgrp["j_ab"], d_j)
        e_mol.index_add_(0, pgrp["mol_t"], e_p)
    # Exact physical weight 1.0 inside e_quad (= d^T J d); outer 0.5 * e_quad * HA_TO_KCAL gives 1/2 d^T J d
    e_lr = torch.einsum("bi,bij,bj->b", dq_pad, plan["k_lr_pad"], dq_pad)
    return torch.clamp(e_mol + e_lr, min=0.0)


def _coulomb_metric_loss(
    diff: torch.Tensor,
    l_chol: torch.Tensor | None,
    natoms: int,
    mse_reg: float = 1e-3,
    atomic_j2c: dict[int, torch.Tensor] | None = None,
    z_mol: torch.Tensor | None = None,
    pos_mol: torch.Tensor | None = None,
    q_int_mol: torch.Tensor | None = None,
    z_naux_map: dict[int, int] | None = None,
    pair_blocks_mol: list[tuple[int, int, torch.Tensor]] | None = None,
    lr_gamma: float = 0.40,
) -> tuple[torch.Tensor, float]:
    """Compute (diff^T J diff) / natoms via exact L^T @ diff, or Atomic + Neighbor-Pair J_AB + LR Coulomb."""
    mse = F.mse_loss(diff, torch.zeros_like(diff))
    if l_chol is not None:
        u = torch.mv(l_chol.t(), diff)
        e_hartree_2 = torch.dot(u, u)
        e_kcal = float((0.5 * e_hartree_2 * HA_TO_KCAL).detach().cpu())
        return (e_hartree_2 / float(max(1, natoms))) + mse_reg * mse, e_kcal

    if atomic_j2c is not None and z_mol is not None and z_naux_map is not None:
        e_quad = diff.new_zeros(())
        dq_atoms: list[torch.Tensor] = []
        atom_slices: list[torch.Tensor] = []
        elem_j_q: list[tuple[torch.Tensor, torch.Tensor]] = []
        seen_z: set[int] = set()
        off = 0
        z_list = z_mol.detach().cpu().tolist()
        for z_val in z_list:
            zv = int(z_val)
            na = int(z_naux_map[zv])
            d_a = diff[off : off + na]
            atom_slices.append(d_a)
            j_a = atomic_j2c[zv].to(device=diff.device, dtype=diff.dtype)
            e_quad = e_quad + torch.dot(d_a, torch.mv(j_a, d_a))
            if q_int_mol is not None:
                q_a = q_int_mol[off : off + na]
                dq_atoms.append(torch.dot(q_a, d_a))
                if zv not in seen_z:
                    elem_j_q.append((j_a, q_a))
                    seen_z.add(zv)
            off += na

        n_at = len(z_list)
        covered_pairs: set[tuple[int, int]] = set()
        if pair_blocks_mol:
            if isinstance(pair_blocks_mol, dict):
                for _key, (i_arr, j_arr, j_stack) in pair_blocks_mol.items():
                    for k_p in range(len(i_arr)):
                        ii, jj = int(i_arr[k_p]), int(j_arr[k_p])
                        if ii == jj:
                            continue
                        j_t = torch.as_tensor(j_stack[k_p], device=diff.device, dtype=diff.dtype)
                        e_quad = e_quad + 2.0 * torch.dot(atom_slices[ii], torch.mv(j_t, atom_slices[jj]))
                        covered_pairs.add((ii, jj))
                        covered_pairs.add((jj, ii))
            else:
                for i_loc, j_loc, j_ab in pair_blocks_mol:
                    ii, jj = int(i_loc), int(j_loc)
                    if ii == jj:
                        continue
                    j_t = torch.as_tensor(j_ab, device=diff.device, dtype=diff.dtype)
                    e_quad = e_quad + 2.0 * torch.dot(atom_slices[ii], torch.mv(j_t, atom_slices[jj]))
                    covered_pairs.add((ii, jj))
                    covered_pairs.add((jj, ii))

        if pos_mol is not None and dq_atoms:
            ang_to_bohr = 1.8897259886
            gamma_eff = float(lr_gamma) if covered_pairs else _compute_spd_lr_gamma(elem_j_q, lr_gamma)
            dq = torch.stack(dq_atoms)
            p_b = pos_mol.to(dtype=diff.dtype) * ang_to_bohr
            dist = torch.cdist(p_b, p_b)
            safe_r = torch.where(dist > 1e-6, dist, torch.ones_like(dist))
            off_diag = (~torch.eye(n_at, dtype=torch.bool, device=diff.device)) & (dist > 1e-6)
            for ii, jj in covered_pairs:
                off_diag[ii, jj] = False
            # Diagonal strictly zeroed & exact physical weight 1.0 inside e_quad
            k_lr = torch.where(
                off_diag,
                torch.erf(gamma_eff * safe_r) / safe_r,
                torch.zeros_like(dist),
            )
            e_quad = e_quad + torch.dot(dq, torch.mv(k_lr, dq))

        e_quad = torch.clamp(e_quad, min=0.0)
        e_kcal = float((0.5 * e_quad * HA_TO_KCAL).detach().cpu())
        return (e_quad / float(max(1, natoms))) + mse_reg * mse, e_kcal

    return mse, 0.0


def compute_equivariant_loss(
    preds: dict[str, Any],
    batch: dict[str, Any],
    spin_weight: float = 20.0,
    dirad_weight: float = 0.002,
    dirad_pos_weight: float = 4.0,
    pos_spin_mult: float = 5.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Coulomb-metric (when L available) or MSE loss for V1/legacy deterministic paths."""
    tot_losses = []
    spin_losses = []
    spin_weights = []
    e_kcal_list = []
    l_list = batch.get("j2c_L")
    nat_list = batch.get("natoms")
    n_mols = len(preds["c_tot"])

    for b in range(n_mols):
        ct_p = preds["c_tot"][b]
        ct_g = batch["c_tot"][b]
        l_b = None if l_list is None else l_list[b]
        nat_b = 1 if nat_list is None else int(nat_list[b])
        ltot_b, ek_b = _coulomb_metric_loss(ct_p - ct_g, l_b, nat_b, mse_reg=1e-3)
        tot_losses.append(ltot_b)
        if l_b is not None:
            e_kcal_list.append(ek_b)

        cs_p = preds["c_spin"][b]
        cs_g = batch["c_spin"][b]
        sp_val = int(batch["spin"][b].item())
        if sp_val != 0:
            ls_b, _ = _coulomb_metric_loss(cs_p - cs_g, l_b, nat_b, mse_reg=0.05)
        else:
            ls_pos, _ = _coulomb_metric_loss(cs_p - cs_g, l_b, nat_b, mse_reg=0.05)
            ls_neg, _ = _coulomb_metric_loss(cs_p + cs_g, l_b, nat_b, mse_reg=0.05)
            ls_b = torch.minimum(ls_pos, ls_neg)
        is_open = (sp_val != 0) or (float(batch["is_diradical"][b].item()) > 0.5)
        w_b = float(pos_spin_mult) if is_open else 1.0
        spin_losses.append(w_b * ls_b)
        spin_weights.append(w_b)

    loss_tot = torch.stack(tot_losses).mean()
    loss_spin = torch.stack(spin_losses).sum() / max(1e-8, float(sum(spin_weights)))
    pw = preds["dirad_logits"].new_tensor(float(dirad_pos_weight))
    loss_dirad = F.binary_cross_entropy_with_logits(
        preds["dirad_logits"], batch["is_diradical"].to(preds["dirad_logits"].dtype), pos_weight=pw
    )
    total = loss_tot + float(spin_weight) * loss_spin + float(dirad_weight) * loss_dirad
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_tot": float(loss_tot.detach().cpu()),
        "loss_spin": float(loss_spin.detach().cpu()),
        "loss_dirad": float(loss_dirad.detach().cpu()),
        "coulomb_kcal_mean": float(np.mean(e_kcal_list)) if e_kcal_list else 0.0,
    }
    return total, stats


def apply_rp_dropout(
    batch: dict[str, Any],
    rp_dropout: float,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Randomly mask reactant/product conditioning (has_rp -> 0) per molecule during training.

    Ensures single-geometry blind inference (e.g., OMol25-Large-OOD / RGD1 audit without R/P)
    retains calibrated dirad_head and Z_2-SpinFlow predictions.
    """
    p = float(rp_dropout)
    if p <= 0.0 or batch.get("has_rp") is None:
        return batch
    has_rp = batch["has_rp"]
    n_mols = int(has_rp.shape[0])
    keep_mol = (torch.rand((n_mols,), generator=generator, device=has_rp.device) >= p).to(has_rp.dtype)
    new_has_rp = has_rp * keep_mol
    keep_node = (new_has_rp[batch["batch_idx"]] > 0.5).unsqueeze(-1)
    out = dict(batch)
    out["has_rp"] = new_has_rp
    if batch.get("pos_r") is not None:
        out["pos_r"] = torch.where(keep_node, batch["pos_r"], batch["pos"])
    if batch.get("pos_p") is not None:
        out["pos_p"] = torch.where(keep_node, batch["pos_p"], batch["pos"])
    return out


def build_atomic_j2c_table(
    schema_path: str | Path | None = None,
    auxbasis: str = "def2-universal-jfit",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[int, torch.Tensor], dict[int, int]]:
    """Precompute exact single-atom auxiliary Coulomb Gram matrices J_{Z} (~220 KB total for 22 elements)."""
    from pyscf import gto
    from pyscf.df import addons

    schema = load_jfit_schema(schema_path)
    j2c_map: dict[int, torch.Tensor] = {}
    naux_map: dict[int, int] = {}
    for sym, meta in schema["elements"].items():
        z = int(meta["Z"])
        naux = int(meta["naux"])
        kw: dict[str, Any] = {"atom": [[sym, [0.0, 0.0, 0.0]]], "basis": "def2-SVP", "spin": z % 2, "verbose": 0}
        if z > 36:
            kw["ecp"] = "def2-SVP"
        am = gto.M(**kw)
        aux = addons.make_auxmol(am, auxbasis=auxbasis)
        jmat = np.asarray(aux.intor("int2c2e"), dtype=np.float64)
        jmat = 0.5 * (jmat + jmat.T)
        assert jmat.shape == (naux, naux), f"Element {sym}: expected {(naux, naux)}, got {jmat.shape}"
        j2c_map[z] = torch.as_tensor(jmat, device=device, dtype=dtype)
        naux_map[z] = naux
    return j2c_map, naux_map


def extract_neighbor_pair_blocks_from_j2c(
    j2c_full: np.ndarray,
    z_arr: np.ndarray,
    pos_arr: np.ndarray,
    z_naux_map: dict[int, int],
    pair_cutoff_ang: float = 4.0,
    store_dtype: np.dtype = np.float16,
) -> list[tuple[int, int, np.ndarray]]:
    """Extract unordered neighbor-pair (i < j, R_ij < pair_cutoff_ang) exact J_AB blocks from full J2c."""
    z_list = [int(z) for z in np.asarray(z_arr).tolist()]
    pos_np = np.asarray(pos_arr, dtype=np.float64)
    nat = len(z_list)
    offs: list[int] = []
    sizes: list[int] = []
    cur = 0
    for zv in z_list:
        na = int(z_naux_map[zv])
        offs.append(cur)
        sizes.append(na)
        cur += na
    if cur != j2c_full.shape[0] or cur != j2c_full.shape[1]:
        raise ValueError(f"J2c shape {j2c_full.shape} does not match schema naux sum {cur}")

    cutoff2 = float(pair_cutoff_ang) ** 2
    blocks: list[tuple[int, int, np.ndarray]] = []
    for i in range(nat):
        oi, si = offs[i], sizes[i]
        pi = pos_np[i]
        for j in range(i + 1, nat):
            d2 = float(np.sum((pi - pos_np[j]) ** 2))
            if d2 < cutoff2:
                oj, sj = offs[j], sizes[j]
                blk = np.asarray(j2c_full[oi : oi + si, oj : oj + sj], dtype=store_dtype).copy()
                blocks.append((i, j, blk))
    return blocks


def group_neighbor_pair_blocks_by_element(
    blocks: list[tuple[int, int, np.ndarray]],
    z_arr: np.ndarray,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pre-group per-molecule neighbor-pair blocks by canonical (z_i <= z_j) into contiguous arrays
    so batched GPU Coulomb preparation performs zero per-pair Python loops."""
    z_list = [int(z) for z in np.asarray(z_arr).tolist()]
    tmp: dict[tuple[int, int], tuple[list[int], list[int], list[np.ndarray]]] = {}
    for i_loc, j_loc, blk in blocks:
        ii, jj = int(i_loc), int(j_loc)
        if ii == jj:
            continue
        zi, zj = z_list[ii], z_list[jj]
        arr = blk
        if zi > zj:
            ii, jj = jj, ii
            zi, zj = zj, zi
            arr = np.ascontiguousarray(arr.T)
        key = (zi, zj)
        bkt = tmp.get(key)
        if bkt is None:
            bkt = ([], [], [])
            tmp[key] = bkt
        bkt[0].append(ii)
        bkt[1].append(jj)
        bkt[2].append(arr)
    out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, (il, jl, al) in tmp.items():
        out[key] = (
            np.asarray(il, dtype=np.int32),
            np.asarray(jl, dtype=np.int32),
            np.stack(al, axis=0),
        )
    return out


class NeighborPairJ2CCache:
    """Thread-safe RAM-bounded PySCF exact neighbor-pair J_AB block builder/cache (R_AB < 4.0 A).

    Pre-groups each molecule's J_AB blocks by canonical (z_i <= z_j) at cache-write time so
    Epoch 2..N batches achieve <3 ms CPU overhead and >90% GPU utilization!
    """

    def __init__(
        self,
        schema_path: str | Path | None = None,
        auxbasis: str = "def2-universal-jfit",
        pair_cutoff_ang: float = 4.0,
        max_cache_gb: float = 4.0,
        num_workers: int = 8,
        store_fp16: bool = True,
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor

        schema = load_jfit_schema(schema_path)
        self.auxbasis = str(auxbasis)
        self.pair_cutoff_ang = float(pair_cutoff_ang)
        self.max_cache_bytes = int(max(0.0, float(max_cache_gb)) * (1024**3))
        self.num_workers = max(1, int(num_workers))
        self.store_dtype = np.float16 if store_fp16 else np.float32
        self.z_to_sym = {int(m["Z"]): sym for sym, m in schema["elements"].items()}
        self.z_naux_map = {int(m["Z"]): int(m["naux"]) for m in schema["elements"].values()}
        self._cache: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._cache_bytes: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self._executor = ThreadPoolExecutor(max_workers=self.num_workers) if self.num_workers > 1 else None

    def _compute_one(
        self, item: dict[str, Any]
    ) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
        from pyscf import gto
        from pyscf.df import addons

        z_arr = np.asarray(item["z"], dtype=np.int64)
        pos_arr = np.asarray(item["pos"], dtype=np.float64)
        syms = [self.z_to_sym[int(z)] for z in z_arr.tolist()]
        nelec_raw = int(np.sum(z_arr)) - int(item.get("charge", 0))
        sp = int(item.get("spin", 0))
        if (nelec_raw - sp) % 2 != 0:
            sp = nelec_raw % 2
        kw: dict[str, Any] = {
            "atom": list(zip(syms, pos_arr.tolist())),
            "basis": "def2-SVP",
            "charge": int(item.get("charge", 0)),
            "spin": sp,
            "unit": "Angstrom",
            "verbose": 0,
        }
        if any(int(z) > 36 for z in z_arr.tolist()):
            kw["ecp"] = "def2-SVP"
        mol = gto.M(**kw)
        aux = addons.make_auxmol(mol, auxbasis=self.auxbasis)
        j2c = np.asarray(aux.intor("int2c2e"), dtype=np.float64)
        j2c = 0.5 * (j2c + j2c.T)
        raw_blks = extract_neighbor_pair_blocks_from_j2c(
            j2c,
            z_arr,
            pos_arr,
            self.z_naux_map,
            pair_cutoff_ang=self.pair_cutoff_ang,
            store_dtype=self.store_dtype,
        )
        return group_neighbor_pair_blocks_by_element(raw_blks, z_arr)

    def get_batch_pair_blocks(
        self, items: list[dict[str, Any]]
    ) -> list[dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        missing_pos: list[int] = []
        results: list[dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] | None] = [None] * len(items)
        for idx, it in enumerate(items):
            sid = str(it["sample_id"])
            cached = self._cache.get(sid)
            if cached is not None:
                results[idx] = cached
                self.cache_hits += 1
            else:
                missing_pos.append(idx)
                self.cache_misses += 1

        if missing_pos:
            miss_items = [items[i] for i in missing_pos]
            if self._executor is not None and len(miss_items) > 1:
                computed = list(self._executor.map(self._compute_one, miss_items))
            else:
                computed = [self._compute_one(it) for it in miss_items]

            for pos_i, grp_dict in zip(missing_pos, computed):
                results[pos_i] = grp_dict
                sid = str(items[pos_i]["sample_id"])
                nbytes = sum(int(i_a.nbytes + j_a.nbytes + m_a.nbytes) for i_a, j_a, m_a in grp_dict.values())
                if sid not in self._cache and (self._cache_bytes + nbytes) <= self.max_cache_bytes:
                    self._cache[sid] = grp_dict
                    self._cache_bytes += nbytes

        return [r if r is not None else {} for r in results]

    def cache_stats(self) -> dict[str, Any]:
        tot = self.cache_hits + self.cache_misses
        return {
            "entries": len(self._cache),
            "cache_gb": self._cache_bytes / float(1024**3),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": float(self.cache_hits / max(1, tot)),
        }


def compute_exact_mol_j2c_coulomb_error_kcal(
    z_arr: np.ndarray,
    pos_arr: np.ndarray,
    diff_c: np.ndarray,
    z_to_sym: dict[int, str],
    charge: int = 0,
    spin: int = 0,
    auxbasis: str = "def2-universal-jfit",
) -> float:
    """Compute exact full molecular PySCF int2c2e Coulomb energy error 0.5 * dc^T J2c dc (kcal/mol)."""
    from pyscf import gto
    from pyscf.df import addons

    z_list = [int(z) for z in np.asarray(z_arr).tolist()]
    syms = [z_to_sym[z] for z in z_list]
    nelec_raw = sum(z_list) - int(charge)
    sp = int(spin)
    if (nelec_raw - sp) % 2 != 0:
        sp = nelec_raw % 2
    kw: dict[str, Any] = {
        "atom": list(zip(syms, np.asarray(pos_arr, dtype=np.float64).tolist())),
        "basis": "def2-SVP",
        "charge": int(charge),
        "spin": sp,
        "unit": "Angstrom",
        "verbose": 0,
    }
    if any(z > 36 for z in z_list):
        kw["ecp"] = "def2-SVP"
    mol = gto.M(**kw)
    aux = addons.make_auxmol(mol, auxbasis=auxbasis)
    j2c = np.asarray(aux.intor("int2c2e"), dtype=np.float64)
    j2c = 0.5 * (j2c + j2c.T)
    dc = np.asarray(diff_c, dtype=np.float64)
    e_ha = 0.5 * float(dc @ (j2c @ dc))
    return float(max(0.0, e_ha) * HA_TO_KCAL)


def compute_v2_flow_loss(
    net: JFitEquivariantNet,
    backbone_out: dict[str, Any],
    batch: dict[str, Any],
    coulomb_weight: float = 1.0,
    spin_weight: float = 2.0,
    dirad_weight: float = 0.25,
    dirad_pos_weight: float = 4.0,
    amp_weight: float = 0.25,
    noise_std: float = 0.06,
    generator: torch.Generator | None = None,
    decouple_spin_flow: bool = False,
    ms0_flow_weight: float = 2.0,
    spos_flow_weight: float = 1.0,
    isolate_dirad_ms0: bool = False,
    atomic_j2c: dict[int, torch.Tensor] | None = None,
    z_naux_map: dict[int, int] | None = None,
    pair_blocks: list[list[tuple[int, int, torch.Tensor]] | None] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """V2/V3/V3.1 training loss: Coulomb metric for c_tot + masked/isolated Dirad BCE + Z_2-OT spin flow.

    When `decouple_spin_flow=True` (V3):
      L_spin = ms0_flow_weight * L_Z2-OT(M_S=0) + spos_flow_weight * L_flow(S>0),
    preventing explicit S>0 radicals from diluting M_S=0 symmetry-breaking gradients.
    When `isolate_dirad_ms0=True` (V3):
      dirad_head BCE only backpropagates through verified spin == 0 samples (respecting batch['dirad_mask']).
    When `pair_blocks` is provided (V3.1):
      bonded neighbor pairs R_AB < 4.0 A use exact two-center int2c2e blocks J_AB, with diagonal-free
      LR monopole Coulomb for R_AB >= 4.0 A.
    """
    n_mols = len(backbone_out["c_tot"])
    l_list = batch.get("j2c_L")
    nat_list = batch.get("natoms")
    device = backbone_out["s"].device
    dtype = backbone_out["s"].dtype

    tot_losses = []
    e_kcal_list: list[float] = []
    spin_cpu = batch["spin"].detach().cpu().tolist()
    dirad_cpu = batch["is_diradical"].detach().cpu().tolist()
    open_idxs: list[int] = [
        b for b in range(n_mols) if (int(spin_cpu[b]) != 0) or (float(dirad_cpu[b]) > 0.5)
    ]

    use_vec_atomic = (
        float(coulomb_weight) > 0.0
        and atomic_j2c is not None
        and z_naux_map is not None
        and (l_list is None or all(lb is None for lb in l_list))
    )
    atomic_plan = None
    if use_vec_atomic:
        atomic_plan = _prepare_atomic_coulomb_plan(
            batch["z_atoms"],
            batch["pos"],
            backbone_out["mol_atom_indices"],
            backbone_out["q_int_mols"],
            atomic_j2c,
            z_naux_map,
            pair_blocks=pair_blocks,
        )
        diffs_tot = [backbone_out["c_tot"][b] - batch["c_tot"][b] for b in range(n_mols)]
        e_quad_tot = _eval_atomic_coulomb_plan(atomic_plan, torch.cat(diffs_tot, dim=0))
        mse_tot = torch.stack([torch.mean(d * d) for d in diffs_tot])
        loss_tot = (e_quad_tot / atomic_plan["nat_t"] + 1e-3 * mse_tot).mean()
        e_kcal_list = (0.5 * e_quad_tot.detach() * HA_TO_KCAL).cpu().tolist()
    else:
        for b in range(n_mols):
            ct_p = backbone_out["c_tot"][b]
            ct_g = batch["c_tot"][b]
            l_b = None if l_list is None else l_list[b]
            pb_b = None if pair_blocks is None else pair_blocks[b]
            idx_b = backbone_out["mol_atom_indices"][b]
            nat_b = len(idx_b) if nat_list is None else int(nat_list[b])
            if float(coulomb_weight) > 0.0 and (l_b is not None or atomic_j2c is not None):
                ltot_b, ek_b = _coulomb_metric_loss(
                    ct_p - ct_g,
                    l_b,
                    nat_b,
                    mse_reg=1e-3,
                    atomic_j2c=atomic_j2c,
                    z_mol=batch["z_atoms"][idx_b],
                    pos_mol=batch["pos"][idx_b],
                    q_int_mol=backbone_out["q_int_mols"][b],
                    z_naux_map=z_naux_map,
                    pair_blocks_mol=pb_b,
                )
                e_kcal_list.append(ek_b)
            else:
                ltot_b = F.mse_loss(ct_p, ct_g)
            tot_losses.append(ltot_b)
        loss_tot = torch.stack(tot_losses).mean()
    pw = backbone_out["dirad_logits"].new_tensor(float(dirad_pos_weight))
    raw_dmask = batch.get("dirad_mask")
    if isolate_dirad_ms0 or raw_dmask is not None:
        dmask = (
            raw_dmask.to(device=device, dtype=torch.bool)
            if raw_dmask is not None
            else torch.ones((n_mols,), device=device, dtype=torch.bool)
        )
        if isolate_dirad_ms0:
            dmask = dmask & (batch["spin"] == 0)
        if bool(dmask.any()):
            loss_dirad = F.binary_cross_entropy_with_logits(
                backbone_out["dirad_logits"][dmask], batch["is_diradical"][dmask].to(dtype), pos_weight=pw
            )
        else:
            loss_dirad = loss_tot.new_zeros(())
    else:
        loss_dirad = F.binary_cross_entropy_with_logits(
            backbone_out["dirad_logits"], batch["is_diradical"].to(dtype), pos_weight=pw
        )

    loss_spin_ms0 = loss_tot.new_zeros(())
    loss_spin_spos = loss_tot.new_zeros(())
    n_open_ms0 = 0
    n_open_spos = 0
    if open_idxs:
        t_mol = torch.rand((n_mols,), generator=generator, device=device, dtype=dtype) * 0.95
        c_t_list: list[torch.Tensor] = []
        cs_tgts: dict[int, torch.Tensor] = {}
        open_set = set(open_idxs)
        for b in range(n_mols):
            q_int = backbone_out["q_int_mols"][b]
            qn2 = torch.dot(q_int, q_int).clamp(min=1e-12)
            qs_tgt = batch["q_spin_target"][b].to(dtype=dtype)
            if b not in open_set:
                c_t_list.append((qs_tgt / qn2) * q_int)
                continue
            eps = net.sample_conserved_prior(q_int, qs_tgt, noise_std=noise_std, generator=generator)
            cs_g = batch["c_spin"][b]
            l_b = None if l_list is None else l_list[b]
            if int(spin_cpu[b]) == 0:
                # Z_2-OT pairing in Coulomb metric (or Euclidean fallback)
                if float(coulomb_weight) > 0.0 and l_b is not None:
                    u_eps = torch.mv(l_b.t(), eps)
                    u_gt = torch.mv(l_b.t(), cs_g)
                    dot_t = torch.dot(u_eps, u_gt)
                else:
                    dot_t = torch.dot(eps, cs_g)
                sign_t = torch.where(dot_t >= 0.0, cs_g.new_tensor(1.0), cs_g.new_tensor(-1.0))
                cs_tgt = sign_t * cs_g
            else:
                cs_tgt = cs_g
            cs_tgts[b] = cs_tgt
            tb = t_mol[b]
            c_t = (1.0 - tb) * eps + tb * cs_tgt
            c_t = c_t + ((qs_tgt - torch.dot(q_int, c_t)) / qn2) * q_int
            c_t_list.append(c_t)

        cs_hats = net.forward_spin_flow(backbone_out, c_t_list, t_mol, q_spin_target=batch["q_spin_target"])
        ms0_terms: list[torch.Tensor] = []
        spos_terms: list[torch.Tensor] = []
        all_terms: list[torch.Tensor] = []
        if atomic_plan is not None:
            zeros_mols = [torch.zeros_like(cs_hats[b]) for b in range(n_mols)]
            hat_full = [cs_hats[b] if b in open_set else zeros_mols[b] for b in range(n_mols)]
            tgt_full = [cs_tgts[b] if b in open_set else zeros_mols[b] for b in range(n_mols)]
            diff_full = [hat_full[b] - tgt_full[b] for b in range(n_mols)]
            e_diff_all = _eval_atomic_coulomb_plan(atomic_plan, torch.cat(diff_full, dim=0))
            eh_all = _eval_atomic_coulomb_plan(atomic_plan, torch.cat(hat_full, dim=0))
            et_all = _eval_atomic_coulomb_plan(atomic_plan, torch.cat(tgt_full, dim=0))
            nat_t = atomic_plan["nat_t"]
            for b in open_idxs:
                d_b = diff_full[b]
                l_vec = (e_diff_all[b] / nat_t[b]) + 0.05 * torch.mean(d_b * d_b)
                l_amp = ((torch.sqrt(eh_all[b].clamp(min=1e-12)) - torch.sqrt(et_all[b].clamp(min=1e-12))) ** 2) / nat_t[b]
                term = l_vec + float(amp_weight) * l_amp
                all_terms.append(term)
                if int(spin_cpu[b]) == 0:
                    ms0_terms.append(term)
                else:
                    spos_terms.append(term)
        else:
            for b in open_idxs:
                cs_hat = cs_hats[b]
                cs_tgt = cs_tgts[b]
                l_b = None if l_list is None else l_list[b]
                idx_b = backbone_out["mol_atom_indices"][b]
                nat_b = len(idx_b) if nat_list is None else int(nat_list[b])
                if float(coulomb_weight) > 0.0 and l_b is not None:
                    u_diff = torch.mv(l_b.t(), cs_hat - cs_tgt)
                    l_vec = (torch.dot(u_diff, u_diff) / float(max(1, nat_b))) + 0.05 * F.mse_loss(cs_hat, cs_tgt)
                    n_hat = torch.sqrt(torch.dot(torch.mv(l_b.t(), cs_hat), torch.mv(l_b.t(), cs_hat)) + 1e-12)
                    n_tgt = torch.sqrt(torch.dot(torch.mv(l_b.t(), cs_tgt), torch.mv(l_b.t(), cs_tgt)) + 1e-12)
                    l_amp = ((n_hat - n_tgt) ** 2) / float(max(1, nat_b))
                    term = l_vec + float(amp_weight) * l_amp
                elif float(coulomb_weight) > 0.0 and atomic_j2c is not None and z_naux_map is not None:
                    z_b = batch["z_atoms"][idx_b]
                    p_b = batch["pos"][idx_b]
                    q_b = backbone_out["q_int_mols"][b]
                    l_vec, _ = _coulomb_metric_loss(
                        cs_hat - cs_tgt, None, nat_b, mse_reg=0.05,
                        atomic_j2c=atomic_j2c, z_mol=z_b, pos_mol=p_b, q_int_mol=q_b, z_naux_map=z_naux_map,
                    )
                    eh, _ = _coulomb_metric_loss(
                        cs_hat, None, 1, mse_reg=0.0,
                        atomic_j2c=atomic_j2c, z_mol=z_b, pos_mol=p_b, q_int_mol=q_b, z_naux_map=z_naux_map,
                    )
                    et, _ = _coulomb_metric_loss(
                        cs_tgt, None, 1, mse_reg=0.0,
                        atomic_j2c=atomic_j2c, z_mol=z_b, pos_mol=p_b, q_int_mol=q_b, z_naux_map=z_naux_map,
                    )
                    l_amp = ((torch.sqrt(eh.clamp(min=1e-12)) - torch.sqrt(et.clamp(min=1e-12))) ** 2) / float(max(1, nat_b))
                    term = l_vec + float(amp_weight) * l_amp
                else:
                    l_vec = F.mse_loss(cs_hat, cs_tgt)
                    n_hat = torch.sqrt(torch.sum(cs_hat * cs_hat) + 1e-12)
                    n_tgt = torch.sqrt(torch.sum(cs_tgt * cs_tgt) + 1e-12)
                    term = l_vec + float(amp_weight) * ((n_hat - n_tgt) ** 2)
                all_terms.append(term)
                if int(spin_cpu[b]) == 0:
                    ms0_terms.append(term)
                else:
                    spos_terms.append(term)
        n_open_ms0 = len(ms0_terms)
        n_open_spos = len(spos_terms)
        if ms0_terms:
            loss_spin_ms0 = torch.stack(ms0_terms).mean()
        if spos_terms:
            loss_spin_spos = torch.stack(spos_terms).mean()
        if decouple_spin_flow:
            loss_spin = float(ms0_flow_weight) * loss_spin_ms0 + float(spos_flow_weight) * loss_spin_spos
        else:
            loss_spin = torch.stack(all_terms).mean()
    else:
        loss_spin = loss_tot.new_zeros(())

    total = loss_tot + float(spin_weight) * loss_spin + float(dirad_weight) * loss_dirad
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_tot": float(loss_tot.detach().cpu()),
        "loss_spin": float(loss_spin.detach().cpu()),
        "loss_spin_ms0": float(loss_spin_ms0.detach().cpu()),
        "loss_spin_spos": float(loss_spin_spos.detach().cpu()),
        "loss_dirad": float(loss_dirad.detach().cpu()),
        "coulomb_kcal_mean": float(np.mean(e_kcal_list)) if e_kcal_list else 0.0,
        "n_open": len(open_idxs),
        "n_open_ms0": n_open_ms0,
        "n_open_spos": n_open_spos,
    }
    return total, stats


class JFitCoeffDataset:
    """In-memory dataset aligning local shard .npz coefficient labels, R/P geometries, and J_aux Cholesky L."""

    def __init__(
        self,
        coeff_dirs: list[str | Path],
        endpoints_npz: str | Path | list[str | Path] | None = None,
        allowed_sample_ids: set[str] | None = None,
        limit: int | None = None,
        schema_path: str | Path | None = None,
        j2c_npz: str | Path | None = None,
        load_rp: bool = True,
        auto_source_level: bool = False,
    ) -> None:
        sym_to_z = {sym: int(meta["Z"]) for sym, meta in load_jfit_schema(schema_path)["elements"].items()}

        geom_map: dict[str, dict[str, Any]] = {}
        pos_all_map: dict[str, np.ndarray] = {}
        npz_paths: list[Path] = []
        if endpoints_npz is not None:
            if isinstance(endpoints_npz, (list, tuple)):
                npz_paths.extend(Path(p) for p in endpoints_npz if p)
            else:
                npz_paths.append(Path(endpoints_npz))
        for cdir in coeff_dirs:
            gp = Path(cdir) / "geoms.npz"
            if gp.exists() and gp not in npz_paths:
                npz_paths.append(gp)

        for npz_p in npz_paths:
            if not npz_p.exists():
                continue
            with np.load(npz_p, allow_pickle=False) as z:
                sids_str = z["sample_id"]
                offs = z["atom_offset"]
                syms_all = z["symbols"]
                coords_all = z["coords"]
                charges = z["charge"]
                spins = z["spin"]
                for r in range(len(sids_str)):
                    sid_k = str(sids_str[r])
                    i0, i1 = int(offs[r]), int(offs[r + 1])
                    pos_arr = np.asarray(coords_all[i0:i1], dtype=np.float32)
                    if load_rp and (sid_k.endswith("_R") or sid_k.endswith("_P")):
                        pos_all_map[sid_k] = pos_arr
                    if allowed_sample_ids is not None and sid_k not in allowed_sample_ids:
                        continue
                    syms_mol = syms_all[i0:i1]
                    if any(str(s) not in sym_to_z for s in syms_mol):
                        continue
                    z_arr = np.array([sym_to_z[str(s)] for s in syms_mol], dtype=np.int64)
                    geom_map[sid_k] = {
                        "sample_id": sid_k,
                        "z": z_arr,
                        "pos": pos_arr,
                        "charge": int(charges[r]),
                        "spin": int(spins[r]),
                        "formula": hill_formula_from_symbols(syms_mol),
                    }

        j2c_map: dict[str, np.ndarray] = {}
        if j2c_npz is not None and Path(j2c_npz).exists():
            with np.load(j2c_npz, allow_pickle=False) as jz:
                for k in jz.files:
                    j2c_map[k] = np.asarray(jz[k], dtype=np.float32)

        self.samples: list[dict[str, Any]] = []
        seen_global: set[str] = set()
        for cdir in coeff_dirs:
            cpath = Path(cdir)
            rec_file = cpath / "records.jsonl"
            if not rec_file.exists():
                continue
            shard_cache: dict[int, dict[str, np.ndarray]] = {}
            for sp_file in sorted(cpath.glob("shard_*.npz")):
                sid_num = int(sp_file.stem.split("_")[1])
                with np.load(sp_file, allow_pickle=False) as sz:
                    shard_cache[sid_num] = {k: np.asarray(sz[k], dtype=np.float32) for k in sz.files}

            with open(rec_file, "r", encoding="utf-8") as f:
                seen_recs: dict[str, dict[str, Any]] = {}
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if r.get("error") or not r.get("converged"):
                        continue
                    seen_recs[r["sample_id"]] = r

            for sample_id, r in seen_recs.items():
                if sample_id in seen_global or sample_id not in geom_map:
                    continue
                sh_id = int(r["shard_id"])
                sh = shard_cache.get(sh_id)
                if sh is None or f"{sample_id}::c_tot" not in sh:
                    continue
                seen_global.add(sample_id)
                g = geom_map[sample_id]
                ct = sh[f"{sample_id}::c_tot"]
                cs = sh.get(f"{sample_id}::c_spin", np.zeros_like(ct))

                pos_r = pos_p = None
                has_rp = False
                if load_rp and sample_id.endswith("_TS"):
                    pref = sample_id[:-3]
                    pr = pos_all_map.get(f"{pref}_R")
                    pp = pos_all_map.get(f"{pref}_P")
                    if pr is not None and pp is not None and pr.shape == g["pos"].shape and pp.shape == g["pos"].shape:
                        pos_r = pr
                        pos_p = pp
                        has_rp = True

                j2c_l = j2c_map.get(f"{sample_id}::L")
                src_lvl = (
                    infer_source_level_from_sample_id(sample_id, r)
                    if auto_source_level
                    else float(r.get("source_level", 0.0))
                )
                self.samples.append(
                    {
                        "sample_id": sample_id,
                        "formula": g["formula"],
                        "z": g["z"],
                        "pos": g["pos"],
                        "pos_r": pos_r,
                        "pos_p": pos_p,
                        "has_rp": has_rp,
                        "j2c_L": j2c_l,
                        "charge": int(g["charge"]),
                        "spin": int(g["spin"]),
                        "q_tot_target": float(r.get("q_tot_target", -g["charge"])),
                        "q_spin_target": float(r.get("q_spin_target", g["spin"])),
                        "is_diradical": bool(r.get("is_diradical", False)),
                        "dirad_verified": bool(r.get("dirad_verified", True)),
                        "source_level": src_lvl,
                        "c_tot": ct,
                        "c_spin": cs,
                    }
                )
                if limit is not None and len(self.samples) >= limit:
                    return

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_jfit_batch(items: list[dict[str, Any]], device: torch.device | str = "cpu") -> dict[str, Any]:
    z_list, pos_list, pos_r_list, pos_p_list, b_list = [], [], [], [], []
    ct_list, cs_list, j2c_list = [], [], []
    chrg, spn, qt, qs, dirad, dmask, sids, forms, has_rp_list, nats, src_lvls = (
        [], [], [], [], [], [], [], [], [], [], []
    )
    any_rp = any(bool(it.get("has_rp", False)) for it in items)
    any_j2c = any(it.get("j2c_L") is not None for it in items)

    ct_np_list: list[np.ndarray] = []
    cs_np_list: list[np.ndarray] = []
    ct_sizes: list[int] = []
    for b_i, it in enumerate(items):
        z_t = torch.as_tensor(it["z"], dtype=torch.long)
        pos_t = torch.as_tensor(it["pos"], dtype=torch.float32)
        z_list.append(z_t)
        pos_list.append(pos_t)
        nats.append(int(len(z_t)))
        if any_rp:
            hrp = bool(it.get("has_rp", False))
            has_rp_list.append(1.0 if hrp else 0.0)
            pos_r_list.append(torch.as_tensor(it["pos_r"], dtype=torch.float32) if hrp else pos_t)
            pos_p_list.append(torch.as_tensor(it["pos_p"], dtype=torch.float32) if hrp else pos_t)
        b_list.append(torch.full((len(z_t),), b_i, dtype=torch.long))
        chrg.append(it["charge"])
        spn.append(it["spin"])
        qt.append(it["q_tot_target"])
        qs.append(it["q_spin_target"])
        dirad.append(int(it["is_diradical"]))
        dmask.append(bool(it.get("dirad_verified", True)))
        src_lvls.append(float(it.get("source_level", 0.0)))
        ct_arr = np.asarray(it["c_tot"], dtype=np.float32)
        cs_arr = np.asarray(it["c_spin"], dtype=np.float32)
        ct_np_list.append(ct_arr)
        cs_np_list.append(cs_arr)
        ct_sizes.append(int(ct_arr.size))
        if any_j2c:
            l_arr = it.get("j2c_L")
            j2c_list.append(None if l_arr is None else torch.as_tensor(l_arr, dtype=torch.float32, device=device))
        sids.append(it["sample_id"])
        forms.append(it.get("formula", ""))

    if ct_np_list:
        ct_cat = torch.from_numpy(np.concatenate(ct_np_list, axis=0)).to(device=device, non_blocking=True)
        cs_cat = torch.from_numpy(np.concatenate(cs_np_list, axis=0)).to(device=device, non_blocking=True)
        ct_list = list(torch.split(ct_cat, ct_sizes, dim=0))
        cs_list = list(torch.split(cs_cat, ct_sizes, dim=0))

    out: dict[str, Any] = {
        "sample_ids": sids,
        "formulas": forms,
        "natoms": nats,
        "z_atoms": torch.cat(z_list, dim=0).to(device),
        "pos": torch.cat(pos_list, dim=0).to(device),
        "batch_idx": torch.cat(b_list, dim=0).to(device),
        "charge": torch.tensor(chrg, dtype=torch.float32, device=device),
        "spin": torch.tensor(spn, dtype=torch.long, device=device),
        "q_tot_target": torch.tensor(qt, dtype=torch.float32, device=device),
        "q_spin_target": torch.tensor(qs, dtype=torch.float32, device=device),
        "is_diradical": torch.tensor(dirad, dtype=torch.float32, device=device),
        "dirad_mask": torch.tensor(dmask, dtype=torch.bool, device=device),
        "source_level": torch.tensor(src_lvls, dtype=torch.float32, device=device),
        "c_tot": ct_list,
        "c_spin": cs_list,
    }
    if any_rp:
        out["pos_r"] = torch.cat(pos_r_list, dim=0).to(device)
        out["pos_p"] = torch.cat(pos_p_list, dim=0).to(device)
        out["has_rp"] = torch.tensor(has_rp_list, dtype=torch.float32, device=device)
    else:
        out["pos_r"] = None
        out["pos_p"] = None
        out["has_rp"] = None
    out["j2c_L"] = j2c_list if any_j2c else None
    return out
