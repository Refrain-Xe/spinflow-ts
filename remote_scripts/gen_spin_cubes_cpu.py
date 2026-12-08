#!/usr/bin/env python3
"""Generate converged BS-UKS spin-density .cube files for aniBB_023_5264 and Hc_1_BS_TS1 (CPU PySCF)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from pyscf.tools import cubegen


def hl_mix(mo_coeff: np.ndarray, mo_occ: np.ndarray, angle_deg: float = 45.0) -> np.ndarray:
    n_occ = int(np.sum(mo_occ > 1.0))
    c_a = mo_coeff.copy()
    c_b = mo_coeff.copy()
    th = np.deg2rad(angle_deg)
    h = mo_coeff[:, n_occ - 1]
    l = mo_coeff[:, n_occ]
    c_a[:, n_occ - 1] = np.cos(th) * h + np.sin(th) * l
    c_b[:, n_occ - 1] = np.cos(th) * h - np.sin(th) * l
    return np.stack([c_a[:, :n_occ] @ c_a[:, :n_occ].T, c_b[:, :n_occ] @ c_b[:, :n_occ].T], axis=0)


def run_cube(name: str, item: dict, out_dir: Path, nx: int = 80) -> None:
    syms = item["symbols"]
    coords = np.asarray(item["coords"], dtype=float)
    chg = int(item["charge"])
    mol = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-SVP", charge=chg, spin=0, unit="Angstrom", verbose=0)

    mf_r = dft.RKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
    mf_r.grids.level = 2
    mf_r.conv_tol = 1e-7
    mf_r.max_cycle = 80
    mf_r.kernel()

    dm0 = hl_mix(mf_r.mo_coeff, mf_r.mo_occ, 45.0)
    mf_u = dft.UKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
    mf_u.grids = mf_r.grids
    mf_u.with_df = mf_r.with_df
    mf_u.conv_tol = 1e-7
    mf_u.max_cycle = 100
    mf_u.level_shift = 0.15
    mf_u.damp = 0.25
    eu = mf_u.kernel(dm0)
    s2 = float(mf_u.spin_square()[0])
    if s2 < 0.05:
        _, mo_new = mf_r.stability(external=True)
        mf_r_st = dft.RKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
        # Try high-spin M_S=1 triplet seed as BS initial guess
        mol_t = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-SVP", charge=chg, spin=2, unit="Angstrom", verbose=0)
        mf_t = dft.UKS(mol_t, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
        mf_t.grids.level = 2
        mf_t.conv_tol = 1e-5
        mf_t.max_cycle = 40
        mf_t.kernel()
        dm_t = mf_t.make_rdm1()
        # Flip one Cu fragment if Cu2 present
        cu_idxs = [i for i, s in enumerate(syms) if s == "Cu"]
        if len(cu_idxs) == 2:
            aos = mol.aoslice_by_atom()
            s0, s1 = aos[cu_idxs[1], 2], aos[cu_idxs[1], 3]
            dma, dmb = dm_t[0].copy(), dm_t[1].copy()
            dma[s0:s1, s0:s1], dmb[s0:s1, s0:s1] = dmb[s0:s1, s0:s1].copy(), dma[s0:s1, s0:s1].copy()
            dm0 = np.stack([dma, dmb], axis=0)
            eu = mf_u.kernel(dm0)
            s2 = float(mf_u.spin_square()[0])

    print(f"[{name}] conv={mf_u.converged} E={eu:.6f} <S^2>={s2:.4f}", flush=True)
    dm = mf_u.make_rdm1()
    spin_dm = dm[0] - dm[1]

    xyz_p = out_dir / f"{name}.xyz"
    lines = [str(len(syms)), f"{name} charge={chg} S2={s2:.4f}"]
    for s, (x, y, z) in zip(syms, coords):
        lines.append(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}")
    xyz_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cubegen.density(mol, str(out_dir / f"{name}_spin.cube"), spin_dm, nx=nx, ny=nx, nz=nx)


def main() -> None:
    base = Path("/tmp/ncs_b8_b9_4060")
    data = json.loads((base / "cube_inputs.json").read_text())
    out = base / "cubes"
    out.mkdir(parents=True, exist_ok=True)
    run_cube("aniBB_023_5264", data["aniBB_023_5264"], out, nx=72)
    run_cube("Hc_1_BS_TS1", data["Hc_1_BS_TS1"], out, nx=72)
    print("CUBES_DONE")


if __name__ == "__main__":
    main()
