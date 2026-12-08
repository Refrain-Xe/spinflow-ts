#!/usr/bin/env python3
"""Fast 16-thread CPU spin-density cube for Hc_1_BS_TS1 (Cu2O2 hemocyanin TS1)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"

import numpy as np
from pyscf import dft, gto, lib
from pyscf.tools import cubegen


def main() -> None:
    lib.num_threads(16)
    inp = json.loads(Path("/tmp/nmi_cpu9950x/scripts/cube_inputs.json").read_text())["Hc_1_BS_TS1"]
    syms = inp["symbols"]
    coords = np.asarray(inp["coords"], dtype=float)
    chg = int(inp["charge"])
    out_dir = Path("/tmp/nmi_cpu9950x/out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # First converge high-spin M_S=1 triplet to seed Cu1(up)-Cu2(down) broken-symmetry M_S=0
    mol_t = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-SVP", charge=chg, spin=2, unit="Angstrom", verbose=0)
    mf_t = dft.UKS(mol_t, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
    mf_t.grids.level = 2
    mf_t.conv_tol = 1e-5
    mf_t.max_cycle = 50
    mf_t.kernel()
    dm_t = mf_t.make_rdm1()

    cu_idxs = [i for i, s in enumerate(syms) if s == "Cu"]
    aos = mol_t.aoslice_by_atom()
    dma, dmb = dm_t[0].copy(), dm_t[1].copy()
    if len(cu_idxs) >= 2:
        s0, s1 = aos[cu_idxs[1], 2], aos[cu_idxs[1], 3]
        dma[s0:s1, :], dmb[s0:s1, :] = dmb[s0:s1, :].copy(), dma[s0:s1, :].copy()
        dma[:, s0:s1], dmb[:, s0:s1] = dmb[:, s0:s1].copy(), dma[:, s0:s1].copy()
    dm0 = np.stack([dma, dmb], axis=0)

    mol = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-SVP", charge=chg, spin=0, unit="Angstrom", verbose=0)
    mf_u = dft.UKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis="def2-universal-jkfit")
    mf_u.grids.level = 2
    mf_u.conv_tol = 1e-7
    mf_u.max_cycle = 100
    mf_u.level_shift = 0.15
    mf_u.damp = 0.2
    eu = float(mf_u.kernel(dm0))
    s2 = float(mf_u.spin_square()[0])
    print(f"[Hc_1_BS_TS1] conv={mf_u.converged} E={eu:.6f} <S^2>={s2:.4f}", flush=True)

    dm = mf_u.make_rdm1()
    spin_dm = dm[0] - dm[1]
    xyz_p = out_dir / "Hc_1_BS_TS1.xyz"
    lines = [str(len(syms)), f"Hc_1_BS_TS1 charge={chg} S2={s2:.4f}"]
    for s, (x, y, z) in zip(syms, coords):
        lines.append(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}")
    xyz_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cubegen.density(mol, str(out_dir / "Hc_1_BS_TS1_spin.cube"), spin_dm, nx=72, ny=72, nz=72)
    print("HC1_CUBE_DONE", flush=True)


if __name__ == "__main__":
    main()
