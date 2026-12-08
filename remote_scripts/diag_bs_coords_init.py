#!/usr/bin/env python
"""CPU diagnosis of T1x_sid7060 and T1x_sid8885 BS retention at Sella perturbed coords_init."""
from __future__ import annotations

import json
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from pyscf import dft, gto

from dft_scf_flow import (
    ElementSADCache,
    build_auxmol,
    dm_to_aux_coeffs,
    lowdin_purify_dm,
    reconstruct_rsh_dm0,
    run_stabilized_scf,
)
from dft_scf_flow.local_frame_wigner import kabsch_rmsd

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUX = "def2-universal-jkfit"


def _make_perturbed_coords(coords_ts: np.ndarray, seed: int, target_rmsd: float = 0.08) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos0 = coords_ts - coords_ts.mean(axis=0, keepdims=True)
    disp = rng.normal(0.0, 1.0, size=coords_ts.shape)
    disp -= disp.mean(axis=0, keepdims=True)
    basis_rot = []
    for axis in np.eye(3):
        b = np.cross(axis, pos0)
        nrm = np.linalg.norm(b)
        if nrm > 1e-12:
            basis_rot.append(b.ravel() / nrm)
    if basis_rot:
        q_rot, _ = np.linalg.qr(np.column_stack(basis_rot))
        d_flat = disp.ravel()
        d_flat = d_flat - q_rot @ (q_rot.T @ d_flat)
        disp = d_flat.reshape(coords_ts.shape)
        disp -= disp.mean(axis=0, keepdims=True)
    cur_rmsd = float(np.sqrt(np.mean(np.sum(disp**2, axis=1))))
    for rmsd_try in (target_rmsd, 0.05):
        cand = coords_ts + (rmsd_try / max(1e-12, cur_rmsd)) * disp
        diff = cand[:, None, :] - cand[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dists, np.inf)
        if float(np.min(dists)) >= 0.65:
            return cand
    return coords_ts + (0.05 / max(1e-12, cur_rmsd)) * disp


def main() -> None:
    npz_path = "data/t1x_test_endpoints.npz"
    sad = ElementSADCache(method="atom")
    with np.load(npz_path, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        offs = z["atom_offset"]
        syms_all = z["symbols"]
        coords_all = z["coords"]

        for target_sid in (7938, 7060, 8885, 8831):
            row_i = [i for i in range(len(sids)) if int(sids[i]) == target_sid and str(roles[i]) == "TS"][0]
            i0, i1 = int(offs[row_i]), int(offs[row_i + 1])
            syms = [str(s) for s in syms_all[i0:i1]]
            c_ts = np.asarray(coords_all[i0:i1], dtype=np.float64)
            c_init = _make_perturbed_coords(c_ts, seed=2026 + target_sid, target_rmsd=0.08)

            mol_ts = gto.M(atom=list(zip(syms, c_ts.tolist())), basis=BASIS, unit="Angstrom", verbose=0)
            mol_init = gto.M(atom=list(zip(syms, c_init.tolist())), basis=BASIS, unit="Angstrom", verbose=0)

            res_ts = run_stabilized_scf(mol_ts, xc=XC, df_auxbasis=DF_AUX, check_rks_to_uks=True, stab_grid_level=1, max_stab_cycles=3)
            res_init = run_stabilized_scf(mol_init, xc=XC, df_auxbasis=DF_AUX, check_rks_to_uks=True, stab_grid_level=1, max_stab_cycles=3)

            # Test rsh_kpbe_g1 at coords_init using GT TS jfit coeffs (matching Sella pilot Step 0!)
            aux_ts = build_auxmol(mol_ts, "def2-universal-jfit")
            aux_init = build_auxmol(mol_init, "def2-universal-jfit")
            pj = dm_to_aux_coeffs(mol_ts, aux_ts, res_ts["dm_final"], dm_sad=sad.get_dm_sad(mol_ts))
            rec = reconstruct_rsh_dm0(
                mol_init, aux_init, pj["c_tot"], c_spin=pj["c_spin"],
                dm_proj=None, k_from_sl=True, sl_xc="PBE", xc=XC,
                dm_sad=sad.get_dm_sad(mol_init), is_uks=True, df_auxbasis=DF_AUX, grid_level=1,
            )
            mf_u = dft.UKS(mol_init, xc=XC).density_fit(auxbasis=DF_AUX)
            mf_u.grids.level = 3
            mf_u.conv_tol = 1e-10
            mf_u.verbose = 0
            e_s0 = float(mf_u.kernel(rec["dm0"]))
            s2_s0 = float(mf_u.spin_square()[0])

            # Test purified dm0 passed into step 0
            dm_p, _, _ = lowdin_purify_dm(rec["dm0"], mol_init.intor("int1e_ovlp"), mol_init.nelec)
            e_sp = float(mf_u.kernel(dm_p))
            s2_sp = float(mf_u.spin_square()[0])

            out = {
                "sid": target_sid,
                "ts_bs": res_ts["switched_to_uks"],
                "ts_s2": round(res_ts["s2_final"], 4),
                "ts_de_mha": round((res_ts["e_final"] - res_ts["e_init"]) * 1000, 3),
                "coords_init_bs": res_init["switched_to_uks"],
                "coords_init_s2": round(res_init["s2_final"], 4),
                "coords_init_de_mha": round((res_init["e_final"] - res_init["e_init"]) * 1000, 3),
                "step0_kpbe_s2": round(s2_s0, 4),
                "step0_purified_s2": round(s2_sp, 4),
            }
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
