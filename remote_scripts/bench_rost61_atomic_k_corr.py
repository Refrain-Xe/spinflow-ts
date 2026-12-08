#!/usr/bin/env python
"""Phase 4 Ablation: Test atomic_k_corr=False vs True on 3d transition-metal complexes
ROST61_m72 (60 atoms Ti) and ROST61_m53 (67 atoms Cu) with wB97X-D / def2-SVP."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np
from pyscf import dft, gto

sys.path.insert(0, "/content/work/src")
from dft_scf_flow.aux_projector import build_auxmol
from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
from dft_scf_flow.io_datasets import load_rost61_3d
from dft_scf_flow.sad_cache import ElementSADCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gpu_mainline_b_dataset import (
    AUXBASIS,
    BASIS,
    DF_AUXBASIS,
    GRID_LEVEL,
    HA_TO_KCAL,
    XC,
    _build_mol,
    _cleanup_gpu,
    _converge_gpu_scf_cascade,
    _gpu_dm_to_aux_coeffs,
    _hybrid_stability_check,
    _new_gpu_mf,
)

TARGETS = ["ROST61_m72", "ROST61_m53"]


def main() -> None:
    ap = argparse.ArgumentParser(description="ROST61 atomic_k_corr ablation")
    ap.add_argument("--rost61-dir", default="work/data/ROST61/rost61")
    ap.add_argument("--out", default="work/out/rost61_atomic_k_corr_ablation.jsonl")
    args = ap.parse_args()

    smap = {s.sample_id: s for s in load_rost61_3d(args.rost61_dir, limit=200)}
    sad = ElementSADCache(method="atom")
    rows: list[dict[str, Any]] = []

    for sid in TARGETS:
        sp = smap[sid]
        mol = _build_mol(sp.symbols, sp.coords_ts, BASIS, sp.charge, sp.spin)
        auxmol = build_auxmol(mol, auxbasis=AUXBASIS)
        base = _converge_gpu_scf_cascade(mol, is_uks=True, max_cycle=100)
        st = _hybrid_stability_check(mol, base["mf"], is_uks=True, max_rotations=2)
        mf_gt = st["mf"]
        e_gt = float(mf_gt.e_tot)
        s2_gt = float(mf_gt.spin_square()[0])
        dm_gt_cp = cp.asarray(mf_gt.make_rdm1(), dtype=cp.float64)

        dm_sad_cp = cp.asarray(sad.get_dm_sad(mol), dtype=cp.float64)
        s_ao_cp = cp.asarray(mol.intor("int1e_ovlp"), dtype=cp.float64)
        from gpu4pyscf.df import int3c2e_bdiv
        from gpu4pyscf.dft import numint as gpuni

        opt3c = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()
        proj = _gpu_dm_to_aux_coeffs(mol, auxmol, dm_gt_cp, dm_sad_cp, s_ao_cp, opt3c=opt3c)

        opt_mol = gpuni._GDFTOpt.from_mol(mol)
        opt_aux = gpuni._GDFTOpt.from_mol(auxmol)
        coarse_grids = build_gpu_coarse_grids(mol, grid_level=1)

        mf_work = _new_gpu_mf(mol, XC, is_uks=True, grid_level=GRID_LEVEL, max_cycle=100, with_df=mf_gt.with_df)
        dm_minao_cp = cp.asarray(mf_work.init_guess_by_minao(mol), dtype=cp.float64)
        if dm_minao_cp.ndim == 2:
            dm_minao_cp = cp.stack([0.5 * dm_minao_cp, 0.5 * dm_minao_cp], axis=0)
        minao_e0_kcal = float((float(mf_work.energy_tot(dm=dm_minao_cp)) - e_gt) * HA_TO_KCAL)

        for ak_flag in (False, True):
            rec = gpu_reconstruct_rsh_dm0(
                mol,
                auxmol,
                proj["c_tot_cp"],
                c_spin=proj["c_spin_cp"],
                dm_proj=None,
                mf_gpu=mf_work,
                xc=XC,
                sl_xc="PBE",
                k_from_sl=True,
                dm_sad=dm_sad_cp,
                s_ao=s_ao_cp,
                opt3c=opt3c,
                opt_mol=opt_mol,
                opt_aux=opt_aux,
                coarse_grids=coarse_grids,
                grid_level=1,
                is_uks=True,
                atomic_k_corr=ak_flag,
            )
            dm0_cp = rec["dm0_cp"]
            e0_kcal = float((float(mf_work.energy_tot(dm=dm0_cp)) - e_gt) * HA_TO_KCAL)
            e_scf = float(mf_work.kernel(dm0_cp))
            cp.cuda.Stream.null.synchronize()
            cyc = int(mf_work.cycles)
            s2_fin = float(mf_work.spin_square()[0])
            row = {
                "sample_id": sid,
                "natoms": len(sp.symbols),
                "metals": (sp.meta or {}).get("metals", []),
                "atomic_k_corr": ak_flag,
                "base_diis_cycles": int(base["diis_cycles"]),
                "base_total_cycles": int(base["total_cycles"]),
                "minao_e0_err_kcal": minao_e0_kcal,
                "recon_e0_err_kcal": e0_kcal,
                "recon_cycles": cyc,
                "eric_vs_base_init_2fock": float((cyc + 2) / max(1, int(base["diis_cycles"]))),
                "hit_gs": bool(mf_work.converged and abs(e_scf - e_gt) < 1e-5 and abs(s2_fin - s2_gt) < 0.05),
                "delta_e_fin_kcal": float((e_scf - e_gt) * HA_TO_KCAL),
                "s2_fin": s2_fin,
                "s2_gt": s2_gt,
                "recon_s": float(rec["timings"]["total_s"]),
            }
            rows.append(row)
            print(
                f"{sid} atomic_k_corr={int(ak_flag)}: minao_e0={minao_e0_kcal:+.1f} -> e0={e0_kcal:+.1f} kcal, "
                f"cyc={cyc}/{base['diis_cycles']} (ERIC2F={row['eric_vs_base_init_2fock']:.3f}), "
                f"hit={int(row['hit_gs'])}, recon_s={row['recon_s']:.2f}s",
                flush=True,
            )

        mf_work.with_df.reset()
        mf_gt.with_df.reset()
        _cleanup_gpu()

    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
