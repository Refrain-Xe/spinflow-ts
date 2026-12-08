#!/usr/bin/env python
"""Phase 0.5 All-GPU Fast RSH Reconstruction Benchmark (< 0.2 s target on A100-40G).

Master Spec v2.0 Section 2.1:
  - Compares pure-GPU def2-universal-jfit + grid_level=1 + cached CDERI reconstruction
    times across 5 to 116 atoms (def2-SVP and def2-TZVP) vs Phase 0 etb:1.5 (52-343 s).
  - Verifies GPU-vs-CPU parity on H2O and checks BS diradical spin preservation on GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np
from pyscf import dft, gto

sys.path.insert(0, "/content/work/src")
from dft_scf_flow import ElementSADCache, build_auxmol, dm_to_aux_coeffs, reconstruct_rsh_dm0
from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
from dft_scf_flow.io_datasets import load_rost61_3d, load_trip50_ts

HA_TO_KCAL = 627.509474


def _vram_gb() -> float:
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    return float((total_b - free_b) / (1024**3))


def _load_t1x_ts(npz_path: str, sid_val: int) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        offs = z["atom_offset"]
        syms = z["symbols"]
        coords = z["coords"]
        for i in range(len(sids)):
            if int(sids[i]) == sid_val and str(roles[i]) == "TS":
                i0, i1 = int(offs[i]), int(offs[i + 1])
                return {
                    "sample_id": f"T1x_sid{sid_val}",
                    "symbols": [str(s) for s in syms[i0:i1]],
                    "coords": np.asarray(coords[i0:i1], dtype=np.float64),
                    "charge": 0,
                    "spin": 0,
                }
    raise RuntimeError(f"T1x sid={sid_val} TS not found in {npz_path}")


def _load_mme55_one(mme_dir: str, name: str) -> dict[str, Any]:
    d = Path(mme_dir) / name
    lines = (d / "mol.xyz").read_text(encoding="utf-8").strip().splitlines()
    nat = int(lines[0].strip())
    syms, coords = [], []
    for ln in lines[2 : 2 + nat]:
        p = ln.split()
        syms.append(p[0])
        coords.append([float(p[1]), float(p[2]), float(p[3])])
    chrg = int((d / ".CHRG").read_text().strip()) if (d / ".CHRG").exists() else 0
    uhf = int((d / ".UHF").read_text().strip()) if (d / ".UHF").exists() else 0
    return {
        "sample_id": f"MME55_{name}",
        "symbols": syms,
        "coords": np.asarray(coords, dtype=np.float64),
        "charge": chrg,
        "spin": uhf,
    }


def _cleanup_gpu() -> None:
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def verify_h2o_cpu_gpu_parity(sad: ElementSADCache, xc: str) -> dict[str, Any]:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-SVP", unit="Angstrom", verbose=0)
    mf_cpu = dft.RKS(mol, xc=xc).density_fit(auxbasis="def2-universal-jkfit")
    mf_cpu.grids.level = 3
    mf_cpu.conv_tol = 1e-10
    mf_cpu.verbose = 0
    mf_cpu.kernel()
    dm_gt = np.asarray(mf_cpu.make_rdm1(), dtype=np.float64)

    dm_sad = sad.get_dm_sad(mol)
    aux_j = build_auxmol(mol, auxbasis="def2-universal-jfit")
    pj = dm_to_aux_coeffs(mol, aux_j, dm_gt, dm_sad=dm_sad, metric="coulomb", enforce_conservation=True)

    mf_gpu = dft.RKS(mol, xc=xc).density_fit(auxbasis="def2-universal-jkfit").to_gpu()
    mf_gpu.grids.level = 3
    mf_gpu.conv_tol = 1e-10
    mf_gpu.verbose = 0
    mf_gpu.with_df.build()

    # Exact grid parity using identical coarse grid coordinates and weights
    g_cpu = dft.gen_grid.Grids(mol)
    g_cpu.level = 1
    g_cpu.build()
    g_gpu = types.SimpleNamespace(
        coords=cp.asarray(g_cpu.coords, dtype=cp.float64),
        weights=cp.asarray(g_cpu.weights, dtype=cp.float64),
    )

    rec_cpu = reconstruct_rsh_dm0(
        mol, aux_j, pj["c_tot"], dm_proj=None, k_from_sl=True, sl_xc="PBE", xc=xc, dm_sad=dm_sad,
        is_uks=False, grid_level=1, mf=mf_cpu, coarse_grids=g_cpu,
    )
    rec_gpu = gpu_reconstruct_rsh_dm0(
        mol, aux_j, pj["c_tot"], dm_proj=None, mf_gpu=mf_gpu, xc=xc, sl_xc="PBE", k_from_sl=True,
        dm_sad=dm_sad, coarse_grids=g_gpu, grid_level=1, is_uks=False,
    )
    fock_diff = float(np.max(np.abs(rec_cpu["fock"] - cp.asnumpy(rec_gpu["fock_cp"]))))
    dm0_diff = float(np.max(np.abs(rec_cpu["dm0"] - cp.asnumpy(rec_gpu["dm0_cp"]))))
    # Also check dm_proj=dm_gt
    rec_cpu_gt = reconstruct_rsh_dm0(
        mol, aux_j, pj["c_tot"], dm_proj=dm_gt, k_from_sl=False, sl_xc="PBE", xc=xc, dm_sad=dm_sad,
        is_uks=False, grid_level=1, mf=mf_cpu, coarse_grids=g_cpu,
    )
    rec_gpu_gt = gpu_reconstruct_rsh_dm0(
        mol, aux_j, pj["c_tot"], dm_proj=dm_gt, mf_gpu=mf_gpu, xc=xc, sl_xc="PBE", k_from_sl=False,
        dm_sad=dm_sad, coarse_grids=g_gpu, grid_level=1, is_uks=False,
    )
    gt_fock_diff = float(np.max(np.abs(rec_cpu_gt["fock"] - cp.asnumpy(rec_gpu_gt["fock_cp"]))))
    mf_gpu.with_df.reset()
    del mf_gpu
    _cleanup_gpu()
    if max(fock_diff, dm0_diff, gt_fock_diff) >= 1e-8:
        raise RuntimeError(
            f"H2O CPU/GPU parity exceeded 1e-8: kpbe_fock={fock_diff:.3e}, kpbe_dm0={dm0_diff:.3e}, dgt_fock={gt_fock_diff:.3e}"
        )
    return {
        "kpbe_fock_max_diff": fock_diff,
        "kpbe_dm0_max_diff": dm0_diff,
        "dgt_fock_max_diff": gt_fock_diff,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Phase 0.5 all-GPU fast reconstruction (<0.2s)")
    ap.add_argument("--data-root", default="/content/work/data")
    ap.add_argument("--out", default="/content/work/logs/gpu_phase05_recon_bench.jsonl")
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    args = ap.parse_args()

    from gpu4pyscf.df import int3c2e_bdiv
    from gpu4pyscf.dft import numint as gpuni
    from gpu4pyscf.lib.cupy_helper import tag_array

    sad = ElementSADCache(method="atom")
    parity = verify_h2o_cpu_gpu_parity(sad, args.xc)
    print("PARITY_CHECK:", json.dumps(parity), flush=True)

    root = Path(args.data_root)
    trip_map = {s.sample_id: s for s in load_trip50_ts(str(root / "TRIP50" / "data" / "trip50.extxyz"), limit=200)}
    rost_map = {s.sample_id: s for s in load_rost61_3d(str(root / "ROST61" / "rost61"), limit=200)}

    t1x_npz = str(root / "t1x_test_endpoints.npz")
    mme_dir = str(root / "mme55_sel" / "MME55")

    bench_cases: list[tuple[dict[str, Any], str, bool]] = [
        (_load_t1x_ts(t1x_npz, 4439), "def2-SVP", False),
        (_load_t1x_ts(t1x_npz, 4063), "def2-SVP", False),
        (_load_t1x_ts(t1x_npz, 7938), "def2-SVP", True),
        ({"sample_id": "ROST61_m30", "symbols": rost_map["ROST61_m30"].symbols, "coords": rost_map["ROST61_m30"].coords_ts, "charge": rost_map["ROST61_m30"].charge, "spin": rost_map["ROST61_m30"].spin}, "def2-SVP", True),
        ({"sample_id": "TRIP50_22-TS", "symbols": trip_map["TRIP50_22-TS"].symbols, "coords": trip_map["TRIP50_22-TS"].coords_ts, "charge": trip_map["TRIP50_22-TS"].charge, "spin": trip_map["TRIP50_22-TS"].spin}, "def2-SVP", True),
        ({"sample_id": "ROST61_m28", "symbols": rost_map["ROST61_m28"].symbols, "coords": rost_map["ROST61_m28"].coords_ts, "charge": rost_map["ROST61_m28"].charge, "spin": rost_map["ROST61_m28"].spin}, "def2-SVP", True),
        ({"sample_id": "ROST61_m72", "symbols": rost_map["ROST61_m72"].symbols, "coords": rost_map["ROST61_m72"].coords_ts, "charge": rost_map["ROST61_m72"].charge, "spin": rost_map["ROST61_m72"].spin}, "def2-SVP", True),
        (_load_mme55_one(mme_dir, "CDO_5A"), "def2-SVP", True),
        (_load_mme55_one(mme_dir, "CoNHase_INT1"), "def2-SVP", False),
        ({"sample_id": "TRIP50_22-TS", "symbols": trip_map["TRIP50_22-TS"].symbols, "coords": trip_map["TRIP50_22-TS"].coords_ts, "charge": trip_map["TRIP50_22-TS"].charge, "spin": trip_map["TRIP50_22-TS"].spin}, "def2-TZVP", True),
        ({"sample_id": "ROST61_m28", "symbols": rost_map["ROST61_m28"].symbols, "coords": rost_map["ROST61_m28"].coords_ts, "charge": rost_map["ROST61_m28"].charge, "spin": rost_map["ROST61_m28"].spin}, "def2-TZVP", True),
        ({"sample_id": "ROST61_m72", "symbols": rost_map["ROST61_m72"].symbols, "coords": rost_map["ROST61_m72"].coords_ts, "charge": rost_map["ROST61_m72"].charge, "spin": rost_map["ROST61_m72"].spin}, "def2-TZVP", True),
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    for spec, basis, is_uks in bench_cases:
        mf_base = mf_pbe = mf_kpbe = mf_dgt = None
        opt3c = opt_mol = opt_aux = coarse_grids = None
        row: dict[str, Any] = {
            "sample_id": spec["sample_id"],
            "basis": basis,
            "natoms": len(spec["symbols"]),
            "charge": int(spec["charge"]),
            "spin": int(spec["spin"]),
            "is_uks": bool(is_uks),
            "oom": False,
            "error": None,
        }
        try:
            mol = gto.M(
                atom=list(zip(spec["symbols"], spec["coords"].tolist())),
                basis=basis,
                charge=int(spec["charge"]),
                spin=int(spec["spin"]),
                unit="Angstrom",
                verbose=0,
            )
            aux_jfit = build_auxmol(mol, auxbasis="def2-universal-jfit")
            row["nao"] = int(mol.nao)
            row["naux_jfit"] = int(aux_jfit.nao)

            # 1. Baseline SCF (plus CPU stability flip ONLY for M_S=0 BS diradical T1x_sid7938!)
            mf_base = (dft.UKS(mol, xc=args.xc) if (is_uks and spec["spin"] != 0) else dft.RKS(mol, xc=args.xc)).density_fit(auxbasis="def2-universal-jkfit").to_gpu()
            mf_base.grids.level = 3
            mf_base.conv_tol = 1e-8
            mf_base.max_cycle = 100
            mf_base.verbose = 0
            t0 = time.perf_counter()
            mf_base.kernel()
            cp.cuda.Stream.null.synchronize()
            base_scf_s = time.perf_counter() - t0
            base_cyc = int(mf_base.cycles)
            if not mf_base.converged:
                mf_fb = mf_base.newton()
                mf_fb.conv_tol = 1e-8
                mf_fb.max_cycle = 100
                mf_fb.verbose = 0
                mf_fb.kernel(mf_base.make_rdm1())
                cp.cuda.Stream.null.synchronize()
                if mf_fb.converged:
                    e_gt = float(mf_fb.e_tot)
                    dm_gt_cp = cp.asarray(mf_fb.make_rdm1(), dtype=cp.float64)
                    s2_tmp = float(mf_fb.spin_square()[0]) if (is_uks and spec["spin"] != 0) else 0.0
                else:
                    e_gt = float(mf_base.e_tot)
                    dm_gt_cp = cp.asarray(mf_base.make_rdm1(), dtype=cp.float64)
                    s2_tmp = float(mf_base.spin_square()[0]) if (is_uks and spec["spin"] != 0) else 0.0
                del mf_fb
            else:
                e_gt = float(mf_base.e_tot)
                dm_gt_cp = cp.asarray(mf_base.make_rdm1(), dtype=cp.float64)
                s2_tmp = None

            if is_uks and spec["spin"] == 0:
                # Hybrid CPU stability check on small BS diradical to get true UKS BS reference density
                mf_cpu_ref = mf_base.to_cpu()
                _, mo_e, _, stable_e = mf_cpu_ref.stability(internal=True, external=True, return_status=True, nroots=1, tol=1e-3)
                if not stable_e:
                    mf_uks_cpu = mf_cpu_ref.to_uks()
                    dm_rot = mf_uks_cpu.make_rdm1(mo_e, (mf_cpu_ref.mo_occ * 0.5, mf_cpu_ref.mo_occ * 0.5))
                    mf_uks_gpu = dft.UKS(mol, xc=args.xc).density_fit(auxbasis="def2-universal-jkfit").to_gpu()
                    mf_uks_gpu.grids.level = 3
                    mf_uks_gpu.conv_tol = 1e-8
                    mf_uks_gpu.verbose = 0
                    mf_uks_gpu.kernel(cp.asarray(dm_rot, dtype=cp.float64))
                    e_gt = float(mf_uks_gpu.e_tot)
                    dm_gt_cp = cp.asarray(mf_uks_gpu.make_rdm1(), dtype=cp.float64)
                    s2_gt = float(mf_uks_gpu.spin_square()[0])
                    mf_uks_gpu.with_df.reset()
                    del mf_uks_gpu
                else:
                    s2_gt = 0.0
            else:
                s2_gt = s2_tmp if s2_tmp is not None else (float(mf_base.spin_square()[0]) if is_uks else 0.0)

            row["base_cycles"] = base_cyc
            row["base_scf_s"] = base_scf_s
            row["e_gt"] = e_gt
            row["s2_gt"] = s2_gt

            # Project oracle coefficients on CPU/GPU cleanly and transfer MF object reuse
            dm_sad_np = sad.get_dm_sad(mol)
            pj = dm_to_aux_coeffs(mol, aux_jfit, cp.asnumpy(dm_gt_cp), dm_sad=dm_sad_np, metric="coulomb", enforce_conservation=True)
            dm_sad_cp = cp.asarray(dm_sad_np, dtype=cp.float64)
            s_ao_cp = cp.asarray(mol.intor("int1e_ovlp"), dtype=cp.float64)
            s_vals, s_vecs = cp.linalg.eigh(0.5 * (s_ao_cp + s_ao_cp.T))
            s_vals = cp.maximum(s_vals, 1e-12)
            x_orth_cp = s_vecs / cp.sqrt(s_vals)[None, :]

            # Switch baseline MF to UKS if spin==0 diradical, else reuse mf_base's DF
            mf_work = (dft.UKS(mol, xc=args.xc) if is_uks else dft.RKS(mol, xc=args.xc)).density_fit(auxbasis="def2-universal-jkfit").to_gpu()
            mf_work.grids.level = 3
            mf_work.conv_tol = 1e-8
            mf_work.max_cycle = 100
            mf_work.verbose = 0
            mf_work.with_df = mf_base.with_df

            t_setup0 = time.perf_counter()
            opt3c = int3c2e_bdiv.Int3c2eOpt(mol, aux_jfit).build()
            opt_mol = gpuni._GDFTOpt.from_mol(mol)
            opt_aux = gpuni._GDFTOpt.from_mol(aux_jfit)
            coarse_grids = build_gpu_coarse_grids(mol, grid_level=1)
            cp.cuda.Stream.null.synchronize()
            row["setup_s"] = time.perf_counter() - t_setup0

            # Warmup once (cuTENSOR / kernel JIT) before timed calls
            _ = gpu_reconstruct_rsh_dm0(
                mol, aux_jfit, pj["c_tot"], c_spin=pj["c_spin"], dm_proj=None, mf_gpu=mf_work,
                xc=args.xc, sl_xc="PBE", k_from_sl=True, dm_sad=dm_sad_cp, s_ao=s_ao_cp, x_orth=x_orth_cp,
                opt3c=opt3c, opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                grid_level=1, is_uks=is_uks,
            )

            # Timed 1: pure semilocal PBE lvl1
            rec_pbe = gpu_reconstruct_rsh_dm0(
                mol, aux_jfit, pj["c_tot"], c_spin=pj["c_spin"], dm_proj=None, mf_gpu=mf_work,
                xc=args.xc, sl_xc="PBE", k_from_sl=False, dm_sad=dm_sad_cp, s_ao=s_ao_cp, x_orth=x_orth_cp,
                opt3c=opt3c, opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                grid_level=1, is_uks=is_uks,
            )
            row["pbe_g1_recon_s"] = rec_pbe["timings"]

            # Timed 2: rsh_kpbe_g1 (zero R/P endpoint overhead!)
            rec_kpbe = gpu_reconstruct_rsh_dm0(
                mol, aux_jfit, pj["c_tot"], c_spin=pj["c_spin"], dm_proj=None, mf_gpu=mf_work,
                xc=args.xc, sl_xc="PBE", k_from_sl=True, dm_sad=dm_sad_cp, s_ao=s_ao_cp, x_orth=x_orth_cp,
                opt3c=opt3c, opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                grid_level=1, is_uks=is_uks,
            )
            row["rsh_kpbe_recon_s"] = rec_kpbe["timings"]
            e0_kpbe_err = float((mf_work.energy_tot(dm=rec_kpbe["dm0_cp"]) - e_gt) * HA_TO_KCAL)

            t0 = time.perf_counter()
            mf_work.kernel(rec_kpbe["dm0_cp"])
            cp.cuda.Stream.null.synchronize()
            kpbe_scf_s = time.perf_counter() - t0
            kpbe_cyc = int(mf_work.cycles)
            kpbe_s2 = float(mf_work.spin_square()[0]) if is_uks else 0.0
            row["rsh_kpbe_cycles"] = kpbe_cyc
            row["rsh_kpbe_eric"] = float((kpbe_cyc + 1) / max(1, base_cyc))
            row["rsh_kpbe_e0_err_kcal"] = e0_kpbe_err
            row["rsh_kpbe_e_err_kcal"] = float((float(mf_work.e_tot) - e_gt) * HA_TO_KCAL)
            row["rsh_kpbe_s2"] = kpbe_s2
            row["rsh_kpbe_scf_s"] = kpbe_scf_s
            row["rsh_kpbe_hit_gs"] = bool(mf_work.converged and abs(float(mf_work.e_tot) - e_gt) < 1e-5 and (not is_uks or abs(kpbe_s2 - s2_gt) < 0.05))

            # Timed 3: oracle rsh_dgt_lvl1
            rec_dgt = gpu_reconstruct_rsh_dm0(
                mol, aux_jfit, pj["c_tot"], c_spin=pj["c_spin"], dm_proj=dm_gt_cp, mf_gpu=mf_work,
                xc=args.xc, sl_xc="PBE", k_from_sl=False, dm_sad=dm_sad_cp, s_ao=s_ao_cp, x_orth=x_orth_cp,
                opt3c=opt3c, opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                grid_level=1, is_uks=is_uks,
            )
            row["rsh_dgt_recon_s"] = rec_dgt["timings"]
            t0 = time.perf_counter()
            mf_work.kernel(rec_dgt["dm0_cp"])
            cp.cuda.Stream.null.synchronize()
            dgt_scf_s = time.perf_counter() - t0
            dgt_cyc = int(mf_work.cycles)
            row["rsh_dgt_cycles"] = dgt_cyc
            row["rsh_dgt_eric"] = float((dgt_cyc + 1) / max(1, base_cyc))
            row["rsh_dgt_scf_s"] = dgt_scf_s
            row["peak_vram_gb"] = _vram_gb()

            print(
                f"{spec['sample_id']:<16s} {basis:<9s} nat={row['natoms']:3d} nao={row['nao']:4d} | "
                f"kpbe_recon={rec_kpbe['timings']['total_s']:.3f}s pbe_recon={rec_pbe['timings']['total_s']:.3f}s | "
                f"base={base_cyc:2d}({base_scf_s:.1f}s) kpbe={kpbe_cyc:2d}(e0={e0_kpbe_err:+.1f}kcal,gs={int(row['rsh_kpbe_hit_gs'])}) "
                f"dgt={dgt_cyc:2d} | vram={row['peak_vram_gb']:.2f}G",
                flush=True,
            )
        except Exception as exc:
            row["oom"] = "out of memory" in str(exc).lower() or isinstance(exc, (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError))
            row["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
            print(f"ERROR {spec['sample_id']} {basis}: {row['error']}", flush=True)
        finally:
            try:
                if mf_base is not None:
                    mf_base.with_df.reset()
            except Exception:
                pass
            mf_base = mf_work = mf_pbe = mf_kpbe = mf_dgt = opt3c = opt_mol = opt_aux = coarse_grids = None
            _cleanup_gpu()
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
