#!/usr/bin/env python
"""GPU Job 2: Package 1 Pilot — Sella (RS-PRFO) Saddle Optimization on 20 Gate T1x TSs.

Enforces CPU-only JAX before importing sella, couples ASE Atoms to GPU4PySCF via
BridgedPySCFCalculator (wB97X-D/def2-SVP, conv_tol=1e-10, grid_response=True),
and certifies every terminal geometry via analytical GPU Hessian (natoms <= 30).
"""
from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np
from ase import Atoms
from pyscf import dft, gto
from sella import Sella

sys.path.insert(0, "/content/work/src")
from dft_scf_flow.aux_projector import aux_int1e1c, build_auxmol
from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
from dft_scf_flow.local_frame_wigner import kabsch_rmsd
from dft_scf_flow.sad_cache import ElementSADCache
from dft_scf_flow.sella_bridge import BridgedPySCFCalculator, _cleanup_gpu

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUXBASIS = "def2-universal-jkfit"
AUXBASIS = "def2-universal-jfit"
SCHEMA_VERSION = "sella_pilot_t1x_v1"

GATE_SIDS = [
    4439, 1155, 4120, 249, 4517, 9246, 2554, 1093, 1285, 4105,
    1062, 1790, 8548, 5969, 7953, 4063, 7938, 7060, 8885, 8831,
]
DIRADICAL_SIDS = {7938, 7060, 8885, 8831}


def _load_gate_ts(npz_path: str) -> list[dict[str, Any]]:
    by_sid: dict[int, dict[str, Any]] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        offs = z["atom_offset"]
        syms = z["symbols"]
        coords = z["coords"]
        for idx in range(len(sids)):
            sv = int(sids[idx])
            if sv in GATE_SIDS and str(roles[idx]) == "TS":
                i0, i1 = int(offs[idx]), int(offs[idx + 1])
                by_sid[sv] = {
                    "sid": sv,
                    "sample_id": f"T1x_sid{sv}_TS",
                    "symbols": [str(s) for s in syms[i0:i1]],
                    "coords_ts": np.asarray(coords[i0:i1], dtype=np.float64),
                }
    return [by_sid[s] for s in GATE_SIDS if s in by_sid]


def _make_perturbed_coords(coords_ts: np.ndarray, seed: int, target_rmsd: float = 0.08) -> tuple[np.ndarray, float]:
    """Deterministic zero-translation zero-infinitesimal-rotation coarse TS perturbation."""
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
            _, _, actual_rmsd = kabsch_rmsd(coords_ts, cand)
            return cand, float(actual_rmsd)
    cand = coords_ts + (0.05 / max(1e-12, cur_rmsd)) * disp
    _, _, actual_rmsd = kabsch_rmsd(coords_ts, cand)
    return cand, float(actual_rmsd)


def _prepare_diradical_step0(spec: dict[str, Any], coords_init: np.ndarray, sad: ElementSADCache) -> dict[str, Any]:
    """Converge GT TS broken-symmetry UKS via CPU stability flip, project to jfit,
    and reconstruct Step-0 UKS rsh_kpbe_g1 dm0 at coords_init (extra_fock=1)."""
    from gpu4pyscf.df import int3c2e_bdiv
    from gpu4pyscf.dft import numint as gpuni

    syms = spec["symbols"]
    mol_gt = gto.M(atom=list(zip(syms, spec["coords_ts"].tolist())), basis=BASIS, charge=0, spin=0, unit="Angstrom", verbose=0)
    mf_r = dft.RKS(mol_gt, xc=XC).density_fit(auxbasis=DF_AUXBASIS)
    mf_r.grids.level = 3
    mf_r.conv_tol = 1e-8
    mf_r.verbose = 0
    mf_r.kernel()
    _, mo_e, _, stable_e = mf_r.stability(internal=True, external=True, return_status=True, nroots=1, tol=1e-3)
    if stable_e:
        raise RuntimeError(f"Expected diradical {spec['sample_id']} reported externally stable on RKS GT!")
    mf_u = mf_r.to_uks()
    dm_rot = mf_u.make_rdm1(mo_e, (mf_r.mo_occ * 0.5, mf_r.mo_occ * 0.5))

    mf_gpu = dft.UKS(mol_gt, xc=XC).density_fit(auxbasis=DF_AUXBASIS).to_gpu()
    mf_gpu.grids.level = 3
    mf_gpu.conv_tol = 1e-8
    mf_gpu.max_cycle = 100
    mf_gpu.verbose = 0
    mf_gpu.kernel(cp.asarray(dm_rot, dtype=cp.float64))
    e_gt_bs = float(mf_gpu.e_tot)
    s2_gt_bs = float(mf_gpu.spin_square()[0])
    dm_gt_cp = cp.asarray(mf_gpu.make_rdm1(), dtype=cp.float64)
    mf_gpu.with_df.reset()
    del mf_gpu, mf_r, mf_u

    # Project GT BS density into def2-universal-jfit
    aux_gt = build_auxmol(mol_gt, auxbasis=AUXBASIS)
    dm_sad_gt_cp = cp.asarray(sad.get_dm_sad(mol_gt), dtype=cp.float64)
    s_ao_gt_cp = cp.asarray(mol_gt.intor("int1e_ovlp"), dtype=cp.float64)
    opt3c_gt = int3c2e_bdiv.Int3c2eOpt(mol_gt, aux_gt).build()
    m_aux = int3c2e_bdiv.int2c2e(aux_gt)
    m_aux[cp.diag_indices(aux_gt.nao)] += 1e-10
    dm_tot = dm_gt_cp[0] + dm_gt_cp[1]
    dm_spin = dm_gt_cp[0] - dm_gt_cp[1]
    ddm = dm_tot - dm_sad_gt_cp
    q_tot = float(cp.einsum("ij,ij->", ddm, s_ao_gt_cp))
    q_spin = float(cp.einsum("ij,ij->", dm_spin, s_ao_gt_cp))
    rhs_tot = int3c2e_bdiv.contract_int3c2e_dm(mol_gt, aux_gt, ddm, hermi=1, int3c2e_opt=opt3c_gt)
    rhs_spin = int3c2e_bdiv.contract_int3c2e_dm(mol_gt, aux_gt, dm_spin, hermi=1, int3c2e_opt=opt3c_gt)
    sol = cp.linalg.solve(m_aux, cp.column_stack([rhs_tot, rhs_spin]))
    q_int_cp = cp.asarray(aux_int1e1c(aux_gt), dtype=cp.float64)
    qn2 = float(cp.dot(q_int_cp, q_int_cp))
    c_tot = sol[:, 0] + ((q_tot - float(cp.dot(q_int_cp, sol[:, 0]))) / qn2) * q_int_cp
    c_spin = sol[:, 1] + ((q_spin - float(cp.dot(q_int_cp, sol[:, 1]))) / qn2) * q_int_cp

    # Reconstruct Step-0 UKS dm0 at coords_init
    mol_init = gto.M(atom=list(zip(syms, coords_init.tolist())), basis=BASIS, charge=0, spin=0, unit="Angstrom", verbose=0)
    aux_init = build_auxmol(mol_init, auxbasis=AUXBASIS)
    dm_sad_init_cp = cp.asarray(sad.get_dm_sad(mol_init), dtype=cp.float64)
    mf_init = dft.UKS(mol_init, xc=XC).density_fit(auxbasis=DF_AUXBASIS).to_gpu()
    mf_init.grids.level = 3
    mf_init.verbose = 0
    rec = gpu_reconstruct_rsh_dm0(
        mol_init,
        aux_init,
        c_tot,
        c_spin=c_spin,
        dm_proj=None,
        mf_gpu=mf_init,
        xc=XC,
        sl_xc="PBE",
        k_from_sl=True,
        dm_sad=dm_sad_init_cp,
        coarse_grids=build_gpu_coarse_grids(mol_init, grid_level=1),
        grid_level=1,
        is_uks=True,
    )
    dm0_np = cp.asnumpy(rec["dm0_cp"]).astype(np.float64)
    mf_init.with_df.reset()
    del mf_init, dm_gt_cp, c_tot, c_spin, sol, opt3c_gt
    _cleanup_gpu()
    return {
        "e_gt_bs": e_gt_bs,
        "s2_gt_bs": s2_gt_bs,
        "mol_init": mol_init,
        "dm0_step0": dm0_np,
    }


def _run_arm(
    sample_id: str,
    sid: int,
    arm_name: str,
    symbols: list[str],
    coords_init: np.ndarray,
    coords_ts: np.ndarray,
    init_rmsd: float,
    is_diradical: bool,
    mode: str,
    is_uks: bool,
    step0_dm: np.ndarray | None = None,
    step0_mol: gto.Mole | None = None,
    step0_extra_fock: int = 0,
    steps: int = 40,
    fmax: float = 0.03,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    used_cart_fb = False
    calc = None
    try:
        def _run_with_internal(internal_flag: bool):
            c = BridgedPySCFCalculator(
                basis=BASIS,
                xc=XC,
                df_auxbasis=DF_AUXBASIS,
                charge=0,
                spin=0,
                is_uks=is_uks,
                mode=mode,
                conv_tol=1e-10,
                conv_tol_grad=3e-6,
                grid_level=3,
                max_cycle=100,
                step0_dm=step0_dm,
                step0_coords=coords_init if step0_dm is not None else None,
                step0_mol=step0_mol,
                step0_extra_fock=step0_extra_fock,
            )
            at = Atoms(symbols=symbols, positions=coords_init.copy())
            at.calc = c
            opt = Sella(at, order=1, internal=internal_flag, eta=1e-3, delta0=0.08, logfile=None, trajectory=None)
            c.attach_to_sella(opt)
            conv = bool(opt.run(fmax=fmax, steps=steps))
            nsteps = int(getattr(opt, "nsteps", 0))
            return c, at, conv, nsteps

        try:
            calc, atoms_fin, opt_conv, nsteps = _run_with_internal(True)
        except Exception:
            used_cart_fb = True
            _cleanup_gpu()
            calc, atoms_fin, opt_conv, nsteps = _run_with_internal(False)

        stats = calc.summary_stats()
        hess = calc.certify_saddle_hessian(atoms_fin)
        _, _, fin_rmsd = kabsch_rmsd(atoms_fin.get_positions(), coords_ts)
        fock_arr = atoms_fin.get_forces()
        max_force = float(np.max(np.linalg.norm(fock_arr, axis=1))) if len(fock_arr) else 0.0
        row = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": sample_id,
            "sid": int(sid),
            "natoms": len(symbols),
            "is_diradical": bool(is_diradical),
            "arm": arm_name,
            "mode": mode,
            "is_uks": bool(is_uks),
            "init_rmsd_ang": float(init_rmsd),
            "opt_converged": bool(opt_conv),
            "opt_steps": nsteps,
            "used_cartesian_fallback": used_cart_fb,
            "max_force_ev_ang": max_force,
            "final_rmsd_to_gt_ts": float(fin_rmsd),
            "final_e_ha": float(hess["e_ha"]),
            "final_s2": float(hess["s2"]),
            "n_imag": int(hess["n_imag"]),
            "n_imag_loose": int(hess["n_imag_loose"]),
            "imag_freqs_cm1": hess["imag_freqs_cm1"],
            "lowest_6_freqs_cm1": hess["lowest_6_freqs_cm1"],
            "hess_sym_err": float(hess["hess_sym_err"]),
            "hess_s": float(hess["hess_s"]),
            "saddle_certified": bool(opt_conv and hess["n_imag"] == 1),
            "total_evals": stats["total_evals"],
            "total_scf_cycles": stats["total_scf_cycles"],
            "total_fock_evals": stats["total_fock_evals"],
            "total_fallback_evals": stats["total_fallback_evals"],
            "lane_counts": stats["lane_counts"],
            "lane_mean_cycles": stats["lane_mean_cycles"],
            "scf_wall_s": stats["total_wall_s"],
            "total_wall_s": float(time.perf_counter() - t0),
            "error": None,
        }
        print(
            f"  {sample_id} [{arm_name:<19s}] opt_conv={int(opt_conv)} steps={nsteps:2d} "
            f"evals={row['total_evals']:2d} fock={row['total_fock_evals']:4d} "
            f"n_imag={row['n_imag']} cert={int(row['saddle_certified'])} "
            f"s2={row['final_s2']:.3f} lanes={row['lane_counts']} t={row['total_wall_s']:.1f}s",
            flush=True,
        )
        return row
    except Exception as exc:
        err = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": sample_id,
            "sid": int(sid),
            "natoms": len(symbols),
            "is_diradical": bool(is_diradical),
            "arm": arm_name,
            "mode": mode,
            "is_uks": bool(is_uks),
            "init_rmsd_ang": float(init_rmsd),
            "saddle_certified": False,
            "total_wall_s": float(time.perf_counter() - t0),
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }
        print(f"  {sample_id} [{arm_name:<19s}] ERROR: {err['error']}", flush=True)
        return err
    finally:
        calc = None
        _cleanup_gpu()


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU Job 2: Sella RS-PRFO Pilot on 20 Gate T1x TSs")
    ap.add_argument("--npz", default="/content/work/data/t1x_test_endpoints.npz")
    ap.add_argument("--out", default="/content/work/out/gpu_sella_pilot_20.jsonl")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--fmax", type=float, default=0.03)
    ap.add_argument("--sids", nargs="+", type=int, default=None, help="Optional subset of sample SIDs to run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[tuple[int, str]] = set()
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("schema_version") == SCHEMA_VERSION and r.get("error") is None:
                    done_keys.add((int(r["sid"]), str(r["arm"])))
    elif not args.resume and out_path.exists():
        out_path.unlink()

    specs = _load_gate_ts(args.npz)
    if args.sids:
        keep_sids = {int(s) for s in args.sids}
        specs = [s for s in specs if s["sid"] in keep_sids]
    elif args.smoke:
        specs = [s for s in specs if s["sid"] in (4439, 7938)]

    sad = ElementSADCache(method="atom")
    print(f"[sella_pilot] running {len(specs)} Gate T1x TSs (done_arms={len(done_keys)})", flush=True)

    for idx, sp in enumerate(specs):
        sid = sp["sid"]
        is_dir = sid in DIRADICAL_SIDS
        coords_init, init_rmsd = _make_perturbed_coords(sp["coords_ts"], seed=2026 + sid, target_rmsd=0.08)
        print(f"\n[{idx+1}/{len(specs)}] {sp['sample_id']} nat={len(sp['symbols'])} dirad={int(is_dir)} init_rmsd={init_rmsd:.4f}A", flush=True)

        if is_dir:
            bs_info = _prepare_diradical_step0(sp, coords_init, sad)
            arms = [
                ("arm_rks_minao", "minao", False, None, None, 0),
                ("arm_uks_kpbe_minao", "minao", True, bs_info["dm0_step0"], bs_info["mol_init"], 1),
                ("arm_uks_kpbe_lru", "lru_lowdin", True, bs_info["dm0_step0"], bs_info["mol_init"], 1),
            ]
        else:
            arms = [
                ("arm_minao", "minao", False, None, None, 0),
                ("arm_prev_naive", "prev_naive", False, None, None, 0),
                ("arm_lru_lowdin", "lru_lowdin", False, None, None, 0),
            ]

        for arm_name, mode, is_uks, s0_dm, s0_mol, s0_ef in arms:
            if (sid, arm_name) in done_keys:
                continue
            row = _run_arm(
                sample_id=sp["sample_id"],
                sid=sid,
                arm_name=arm_name,
                symbols=sp["symbols"],
                coords_init=coords_init,
                coords_ts=sp["coords_ts"],
                init_rmsd=init_rmsd,
                is_diradical=is_dir,
                mode=mode,
                is_uks=is_uks,
                step0_dm=s0_dm,
                step0_mol=s0_mol,
                step0_extra_fock=s0_ef,
                steps=args.steps,
                fmax=args.fmax,
            )
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())


if __name__ == "__main__":
    main()
