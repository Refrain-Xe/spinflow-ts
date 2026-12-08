#!/usr/bin/env python
"""Phase 3 Audit Remediation Verification on GPU (A100):
  Test A: Coulson-Fischer absorbing-wall guard (enable_cf_guard=True) + bidirectional Sella.IRC
          on all 4 T1x broken-symmetry diradical TSs (7938, 7060, 8885, 8831)
  Test B: All-GPU Lowdin & G-Ext-DIIS wall-clock benchmark (prev_naive vs lru_lowdin vs g_ext_diis)
          on 4 closed-shell T1x TSs (4439, 1155, 4120, 4105)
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

import numpy as np
from ase import Atoms
from sella import Sella

sys.path.insert(0, "/content/work/src")
from dft_scf_flow.local_frame_wigner import kabsch_rmsd
from dft_scf_flow.sad_cache import ElementSADCache
from dft_scf_flow.sella_bridge import (
    BridgedPySCFCalculator,
    _cleanup_gpu,
    run_bidirectional_irc,
)

# Reuse exact perturbation & BS Step-0 preparation from run_gpu_sella_pilot
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gpu_sella_pilot import (
    BASIS,
    DF_AUXBASIS,
    XC,
    _make_perturbed_coords,
    _prepare_diradical_step0,
)

BS_SIDS = [7938, 7060, 8885, 8831]
CLOSED_SIDS = [4439, 1155, 4120, 4105]


def _load_t1x_triples(npz_path: str, target_sids: list[int]) -> dict[int, dict[str, Any]]:
    tset = set(int(s) for s in target_sids)
    out: dict[int, dict[str, Any]] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        offs = z["atom_offset"]
        syms = z["symbols"]
        coords = z["coords"]
        for i in range(len(sids)):
            sv = int(sids[i])
            if sv not in tset:
                continue
            role = str(roles[i])
            i0, i1 = int(offs[i]), int(offs[i + 1])
            ent = out.setdefault(sv, {"sid": sv, "sample_id": f"T1x_sid{sv}_TS"})
            if role == "TS":
                ent["symbols"] = [str(s) for s in syms[i0:i1]]
                ent["coords_ts"] = np.asarray(coords[i0:i1], dtype=np.float64)
            elif role == "R":
                ent["coords_r"] = np.asarray(coords[i0:i1], dtype=np.float64)
            elif role == "P":
                ent["coords_p"] = np.asarray(coords[i0:i1], dtype=np.float64)
    return out


def _run_sella_arm(
    spec: dict[str, Any],
    coords_init: np.ndarray,
    init_rmsd: float,
    arm_name: str,
    mode: str,
    is_uks: bool,
    enable_cf_guard: bool = False,
    step0_dm: np.ndarray | None = None,
    step0_mol=None,
    step0_extra_fock: int = 0,
    steps: int = 40,
    fmax: float = 0.03,
    run_irc: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    used_cart_fb = False
    calc = None
    try:
        def _opt(internal_flag: bool):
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
                enable_cf_guard=enable_cf_guard,
                cf_probe_every=2,
            )
            at = Atoms(symbols=spec["symbols"], positions=coords_init.copy())
            at.calc = c
            opt = Sella(at, order=1, internal=internal_flag, eta=1e-3, delta0=0.08, logfile=None, trajectory=None)
            c.attach_to_sella(opt)
            conv = bool(opt.run(fmax=fmax, steps=steps))
            nsteps = int(getattr(opt, "nsteps", 0))
            return c, at, conv, nsteps

        try:
            calc, atoms_fin, opt_conv, nsteps = _opt(True)
        except Exception:
            used_cart_fb = True
            _cleanup_gpu()
            calc, atoms_fin, opt_conv, nsteps = _opt(False)

        stats = calc.summary_stats()
        hess = calc.certify_saddle_hessian(atoms_fin)
        _, _, fin_rmsd = kabsch_rmsd(atoms_fin.get_positions(), spec["coords_ts"])
        certified = bool(opt_conv and hess["n_imag"] == 1)

        irc_res = None
        if run_irc and certified:
            irc_res = run_bidirectional_irc(
                atoms_fin,
                calc,
                dx=0.10,
                fmax=0.05,
                max_steps=20,
                ref_r_coords=spec.get("coords_r"),
                ref_p_coords=spec.get("coords_p"),
            )

        row = {
            "sample_id": spec["sample_id"],
            "sid": int(spec["sid"]),
            "natoms": len(spec["symbols"]),
            "arm": arm_name,
            "mode": mode,
            "enable_cf_guard": bool(enable_cf_guard),
            "init_rmsd_ang": float(init_rmsd),
            "opt_converged": bool(opt_conv),
            "opt_steps": nsteps,
            "used_cartesian_fallback": used_cart_fb,
            "final_rmsd_to_gt_ts": float(fin_rmsd),
            "final_e_ha": float(hess["e_ha"]),
            "final_s2": float(hess["s2"]),
            "n_imag": int(hess["n_imag"]),
            "imag_freqs_cm1": hess["imag_freqs_cm1"],
            "saddle_certified": certified,
            "cf_rescue_count": int(stats["cf_rescue_count"]),
            "cf_rescued_at_cert": bool(hess.get("cf_rescued_at_cert", False)),
            "total_evals": int(stats["total_evals"]),
            "total_scf_cycles": int(stats["total_scf_cycles"]),
            "total_fock_evals": int(stats["total_fock_evals"]),
            "lane_counts": stats["lane_counts"],
            "scf_wall_s": float(stats["total_wall_s"]),
            "hess_s": float(hess["hess_s"]),
            "opt_plus_hess_wall_s": float(stats["total_wall_s"] + hess["hess_s"]),
            "total_wall_s": float(time.perf_counter() - t0),
            "irc": irc_res,
            "error": None,
        }
        irc_tag = (
            f" irc=(fwd:{int(irc_res['fwd_converged'])}/s2={irc_res['fwd_s2']:.2f}/dE={irc_res['fwd_barrier_kcal']:.1f},"
            f"rev:{int(irc_res['rev_converged'])}/s2={irc_res['rev_s2']:.2f}/dE={irc_res['rev_barrier_kcal']:.1f})"
            if irc_res
            else ""
        )
        print(
            f"  {spec['sample_id']} [{arm_name:<22s}] opt={int(opt_conv)} steps={nsteps:2d} "
            f"fock={row['total_fock_evals']:4d} n_imag={row['n_imag']} cert={int(certified)} "
            f"s2={row['final_s2']:.3f} cf_res={row['cf_rescue_count']} scf_w={row['scf_wall_s']:.1f}s{irc_tag}",
            flush=True,
        )
        return row
    except Exception as exc:
        err = {
            "sample_id": spec["sample_id"],
            "sid": int(spec["sid"]),
            "arm": arm_name,
            "saddle_certified": False,
            "total_wall_s": float(time.perf_counter() - t0),
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }
        print(f"  {spec['sample_id']} [{arm_name:<22s}] ERROR: {err['error']}", flush=True)
        return err
    finally:
        calc = None
        _cleanup_gpu()


def _load_existing_rows(path_str: str, resume: bool) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
    p = Path(path_str)
    rows: list[dict[str, Any]] = []
    done: set[tuple[str, str]] = set()
    if not resume or not p.exists():
        return rows, done
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
            if not r.get("error"):
                rows.append(r)
                done.add((r["sample_id"], r["arm"]))
        except json.JSONDecodeError:
            continue
    return rows, done


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Phase 3 Sella audit fixes on GPU (A100)")
    ap.add_argument("--npz", default="work/data/t1x_test_endpoints.npz")
    ap.add_argument("--out-bs", default="work/out/gpu_sella_bs4_cfguard_irc.jsonl")
    ap.add_argument("--out-closed", default="work/out/gpu_sella_closed4_gext_bench.jsonl")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--fmax", type=float, default=0.03)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    sad = ElementSADCache(method="atom")

    # Test A: 4 BS Diradicals with enable_cf_guard=True + bidirectional IRC
    print("=== TEST A: 4 BS DIRADICAL TSs (CF-GUARD + BIDIRECTIONAL IRC) ===", flush=True)
    bs_specs = _load_t1x_triples(args.npz, BS_SIDS)
    bs_rows, bs_done = _load_existing_rows(args.out_bs, args.resume)
    for sid in BS_SIDS:
        spec = bs_specs[sid]
        arm_name = "arm_uks_kpbe_lru_cfguard"
        if (spec["sample_id"], arm_name) in bs_done:
            print(f"[BS {sid}] already complete in {args.out_bs}, skipping (--resume)", flush=True)
            continue
        coords_init, init_rmsd = _make_perturbed_coords(spec["coords_ts"], seed=2026 + sid)
        print(f"\n[BS {sid}] nat={len(spec['symbols'])} init_rmsd={init_rmsd:.4f}A", flush=True)
        bs_info = _prepare_diradical_step0(spec, coords_init, sad)
        row = _run_sella_arm(
            spec,
            coords_init,
            init_rmsd,
            arm_name=arm_name,
            mode="lru_lowdin",
            is_uks=True,
            enable_cf_guard=True,
            step0_dm=bs_info["dm0_step0"],
            step0_mol=bs_info["mol_init"],
            step0_extra_fock=2,
            steps=args.steps,
            fmax=args.fmax,
            run_irc=True,
        )
        bs_rows.append(row)
        Path(args.out_bs).write_text("\n".join(json.dumps(r) for r in bs_rows) + "\n", encoding="utf-8")

    # Test B: 4 Closed-shell TSs comparing prev_naive vs all-GPU lru_lowdin vs g_ext_diis
    print("\n=== TEST B: 4 CLOSED-SHELL TSs (ALL-GPU LOWDIN & G-EXT-DIIS WALL-CLOCK) ===", flush=True)
    cl_specs = _load_t1x_triples(args.npz, CLOSED_SIDS)
    cl_rows, cl_done = _load_existing_rows(args.out_closed, args.resume)
    for sid in CLOSED_SIDS:
        spec = cl_specs[sid]
        coords_init, init_rmsd = _make_perturbed_coords(spec["coords_ts"], seed=2026 + sid)
        print(f"\n[CLOSED {sid}] nat={len(spec['symbols'])} init_rmsd={init_rmsd:.4f}A", flush=True)
        for arm_name, mode in [
            ("arm_prev_naive", "prev_naive"),
            ("arm_lru_lowdin_gpu", "lru_lowdin"),
            ("arm_g_ext_diis", "g_ext_diis"),
        ]:
            if (spec["sample_id"], arm_name) in cl_done:
                print(f"  {spec['sample_id']} [{arm_name}] already complete, skipping (--resume)", flush=True)
                continue
            row = _run_sella_arm(
                spec,
                coords_init,
                init_rmsd,
                arm_name=arm_name,
                mode=mode,
                is_uks=False,
                enable_cf_guard=False,
                steps=args.steps,
                fmax=args.fmax,
                run_irc=False,
            )
            cl_rows.append(row)
            Path(args.out_closed).write_text("\n".join(json.dumps(r) for r in cl_rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
