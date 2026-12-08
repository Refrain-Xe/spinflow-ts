#!/usr/bin/env python
"""Stage A: Full TRIP50 50-TS Sella (def2-SVP) + def2-TZVP 6-TS Publication-Basis
Wall-Clock Scaling Benchmark comparing arm_minao vs arm_prev_naive vs arm_g_ext_diis.
"""
from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sella_bench_common import (
    DF_AUXBASIS,
    append_jsonl_row,
    load_resume_jsonl,
    make_perturbed_coords,
    run_sella_arm,
)
from dft_scf_flow.io_datasets import load_trip50_ts

TZVP_TARGETS = [
    "TRIP50_5-TS",
    "TRIP50_9-TS",
    "TRIP50_16-TS",
    "TRIP50_18-TS",
    "TRIP50_22-TS",
    "TRIP50_45-TS",
]


def _rxn_idx(sample_id: str) -> int:
    m = re.search(r"TRIP50_(\d+)-TS", sample_id)
    return int(m.group(1)) if m else 0


ARM_MODES = {
    "arm_minao": "minao",
    "arm_prev_naive": "prev_naive",
    "arm_aspc": "aspc",
    "arm_g_ext_diis": "g_ext_diis",
}


def _run_suite(
    specs,
    out_path: Path,
    basis: str,
    hessian_natoms_cutoff: int,
    steps: int,
    fmax: float,
    max_evals: int,
    resume: bool,
    arm_names: list[str] | None = None,
) -> None:
    rows, done = load_resume_jsonl(out_path) if resume else ([], set())
    if not resume and out_path.exists():
        out_path.unlink()

    use_arms = arm_names or ["arm_minao", "arm_prev_naive", "arm_g_ext_diis"]
    arms = [(a, ARM_MODES[a]) for a in use_arms]
    print(
        f"[trip50_suite] basis={basis} n_specs={len(specs)} arms={use_arms} done_arms={len(done)} hess_cutoff={hessian_natoms_cutoff}",
        flush=True,
    )
    for idx, sp in enumerate(specs, 1):
        seed = 4000 + _rxn_idx(sp.sample_id)
        coords_init, init_rmsd = make_perturbed_coords(sp.coords_ts, seed=seed, target_rmsd=0.08)
        if all((sp.sample_id, a[0]) in done for a in arms):
            continue
        print(
            f"\n[{idx}/{len(specs)}] {sp.sample_id} ({basis}) nat={len(sp.symbols)} spin={sp.spin} rmsd={init_rmsd:.4f}A",
            flush=True,
        )
        for arm_name, mode in arms:
            if (sp.sample_id, arm_name) in done:
                continue
            row = run_sella_arm(
                sample_id=sp.sample_id,
                symbols=sp.symbols,
                coords_init=coords_init,
                coords_ts=sp.coords_ts,
                init_rmsd=init_rmsd,
                arm_name=arm_name,
                mode=mode,
                is_uks=True,
                basis=basis,
                df_auxbasis=DF_AUXBASIS,
                charge=int(sp.charge),
                spin=int(sp.spin),
                enable_cf_guard=False,
                steps=steps,
                fmax=fmax,
                max_evals=max_evals,
                hessian_natoms_cutoff=hessian_natoms_cutoff,
                max_arm_wall_s=3600,
                extra_meta={"rxn_idx": _rxn_idx(sp.sample_id)},
            )
            append_jsonl_row(out_path, row)
            rows.append(row)
            done.add((sp.sample_id, arm_name))
            print(
                f"  {arm_name:<15s} opt={int(bool(row.get('opt_converged')))} cap={int(bool(row.get('budget_capped')))} "
                f"cert={row.get('saddle_certified')} fock={row.get('total_fock_evals')} "
                f"scf_w={row.get('scf_wall_s', 0):.1f}s hess_s={row.get('hess_s', 0):.1f}s err={row.get('error')}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage A: Full TRIP50-50 & TZVP-6 Sella Benchmark")
    ap.add_argument("--extxyz", default="work/data/TRIP50/data/trip50.extxyz")
    ap.add_argument("--out-trip50", default="work/out/gpu_sella_trip50_50_v2.jsonl")
    ap.add_argument("--out-tzvp", default="work/out/gpu_sella_tzvp_6.jsonl")
    ap.add_argument("--out-tzvp50", default="/content/work/out/gpu_sella_tzvp_50.jsonl")
    ap.add_argument("--part", choices=["all", "trip50", "tzvp", "tzvp50"], default="all")
    ap.add_argument("--arms", default="arm_minao,arm_prev_naive,arm_g_ext_diis")
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--fmax", type=float, default=0.03)
    ap.add_argument("--max-evals", type=int, default=150)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arm_names:
        if a not in ARM_MODES:
            raise ValueError(f"Unsupported TRIP50 arm: {a!r}")

    all_ts = sorted(load_trip50_ts(args.extxyz, limit=200), key=lambda s: _rxn_idx(s.sample_id))
    assert len(all_ts) == 50, f"Expected 50 TRIP50 TSs, got {len(all_ts)}"

    if args.part in ("all", "trip50"):
        _run_suite(
            all_ts,
            Path(args.out_trip50),
            basis="def2-SVP",
            hessian_natoms_cutoff=40,
            steps=args.steps,
            fmax=args.fmax,
            max_evals=args.max_evals,
            resume=args.resume,
            arm_names=arm_names,
        )

    if args.part in ("all", "tzvp"):
        tmap = {s.sample_id: s for s in all_ts}
        tzvp_specs = [tmap[k] for k in TZVP_TARGETS]
        _run_suite(
            tzvp_specs,
            Path(args.out_tzvp),
            basis="def2-TZVP",
            hessian_natoms_cutoff=30,
            steps=args.steps,
            fmax=args.fmax,
            max_evals=args.max_evals,
            resume=args.resume,
            arm_names=arm_names,
        )

    if args.part == "tzvp50":
        # Defer known extreme cold-MINAO outlier TRIP50_26-TS to the end.
        ordered = [s for s in all_ts if s.sample_id != "TRIP50_26-TS"] + [
            s for s in all_ts if s.sample_id == "TRIP50_26-TS"
        ]
        end_i = args.end_idx if args.end_idx > 0 else None
        tzvp50_specs = ordered[args.start_idx : end_i]
        _run_suite(
            tzvp50_specs,
            Path(args.out_tzvp50),
            basis="def2-TZVP",
            hessian_natoms_cutoff=30,
            steps=args.steps,
            fmax=args.fmax,
            max_evals=args.max_evals,
            resume=args.resume,
            arm_names=arm_names,
        )


if __name__ == "__main__":
    main()
