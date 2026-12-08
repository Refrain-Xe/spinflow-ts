#!/usr/bin/env python
"""Stage B: T1x Held-Out 50-TS Zero-Oracle End-to-End Sella Benchmark.

Selects 50 strictly held-out test TSs (30 closed-shell + 20 BS diradicals):
  - Closed-30: arm_minao vs arm_prev_naive vs arm_v25_gext (V2.5 Step-0 + G-Ext-DIIS)
  - Diradical-20: arm_uks_minao vs arm_v25_gext_cfguard (V2.5 Step-0 + G-Ext-DIIS + CF-Guard)
    + bidirectional Sella.IRC on first 10 certified BS TSs.
Zero Oracle: Step-0 runs V2.5 directly on coords_init without touching GT densities.
"""
from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sella_bench_common import (
    append_jsonl_row,
    load_resume_jsonl,
    load_t1x_triples_by_sid,
    load_v25_model,
    make_perturbed_coords,
    prepare_v25_step0_gpu,
    run_sella_arm,
    zero_oracle_route_from_step0,
)
from dft_scf_flow.sad_cache import ElementSADCache

DEFAULT_ARMS = [
    "arm_minao",
    "arm_prev_naive",
    "arm_uks_mix_step0_prev",
    "arm_uks_mix_cold",
    "arm_v25_zero_oracle",
]


def _arm_spec(arm_name: str) -> tuple[str, bool, bool]:
    if arm_name == "arm_minao":
        return "minao", False, False
    if arm_name == "arm_prev_naive":
        return "prev_naive", False, False
    if arm_name == "arm_aspc":
        return "aspc", False, False
    if arm_name == "arm_uks_aspc":
        return "aspc", True, False
    if arm_name == "arm_uks_mix_step0_prev":
        return "uks_mix_step0_prev", True, False
    if arm_name == "arm_uks_mix_cold":
        return "uks_mix_cold", True, False
    if arm_name in ("arm_v25_zero_oracle", "arm_v31_zero_oracle", "arm_v25_gext", "arm_v25_gext_cfguard"):
        return "g_ext_diis", False, True
    if arm_name == "arm_uks_minao":
        return "minao", True, False
    raise ValueError(f"Unsupported arm: {arm_name!r}")

GATE_SIDS = [
    4439, 1155, 4120, 249, 4517, 9246, 2554, 1093, 1285, 4105,
    1062, 1790, 8548, 5969, 7953, 4063, 7938, 7060, 8885, 8831,
]


def _select_50_sids(test_records_path: str) -> tuple[list[int], list[int]]:
    dirad_all: list[int] = []
    closed_all: list[int] = []
    seen: set[int] = set()
    with open(test_records_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("error") or not r.get("converged"):
                continue
            sv = int(r["sid"])
            if sv in seen:
                continue
            seen.add(sv)
            if r.get("is_diradical"):
                dirad_all.append(sv)
            else:
                closed_all.append(sv)
    dirad_all = sorted(dirad_all)
    closed_all = sorted(closed_all)

    gate_c = [s for s in GATE_SIDS if s in set(closed_all)]
    rem_c = [s for s in closed_all if s not in set(gate_c)]
    c_pos = np.linspace(0, len(rem_c) - 1, 30 - len(gate_c), dtype=int)
    closed_30 = gate_c + [rem_c[int(i)] for i in c_pos]

    gate_d = [s for s in GATE_SIDS if s in set(dirad_all)]
    rem_d = [s for s in dirad_all if s not in set(gate_d)]
    d_pos = np.linspace(0, len(rem_d) - 1, 20 - len(gate_d), dtype=int)
    dirad_20 = gate_d + [rem_d[int(i)] for i in d_pos]
    return closed_30, dirad_20


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage B: T1x 50-TS Zero-Oracle E2E Sella Benchmark")
    ap.add_argument("--endpoints-npz", default="work/data/t1x_all_endpoints.npz")
    ap.add_argument("--test-records", default="work/data/t1x_uks_cpu_jfit/records.jsonl")
    ap.add_argument("--ckpt", default="work/models/jfit_t1x_train5k_v25/best_model.pt")
    ap.add_argument("--schema", default=None, help="Optional jfit element schema JSON (e.g. V3 22-elem schema)")
    ap.add_argument("--source-level", type=float, default=None, help="Optional 1-bit source_level (0.0=SVP, 1.0=TZVPD)")
    ap.add_argument("--use-rp", action=argparse.BooleanOptionalAction, default=True, help="Pass R/P endpoints to Step-0 model (False for single-frame V3/V3.1)")
    ap.add_argument("--out", default="work/out/gpu_sella_t1x50_e2e_v25.jsonl")
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    ap.add_argument("--closed-recon", choices=["rsh_kpbe", "pure_pbe"], default="rsh_kpbe")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--fmax", type=float, default=0.03)
    ap.add_argument("--max-evals", type=int, default=150)
    ap.add_argument("--irc-limit", type=int, default=10)
    ap.add_argument("--irc-max-steps", type=int, default=60)
    ap.add_argument("--zero-oracle", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--sids", default="", help="Optional comma-separated SID filter (e.g. 4522)")
    ap.add_argument("--max-arm-wall-s", type=int, default=900)
    ap.add_argument("--dirad-prob-thresh", type=float, default=0.15)
    ap.add_argument("--cf-gap-thresh-ev", type=float, default=5.5)
    ap.add_argument("--polish-soft-imag", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arm_names:
        _arm_spec(a)

    closed_30, dirad_20 = _select_50_sids(args.test_records)
    if args.sids.strip():
        want_sids = {int(x.strip()) for x in args.sids.split(",") if x.strip()}
        closed_30 = [s for s in closed_30 if s in want_sids]
        dirad_20 = [s for s in dirad_20 if s in want_sids]
    specs = load_t1x_triples_by_sid(args.endpoints_npz, closed_30 + dirad_20)
    out_path = Path(args.out)
    rows, done = load_resume_jsonl(out_path) if args.resume else ([], set())
    if not args.resume and out_path.exists():
        out_path.unlink()

    sad = ElementSADCache(method="atom")
    net, sym_to_z, _ = load_v25_model(args.ckpt, schema_path=args.schema)

    print(
        f"[t1x50_e2e] xc={args.xc} zero_oracle={args.zero_oracle} arms={arm_names} "
        f"closed={len(closed_30)} dirad={len(dirad_20)} done_arms={len(done)} closed_recon={args.closed_recon}",
        flush=True,
    )

    n_irc_done = sum(
        1 for r in rows
        if r.get("group") == "dirad20" and isinstance(r.get("irc"), dict) and not r["irc"].get("error")
    )

    def _run_group(group_name: str, sids: list[int], legacy_dirad: bool) -> None:
        nonlocal n_irc_done
        if args.zero_oracle:
            group_arms = arm_names
        elif not legacy_dirad:
            group_arms = ["arm_minao", "arm_prev_naive", "arm_v25_gext"]
        else:
            group_arms = ["arm_uks_minao", "arm_v25_gext_cfguard"]

        for idx, sv in enumerate(sids, 1):
            sp = specs[sv]
            sid_str = sp["sample_id"]
            if all((sid_str, a) in done for a in group_arms):
                continue
            coords_init, init_rmsd = make_perturbed_coords(sp["coords_ts"], seed=2026 + sv, target_rmsd=0.08)
            print(
                f"\n[{group_name.upper()} {idx}/{len(sids)}] {sid_str} nat={len(sp['symbols'])} rmsd={init_rmsd:.4f}A",
                flush=True,
            )
            step0 = None
            for arm_name in group_arms:
                if (sid_str, arm_name) in done:
                    continue
                mode, base_uks, use_step0 = _arm_spec(arm_name)
                extra_meta: dict[str, Any] = {
                    "group": group_name,
                    "sid": sv,
                    "closed_recon": args.closed_recon,
                    "zero_oracle": bool(args.zero_oracle),
                }
                s_dm = s_mol = None
                s_extra = 0
                uks_flag = base_uks
                cf_guard = False
                rks_gap_trigger = False
                if use_step0:
                    if step0 is None:
                        step0 = prepare_v25_step0_gpu(
                            sp["symbols"], coords_init, sad, net, sym_to_z,
                            coords_r=sp.get("coords_r") if args.use_rp else None,
                            coords_p=sp.get("coords_p") if args.use_rp else None,
                            xc=args.xc, closed_recon=args.closed_recon, seed=2026 + sv,
                            source_level=args.source_level,
                        )
                    s_dm = step0["dm0_step0"]
                    s_mol = step0["mol_init"]
                    s_extra = step0["step0_extra_fock"]
                    if args.zero_oracle:
                        uks_flag, cf_guard, rks_gap_trigger = zero_oracle_route_from_step0(
                            step0, spin=0, dirad_prob_thresh=args.dirad_prob_thresh
                        )
                    else:
                        uks_flag = True if legacy_dirad else bool(step0["pred_is_uks"])
                        cf_guard = bool(legacy_dirad)
                    extra_meta.update(
                        {
                            "step0_dirad_prob": step0["dirad_prob"],
                            "step0_mode": step0["selected_mode"],
                            "step0_pred_uks": step0["pred_is_uks"],
                            "step0_wall_s": step0["step0_wall_s"],
                        }
                    )
                do_irc = bool(
                    use_step0
                    and group_name == "dirad20"
                    and n_irc_done < args.irc_limit
                )
                row = run_sella_arm(
                    sample_id=sid_str, symbols=sp["symbols"], coords_init=coords_init,
                    coords_ts=sp["coords_ts"], init_rmsd=init_rmsd, arm_name=arm_name,
                    mode=mode, is_uks=uks_flag, xc=args.xc,
                    enable_cf_guard=cf_guard, cf_probe_every=2,
                    enable_rks_gap_cf_trigger=rks_gap_trigger,
                    cf_gap_thresh_ev=args.cf_gap_thresh_ev,
                    polish_soft_imag=args.polish_soft_imag,
                    step0_dm=s_dm, step0_mol=s_mol, step0_extra_fock=s_extra,
                    steps=args.steps, fmax=args.fmax, max_evals=args.max_evals,
                    max_arm_wall_s=args.max_arm_wall_s,
                    run_irc=do_irc, irc_max_steps=args.irc_max_steps,
                    coords_r=sp.get("coords_r"), coords_p=sp.get("coords_p"),
                    extra_meta=extra_meta,
                )
                if do_irc and isinstance(row.get("irc"), dict) and not row["irc"].get("error"):
                    n_irc_done += 1
                append_jsonl_row(out_path, row)
                rows.append(row)
                done.add((sid_str, arm_name))
                print(
                    f"  {arm_name:<22s} opt={int(bool(row.get('opt_converged')))} cap={int(bool(row.get('budget_capped')))} "
                    f"cert={row.get('saddle_certified')} s2={row.get('final_s2', 0):.3f} cf={row.get('cf_rescue_count', 0)} "
                    f"fock={row.get('total_fock_evals')} scf_w={row.get('scf_wall_s', 0):.1f}s irc={int(row.get('irc') is not None)}",
                    flush=True,
                )

    _run_group("closed30", closed_30, False)
    _run_group("dirad20", dirad_20, True)


if __name__ == "__main__":
    main()
