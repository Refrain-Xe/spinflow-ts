#!/usr/bin/env python
"""Stage D v2: Strict Zero-Oracle Coarse Generative-TS Perturbation (0.20 A) & Balanced
Kabsch-aligned 0.5*(R+P) Midpoint Sella Refinement Benchmark (with UKS guess=mix baselines).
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
    make_kabsch_midpoint,
    make_perturbed_coords,
    prepare_v25_step0_gpu,
    run_sella_arm,
    zero_oracle_route_from_step0,
)
from dft_scf_flow.local_frame_wigner import kabsch_rmsd
from dft_scf_flow.sad_cache import ElementSADCache

DEFAULT_ARMS = [
    "arm_minao",
    "arm_prev_naive",
    "arm_uks_mix_step0_prev",
    "arm_uks_mix_cold",
    "arm_v25_zero_oracle",
]


def _select_20_sids(test_records_path: str) -> tuple[list[int], list[int]]:
    dirad: list[int] = []
    closed: list[int] = []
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
                dirad.append(sv)
            else:
                closed.append(sv)
    dirad = sorted(dirad)
    closed = sorted(closed)
    c_sel = [closed[int(i)] for i in np.linspace(0, len(closed) - 1, 12, dtype=int)]
    d_sel = [dirad[int(i)] for i in np.linspace(0, len(dirad) - 1, 8, dtype=int)]
    return c_sel, d_sel


def _arm_spec(arm_name: str) -> tuple[str, bool, bool]:
    """Return (calculator_mode, is_uks_baseline, uses_v25_step0)."""
    if arm_name == "arm_minao":
        return "minao", False, False
    if arm_name == "arm_prev_naive":
        return "prev_naive", False, False
    if arm_name == "arm_uks_mix_step0_prev":
        return "uks_mix_step0_prev", True, False
    if arm_name == "arm_uks_mix_cold":
        return "uks_mix_cold", True, False
    if arm_name == "arm_v25_zero_oracle":
        return "g_ext_diis", False, True
    raise ValueError(f"Unsupported arm: {arm_name!r}")


def _run_regime_item(
    *,
    sid_tag: str,
    sv: int,
    is_dirad_gt: bool,
    regime: str,
    sp: dict[str, Any],
    coords_init: np.ndarray,
    init_rmsd: float,
    step0_seed: int,
    arm_names: list[str],
    args: argparse.Namespace,
    sad: ElementSADCache,
    net: Any,
    sym_to_z: dict[str, int],
    out_path: Path,
    rows: list[dict[str, Any]],
    done: set[tuple[str, str]],
    extra_regime_meta: dict[str, Any] | None = None,
) -> None:
    step0 = None
    for arm_name in arm_names:
        if (sid_tag, arm_name) in done:
            continue
        mode, base_uks, use_v25 = _arm_spec(arm_name)
        extra_meta: dict[str, Any] = {
            "regime": regime,
            "sid": sv,
            "is_diradical_gt": is_dirad_gt,
            "zero_oracle": True,
        }
        if extra_regime_meta:
            extra_meta.update(extra_regime_meta)

        s_dm = s_mol = None
        s_extra = 0
        uks_flag = base_uks
        cf_guard = False
        rks_gap_trigger = False
        if use_v25:
            if step0 is None:
                step0 = prepare_v25_step0_gpu(
                    sp["symbols"], coords_init, sad, net, sym_to_z,
                    coords_r=sp.get("coords_r"), coords_p=sp.get("coords_p"),
                    closed_recon=args.closed_recon, seed=step0_seed,
                )
            s_dm = step0["dm0_step0"]
            s_mol = step0["mol_init"]
            s_extra = step0["step0_extra_fock"]
            uks_flag, cf_guard, rks_gap_trigger = zero_oracle_route_from_step0(
                step0, spin=0, dirad_prob_thresh=args.dirad_prob_thresh
            )
            extra_meta.update(
                {
                    "step0_dirad_prob": step0["dirad_prob"],
                    "step0_mode": step0["selected_mode"],
                    "step0_pred_uks": step0["pred_is_uks"],
                    "step0_wall_s": step0["step0_wall_s"],
                }
            )

        row = run_sella_arm(
            sample_id=sid_tag, symbols=sp["symbols"], coords_init=coords_init,
            coords_ts=sp["coords_ts"], init_rmsd=init_rmsd, arm_name=arm_name,
            mode=mode, is_uks=uks_flag, enable_cf_guard=cf_guard,
            cf_probe_every=2, enable_rks_gap_cf_trigger=rks_gap_trigger,
            cf_gap_thresh_ev=args.cf_gap_thresh_ev, polish_soft_imag=args.polish_soft_imag,
            step0_dm=s_dm, step0_mol=s_mol, step0_extra_fock=s_extra,
            steps=args.steps, fmax=args.fmax, max_evals=args.max_evals,
            extra_meta=extra_meta,
        )
        append_jsonl_row(out_path, row)
        rows.append(row)
        done.add((sid_tag, arm_name))
        print(
            f"  {arm_name:<22s} opt={int(bool(row.get('opt_converged')))} cap={int(bool(row.get('budget_capped')))} "
            f"cert={row.get('saddle_certified')} s2={row.get('final_s2', 0):.3f} cf={row.get('cf_rescue_count', 0)} "
            f"fock={row.get('total_fock_evals')} scf_w={row.get('scf_wall_s', 0):.1f}s",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage D v2: Zero-Oracle Coarse 0.20 A & Balanced Midpoint Benchmark")
    ap.add_argument("--endpoints-npz", default="work/data/t1x_all_endpoints.npz")
    ap.add_argument("--test-records", default="work/data/t1x_uks_cpu_jfit/records.jsonl")
    ap.add_argument("--ckpt", default="work/models/jfit_t1x_train10k_v25/best_model.pt")
    ap.add_argument("--out", default="work/out/gpu_sella_coarse_realism_v25_zoracle.jsonl")
    ap.add_argument("--closed-recon", choices=["rsh_kpbe", "pure_pbe"], default="pure_pbe")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--fmax", type=float, default=0.03)
    ap.add_argument("--max-evals", type=int, default=150)
    ap.add_argument("--dirad-prob-thresh", type=float, default=0.15)
    ap.add_argument("--cf-gap-thresh-ev", type=float, default=5.5)
    ap.add_argument("--polish-soft-imag", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arm_names:
        _arm_spec(a)

    c_sel, d_sel = _select_20_sids(args.test_records)
    specs = load_t1x_triples_by_sid(args.endpoints_npz, c_sel + d_sel)
    out_path = Path(args.out)
    rows, done = load_resume_jsonl(out_path) if args.resume else ([], set())
    if not args.resume and out_path.exists():
        out_path.unlink()

    sad = ElementSADCache(method="atom")
    net, sym_to_z, _ = load_v25_model(args.ckpt)

    ordered = [(sv, False) for sv in c_sel] + [(sv, True) for sv in d_sel]
    print(f"[coarse_realism_v2] arms={arm_names} regime1={len(ordered)} done={len(done)}", flush=True)

    # Regime 1: 0.20 A generative-scale coarse TS perturbation
    for idx, (sv, is_dirad) in enumerate(ordered, 1):
        sp = specs[sv]
        sid_tag = f"{sp['sample_id']}@r020"
        if all((sid_tag, a) in done for a in arm_names):
            continue
        coords_init, init_rmsd = make_perturbed_coords(sp["coords_ts"], seed=7026 + sv, target_rmsd=0.20)
        print(f"\n[R020 {idx}/{len(ordered)}] {sid_tag} gt_dirad={int(is_dirad)} init_rmsd={init_rmsd:.4f}A", flush=True)
        _run_regime_item(
            sid_tag=sid_tag, sv=sv, is_dirad_gt=is_dirad, regime="coarse_0.20A",
            sp=sp, coords_init=coords_init, init_rmsd=init_rmsd, step0_seed=7026 + sv,
            arm_names=arm_names, args=args, sad=sad, net=net, sym_to_z=sym_to_z,
            out_path=out_path, rows=rows, done=done,
        )

    # Regime 2: Balanced Zero-GT Kabsch-aligned 0.5*(R+P) Midpoints (up to 6 closed + 6 dirad)
    def _pick_midpoints(sid_list: list[int], is_dirad_flag: bool, limit: int = 6):
        out_cands = []
        for sv in sid_list:
            sp = specs[sv]
            if "coords_r" not in sp or "coords_p" not in sp:
                continue
            mid, min_d = make_kabsch_midpoint(sp["coords_r"], sp["coords_p"])
            if min_d >= 0.70:
                _, _, mid_rmsd = kabsch_rmsd(mid, sp["coords_ts"])
                out_cands.append((sv, is_dirad_flag, mid, float(mid_rmsd), min_d))
            if len(out_cands) >= limit:
                break
        return out_cands

    mid_candidates = _pick_midpoints(c_sel, False, 6) + _pick_midpoints(d_sel, True, 6)
    print(f"\n[coarse_realism_v2] regime2_midpoint selected={len(mid_candidates)}", flush=True)
    for idx, (sv, is_dirad, coords_mid, mid_rmsd, min_d) in enumerate(mid_candidates, 1):
        sp = specs[sv]
        sid_tag = f"{sp['sample_id']}@midRP"
        if all((sid_tag, a) in done for a in arm_names):
            continue
        print(
            f"\n[MID_RP {idx}/{len(mid_candidates)}] {sid_tag} gt_dirad={int(is_dirad)} min_d={min_d:.3f}A ts_rmsd={mid_rmsd:.4f}A",
            flush=True,
        )
        _run_regime_item(
            sid_tag=sid_tag, sv=sv, is_dirad_gt=is_dirad, regime="midpoint_RP",
            sp=sp, coords_init=coords_mid, init_rmsd=mid_rmsd, step0_seed=8026 + sv,
            arm_names=arm_names, args=args, sad=sad, net=net, sym_to_z=sym_to_z,
            out_path=out_path, rows=rows, done=done,
            extra_regime_meta={"mid_min_dist_ang": min_d},
        )


if __name__ == "__main__":
    main()
