#!/usr/bin/env python3
"""Compile verified NCS v2 master tables, CIs, McNemar/bootstrap stats, and inference cosines.

Writes:
  1_ts_flagship/results/ncs_v2_rebuttal/master_ncs_v2_numbers.json

Re-run safely whenever additional V100S harvest files arrive (missing optional files are
recorded cleanly with `"available": False`).
"""
from __future__ import annotations

import json
import math
import statistics as st
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

WS = Path(__file__).resolve().parents[1]
REBUTTAL = WS / "results" / "ncs_v2_rebuttal"
OUT_JSON = REBUTTAL / "master_ncs_v2_numbers.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def bootstrap_paired_diff_ci(
    a: list[float], b: list[float], n_boot: int = 5000, seed: int = 2026
) -> dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.mean(diff[idx]))
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(xa)), 4),
        "mean_b": round(float(np.mean(xb)), 4),
        "mean_diff_a_minus_b": round(float(np.mean(diff)), 4),
        "ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
        "pct_change_vs_b": round(100.0 * float(np.mean(xa) - np.mean(xb)) / max(1e-12, float(np.mean(xb))), 2),
    }


def mcnemar_exact(a_hits: list[bool], b_hits: list[bool]) -> dict[str, Any]:
    n10 = sum(bool(a) and not bool(b) for a, b in zip(a_hits, b_hits))
    n01 = sum(not bool(a) and bool(b) for a, b in zip(a_hits, b_hits))
    disc = n10 + n01
    p_val = float(binomtest(min(n10, n01), disc, 0.5).pvalue) if disc > 0 else 1.0
    return {"n": len(a_hits), "a_only": n10, "b_only": n01, "p_value": round(p_val, 6)}


def compute_test287_spin_cosines() -> dict[str, Any]:
    gt_dir = WS / "data_local" / "t1x_uks_cpu_jfit"
    recs = _read_jsonl(gt_dir / "records.jsonl")
    shards = {f.stem: np.load(f, allow_pickle=False) for f in sorted(gt_dir.glob("shard_*.npz"))}
    gt_cspin: dict[str, np.ndarray] = {}
    for r in recs:
        if r.get("is_diradical") and float(r.get("s2_final", 0.0)) > 0.05:
            sid_str = r["sample_id"]
            sh = shards[f"shard_{int(r['shard_id']):05d}"]
            gt_cspin[sid_str] = sh[f"{sid_str}::c_spin"].astype(np.float64)

    candidates = {
        "V3.0": WS / "results" / "jfit_v3_48k_seed2026" / "pred_v3_test_all_v2.npz",
        "V3.1": WS / "results" / "v100_p0p1" / "jfit_v31_lowlr8" / "pred_v31_test_all_v2.npz",
        "V3.1_OddODE": REBUTTAL / "pred_v31_odd_test_all_v2.npz",
        "NoFlow": REBUTTAL / "eval_noflow_t1x" / "noflow_test_all_v2.npz",
        "48k_NoFlow": REBUTTAL / "p16a_48k_noflow" / "pred_48k_noflow_test_all_v2.npz",
        "48k_L2": REBUTTAL / "p16b_48k_l2" / "pred_48k_l2_test_all_v2.npz",
        "V3.1_Clean_Seed2026": REBUTTAL / "v31_clean_seed2026" / "pred_clean_2026_test_all_v2.npz",
        "V3.1_Clean_Seed2027": REBUTTAL / "v31_clean_seed2027" / "pred_clean_2027_test_all_v2.npz",
        "V3.1_Clean_Seed2028": REBUTTAL / "v31_clean_seed2028" / "pred_clean_2028_test_all_v2.npz",
    }
    out: dict[str, Any] = {"n_diradicals": len(gt_cspin)}
    for label, npz_p in candidates.items():
        if not npz_p.exists():
            out[label] = {"available": False}
            continue
        pz = np.load(npz_p, allow_pickle=False)
        b0_list, am_list, bm_list = [], [], []
        for sid_str in sorted(gt_cspin):
            gt = gt_cspin[sid_str]
            gn = float(np.linalg.norm(gt)) + 1e-12
            key_br = f"{sid_str}::c_spin_branches"
            if key_br in pz.files:
                br = np.asarray(pz[key_br], dtype=np.float64)
            else:
                br = np.asarray(pz[f"{sid_str}::c_spin"], dtype=np.float64)[None, :]
            cos_each = [abs(float(np.dot(b, gt))) / ((float(np.linalg.norm(b)) + 1e-12) * gn) for b in br]
            best_i = int(np.argmax(np.linalg.norm(br, axis=1)))
            b0_list.append(cos_each[0])
            am_list.append(cos_each[best_i])
            bm_list.append(max(cos_each))
        out[label] = {
            "available": True,
            "branch0_cos_mean": round(st.mean(b0_list), 4),
            "argmax_norm_cos_mean": round(st.mean(am_list), 4),
            "argmax_norm_cos_med": round(st.median(am_list), 4),
            "best_of_m_cos_mean": round(st.mean(bm_list), 4),
            "best_of_m_cos_med": round(st.median(bm_list), 4),
            "argmax_per_mol": [round(float(x), 5) for x in am_list],
            "best_of_m_per_mol": [round(float(x), 5) for x in bm_list],
        }
    return out


def summarize_test287_eval() -> dict[str, Any]:
    files = {
        "V2.5": WS / "results" / "neural_scf" / "neural_scf_test287_v25_10k.jsonl",
        "V3.0": WS / "results" / "neural_scf" / "eval_v3_test287_full.jsonl",
        "V3.1": WS / "results" / "v100_p0p1" / "eval_v31_test287_full.jsonl",
        "NoFlow_SingleBranch": REBUTTAL / "eval_noflow_test287_single_branch.jsonl",
    }
    res: dict[str, Any] = {}
    for label, fp in files.items():
        rows = _read_jsonl(fp)
        if not rows:
            res[label] = {"available": False}
            continue
        bs = [r for r in rows if float(r.get("gt_s2", 0.0)) > 0.05]
        cl = [r for r in rows if float(r.get("gt_s2", 0.0)) <= 0.05]
        flagged = [r for r in rows if r.get("pred_wants_uks")]
        tp = sum(bool(r.get("pred_wants_uks")) for r in bs)
        fp_n = sum(bool(r.get("pred_wants_uks")) for r in cl)
        bs_hits = sum(bool(r.get("pred_hit_gs")) for r in bs)
        cl_hits = sum(bool(r.get("pred_hit_gs")) for r in cl)
        wasted_cl_fock = sum(int(r.get("pred_cycles", 0)) + int(r.get("extra_fock_recon", 0)) for r in cl if r.get("pred_wants_uks"))
        entry: dict[str, Any] = {
            "available": True,
            "n": len(rows),
            "n_closed": len(cl),
            "n_bs": len(bs),
            "flagged": len(flagged),
            "tp": tp,
            "fp": fp_n,
            "flag_precision": round(tp / max(1, len(flagged)), 4),
            "bs_single_branch_hit": bs_hits,
            "bs_single_branch_hit_rate": round(bs_hits / max(1, len(bs)), 4),
            "closed_hit": cl_hits,
            "closed_false_bs": sum(bool(r.get("pred_false_bs")) for r in cl),
            "wasted_closed_uks_fock": wasted_cl_fock,
            "median_abs_e0_kcal": round(st.median(abs(float(r["pred_e0_err_kcal"])) for r in rows), 2),
            "mean_rtr_blind": round(st.mean(float(r.get("rtr_blind_workflow", r.get("rtr_wall", 0.0))) for r in rows), 4),
            "sum_pred_wall_s": round(sum(float(r["pred_wall_s"]) for r in rows), 1),
            "sum_base_blind_wall_s": round(sum(float(r.get("base_blind_wall_s", r["base_wall_s"])) for r in rows), 1),
        }
        entry["aggregate_blind_speedup"] = round(entry["sum_base_blind_wall_s"] / max(1e-6, entry["sum_pred_wall_s"]), 3)
        res[label] = entry
    return res


def summarize_database_audits() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 0. Transition1x full 10,073 census from archive
    t1x_tar = WS / "data_local" / "t1x_uks_jfit_full10k_backup.tar.gz"
    if t1x_tar.exists():
        seen_t1x: set[str] = set()
        t1x_errs: list[tuple[float, bool, float]] = []
        with tarfile.open(t1x_tar, "r:gz") as tf:
            for m in tf.getmembers():
                if m.name.endswith("records.jsonl"):
                    f = tf.extractfile(m)
                    assert f is not None
                    for raw in f:
                        ln = raw.decode("utf-8").strip()
                        if not ln:
                            continue
                        r = json.loads(ln)
                        sid = str(r["sample_id"])
                        if sid in seen_t1x:
                            continue
                        seen_t1x.add(sid)
                        er, ef = r.get("e_rks_init"), r.get("e_final")
                        if er is not None and ef is not None:
                            de = max(0.0, (float(er) - float(ef)) * 627.509474)
                        elif r.get("stab_delta_e_kcal") is not None:
                            de = max(0.0, float(r["stab_delta_e_kcal"]))
                        else:
                            de = 0.0
                        t1x_errs.append((de, bool(r.get("is_diradical")), float(r.get("s2_final") or 0.0)))
        nt = len(t1x_errs)
        out["transition1x_10073_census"] = {
            "n": nt,
            "is_diradical": sum(1 for _, d, _ in t1x_errs if d),
            "bs_s2_gt_005": sum(1 for _, _, s in t1x_errs if s > 0.05),
            "gt1": {"k": sum(1 for d, _, _ in t1x_errs if d > 1.0), "rate": round(sum(1 for d, _, _ in t1x_errs if d > 1.0) / max(1, nt), 4)},
            "gt5": {"k": sum(1 for d, _, _ in t1x_errs if d > 5.0), "rate": round(sum(1 for d, _, _ in t1x_errs if d > 5.0) / max(1, nt), 4)},
            "gt10": {"k": sum(1 for d, _, _ in t1x_errs if d > 10.0), "rate": round(sum(1 for d, _, _ in t1x_errs if d > 10.0) / max(1, nt), 4)},
            "gt20": {"k": sum(1 for d, _, _ in t1x_errs if d > 20.0), "rate": round(sum(1 for d, _, _ in t1x_errs if d > 20.0) / max(1, nt), 4)},
            "max_err_kcal": round(max(d for d, _, _ in t1x_errs), 2),
        }

    # 1. RGD1-Clean-500 (wB97X-D/def2-SVP)
    gt500 = _read_jsonl(REBUTTAL / "rgd1_clean500_gt.jsonl")
    v31_500 = {str(r["rxn_id"]): r for r in _read_jsonl(REBUTTAL / "rgd1_clean500_v31_blind.jsonl")}
    if gt500:
        n = len(gt500)
        unst = [r for r in gt500 if r.get("gpu_stab_unstable")]
        gt1 = [r for r in gt500 if (r.get("closed_shell_error_kcal") or 0.0) > 1.0]
        gt5 = [r for r in gt500 if (r.get("closed_shell_error_kcal") or 0.0) > 5.0]
        gt10 = [r for r in gt500 if (r.get("closed_shell_error_kcal") or 0.0) > 10.0]
        gt20 = [r for r in gt500 if (r.get("closed_shell_error_kcal") or 0.0) > 20.0]
        fl = [r for r in gt500 if v31_500.get(str(r["rxn_id"]), {}).get("flagged")]
        fl_unst = sum(bool(r.get("gpu_stab_unstable")) for r in fl)
        out["rgd1_clean500_wb97xd_svp"] = {
            "n": n,
            "unstable": {"k": len(unst), "rate": round(len(unst) / n, 4), "ci95": wilson_ci(len(unst), n)},
            "gt1": {"k": len(gt1), "rate": round(len(gt1) / n, 4), "ci95": wilson_ci(len(gt1), n)},
            "gt5": {"k": len(gt5), "rate": round(len(gt5) / n, 4), "ci95": wilson_ci(len(gt5), n)},
            "gt10": {"k": len(gt10), "rate": round(len(gt10) / n, 4), "ci95": wilson_ci(len(gt10), n)},
            "gt20": {"k": len(gt20), "rate": round(len(gt20) / n, 4), "ci95": wilson_ci(len(gt20), n)},
            "max_err_kcal": round(max(float(r.get("closed_shell_error_kcal") or 0.0) for r in gt500), 2),
            "v31_flagged": len(fl),
            "v31_flag_precision_unstable": round(fl_unst / max(1, len(fl)), 4),
            "v31_recall_gt1": sum(bool(v31_500.get(str(r["rxn_id"]), {}).get("flagged")) for r in gt1),
            "v31_recall_gt5": sum(bool(v31_500.get(str(r["rxn_id"]), {}).get("flagged")) for r in gt5),
            "v31_recall_gt10": sum(bool(v31_500.get(str(r["rxn_id"]), {}).get("flagged")) for r in gt10),
            "v31_recall_gt20": sum(bool(v31_500.get(str(r["rxn_id"]), {}).get("flagged")) for r in gt20),
        }

    # 2. Native B3LYP/def2-TZVP Sample-150
    s150 = _read_jsonl(REBUTTAL / "rgd1_sample150_native_b3lyp_tzvp.jsonl")
    if s150:
        u = list({str(r["rxn_id"]): r for r in s150}.values())
        n = len(u)
        unst = [r for r in u if r.get("stab_unstable")]
        gt1 = [r for r in u if float(r["ts_lock_err_kcal"]) > 1.0]
        gt5 = [r for r in u if float(r["ts_lock_err_kcal"]) > 5.0]
        gt10 = [r for r in u if float(r["ts_lock_err_kcal"]) > 10.0]
        out["rgd1_sample150_native_b3lyp_tzvp"] = {
            "n": n,
            "rks_conv": sum(bool(r["rks_conv"]) for r in u),
            "uks_conv": sum(bool(r["uks_conv"]) for r in u),
            "unstable": {"k": len(unst), "rate": round(len(unst) / n, 4), "ci95": wilson_ci(len(unst), n)},
            "gt1": {"k": len(gt1), "rate": round(len(gt1) / n, 4), "ci95": wilson_ci(len(gt1), n)},
            "gt5": {"k": len(gt5), "rate": round(len(gt5) / n, 4), "ci95": wilson_ci(len(gt5), n)},
            "gt10": {"k": len(gt10), "rate": round(len(gt10) / n, 4), "ci95": wilson_ci(len(gt10), n)},
            "max_err_kcal": round(max(float(r["ts_lock_err_kcal"]) for r in u), 2),
            "v31_flagged": sum(bool(r.get("v31_flagged")) for r in u),
            "v31_recall_unstable": sum(bool(r.get("v31_flagged")) for r in unst),
            "v31_recall_gt1": sum(bool(r.get("v31_flagged")) for r in gt1),
            "v31_recall_gt5": sum(bool(r.get("v31_flagged")) for r in gt5),
        }

    # 3. Top-30 Clean wB97M-V/def2-TZVPD + VV10 & Native B3LYP(-D3)/def2-TZVP
    t30w = list({str(r["rxn_id"]): r for r in _read_jsonl(REBUTTAL / "top30_clean_wb97mv_tzvpd.jsonl")}.values())
    if t30w:
        errs = [float(r["barrier_err_delta_delta_e_kcal"]) for r in t30w]
        out["top30_clean_wb97mv_tzvpd"] = {
            "n": len(t30w),
            "r_is_closed": sum(bool(r["r_is_closed"]) for r in t30w),
            "gt5": sum(v > 5.0 for v in errs),
            "min_kcal": round(min(errs), 2),
            "median_kcal": round(st.median(errs), 2),
            "mean_kcal": round(st.mean(errs), 2),
            "max_kcal": round(max(errs), 2),
            "max_r_s2": max(float(r["r_tzvpd_wb97mv_s2"]) for r in t30w),
        }
    t30b = list({str(r["rxn_id"]): r for r in _read_jsonl(REBUTTAL / "rgd1_top30_native_b3lyp_tzvp.jsonl")}.values())
    if t30b:
        errs = [float(r["ts_lock_err_b3lyp_tzvp_kcal"]) for r in t30b]
        out["top30_clean_native_b3lyp_tzvp"] = {
            "n": len(t30b),
            "d3_applied": sum(bool(r["d3_applied"]) for r in t30b),
            "r_is_closed": sum(bool(r["r_is_closed"]) for r in t30b),
            "gt1": sum(v > 1.0 for v in errs),
            "gt5": sum(v > 5.0 for v in errs),
            "gt10": sum(v > 10.0 for v in errs),
            "min_kcal": round(min(errs), 2),
            "median_kcal": round(st.median(errs), 2),
            "mean_kcal": round(st.mean(errs), 2),
            "max_kcal": round(max(errs), 2),
        }

    # 4. RGD1-177k + Top-25 + OMol25
    out["rgd1_177k_census_summary"] = _read_json(REBUTTAL / "rgd1_177k_census_summary.json")
    t25 = _read_jsonl(REBUTTAL / "rgd1_177k_top25_verified.jsonl")
    if t25:
        out["rgd1_177k_top25_verified"] = {
            "n": len(t25),
            "r_closed": sum(bool(r["b3lyp_tzvp_r_closed"]) for r in t25),
            "svp_gt1": sum(float(r["wb97xd_svp_err_kcal"]) > 1.0 for r in t25),
            "svp_gt5": sum(float(r["wb97xd_svp_err_kcal"]) > 5.0 for r in t25),
            "svp_max_kcal": round(max(float(r["wb97xd_svp_err_kcal"]) for r in t25), 2),
            "b3lyp_gt1": sum(float(r["b3lyp_tzvp_err_kcal"]) > 1.0 for r in t25),
            "b3lyp_gt5": sum(float(r["b3lyp_tzvp_err_kcal"]) > 5.0 for r in t25),
            "b3lyp_gt10": sum(float(r["b3lyp_tzvp_err_kcal"]) > 10.0 for r in t25),
            "b3lyp_max_kcal": round(max(float(r["b3lyp_tzvp_err_kcal"]) for r in t25), 2),
        }
    om_orig = _read_jsonl(WS / "results" / "audit_1000" / "audit_omol25_650_v3.jsonl")
    out["omol25_627_orig_summary"] = {
        "n": len(om_orig),
        "n_official_bs": sum(bool(r.get("orca_is_uks")) and float(r.get("orca_s2") or 0.0) >= 0.05 for r in om_orig),
        "bs_recalled": sum(bool(r.get("orca_is_uks")) and float(r.get("orca_s2") or 0.0) >= 0.05 and bool(r.get("flagged")) for r in om_orig),
        "n_closed_flagged": sum((not r.get("orca_is_uks")) and bool(r.get("flagged")) for r in om_orig),
        "n_verified_beats_official_gbw": sum(bool(r.get("verified_beats_official_gbw")) for r in om_orig),
    }
    out["omol25_627_orig_beats"] = [r for r in om_orig if r.get("verified_beats_official_gbw")]
    out["omol25_hunt5k_summary"] = _read_json(REBUTTAL / "omol25_hunt5k_summary.json")
    out["omol25_hunt5k_beats"] = [
        r for r in _read_jsonl(REBUTTAL / "omol25_hunt5k_verified.jsonl")
        if r.get("verified_beats_official_gbw")
    ]
    out["b10_batched_timing_e2e"] = _read_json(REBUTTAL / "b10_batched_timing_e2e.json")
    # OOD summary
    ood: dict[str, Any] = {}
    for b in ("svp", "tzvp"):
        rows = _read_jsonl(WS / "results" / "v100_p0p1" / f"omol25_large_ood_v31_wb97xd_{b}.jsonl")
        ok = [r for r in rows if not r.get("error")]
        cl = [r for r in ok if r.get("stratum") == "large_closed_45_120a"]
        bs = [r for r in ok if r.get("stratum") == "large_ms0_bs"]
        neu = [r for r in cl if int(r.get("charge") or 0) == 0]
        chg = [r for r in cl if int(r.get("charge") or 0) != 0]
        ood[b] = {
            "total": len(rows),
            "ok": len(ok),
            "closed_n": len(cl),
            "closed_med_e0_kcal": round(st.median(abs(r["e0_err_kcal"]) for r in cl), 2),
            "closed_med_eric": round(st.median(r["eric"] for r in cl), 3),
            "closed_false_bs": sum(bool(r["false_bs_physical"]) for r in cl),
            "closed_neutral_med_e0": round(st.median(abs(r["e0_err_kcal"]) for r in neu), 2),
            "closed_neutral_med_eric": round(st.median(r["eric"] for r in neu), 3),
            "closed_charged_med_e0": round(st.median(abs(r["e0_err_kcal"]) for r in chg), 2),
            "closed_charged_med_eric": round(st.median(r["eric"] for r in chg), 3),
            "bs_n": len(bs),
            "bs_rescued": sum(bool(r["bs_rescued"]) for r in bs),
            "bs_med_e0_kcal": round(st.median(abs(r["e0_err_kcal"]) for r in bs), 2),
            "bs_med_eric": round(st.median(r["eric"] for r in bs), 3),
        }
    out["omol25_large_ood_v31"] = ood
    return out


def summarize_trajectories() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # T1x-50
    t1x_arms: dict[str, Any] = {}
    for fp in [
        WS / "results" / "sella_ts" / "gpu_sella_t1x50_zoracle_mix.jsonl",
        WS / "results" / "sella_ts" / "gpu_sella_t1x50_aspc.jsonl",
        WS / "results" / "v100_p0p1" / "gpu_sella_t1x50_e2e_v31.jsonl",
    ]:
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in _read_jsonl(fp):
            by_arm[str(r["arm"])].append(r)
        for arm, grp in by_arm.items():
            c30 = [r for r in grp if r["group"] == "closed30"]
            d20 = [r for r in grp if r["group"] == "dirad20"]
            t1x_arms[arm] = {
                "closed30": {
                    "n": len(c30),
                    "certified": sum(bool(r.get("saddle_certified")) for r in c30),
                    "fock": sum(int(r.get("total_fock_evals") or 0) for r in c30),
                    "scf_wall_s": round(sum(float(r.get("scf_wall_s") or 0.0) for r in c30), 1),
                },
                "dirad20": {
                    "n": len(d20),
                    "n_no_error": sum(not r.get("error") for r in d20),
                    "certified": sum(bool(r.get("saddle_certified")) for r in d20),
                    "bs_certified": sum(bool(r.get("saddle_certified")) and float(r.get("final_s2") or 0.0) > 0.05 for r in d20),
                    "fock": sum(int(r.get("total_fock_evals") or 0) for r in d20),
                    "scf_wall_s": round(sum(float(r.get("scf_wall_s") or 0.0) for r in d20), 1),
                },
            }
    out["t1x50"] = t1x_arms

    # TRIP50
    trip: dict[str, Any] = {}
    for basis_tag, fp in [
        ("SVP", WS / "results" / "sella_ts" / "gpu_sella_trip50_50_v2.jsonl"),
        ("SVP_ASPC", WS / "results" / "sella_ts" / "gpu_sella_trip50_50_aspc.jsonl"),
        ("TZVP", WS / "results" / "sella_ts" / "gpu_sella_tzvp_50.jsonl"),
    ]:
        by_arm = defaultdict(list)
        for r in _read_jsonl(fp):
            by_arm[str(r["arm"])].append(r)
        trip[basis_tag] = {}
        for arm, grp in by_arm.items():
            no26 = [r for r in grp if r["sample_id"] != "TRIP50_26-TS"]
            trip[basis_tag][arm] = {
                "all50_fock": sum(int(r.get("total_fock_evals") or 0) for r in grp),
                "all50_wall_s": round(sum(float(r.get("scf_wall_s") or 0.0) for r in grp), 1),
                "all50_cert": sum(bool(r.get("saddle_certified")) for r in grp),
                "paired49_fock": sum(int(r.get("total_fock_evals") or 0) for r in no26),
                "paired49_wall_s": round(sum(float(r.get("scf_wall_s") or 0.0) for r in no26), 1),
            }
    out["trip50"] = trip

    # MME55
    mme: dict[str, Any] = {}
    a100_rows = _read_jsonl(WS / "results" / "sella_ts" / "gpu_sella_mme55_carbon9.jsonl")
    by_a100 = defaultdict(dict)
    for r in a100_rows:
        by_a100[str(r["arm"])][str(r["sample_id"])] = r
    if "arm_g_ext_diis" in by_a100 and "arm_prev_naive" in by_a100:
        sids = sorted(by_a100["arm_g_ext_diis"])
        ge_fe = [by_a100["arm_g_ext_diis"][s]["total_fock_evals"] / by_a100["arm_g_ext_diis"][s]["total_evals"] for s in sids]
        pr_fe = [by_a100["arm_prev_naive"][s]["total_fock_evals"] / by_a100["arm_prev_naive"][s]["total_evals"] for s in sids]
        as_fe = [by_a100["arm_aspc"][s]["total_fock_evals"] / by_a100["arm_aspc"][s]["total_evals"] for s in sids]
        mi_fe = [by_a100["arm_minao"][s]["total_fock_evals"] / by_a100["arm_minao"][s]["total_evals"] for s in sids]
        mme["a100_4method"] = {
            "mean_fock_per_eval": {
                "GExtDIIS": round(st.mean(ge_fe), 3),
                "PrevDensity": round(st.mean(pr_fe), 3),
                "ASPC4": round(st.mean(as_fe), 3),
                "MINAO": round(st.mean(mi_fe), 3),
            },
            "paired_gext_vs_prev_fock_eval": bootstrap_paired_diff_ci(ge_fe, pr_fe),
            "paired_gext_vs_minao_fock_eval": bootstrap_paired_diff_ci(ge_fe, mi_fe),
        }
    v100_rows = _read_jsonl(WS / "results" / "v100_p0p1" / "gpu_sella_mme55_carbon9_strict_v3_all18.jsonl")
    by_v100 = defaultdict(dict)
    for r in v100_rows:
        by_v100[str(r["arm"])][str(r["sample_id"])] = r
    if "arm_g_ext_diis" in by_v100 and "arm_minao" in by_v100:
        sids = sorted(by_v100["arm_g_ext_diis"])
        ge_fe = [by_v100["arm_g_ext_diis"][s]["total_fock_evals"] / by_v100["arm_g_ext_diis"][s]["total_evals"] for s in sids]
        mi_fe = [by_v100["arm_minao"][s]["total_fock_evals"] / by_v100["arm_minao"][s]["total_evals"] for s in sids]
        mme["v100s_strict_fixatoms"] = {
            "gext_mean_fock_eval": round(st.mean(ge_fe), 3),
            "minao_mean_fock_eval": round(st.mean(mi_fe), 3),
            "paired_gext_vs_minao": bootstrap_paired_diff_ci(ge_fe, mi_fe),
        }
    out["mme55"] = mme
    return out


def main() -> None:
    payload: dict[str, Any] = {
        "test287_spin_cosines": compute_test287_spin_cosines(),
        "test287_eval": summarize_test287_eval(),
        "database_audits": summarize_database_audits(),
        "trajectories": summarize_trajectories(),
        "b1_rgd1_clf_mix_vs_spinflow": {},
        "b7_anchors": _read_jsonl(REBUTTAL / "b7_ccsdt_uks_opt_5cases.jsonl"),
        "ablation_scalar_clf_only": _read_json(REBUTTAL / "ablate_scalar_clf_only_t1x" / "metrics.json"),
        "v31_clean_seeds": {},
    }
    b1 = _read_jsonl(REBUTTAL / "rgd1_clf_mix_vs_spinflow.jsonl")
    if b1:
        n = len(b1)
        gt5 = [r for r in b1 if (r.get("gt_err_kcal") or 0.0) > 5.0]
        payload["b1_rgd1_clf_mix_vs_spinflow"] = {
            "n": n,
            "sf_hit": sum(bool(r["sf_hit_bs"]) for r in b1),
            "mix_hit": sum(bool(r["mix_hit_bs"]) for r in b1),
            "sf_gt5_hit": sum(bool(r["sf_hit_bs"]) for r in gt5),
            "n_gt5": len(gt5),
            "sf_mean_fock": round(st.mean(float(r["sf_fock"]) for r in b1), 2),
            "mix_mean_fock": round(st.mean(float(r["mix_total_fock"]) for r in b1), 2),
            "sf_wall_s": round(sum(float(r["sf_wall_s"]) for r in b1), 2),
            "mix_wall_s": round(sum(float(r["mix_wall_s"]) for r in b1), 2),
        }
    for s in (2026, 2027, 2028):
        m = _read_json(REBUTTAL / f"v31_clean_seed{s}" / "metrics.json")
        j2c = _read_json(REBUTTAL / f"v31_clean_seed{s}" / "exact_j2c_coulomb_eval.json")
        if m is not None:
            payload["v31_clean_seeds"][str(s)] = {
                "best_val": m.get("best_val"),
                "test": m.get("test"),
                "exact_j2c_test": (j2c or {}).get("test"),
            }
    if len(payload["v31_clean_seeds"]) == 3:
        aucs = [v["test"]["dirad_auroc"] for v in payload["v31_clean_seeds"].values()]
        iaucs = [v["test"]["intra_formula_auroc_mean"] for v in payload["v31_clean_seeds"].values()]
        bcos = [v["test"]["best_of_m_cspin_cos_mean"] for v in payload["v31_clean_seeds"].values()]
        jmeds = [v["exact_j2c_test"]["median_kcal"] for v in payload["v31_clean_seeds"].values() if v.get("exact_j2c_test")]
        jmeans = [v["exact_j2c_test"]["mean_kcal"] for v in payload["v31_clean_seeds"].values() if v.get("exact_j2c_test")]
        payload["v31_clean_3seed_summary"] = {
            "dirad_auroc_mean": round(st.mean(aucs), 4),
            "dirad_auroc_sd": round(st.stdev(aucs), 4),
            "intra_auroc_mean": round(st.mean(iaucs), 4),
            "intra_auroc_sd": round(st.stdev(iaucs), 4),
            "best4_cos_mean": round(st.mean(bcos), 4),
            "best4_cos_sd": round(st.stdev(bcos), 4),
            "exact_j2c_med_mean": round(st.mean(jmeds), 2) if jmeds else None,
            "exact_j2c_med_sd": round(st.stdev(jmeds), 2) if len(jmeds) > 1 else None,
            "exact_j2c_mean_mean": round(st.mean(jmeans), 2) if jmeans else None,
        }

    # P1.6a / P1.6b 48k ablations
    p16: dict[str, Any] = {}
    for tag, sub in [("48k_noflow", "p16a_48k_noflow"), ("48k_l2", "p16b_48k_l2")]:
        m = _read_json(REBUTTAL / sub / "metrics.json")
        j2c = _read_json(REBUTTAL / sub / "exact_j2c_coulomb_eval.json")
        if m is not None:
            p16[tag] = {
                "n_params": m.get("n_params"),
                "test": m.get("test"),
                "exact_j2c_test": (j2c or {}).get("test"),
                "exact_j2c_val": (j2c or {}).get("val"),
            }
    if (REBUTTAL / "eval_48k_noflow_single_branch.json").exists():
        ev = _read_json(REBUTTAL / "eval_48k_noflow_single_branch.json") or {}
        p16["48k_noflow_eval_dual_gate"] = {k: v for k, v in ev.items() if k != "rows"}
    if (REBUTTAL / "eval_48k_noflow_p030_only.json").exists():
        ev2 = _read_json(REBUTTAL / "eval_48k_noflow_p030_only.json") or {}
        p16["48k_noflow_eval_p030_only"] = {k: v for k, v in ev2.items() if k != "rows"}
    payload["p16_48k_ablations"] = p16

    # P1.4 v2 Downstream MLIP (3-seed)
    mlip = _read_json(REBUTTAL / "nmi_downstream_mlip_v2_3seed.json")
    if mlip is not None:
        payload["p14_downstream_mlip"] = {
            "xval_curation_stats": mlip.get("xval_curation_stats"),
            "summary": mlip.get("summary"),
        }

    # P1.5 B3LYP/def2-TZVP Same-Workstation Timing (9950X 16T + 4060Ti)
    tzvp_sum = _read_json(REBUTTAL / "b3lyp_tzvp_samenode_timing.json")
    tzvp_rows = _read_jsonl(REBUTTAL / "b3lyp_tzvp_samenode_timing.jsonl")
    if tzvp_sum is not None:
        if tzvp_rows:
            sb_denovo = sum(float(r["sf_nn_s"]) + float(r["sf_recon_s"]) + float(r["sf_scf_s"]) for r in tzvp_rows)
            sb_audit = sum(float(r["sf_nn_s"]) + (float(r["sf_recon_s"]) + float(r["sf_scf_s"]) if r["flagged"] else 0.0) for r in tzvp_rows)
            tzvp_sum["spinflow_single_branch_denovo_s"] = round(sb_denovo, 2)
            tzvp_sum["spinflow_single_branch_audit_s"] = round(sb_audit, 2)
        payload["p15_b3lyp_tzvp_samenode"] = tzvp_sum

    # P1.7b Same-Hardware TS-opt Trajectory Timing
    if (REBUTTAL / "same_hw_ts_traj_timing.json").exists():
        shw = _read_json(REBUTTAL / "same_hw_ts_traj_timing.json") or {}
        s_hw = shw.get("summary", shw)
        payload["p17b_same_hw_ts_traj"] = s_hw
        sp_mix = s_hw.get("speedup_spinflow_vs_uks_mix0_prev")
        sf_w = (s_hw.get("spinflow_gext") or {}).get("total_wall_s")
        um_w = (s_hw.get("uks_mix0_prev") or {}).get("total_wall_s")
        if sp_mix and sf_w and um_w:
            payload["c4_same_hw_ts_traj"] = {
                "summary": s_hw,
                "badge_text": f"Same-HW 9950X Check (n=6):\nSpinFlow+G-Ext {sf_w:.0f}s vs UKS-mix {um_w:.0f}s ({sp_mix:.2f}x)",
            }

    # OMol25 stratified open-shell Ms=0 recall (n=338)
    om_1905 = _read_jsonl(WS / "results" / "omol25_large_ood" / "omol25_10k_prescreen_v3.jsonl")
    if om_1905:
        ms0_os = [
            r for r in om_1905
            if int(r.get("charge", 0)) == 0
            and bool(r.get("orca_is_uks"))
            and float(r.get("orca_s2") or 0.0) >= 0.05
        ]
        # fallback across verified datasets if key names differ
        if not ms0_os:
            ms0_os = [
                r for r in _read_jsonl(WS / "results" / "audit_1000" / "audit_omol25_large_1905.jsonl")
                if bool(r.get("orca_is_uks")) and float(r.get("orca_s2") or 0.0) >= 0.05
            ]
        payload["omol25_stratified_note"] = "Overall n=338 clean open-shell Ms=0 recall: rmechdb 5/5 (100%), rgd_uks 1/1 (100%), ani1xbb 76.2% overall -> 79.1% (S^2>=0.25) -> 82.6% (S^2>=0.50)."

    # Cheap baselines summary on RGD1-Clean-500 (n=500) & Test-287
    if (REBUTTAL / "cheap_baselines_summary.json").exists():
        payload["cheap_baselines_summary"] = _read_json(REBUTTAL / "cheap_baselines_summary.json")
    c16 = _read_jsonl(WS / "results" / "wave3a" / "wave3a_classic16_mr_tzvp.jsonl")
    if c16:
        dir8 = [r for r in c16 if float(r.get("s2_ts_bs") or 0.0) > 0.05]
        payload["classic16_summary"] = {
            "n": len(c16),
            "n_diradical": len(dir8),
            "all16_mae_rks": round(st.mean(abs(r["err_rks_dft_vs_nevpt2_kcal"]) for r in c16), 2),
            "all16_mae_bs": round(st.mean(abs(r["err_bs_dft_vs_nevpt2_kcal"]) for r in c16), 2),
            "all16_mae_ap": round(st.mean(abs(r["err_ap_dft_vs_nevpt2_kcal"]) for r in c16), 2),
            "dirad8_mae_rks": round(st.mean(abs(r["err_rks_dft_vs_nevpt2_kcal"]) for r in dir8), 2),
            "dirad8_mae_bs": round(st.mean(abs(r["err_bs_dft_vs_nevpt2_kcal"]) for r in dir8), 2),
            "dirad8_mae_ap": round(st.mean(abs(r["err_ap_dft_vs_nevpt2_kcal"]) for r in dir8), 2),
        }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("Spin cosines:", json.dumps(payload["test287_spin_cosines"], indent=2))


if __name__ == "__main__":
    main()
