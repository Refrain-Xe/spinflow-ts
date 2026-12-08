#!/usr/bin/env python3
"""Step 1: Strict reaction-level zero-leakage audit + zero-OMol25/zero-RGD1 V2.5 blind RGD1 eval.

Checks:
  1. Reaction-level & sample-level overlap between V3/V3.1 train shards (train_chunk_00..14),
     val shard (train_chunk_15), T1x-10k train/val/Test-287, and all audit sets:
       - RGD1-500 (including Top-30)
       - OMol25-627
       - OMol25-10k-hunt top-80
       - OMol25-Large-OOD
  2. Clean subset metrics (exact MR_<id>_<sub> disjoint AND parent MR_<id> disjoint) with
     10,000-bootstrap 95% CIs.
  3. Zero-leakage cross-database blind inference using pure-T1x V2.5 (`has_rp=0`, <=7 heavy-atom
     training domain) on RGD1-500 (>=8 heavy atoms).
"""
from __future__ import annotations

import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE / "remote_ref") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))

from equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema  # noqa: E402

PAT_RGD = re.compile(r"rgd_uks__(MR_\d+_\d+)_")
PAT_RGD_PARENT = re.compile(r"^(MR_\d+)_\d+$")
PAT_TRAIL_QM = re.compile(r"_(-?\d+)_(\d+)$")


def extract_rxn_keys(identifier: str) -> dict[str, str | None]:
    """Extract subset, exact reaction key, and parent reaction key from an OMol25/RGD1/T1x ID."""
    s = str(identifier).strip()
    m_rgd = PAT_RGD.search(s)
    if m_rgd:
        exact = m_rgd.group(1)
        mp = PAT_RGD_PARENT.match(exact)
        return {"subset": "rgd_uks", "exact": exact, "parent": mp.group(1) if mp else exact}
    if s.startswith("MR_"):
        mp = PAT_RGD_PARENT.match(s)
        return {"subset": "rgd1", "exact": s, "parent": mp.group(1) if mp else s}

    # General OMol25 sample_id or rel_path: e.g. OMol25_00001_t12_rmech__rmechdb__rxn123_4_0_1
    parts = s.split("__")
    if len(parts) >= 3:
        subset = parts[-2]
        tail = parts[-1]
        tail_no_qm = PAT_TRAIL_QM.sub("", tail)
        # Drop trajectory step index (_step<k> or _<digits>) for rmechdb/pmechdb only; aniBB_006_123127 is already a unique molecule ID
        if subset in ("rmechdb", "pmechdb"):
            parent = re.sub(r"_step\d+$", "", tail_no_qm)
        else:
            parent = tail_no_qm
        return {"subset": subset, "exact": f"{subset}::{tail_no_qm}", "parent": f"{subset}::{parent}"}
    return {"subset": "other", "exact": s, "parent": s}


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    return float((pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def compute_pr_auc(labels: list[int], scores: list[float]) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord == 1)
    prec = tp / np.arange(1, len(y_ord) + 1)
    return float(np.sum(prec[y_ord == 1]) / n_pos)


def bootstrap_prop_ci(flags: list[int] | np.ndarray, n_boot: int = 10000, seed: int = 20261205) -> dict[str, Any]:
    arr = np.asarray(flags, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"k": 0, "n": 0, "rate": 0.0, "ci95": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"k": int(arr.sum()), "n": int(n), "rate": float(arr.mean()), "ci95": [float(lo), float(hi)]}


def scan_v3_tarballs() -> tuple[dict[str, Any], dict[str, Any]]:
    train_exact_rgd: set[str] = set()
    train_parent_rgd: set[str] = set()
    train_exact_omol: set[str] = set()
    train_parent_omol: set[str] = set()
    train_sids: set[str] = set()
    val_exact_rgd: set[str] = set()
    val_parent_rgd: set[str] = set()
    val_exact_omol: set[str] = set()
    val_parent_omol: set[str] = set()
    val_sids: set[str] = set()
    tier_counts = Counter()
    subset_counts = Counter()
    n_train = n_val = 0

    for idx in range(16):
        tgz = WORKSPACE / f"data_local/v3_jfit/train_chunk_{idx:02d}.tgz"
        is_val = idx == 15
        with tarfile.open(tgz, "r:gz") as tf:
            mem = tf.getmember(f"train_chunk_{idx:02d}/records.jsonl")
            f = tf.extractfile(mem)
            assert f is not None
            for raw in f:
                ln = raw.decode("utf-8").strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                sid = str(rec.get("sample_id", ""))
                src = str(rec.get("source_dir", ""))
                keys = extract_rxn_keys(sid)
                if not is_val:
                    n_train += 1
                    tier_counts[str(rec.get("tier", ""))] += 1
                    subset_counts[str(keys["subset"])] += 1
                    train_sids.add(src)
                    if keys["subset"] == "rgd_uks":
                        train_exact_rgd.add(str(keys["exact"]))
                        train_parent_rgd.add(str(keys["parent"]))
                    else:
                        train_exact_omol.add(str(keys["exact"]))
                        train_parent_omol.add(str(keys["parent"]))
                else:
                    n_val += 1
                    val_sids.add(src)
                    if keys["subset"] == "rgd_uks":
                        val_exact_rgd.add(str(keys["exact"]))
                        val_parent_rgd.add(str(keys["parent"]))
                    else:
                        val_exact_omol.add(str(keys["exact"]))
                        val_parent_omol.add(str(keys["parent"]))

    return (
        {
            "n_train": n_train,
            "n_val": n_val,
            "tier_counts": dict(tier_counts),
            "subset_counts": dict(subset_counts),
            "train_exact_rgd": train_exact_rgd,
            "train_parent_rgd": train_parent_rgd,
            "train_exact_omol": train_exact_omol,
            "train_parent_omol": train_parent_omol,
            "train_sids": train_sids,
            "val_exact_rgd": val_exact_rgd,
            "val_parent_rgd": val_parent_rgd,
            "val_exact_omol": val_exact_omol,
            "val_parent_omol": val_parent_omol,
            "val_sids": val_sids,
        },
        {
            "exact_rgd_overlap_train": sorted(train_exact_rgd),
            "parent_rgd_overlap_train": sorted(train_parent_rgd),
        },
    )


def scan_t1x_splits() -> dict[str, Any]:
    test_recs = [json.loads(l) for l in open(WORKSPACE / "data_local/t1x_uks_cpu_jfit/records.jsonl", encoding="utf-8")]
    val_recs = [json.loads(l) for l in open(WORKSPACE / "data_local/t1x_uks_cpu_val_jfit/records.jsonl", encoding="utf-8")]
    train_sids: set[str] = set()
    train_nums: set[int] = set()
    with tarfile.open(WORKSPACE / "data_local/t1x_uks_jfit_full10k_backup.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith("records.jsonl") and "train" in m.name:
                f = tf.extractfile(m)
                assert f is not None
                for raw in f:
                    ln = raw.decode("utf-8").strip()
                    if ln:
                        r = json.loads(ln)
                        train_sids.add(str(r["sample_id"]))
                        train_nums.add(int(r["sid"]))

    test_sids = {str(r["sample_id"]) for r in test_recs}
    test_nums = {int(r["sid"]) for r in test_recs}
    val_sids = {str(r["sample_id"]) for r in val_recs}
    val_nums = {int(r["sid"]) for r in val_recs}

    ep = np.load(WORKSPACE / "data_local/t1x_all_endpoints.npz")
    ep_sids = ep["sample_id"]
    ep_splits = ep["split"]
    split_counts = Counter(str(x) for x in ep_splits)
    # Check formula distribution across t1x splits using symbols + offs
    offs = ep["atom_offset"]
    syms = ep["symbols"]
    sid_to_formula: dict[str, str] = {}
    for i, sid_raw in enumerate(ep_sids):
        sid_s = str(sid_raw)
        if not sid_s.endswith("_TS"):
            continue
        c = Counter(str(x) for x in syms[int(offs[i]) : int(offs[i + 1])])
        fm = "".join(f"{el}{c[el]}" for el in sorted(c))
        sid_to_formula[sid_s] = fm
    train_fms = {sid_to_formula[s] for s in train_sids if s in sid_to_formula}
    test_fms = {sid_to_formula[s] for s in test_sids if s in sid_to_formula}
    return {
        "n_train_t1x": len(train_sids),
        "n_val_t1x": len(val_sids),
        "n_test_t1x": len(test_sids),
        "train_test_sample_overlap": len(train_sids & test_sids),
        "train_test_sid_overlap": len(train_nums & test_nums),
        "val_test_sid_overlap": len(val_nums & test_nums),
        "n_unique_test_formulas": len(test_fms),
        "test_formulas_seen_in_train": len(test_fms & train_fms),
        "t1x_endpoints_split_counts": dict(split_counts),
    }


def eval_rgd1_with_v25(geoms: list[dict[str, Any]], batch_size: int = 64) -> dict[str, dict[str, float]]:
    device = torch.device("cpu")
    ckpt = torch.load(WORKSPACE / "models/jfit_t1x_train10k_v25/best_model.pt", map_location=device, weights_only=False)
    net = JFitEquivariantNet(hidden_s=128, n_layers=4, use_spin_flow=True).to(device)
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()
    schema = load_jfit_schema(None)
    sym_to_z = {sym: int(meta["Z"]) for sym, meta in schema["elements"].items()}

    out: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for i0 in range(0, len(geoms), batch_size):
            sub = geoms[i0 : i0 + batch_size]
            zs, poss, bidxs, chrgs, spns, qts, qss = [], [], [], [], [], [], []
            for j, g in enumerate(sub):
                syms = g["symbols"]
                zs.append(torch.tensor([sym_to_z[s] for s in syms], dtype=torch.long))
                poss.append(torch.as_tensor(g["coords"], dtype=torch.float32))
                bidxs.append(torch.full((len(syms),), j, dtype=torch.long))
                q = float(g.get("charge", 0))
                sp = int(g.get("spin", 0))
                chrgs.append(q)
                spns.append(sp)
                qts.append(-q)
                qss.append(float(sp))
            pos_cat = torch.cat(poss, dim=0).to(device)
            has_rp = torch.zeros((len(sub),), dtype=torch.float32, device=device)
            res = net.sample_spin_branches(
                torch.cat(zs, dim=0).to(device),
                pos_cat,
                torch.cat(bidxs, dim=0).to(device),
                torch.tensor(chrgs, dtype=torch.float32, device=device),
                torch.tensor(spns, dtype=torch.long, device=device),
                torch.tensor(qts, dtype=torch.float32, device=device),
                torch.tensor(qss, dtype=torch.float32, device=device),
                pos_r=pos_cat,
                pos_p=pos_cat,
                has_rp=has_rp,
                n_branches=4,
                n_steps=6,
                noise_std=0.06,
                seed=2026 + i0,
            )
            probs = torch.sigmoid(res["dirad_logits"]).detach().cpu().numpy()
            for j, g in enumerate(sub):
                br = res["c_spin_branches"][j].detach().cpu().numpy()
                max_norm = float(np.max(np.linalg.norm(br, axis=1)))
                out[str(g["rxn_id"])] = {"dirad_prob": float(probs[j]), "c_spin_norm": max_norm}
    return out


def summarize_rgd1_subset(rows: list[dict[str, Any]], gt_map: dict[str, dict[str, Any]], v25_map: dict[str, dict[str, float]], name: str) -> dict[str, Any]:
    y_gt5 = [1 if float(gt_map[r["rxn_id"]].get("closed_shell_error_kcal") or 0.0) > 5.0 else 0 for r in rows]
    y_gt20 = [1 if float(gt_map[r["rxn_id"]].get("closed_shell_error_kcal") or 0.0) > 20.0 else 0 for r in rows]
    y_unstab = [1 if gt_map[r["rxn_id"]].get("gpu_stab_unstable") else 0 for r in rows]
    probs_v31 = [float(r["dirad_prob"]) for r in rows]
    flagged_v31 = [bool(r["flagged"]) for r in rows]
    probs_v25 = [v25_map[r["rxn_id"]]["dirad_prob"] for r in rows]
    norms_v25 = [v25_map[r["rxn_id"]]["c_spin_norm"] for r in rows]

    # Single-branch rescue among V3.1 flagged >5 kcal/mol
    gt5_rows = [r for r, yg in zip(rows, y_gt5) if yg == 1]
    gt20_rows = [r for r, yg in zip(rows, y_gt20) if yg == 1]
    fl_rows = [r for r, fl in zip(rows, flagged_v31) if fl]

    rec_gt5_v31 = [1 if r["flagged"] else 0 for r in gt5_rows]
    rec_gt5_single = [1 if (r["flagged"] and r.get("fallback_stage") == "none" and (r.get("closed_shell_error_kcal") or 0.0) > 5.0) else 0 for r in gt5_rows]
    rec_gt20_v31 = [1 if r["flagged"] else 0 for r in gt20_rows]
    rec_gt20_single = [1 if (r["flagged"] and r.get("fallback_stage") == "none") else 0 for r in gt20_rows]

    prec_gt5 = [1 if float(gt_map[r["rxn_id"]].get("closed_shell_error_kcal") or 0.0) > 5.0 else 0 for r in fl_rows]
    prec_gt1 = [1 if float(gt_map[r["rxn_id"]].get("closed_shell_error_kcal") or 0.0) > 1.0 else 0 for r in fl_rows]
    prec_unstab = [1 if gt_map[r["rxn_id"]].get("gpu_stab_unstable") else 0 for r in fl_rows]

    # V2.5 recall at matched flag rate (top len(fl_rows)) and at (p>=0.30 & norm>=0.10)
    k_match = len(fl_rows)
    top_idx_v25 = set(np.argsort(-np.asarray(probs_v25))[:k_match].tolist())
    v25_match_gt5 = [1 if i in top_idx_v25 else 0 for i, yg in enumerate(y_gt5) if yg == 1]
    v25_std_fl = [1 if (p >= 0.30 and n >= 0.10) else 0 for p, n in zip(probs_v25, norms_v25)]
    v25_std_gt5 = [1 if fl == 1 else 0 for fl, yg in zip(v25_std_fl, y_gt5) if yg == 1]

    return {
        "name": name,
        "n": len(rows),
        "gt_unstable": bootstrap_prop_ci(y_unstab),
        "gt_err_gt5": bootstrap_prop_ci(y_gt5),
        "gt_err_gt20": bootstrap_prop_ci(y_gt20),
        "v31_flag_rate": bootstrap_prop_ci([1 if x else 0 for x in flagged_v31]),
        "v31_auroc_gt5": compute_auroc(y_gt5, probs_v31),
        "v31_prauc_gt5": compute_pr_auc(y_gt5, probs_v31),
        "v31_auroc_unstab": compute_auroc(y_unstab, probs_v31),
        "v31_recall_gt5": bootstrap_prop_ci(rec_gt5_v31),
        "v31_recall_gt5_single_branch": bootstrap_prop_ci(rec_gt5_single),
        "v31_recall_gt20": bootstrap_prop_ci(rec_gt20_v31),
        "v31_recall_gt20_single_branch": bootstrap_prop_ci(rec_gt20_single),
        "v31_precision_among_flagged_gt5": bootstrap_prop_ci(prec_gt5),
        "v31_precision_among_flagged_gt1": bootstrap_prop_ci(prec_gt1),
        "v31_precision_among_flagged_unstab": bootstrap_prop_ci(prec_unstab),
        "v25_zero_omol25_auroc_gt5": compute_auroc(y_gt5, probs_v25),
        "v25_zero_omol25_prauc_gt5": compute_pr_auc(y_gt5, probs_v25),
        "v25_zero_omol25_auroc_unstab": compute_auroc(y_unstab, probs_v25),
        "v25_zero_omol25_recall_gt5_matched_k": bootstrap_prop_ci(v25_match_gt5),
        "v25_zero_omol25_std_flag_rate": bootstrap_prop_ci(v25_std_fl),
        "v25_zero_omol25_recall_gt5_std_thresh": bootstrap_prop_ci(v25_std_gt5),
    }


def main() -> None:
    v3_info, _ = scan_v3_tarballs()
    t1x_info = scan_t1x_splits()

    rgd_blind = [json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/audit_rgd1_500_v31_blind_samegpu.jsonl", encoding="utf-8")]
    rgd_gt_list = [json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/rgd1_500_same_gpu_fair_v100.jsonl", encoding="utf-8")]
    gt_map = {str(r["rxn_id"]): r for r in rgd_gt_list}
    top30_rows = [json.loads(l) for l in open(WORKSPACE / "results/audit_1000/audit_rgd1_top30_wb97mv_tzvpd.jsonl", encoding="utf-8")]
    geoms_500 = json.loads((WORKSPACE / "data_local/rgd1_locked500_geoms.json").read_text(encoding="utf-8"))

    # Reaction overlaps on RGD1-500
    train_exact_rgd = v3_info["train_exact_rgd"]
    val_exact_rgd = v3_info["val_exact_rgd"]
    train_parent_rgd = v3_info["train_parent_rgd"]
    val_parent_rgd = v3_info["val_parent_rgd"]

    ov_exact_train = [r["rxn_id"] for r in rgd_blind if r["rxn_id"] in train_exact_rgd]
    ov_exact_val = [r["rxn_id"] for r in rgd_blind if r["rxn_id"] in val_exact_rgd]
    ov_parent_train = [r["rxn_id"] for r in rgd_blind if extract_rxn_keys(r["rxn_id"])["parent"] in train_parent_rgd]
    ov_parent_val = [r["rxn_id"] for r in rgd_blind if extract_rxn_keys(r["rxn_id"])["parent"] in val_parent_rgd]

    clean_exact = [r for r in rgd_blind if r["rxn_id"] not in train_exact_rgd and r["rxn_id"] not in val_exact_rgd]
    clean_parent = [
        r for r in rgd_blind
        if extract_rxn_keys(r["rxn_id"])["parent"] not in train_parent_rgd
        and extract_rxn_keys(r["rxn_id"])["parent"] not in val_parent_rgd
    ]

    # Top-30 overlap check
    top30_ov_exact = [r["rxn_id"] for r in top30_rows if r["rxn_id"] in (train_exact_rgd | val_exact_rgd)]
    top30_ov_parent = [r["rxn_id"] for r in top30_rows if extract_rxn_keys(r["rxn_id"])["parent"] in (train_parent_rgd | val_parent_rgd)]

    # OMol25-627 overlap check
    omol627 = [json.loads(l) for l in open(WORKSPACE / "results/audit_1000/audit_omol25_650_v3.jsonl", encoding="utf-8")]
    all_tr_exact = v3_info["train_exact_rgd"] | v3_info["train_exact_omol"] | v3_info["val_exact_rgd"] | v3_info["val_exact_omol"]
    all_tr_parent = v3_info["train_parent_rgd"] | v3_info["train_parent_omol"] | v3_info["val_parent_rgd"] | v3_info["val_parent_omol"]
    all_tr_sids = v3_info["train_sids"] | v3_info["val_sids"]

    om627_sid_ov = []
    om627_rxn_ov = []
    om627_par_ov = []
    om627_hits = []
    for r in omol627:
        sid = str(r.get("sample_id", ""))
        keys = extract_rxn_keys(sid)
        is_hit = bool(r.get("verified_beats_official_gbw"))
        if sid in all_tr_sids:
            om627_sid_ov.append(sid)
        if keys["exact"] in all_tr_exact:
            om627_rxn_ov.append(sid)
        if keys["parent"] in all_tr_parent:
            om627_par_ov.append(sid)
        if is_hit:
            om627_hits.append({
                "sample_id": sid,
                "exact": keys["exact"],
                "parent": keys["parent"],
                "in_train_sid": sid in all_tr_sids,
                "in_train_exact_rxn": keys["exact"] in all_tr_exact,
                "in_train_parent_rxn": keys["parent"] in all_tr_parent,
                "delta_tzvpd_kcal": r.get("wb97mv_drop_vs_orca_kcal"),
            })

    # OMol25-10k-hunt top80 & Large-OOD
    hunt80 = [json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/omol25_10k_hunt_verified_top80.jsonl", encoding="utf-8")]
    hunt_rxn_ov = [r for r in hunt80 if extract_rxn_keys(r["sample_id"])["exact"] in all_tr_exact]
    hunt_hits = [r for r in hunt80 if float(r.get("below_orca_kcal") or 0.0) > 1.0]
    hunt_hits_clean = [r for r in hunt_hits if extract_rxn_keys(r["sample_id"])["exact"] not in all_tr_exact]

    large_ood = [json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/omol25_large_ood_v31_wb97xd_tzvp.jsonl", encoding="utf-8")]
    large_rxn_ov = [r["sample_id"] for r in large_ood if extract_rxn_keys(r["sample_id"])["exact"] in all_tr_exact]

    # Run pure-T1x V2.5 blind inference on RGD1-500!
    v25_map = eval_rgd1_with_v25(geoms_500)
    out_v25_path = WORKSPACE / "results/ncs_v2_rebuttal/v25_blind_rgd1_500.jsonl"
    out_v25_path.parent.mkdir(parents=True, exist_ok=True)
    with out_v25_path.open("w", encoding="utf-8") as f:
        for r in rgd_blind:
            rid = r["rxn_id"]
            gt = gt_map[rid]
            f.write(json.dumps({
                "rxn_id": rid,
                "v25_dirad_prob": v25_map[rid]["dirad_prob"],
                "v25_c_spin_norm": v25_map[rid]["c_spin_norm"],
                "v31_dirad_prob": r["dirad_prob"],
                "v31_flagged": r["flagged"],
                "gt_closed_err_kcal": gt.get("closed_shell_error_kcal"),
                "gt_unstable": gt.get("gpu_stab_unstable"),
            }) + "\n")

    summary = {
        "v3_dataset_counts": {
            "omol25_train_records": v3_info["n_train"],
            "omol25_val_records": v3_info["n_val"],
            "t1x_train_records": t1x_info["n_train_t1x"],
            "t1x_val_records": t1x_info["n_val_t1x"],
            "total_train_records": v3_info["n_train"] + t1x_info["n_train_t1x"],
            "total_val_records": v3_info["n_val"] + t1x_info["n_val_t1x"],
            "omol25_train_subsets": v3_info["subset_counts"],
            "omol25_train_tiers": v3_info["tier_counts"],
        },
        "t1x_leakage_check": t1x_info,
        "rgd1_500_overlap": {
            "exact_rxn_overlap_train": len(ov_exact_train),
            "exact_rxn_overlap_val": len(ov_exact_val),
            "parent_mr_overlap_train": len(ov_parent_train),
            "parent_mr_overlap_val": len(ov_parent_val),
            "n_clean_exact": len(clean_exact),
            "n_clean_parent": len(clean_parent),
            "top30_exact_rxn_overlap": len(top30_ov_exact),
            "top30_parent_mr_overlap": len(top30_ov_parent),
            "top30_overlap_ids": top30_ov_exact,
        },
        "rgd1_eval": {
            "all_500": summarize_rgd1_subset(rgd_blind, gt_map, v25_map, "RGD1-500 (All)"),
            "clean_exact_rxn_disjoint": summarize_rgd1_subset(clean_exact, gt_map, v25_map, "RGD1-Clean (exact MR_id_sub disjoint)"),
            "clean_parent_rxn_disjoint": summarize_rgd1_subset(clean_parent, gt_map, v25_map, "RGD1-Clean (parent MR_id disjoint)"),
        },
        "omol25_627_overlap": {
            "n_total": len(omol627),
            "sample_id_overlap": len(om627_sid_ov),
            "exact_rxn_overlap": len(om627_rxn_ov),
            "parent_rxn_overlap": len(om627_par_ov),
            "verified_5_hits": om627_hits,
        },
        "omol25_10k_hunt_top80_overlap": {
            "n_top80": len(hunt80),
            "exact_rxn_overlap": len(hunt_rxn_ov),
            "n_hits_gt1kcal": len(hunt_hits),
            "n_hits_gt1kcal_clean_rxn": len(hunt_hits_clean),
        },
        "omol25_large_ood_overlap": {
            "n_total": len(large_ood),
            "exact_rxn_overlap": len(large_rxn_ov),
        },
        "exclude_ids_for_v31_clean_retrain": {
            "rgd1_500_exact_rxns": sorted({r["rxn_id"] for r in rgd_blind}),
            "rgd1_500_parent_mrs": sorted({str(extract_rxn_keys(r["rxn_id"])["parent"]) for r in rgd_blind}),
            "omol25_627_exact_rxns": sorted({str(extract_rxn_keys(r["sample_id"])["exact"]) for r in omol627}),
            "omol25_large_exact_rxns": sorted({str(extract_rxn_keys(r["sample_id"])["exact"]) for r in large_ood}),
        },
    }

    out_json = WORKSPACE / "results/ncs_v2_rebuttal/zero_leakage_audit.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    excl_json = WORKSPACE / "results/ncs_v2_rebuttal/exclude_audit_rxn_ids.json"
    excl_json.write_text(json.dumps(summary["exclude_ids_for_v31_clean_retrain"], indent=2) + "\n", encoding="utf-8")

    print("=== ZERO-LEAKAGE AUDIT SUMMARY ===")
    print("Total train records:", summary["v3_dataset_counts"]["total_train_records"], "Val:", summary["v3_dataset_counts"]["total_val_records"])
    print("RGD1-500 overlap: exact_train=", len(ov_exact_train), "exact_val=", len(ov_exact_val),
          "parent_train=", len(ov_parent_train), "parent_val=", len(ov_parent_val),
          "top30_exact_ov=", len(top30_ov_exact))
    for k, sub in summary["rgd1_eval"].items():
        print(f"  [{k}] n={sub['n']} | >5kcal={sub['gt_err_gt5']['k']}/{sub['n']} ({100*sub['gt_err_gt5']['rate']:.1f}%, 95%CI {100*sub['gt_err_gt5']['ci95'][0]:.1f}-{100*sub['gt_err_gt5']['ci95'][1]:.1f}%) | "
              f"V3.1 rec>5={sub['v31_recall_gt5']['k']}/{sub['v31_recall_gt5']['n']} ({100*sub['v31_recall_gt5']['rate']:.1f}%) AUROC={sub['v31_auroc_gt5']:.3f} | "
              f"V2.5(0-OMol25!) AUROC={sub['v25_zero_omol25_auroc_gt5']:.3f} rec@k={sub['v25_zero_omol25_recall_gt5_matched_k']['k']}/{sub['v25_zero_omol25_recall_gt5_matched_k']['n']} ({100*sub['v25_zero_omol25_recall_gt5_matched_k']['rate']:.1f}%)")
    print("OMol25-627 overlap: sid=", len(om627_sid_ov), "exact_rxn=", len(om627_rxn_ov), "parent_rxn=", len(om627_par_ov))
    for h in om627_hits:
        print("  hit:", h["sample_id"], "in_train_exact=", h["in_train_exact_rxn"], "in_train_parent=", h["in_train_parent_rxn"], "delta_tzvpd=", h["delta_tzvpd_kcal"])
    print("T1x train/test sid overlap:", t1x_info["train_test_sid_overlap"], "val/test:", t1x_info["val_test_sid_overlap"])


if __name__ == "__main__":
    main()
