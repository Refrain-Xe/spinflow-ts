#!/usr/bin/env python3
"""Step 2: Cheap classical baselines (GFN2-xTB FOD, xTB HOMO-LUMO gap, pure-geometry GBDT/RF),
validation-split threshold audit, and full bootstrap 95% CIs + McNemar tests.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE / "remote_ref") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))
if str(WORKSPACE / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "scripts"))

from audit_zero_leakage_v2 import (  # noqa: E402
    bootstrap_prop_ci,
    compute_auroc,
    compute_pr_auc,
    extract_rxn_keys,
)
from equivariant_jfit_net import JFitCoeffDataset, JFitEquivariantNet, collate_jfit_batch, load_jfit_schema  # noqa: E402

COV_R = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
}
Z_MAP = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53,
}
VALENCE_MAP = {"H": 1.0, "B": 3.0, "C": 4.0, "N": 3.0, "O": 2.0, "F": 1.0, "Si": 4.0, "P": 3.0, "S": 2.0, "Cl": 1.0, "Br": 1.0, "I": 1.0}


def featurize_geom(symbols: list[str], coords: np.ndarray, charge: int = 0, spin: int = 0) -> np.ndarray:
    """Size- and permutation-invariant 34-D 3D geometry descriptor (pairwise stretch + Coulomb spectrum + valence deficit)."""
    n = len(symbols)
    c = np.asarray(coords, dtype=np.float64)
    diff = c[:, None, :] - c[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
    np.fill_diagonal(dist, np.inf)

    radii = np.array([COV_R.get(s, 0.80) for s in symbols], dtype=np.float64)
    zs = np.array([Z_MAP.get(s, 6) for s in symbols], dtype=np.float64)
    val_tgt = np.array([VALENCE_MAP.get(s, 4.0) for s in symbols], dtype=np.float64)

    rsum = radii[:, None] + radii[None, :]
    rho = dist / rsum

    # Bond order matrix & coordination deficit
    bo = np.exp(-4.0 * np.clip(rho - 1.0, -0.5, 4.0))
    np.fill_diagonal(bo, 0.0)
    coord = bo.sum(axis=1)
    deficit = val_tgt - coord

    iu = np.triu_indices(n, k=1)
    d_pairs = dist[iu]
    rho_pairs = rho[iu]
    heavy = np.array([s != "H" for s in symbols], dtype=bool)
    hh_mask = heavy[iu[0]] & heavy[iu[1]]

    # Transition-state stretched bond window: 1.05 <= rho <= 2.2
    ts_band = rho_pairs[(rho_pairs >= 1.05) & (rho_pairs <= 2.20)]
    ts_sorted = np.sort(ts_band)[:6] if len(ts_band) else np.zeros(0)
    ts_pad = np.pad(ts_sorted, (0, 6 - len(ts_sorted)), constant_values=2.5)[:6]

    rho_near = np.sort(rho_pairs)[:8]
    rho_near_pad = np.pad(rho_near, (0, max(0, 8 - len(rho_near))), constant_values=3.0)[:8]

    hh_rho = np.sort(rho_pairs[hh_mask]) if np.any(hh_mask) else np.zeros(0)
    hh_near = np.pad(hh_rho[:4], (0, max(0, 4 - len(hh_rho[:4]))), constant_values=3.0)[:4]
    hh_min_d = float(np.min(d_pairs[hh_mask])) if np.any(hh_mask) else 5.0

    # Coulomb matrix normalized top/bottom eigenvalues
    cm = np.outer(zs, zs) / np.where(np.isinf(dist), 1.0, dist)
    np.fill_diagonal(cm, 0.5 * (zs ** 2.4))
    eigs = np.sort(np.linalg.eigvalsh(cm))[::-1]
    eigs_top = np.pad(eigs[:6], (0, max(0, 6 - len(eigs[:6]))), constant_values=0.0)[:6]
    eig_min = float(eigs[-1])

    n_heavy = int(np.sum(heavy))
    cnt = lambda sym: float(sum(1 for s in symbols if s == sym))

    feats = [
        float(n), float(n_heavy), float(n_heavy) / max(1.0, float(n)),
        float(charge), float(spin),
        cnt("H") / n, cnt("C") / n, cnt("N") / n, cnt("O") / n,
        float(np.min(d_pairs)), hh_min_d,
        float(np.max(deficit)), float(np.mean(deficit)), float(np.min(deficit)),
        float(np.sum((rho_pairs >= 1.15) & (rho_pairs <= 1.85))),
        float(np.sum((rho_pairs[hh_mask] >= 1.15) & (rho_pairs[hh_mask] <= 1.85))) if np.any(hh_mask) else 0.0,
        eig_min,
        *ts_pad.tolist(),
        *rho_near_pad.tolist(),
        *hh_near.tolist(),
        *eigs_top.tolist(),
    ]
    return np.asarray(feats, dtype=np.float32)


def paired_bootstrap_delta_auroc(y: list[int], s_a: list[float], s_b: list[float], n_boot: int = 5000, seed: int = 2026) -> dict[str, Any]:
    y_a = np.asarray(y, dtype=np.int64)
    sa = np.asarray(s_a, dtype=np.float64)
    sb = np.asarray(s_b, dtype=np.float64)
    auc_a = compute_auroc(y_a.tolist(), sa.tolist())
    auc_b = compute_auroc(y_a.tolist(), sb.tolist())
    rng = np.random.default_rng(seed)
    n = len(y_a)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_a[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        deltas.append(compute_auroc(yb.tolist(), sa[idx].tolist()) - compute_auroc(yb.tolist(), sb[idx].tolist()))
    da = np.asarray(deltas, dtype=np.float64)
    lo, hi = np.percentile(da, [2.5, 97.5])
    # Two-sided bootstrap p-value around 0
    p_val = float(2.0 * min(np.mean(da <= 0.0), np.mean(da >= 0.0)))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": float(auc_a - auc_b),
        "delta_ci95": [float(lo), float(hi)],
        "p_value": min(1.0, p_val),
    }


def mcnemar_exact(hit_a: list[bool], hit_b: list[bool]) -> dict[str, Any]:
    a = np.asarray(hit_a, dtype=bool)
    b = np.asarray(hit_b, dtype=bool)
    n10 = int(np.sum(a & (~b)))  # A right, B wrong
    n01 = int(np.sum((~a) & b))  # B right, A wrong
    p = float(binomtest(min(n10, n01), n=max(1, n10 + n01), p=0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {"a_only": n10, "b_only": n01, "p_value": p}


def eval_threshold_summary(y: list[int], scores: list[float], higher_is_pos: bool = True, flag_k: int | None = None, fixed_thresh: float | None = None) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    if not higher_is_pos:
        s_arr = -s_arr
    auroc = compute_auroc(y_arr.tolist(), s_arr.tolist())
    prauc = compute_pr_auc(y_arr.tolist(), s_arr.tolist())
    out: dict[str, Any] = {"auroc": auroc, "prauc": prauc}

    if flag_k is not None and flag_k > 0:
        order = np.argsort(-s_arr, kind="mergesort")
        pred = np.zeros_like(y_arr)
        pred[order[:flag_k]] = 1
        pos_idx = y_arr == 1
        fl_idx = pred == 1
        out["matched_k"] = {
            "k": int(flag_k),
            "flag_rate": float(flag_k / len(y_arr)),
            "recall": bootstrap_prop_ci(pred[pos_idx]),
            "precision": bootstrap_prop_ci(y_arr[fl_idx]),
            "pred_flags": pred.tolist(),
        }
    if fixed_thresh is not None:
        pred = (s_arr >= fixed_thresh).astype(np.int64)
        pos_idx = y_arr == 1
        fl_idx = pred == 1
        out["fixed_thresh"] = {
            "thresh": float(fixed_thresh),
            "flagged": int(pred.sum()),
            "flag_rate": float(pred.mean()),
            "recall": bootstrap_prop_ci(pred[pos_idx]),
            "precision": bootstrap_prop_ci(y_arr[fl_idx]) if int(fl_idx.sum()) > 0 else {"k": 0, "n": 0, "rate": 0.0, "ci95": [0.0, 0.0]},
        }
    return out


def audit_validation_thresholds() -> dict[str, Any]:
    """Run batched V3.1 inference on local T1x val split (1,000 TSs) to audit threshold selection without touching Test-287."""
    device = torch.device("cpu")
    ckpt_path = WORKSPACE / "results/v100_p0p1/jfit_v31_lowlr8/best_model.pt"
    schema_path = WORKSPACE / "remote_ref/jfit_element_schema_v3.json"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    net = JFitEquivariantNet(schema_path=schema_path, hidden_s=256, n_layers=6, use_spin_flow=True).to(device)
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()

    val_ds = JFitCoeffDataset(
        [WORKSPACE / "data_local/t1x_uks_cpu_val_jfit"],
        WORKSPACE / "data_local/t1x_all_endpoints.npz",
        schema_path=schema_path,
        load_rp=False,
        auto_source_level=True,
    )
    y_val: list[int] = []
    p_val: list[float] = []
    norm_val: list[float] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i0 in range(0, len(val_ds), 64):
            items = [val_ds[i] for i in range(i0, min(len(val_ds), i0 + 64))]
            batch = collate_jfit_batch(items, device=device)
            res = net.sample_spin_branches(
                batch["z_atoms"], batch["pos"], batch["batch_idx"],
                batch["charge"], batch["spin"], batch["q_tot_target"], batch["q_spin_target"],
                pos_r=batch["pos_r"], pos_p=batch["pos_p"], has_rp=batch["has_rp"],
                n_branches=4, n_steps=6, noise_std=0.06, seed=2026 + i0,
                source_level=batch["source_level"],
            )
            probs = torch.sigmoid(res["dirad_logits"]).detach().cpu().numpy()
            norms = [float(np.max(np.linalg.norm(br.detach().cpu().numpy(), axis=1))) for br in res["c_spin_branches"]]
            for it, pr, nm in zip(items, probs, norms):
                if int(it["spin"]) == 0:
                    y_val.append(1 if it["is_diradical"] else 0)
                    p_val.append(float(pr))
                    norm_val.append(float(nm))
    wall = time.perf_counter() - t0
    y_arr = np.asarray(y_val, dtype=np.int64)
    p_arr = np.asarray(p_val, dtype=np.float64)
    n_arr = np.asarray(norm_val, dtype=np.float64)

    grid = []
    best_j = (-1.0, 0.0)
    best_f2 = (-1.0, 0.0)
    for tau in np.linspace(0.05, 0.70, 14):
        pred = (p_arr >= tau) & (n_arr >= 0.10)
        tp = int(np.sum(pred & (y_arr == 1)))
        fp = int(np.sum(pred & (y_arr == 0)))
        fn = int(np.sum((~pred) & (y_arr == 1)))
        tn = int(np.sum((~pred) & (y_arr == 0)))
        tpr = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        prec = tp / max(1, tp + fp)
        f2 = (5 * prec * tpr) / max(1e-12, 4 * prec + tpr)
        j = tpr - fpr
        if j > best_j[0]:
            best_j = (j, float(tau))
        if f2 > best_f2[0]:
            best_f2 = (f2, float(tau))
        grid.append({"tau": round(float(tau), 3), "recall": round(tpr, 4), "precision": round(prec, 4), "fpr": round(fpr, 4), "youden_j": round(j, 4), "f2": round(f2, 4), "flag_rate": round(float(pred.mean()), 4)})

    return {
        "n_val_ms0": len(y_val),
        "n_val_bs": int(y_arr.sum()),
        "batch64_wall_s": wall,
        "ms_per_mol_batch64": 1000.0 * wall / max(1, len(y_val)),
        "val_auroc": compute_auroc(y_val, p_val),
        "youden_j_optimal_tau": best_j[1],
        "f2_optimal_tau": best_f2[1],
        "selected_tau_030": next((g for g in grid if abs(g["tau"] - 0.30) < 0.01), None),
        "grid": grid,
    }


def main() -> None:
    zero_audit = json.loads((WORKSPACE / "results/ncs_v2_rebuttal/zero_leakage_audit.json").read_text())
    excl_rgd_exact = set(zero_audit["rgd1_500_overlap"].get("top30_overlap_ids", []))
    # Build exact/parent exclusion sets directly from scan
    excl_json = json.loads((WORKSPACE / "results/ncs_v2_rebuttal/exclude_audit_rxn_ids.json").read_text())

    # 1. Load T1x-10k training geometries for GBDT(T1x) & RF(T1x)
    ep = np.load(WORKSPACE / "data_local/t1x_all_endpoints.npz")
    sids = [str(s) for s in ep["sample_id"]]
    offs, syms, coords, chrg, spn = ep["atom_offset"], ep["symbols"], ep["coords"], ep["charge"], ep["spin"]
    sid_to_idx = {s: i for i, s in enumerate(sids)}

    t1x_tr_X, t1x_tr_y = [], []
    with tarfile.open(WORKSPACE / "data_local/t1x_uks_jfit_full10k_backup.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith("records.jsonl") and "train" in m.name:
                f = tf.extractfile(m)
                assert f is not None
                for raw in f:
                    ln = raw.decode("utf-8").strip()
                    if not ln:
                        continue
                    r = json.loads(ln)
                    if int(r.get("spin", 0)) != 0:
                        continue
                    idx = sid_to_idx[str(r["sample_id"])]
                    i0, i1 = int(offs[idx]), int(offs[idx + 1])
                    feat = featurize_geom([str(x) for x in syms[i0:i1]], coords[i0:i1], int(chrg[idx]), int(spn[idx]))
                    t1x_tr_X.append(feat)
                    t1x_tr_y.append(1 if r["is_diradical"] else 0)

    X_t1x = np.asarray(t1x_tr_X, dtype=np.float32)
    y_t1x = np.asarray(t1x_tr_y, dtype=np.int64)
    print(f"[GBDT-T1x] Loaded train M_S=0 n={len(X_t1x)}, bs={int(y_t1x.sum())}")

    gbdt_t1x = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.06, class_weight="balanced", random_state=2026)
    gbdt_t1x.fit(X_t1x, y_t1x)
    rf_t1x = RandomForestClassifier(n_estimators=300, max_depth=16, class_weight="balanced", n_jobs=4, random_state=2026)
    rf_t1x.fit(X_t1x, y_t1x)

    # 2. Load Test-287 & GFN2-xTB FOD results
    t287_eval = [json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/eval_v31_test287_full.jsonl")]
    t287_xtb = {r["id"]: r for r in (json.loads(l) for l in open(WORKSPACE / "results/ncs_v2_rebuttal/xtb_fod_test287.jsonl"))}
    v25_t287 = {r["sample_id"]: r for r in (json.loads(l) for l in open(WORKSPACE / "results/neural_scf/neural_scf_test287_v25_10k.jsonl"))}

    X_t287, y_t287, s_v31_t287, s_v25_t287, s_nfod_t287, s_gap_t287 = [], [], [], [], [], []
    flag_k_t287 = sum(1 for r in t287_eval if r["pred_wants_uks"])
    for r in t287_eval:
        sid = str(r["sample_id"])
        idx = sid_to_idx[sid]
        i0, i1 = int(offs[idx]), int(offs[idx + 1])
        X_t287.append(featurize_geom([str(x) for x in syms[i0:i1]], coords[i0:i1], int(chrg[idx]), int(spn[idx])))
        # Use strict BS target (59 GT BS or 61 including 2 uncovered BS)
        y_t287.append(1 if float(r["gt_s2"]) > 0.05 else 0)
        s_v31_t287.append(float(r["dirad_prob"]))
        s_v25_t287.append(float(v25_t287[sid]["dirad_prob"]))
        s_nfod_t287.append(float(t287_xtb[sid]["nfod"]))
        s_gap_t287.append(float(t287_xtb[sid]["hl_gap_ev"]))

    X_t287_arr = np.asarray(X_t287, dtype=np.float32)
    p_gbdt_t287 = gbdt_t1x.predict_proba(X_t287_arr)[:, 1].tolist()
    p_rf_t287 = rf_t1x.predict_proba(X_t287_arr)[:, 1].tolist()

    test287_cmp = {
        "n": len(y_t287),
        "n_bs_gt_s2": int(sum(y_t287)),
        "flag_k_v31": flag_k_t287,
        "SpinFlow_V31": eval_threshold_summary(y_t287, s_v31_t287, True, flag_k=flag_k_t287, fixed_thresh=0.30),
        "SpinFlow_V25": eval_threshold_summary(y_t287, s_v25_t287, True, flag_k=flag_k_t287, fixed_thresh=0.30),
        "Geometry_GBDT_T1x": eval_threshold_summary(y_t287, p_gbdt_t287, True, flag_k=flag_k_t287, fixed_thresh=0.50),
        "Geometry_RF_T1x": eval_threshold_summary(y_t287, p_rf_t287, True, flag_k=flag_k_t287, fixed_thresh=0.50),
        "GFN2_xTB_NFOD": eval_threshold_summary(y_t287, s_nfod_t287, True, flag_k=flag_k_t287, fixed_thresh=0.20),
        "GFN2_xTB_NegGap": eval_threshold_summary(y_t287, s_gap_t287, False, flag_k=flag_k_t287),
        "delta_auroc_V31_vs_NFOD": paired_bootstrap_delta_auroc(y_t287, s_v31_t287, s_nfod_t287),
        "delta_auroc_V31_vs_GBDT": paired_bootstrap_delta_auroc(y_t287, s_v31_t287, p_gbdt_t287),
        "delta_auroc_V31_vs_NegGap": paired_bootstrap_delta_auroc(y_t287, s_v31_t287, [-g for g in s_gap_t287]),
        "xtb_wall_s_total": float(sum(t287_xtb[r["sample_id"]]["wall_s"] for r in t287_eval)),
    }

    # 3. Evaluate on RGD1-500 AND RGD1-Clean (exact rxn disjoint & parent MR disjoint)
    rgd_blind = [json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/audit_rgd1_500_v31_blind_samegpu.jsonl")]
    rgd_gt = {r["rxn_id"]: r for r in (json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/rgd1_500_same_gpu_fair_v100.jsonl"))}
    rgd_xtb = {r["id"]: r for r in (json.loads(l) for l in open(WORKSPACE / "results/ncs_v2_rebuttal/xtb_fod_rgd1_500.jsonl"))}
    rgd_v25 = {r["rxn_id"]: r for r in (json.loads(l) for l in open(WORKSPACE / "results/ncs_v2_rebuttal/v25_blind_rgd1_500.jsonl"))}
    rgd_geoms = {g["rxn_id"]: g for g in json.loads((WORKSPACE / "data_local/rgd1_locked500_geoms.json").read_text())}

    # Determine train overlap rxn sets directly from tarballs (fast, records only)
    tr_exact, tr_parent = set(), set()
    for idx in range(16):
        with tarfile.open(WORKSPACE / f"data_local/v3_jfit/train_chunk_{idx:02d}.tgz", "r:gz") as tf:
            f = tf.extractfile(f"train_chunk_{idx:02d}/records.jsonl")
            assert f is not None
            for raw in f:
                ln = raw.decode("utf-8").strip()
                if not ln:
                    continue
                keys = extract_rxn_keys(json.loads(ln)["sample_id"])
                if keys["subset"] == "rgd_uks":
                    tr_exact.add(str(keys["exact"]))
                    tr_parent.add(str(keys["parent"]))

    def run_rgd_slice(slice_rows: list[dict[str, Any]]) -> dict[str, Any]:
        Xr, yr5, yr20, yr_u, sv31, sv25, snfod, sgap = [], [], [], [], [], [], [], []
        fl_k = sum(1 for r in slice_rows if r["flagged"])
        for r in slice_rows:
            rid = str(r["rxn_id"])
            g = rgd_geoms[rid]
            gt = rgd_gt[rid]
            err = float(gt.get("closed_shell_error_kcal") or 0.0)
            Xr.append(featurize_geom(g["symbols"], g["coords"], 0, 0))
            yr5.append(1 if err > 5.0 else 0)
            yr20.append(1 if err > 20.0 else 0)
            yr_u.append(1 if gt.get("gpu_stab_unstable") else 0)
            sv31.append(float(r["dirad_prob"]))
            sv25.append(float(rgd_v25[rid]["v25_dirad_prob"]))
            snfod.append(float(rgd_xtb[rid]["nfod"]))
            sgap.append(float(rgd_xtb[rid]["hl_gap_ev"]))
        Xr_arr = np.asarray(Xr, dtype=np.float32)
        pgbdt = gbdt_t1x.predict_proba(Xr_arr)[:, 1].tolist()
        prf = rf_t1x.predict_proba(Xr_arr)[:, 1].tolist()

        res_gt5 = {
            "n": len(yr5),
            "n_pos_gt5": int(sum(yr5)),
            "n_pos_gt20": int(sum(yr20)),
            "flag_k_v31": fl_k,
            "SpinFlow_V31": eval_threshold_summary(yr5, sv31, True, flag_k=fl_k, fixed_thresh=0.30),
            "SpinFlow_V25_ZeroOMol25": eval_threshold_summary(yr5, sv25, True, flag_k=fl_k, fixed_thresh=0.30),
            "Geometry_GBDT_T1x": eval_threshold_summary(yr5, pgbdt, True, flag_k=fl_k, fixed_thresh=0.50),
            "Geometry_RF_T1x": eval_threshold_summary(yr5, prf, True, flag_k=fl_k, fixed_thresh=0.50),
            "GFN2_xTB_NFOD": eval_threshold_summary(yr5, snfod, True, flag_k=fl_k, fixed_thresh=0.20),
            "GFN2_xTB_NFOD_05": eval_threshold_summary(yr5, snfod, True, fixed_thresh=0.50),
            "GFN2_xTB_NegGap": eval_threshold_summary(yr5, sgap, False, flag_k=fl_k),
            "delta_auroc_V31_vs_NFOD": paired_bootstrap_delta_auroc(yr5, sv31, snfod),
            "delta_auroc_V25_vs_NFOD": paired_bootstrap_delta_auroc(yr5, sv25, snfod),
            "delta_auroc_V31_vs_GBDT": paired_bootstrap_delta_auroc(yr5, sv31, pgbdt),
            "delta_auroc_V31_vs_NegGap": paired_bootstrap_delta_auroc(yr5, sv31, [-g for g in sgap]),
        }
        # Also McNemar on >5 kcal/mol at matched flag rate
        pos_mask = np.asarray(yr5, dtype=bool)
        fl_v31_m = np.asarray(res_gt5["SpinFlow_V31"]["matched_k"]["pred_flags"], dtype=bool)[pos_mask].tolist()
        fl_nfod_m = np.asarray(res_gt5["GFN2_xTB_NFOD"]["matched_k"]["pred_flags"], dtype=bool)[pos_mask].tolist()
        fl_gbdt_m = np.asarray(res_gt5["Geometry_GBDT_T1x"]["matched_k"]["pred_flags"], dtype=bool)[pos_mask].tolist()
        fl_v25_m = np.asarray(res_gt5["SpinFlow_V25_ZeroOMol25"]["matched_k"]["pred_flags"], dtype=bool)[pos_mask].tolist()
        res_gt5["mcnemar_recall_gt5_V31_vs_NFOD"] = mcnemar_exact(fl_v31_m, fl_nfod_m)
        res_gt5["mcnemar_recall_gt5_V31_vs_GBDT"] = mcnemar_exact(fl_v31_m, fl_gbdt_m)
        res_gt5["mcnemar_recall_gt5_V25_vs_NFOD"] = mcnemar_exact(fl_v25_m, fl_nfod_m)
        return res_gt5

    rgd_clean_exact = [r for r in rgd_blind if r["rxn_id"] not in tr_exact]
    rgd_clean_parent = [r for r in rgd_blind if extract_rxn_keys(r["rxn_id"])["parent"] not in tr_parent]

    # 3b. Evaluate strictly zero-overlap RGD1-Clean-500 (n=500) with GFN2-xTB / RF / GBDT
    c500_geoms = {g["rxn_id"]: g for g in json.loads((WORKSPACE / "data_local/rgd1_clean500_geoms.json").read_text())}
    c500_gt = {r["rxn_id"]: r for r in (json.loads(l) for l in open(WORKSPACE / "results/ncs_v2_rebuttal/rgd1_clean500_gt.jsonl"))}
    c500_v31 = [json.loads(l) for l in open(WORKSPACE / "results/ncs_v2_rebuttal/rgd1_clean500_v31_blind.jsonl")]
    c500_xtb = {r["id"]: r for r in (json.loads(l) for l in open(WORKSPACE / "results/ncs_v2_rebuttal/xtb_fod_rgd1_clean500.jsonl"))}

    Xc5, yc5, sv31_c5, snfod_c5, sgap_c5 = [], [], [], [], []
    fl_k_c5 = sum(1 for r in c500_v31 if r["flagged"])
    for r in c500_v31:
        rid = str(r["rxn_id"])
        g = c500_geoms[rid]
        Xc5.append(featurize_geom(g["symbols"], g["coords"], 0, 0))
        yc5.append(1 if float(c500_gt[rid].get("closed_shell_error_kcal") or 0.0) > 5.0 else 0)
        sv31_c5.append(float(r["dirad_prob"]))
        snfod_c5.append(float(c500_xtb[rid]["nfod"]))
        sgap_c5.append(float(c500_xtb[rid]["hl_gap_ev"]))
    Xc5_arr = np.asarray(Xc5, dtype=np.float32)
    pgbdt_c5 = gbdt_t1x.predict_proba(Xc5_arr)[:, 1].tolist()
    prf_c5 = rf_t1x.predict_proba(Xc5_arr)[:, 1].tolist()
    rgd1_clean500_cmp = {
        "n": len(yc5),
        "n_pos_gt5": int(sum(yc5)),
        "flag_k_v31": fl_k_c5,
        "SpinFlow_V31": eval_threshold_summary(yc5, sv31_c5, True, flag_k=fl_k_c5, fixed_thresh=0.30),
        "Geometry_GBDT_T1x": eval_threshold_summary(yc5, pgbdt_c5, True, flag_k=fl_k_c5, fixed_thresh=0.50),
        "Geometry_RF_T1x": eval_threshold_summary(yc5, prf_c5, True, flag_k=fl_k_c5, fixed_thresh=0.50),
        "GFN2_xTB_NFOD": eval_threshold_summary(yc5, snfod_c5, True, flag_k=fl_k_c5, fixed_thresh=0.20),
        "GFN2_xTB_NegGap": eval_threshold_summary(yc5, sgap_c5, False, flag_k=fl_k_c5),
        "delta_auroc_V31_vs_NFOD": paired_bootstrap_delta_auroc(yc5, sv31_c5, snfod_c5),
        "delta_auroc_V31_vs_GBDT": paired_bootstrap_delta_auroc(yc5, sv31_c5, pgbdt_c5),
        "delta_auroc_V31_vs_NegGap": paired_bootstrap_delta_auroc(yc5, sv31_c5, [-g for g in sgap_c5]),
    }
    pos_c5 = np.asarray(yc5, dtype=bool)
    rgd1_clean500_cmp["mcnemar_recall_gt5_V31_vs_NFOD"] = mcnemar_exact(
        np.asarray(rgd1_clean500_cmp["SpinFlow_V31"]["matched_k"]["pred_flags"], dtype=bool)[pos_c5].tolist(),
        np.asarray(rgd1_clean500_cmp["GFN2_xTB_NFOD"]["matched_k"]["pred_flags"], dtype=bool)[pos_c5].tolist(),
    )

    # 4. Validation-split threshold audit + Statistical Rigor on MME55 & T1x-50
    val_audit = audit_validation_thresholds()

    # T1x-50 McNemar & Fock stats
    t1x50 = [json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/gpu_sella_t1x50_e2e_v31.jsonl")]
    by_arm = {}
    for r in t1x50:
        by_arm.setdefault(r["arm"], []).append(r)

    mme_rows = [json.loads(l) for l in open(WORKSPACE / "results/v100_p0p1/gpu_sella_mme55_carbon9_strict_v3_all18.jsonl")]
    mme_minao = {r["sample_id"]: r for r in mme_rows if r["arm"] == "arm_minao"}
    mme_gext = {r["sample_id"]: r for r in mme_rows if r["arm"] == "arm_g_ext_diis"}
    mme_fpe = lambda r: float(r["total_fock_evals"]) / max(1, int(r["total_evals"]))
    mme_diffs = [mme_fpe(mme_gext[k]) - mme_fpe(mme_minao[k]) for k in mme_minao]

    out_cheap = {
        "test287_baselines": test287_cmp,
        "rgd1_500_all": run_rgd_slice(rgd_blind),
        "rgd1_clean_exact": run_rgd_slice(rgd_clean_exact),
        "rgd1_clean_parent": run_rgd_slice(rgd_clean_parent),
        "rgd1_clean500": rgd1_clean500_cmp,
    }
    # Remove large pred_flags arrays before writing summary JSON
    for sec in out_cheap.values():
        if isinstance(sec, dict):
            for m in sec.values():
                if isinstance(m, dict) and "matched_k" in m and "pred_flags" in m["matched_k"]:
                    del m["matched_k"]["pred_flags"]

    (WORKSPACE / "results/ncs_v2_rebuttal/cheap_baselines_summary.json").write_text(json.dumps(out_cheap, indent=2) + "\n", encoding="utf-8")

    # Validation & statistical rigor report
    rng_m = np.random.default_rng(2026)
    mme_boot = [np.mean(rng_m.choice(mme_diffs, size=len(mme_diffs), replace=True)) for _ in range(10000)]
    rigor = {
        "validation_threshold_audit": val_audit,
        "mme55_paired_fock_per_eval": {
            "n_clusters": len(mme_diffs),
            "minao_mean": float(np.mean([mme_fpe(r) for r in mme_minao.values()])),
            "gext_mean": float(np.mean([mme_fpe(r) for r in mme_gext.values()])),
            "mean_diff": float(np.mean(mme_diffs)),
            "diff_ci95": [float(np.percentile(mme_boot, 2.5)), float(np.percentile(mme_boot, 97.5))],
        },
        "test287_route_bs_hits_mcnemar_v31_vs_v25": mcnemar_exact(
            [bool(r["pred_hit_gs"] or (r["pred_wants_uks"] and r["pred_s2"] < 0.05 and r["uks_mix_minao_hit_gs"])) for r in t287_eval if r["gt_s2"] > 0.05],
            [bool(v25_t287[r["sample_id"]]["pred_hit_gs"]) for r in t287_eval if r["gt_s2"] > 0.05],
        ),
    }
    (WORKSPACE / "results/ncs_v2_rebuttal/statistical_rigor_v2.json").write_text(json.dumps(rigor, indent=2) + "\n", encoding="utf-8")

    print("=== CHEAP BASELINES & STATISTICAL AUDIT ===")
    for label, blk in [("Test-287", out_cheap["test287_baselines"]), ("RGD1-Clean(parent)", out_cheap["rgd1_clean_parent"])]:
        print(f"[{label}] n={blk['n']} (k_match={blk['flag_k_v31']}):")
        for mname in ("SpinFlow_V31", "SpinFlow_V25" if label == "Test-287" else "SpinFlow_V25_ZeroOMol25", "Geometry_GBDT_T1x", "Geometry_RF_T1x", "GFN2_xTB_NFOD", "GFN2_xTB_NegGap"):
            m = blk[mname]
            mk = m["matched_k"]
            print(f"  {mname:<25s} AUROC={m['auroc']:.3f} PR-AUC={m['prauc']:.3f} | @k Recall={mk['recall']['k']}/{mk['recall']['n']} ({100*mk['recall']['rate']:.1f}%) Prec={100*mk['precision']['rate']:.1f}%")
    print("RGD1-Clean ΔAUROC V31 vs NFOD:", out_cheap["rgd1_clean_parent"]["delta_auroc_V31_vs_NFOD"])
    print("RGD1-Clean ΔAUROC V25(0-OMol25!) vs NFOD:", out_cheap["rgd1_clean_parent"]["delta_auroc_V25_vs_NFOD"])
    print("Val threshold audit:", {k: val_audit[k] for k in ("n_val_ms0", "n_val_bs", "val_auroc", "youden_j_optimal_tau", "f2_optimal_tau", "ms_per_mol_batch64")})


if __name__ == "__main__":
    main()
