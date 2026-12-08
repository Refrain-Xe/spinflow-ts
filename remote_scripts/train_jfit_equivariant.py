#!/usr/bin/env python
"""Train and evaluate V1/V2 JFitEquivariantNet on def2-universal-jfit density coefficients."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[1]
try:
    from dft_scf_flow.equivariant_jfit_net import (
        HA_TO_KCAL,
        JFitCoeffDataset,
        JFitEquivariantNet,
        NeighborPairJ2CCache,
        _coulomb_metric_loss,
        _eval_atomic_coulomb_plan,
        _prepare_atomic_coulomb_plan,
        apply_rp_dropout,
        build_atomic_j2c_table,
        build_bs_oversample_indices,
        collate_jfit_batch,
        compute_equivariant_loss,
        compute_exact_mol_j2c_coulomb_error_kcal,
        compute_v2_flow_loss,
        load_jfit_schema,
    )
except ImportError:
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))
    from equivariant_jfit_net import (
        HA_TO_KCAL,
        JFitCoeffDataset,
        JFitEquivariantNet,
        NeighborPairJ2CCache,
        _coulomb_metric_loss,
        _eval_atomic_coulomb_plan,
        _prepare_atomic_coulomb_plan,
        apply_rp_dropout,
        build_atomic_j2c_table,
        build_bs_oversample_indices,
        collate_jfit_batch,
        compute_equivariant_loss,
        compute_exact_mol_j2c_coulomb_error_kcal,
        compute_v2_flow_loss,
        load_jfit_schema,
    )

GATE_SIDS = [
    4439, 1155, 4120, 249, 4517, 9246, 2554, 1093, 1285, 4105,
    1062, 1790, 8548, 5969, 7953, 4063, 7938, 7060, 8885, 8831,
]
_PAT_RGD_EXACT = re.compile(r"rgd_uks__(MR_\d+_\d+)_")
_PAT_RGD_PARENT = re.compile(r"^(MR_\d+)_\d+$")
_PAT_TRAIL_QM = re.compile(r"_(-?\d+)_(\d+)$")


def filter_samples_by_rxn_ids(samples: list[dict[str, Any]], exclude_json: str | Path) -> tuple[list[dict[str, Any]], int]:
    """Filter out samples whose exact or parent reaction ID matches any excluded audit set."""
    cfg = json.loads(Path(exclude_json).read_text(encoding="utf-8"))
    bad_rgd_exact = set(cfg.get("rgd1_500_exact_rxns", []))
    bad_rgd_parent = set(cfg.get("rgd1_500_parent_mrs", []))
    bad_omol_exact = set(cfg.get("omol25_627_exact_rxns", [])) | set(cfg.get("omol25_large_exact_rxns", []))
    bad_sids = set(cfg.get("exclude_sample_ids", []))

    kept: list[dict[str, Any]] = []
    removed = 0
    for s in samples:
        sid = str(s.get("sample_id", ""))
        drop = sid in bad_sids
        if not drop:
            m_rgd = _PAT_RGD_EXACT.search(sid)
            if m_rgd:
                ex = m_rgd.group(1)
                mp = _PAT_RGD_PARENT.match(ex)
                par = mp.group(1) if mp else ex
                if ex in bad_rgd_exact or par in bad_rgd_parent:
                    drop = True
        if not drop and "__" in sid:
            parts = sid.split("__")
            if len(parts) >= 3:
                subset = parts[-2]
                tail_no_qm = _PAT_TRAIL_QM.sub("", parts[-1])
                if f"{subset}::{tail_no_qm}" in bad_omol_exact:
                    drop = True
        if drop:
            removed += 1
        else:
            kept.append(s)
    return kept, removed


def _pick_device(req: str) -> torch.device:
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def _compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Rank-based Mann-Whitney U AUROC (handles ties accurately; 0.0 on single class)."""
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


@torch.no_grad()
def evaluate(
    net: JFitEquivariantNet,
    ds: JFitCoeffDataset,
    batch_size: int,
    device: torch.device,
    spin_weight: float,
    dirad_weight: float,
    pos_spin_mult: float = 5.0,
    flow_branches: int = 4,
    flow_steps: int = 6,
    noise_std: float = 0.06,
    isolate_dirad_ms0: bool = False,
    atomic_j2c: dict[int, torch.Tensor] | None = None,
    z_naux_map: dict[int, int] | None = None,
    pair_cache: NeighborPairJ2CCache | None = None,
    use_source_level: bool = False,
) -> dict[str, Any]:
    net.eval()
    se_tot = sq_tot = n_tot = 0.0
    se_spin = n_spin = 0.0
    coulomb_kcal_vals: list[float] = []
    dirad_cos: list[float] = []
    dirad_best_cos: list[float] = []
    pred_spin_norms: list[float] = []
    pred_best_spin_norms: list[float] = []
    gt_spin_norms: list[float] = []
    y_dirad: list[int] = []
    p_dirad: list[float] = []
    formulas_all: list[str] = []
    dirad_bces: list[float] = []
    dirad_tp = dirad_fp = dirad_tn = dirad_fn = 0
    losses = []

    for i0 in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(i0, min(len(ds), i0 + batch_size))]
        batch = collate_jfit_batch(items, device=device)
        src_lvl = batch["source_level"] if use_source_level else None

        if net.use_spin_flow:
            res = net.sample_spin_branches(
                batch["z_atoms"],
                batch["pos"],
                batch["batch_idx"],
                batch["charge"],
                batch["spin"],
                batch["q_tot_target"],
                batch["q_spin_target"],
                pos_r=batch["pos_r"],
                pos_p=batch["pos_p"],
                has_rp=batch["has_rp"],
                n_branches=flow_branches,
                n_steps=flow_steps,
                noise_std=noise_std,
                seed=2026 + i0,
                source_level=src_lvl,
            )
            preds = {
                "c_tot": res["c_tot"],
                "c_spin": res["c_spin"],
                "dirad_logits": res["dirad_logits"],
            }
        else:
            preds = net(
                batch["z_atoms"],
                batch["pos"],
                batch["batch_idx"],
                batch["charge"],
                batch["spin"],
                batch["q_tot_target"],
                batch["q_spin_target"],
                pos_r=batch["pos_r"],
                pos_p=batch["pos_p"],
                has_rp=batch["has_rp"],
                source_level=src_lvl,
            )
            res = None

        _, st = compute_equivariant_loss(
            preds, batch, spin_weight=spin_weight, dirad_weight=dirad_weight, pos_spin_mult=pos_spin_mult
        )
        losses.append(st["loss_total"])
        raw_dmask = batch.get("dirad_mask")
        if isolate_dirad_ms0 or raw_dmask is not None:
            dmask = (
                raw_dmask.to(device=device, dtype=torch.bool)
                if raw_dmask is not None
                else torch.ones((len(items),), device=device, dtype=torch.bool)
            )
            if isolate_dirad_ms0:
                dmask = dmask & (batch["spin"] == 0)
            if bool(dmask.any()):
                bce_val = F.binary_cross_entropy_with_logits(
                    preds["dirad_logits"][dmask],
                    batch["is_diradical"][dmask].to(preds["dirad_logits"].dtype),
                    pos_weight=preds["dirad_logits"].new_tensor(4.0),
                )
                dirad_bces.append(float(bce_val.detach().cpu()))
        else:
            dmask = torch.ones((len(items),), device=device, dtype=torch.bool)
            bce_val = F.binary_cross_entropy_with_logits(
                preds["dirad_logits"],
                batch["is_diradical"].to(preds["dirad_logits"].dtype),
                pos_weight=preds["dirad_logits"].new_tensor(4.0),
            )
            dirad_bces.append(float(bce_val.detach().cpu()))

        probs = torch.sigmoid(preds["dirad_logits"]).detach().cpu().numpy()
        dmask_np = dmask.detach().cpu().numpy()
        l_list = batch.get("j2c_L")
        ek_vec_atomic: list[float] | None = None
        if (l_list is None or all(lb is None for lb in l_list)) and atomic_j2c is not None and z_naux_map is not None:
            b_cpu = batch["batch_idx"].detach().cpu().tolist()
            mol_aidx: list[list[int]] = [[] for _ in range(len(items))]
            for ai, bi in enumerate(b_cpu):
                mol_aidx[bi].append(ai)
            z_cpu = batch["z_atoms"].detach().cpu().tolist()
            q_mols = [
                torch.cat([getattr(net, f"q_int_{net.z_to_idx[int(z_cpu[ai])]}").to(device=device, dtype=preds["c_tot"][0].dtype) for ai in idxs], dim=0)
                for idxs in mol_aidx
            ]
            ev_pairs = pair_cache.get_batch_pair_blocks(items) if pair_cache is not None else None
            ev_plan = _prepare_atomic_coulomb_plan(
                batch["z_atoms"], batch["pos"], mol_aidx, q_mols, atomic_j2c, z_naux_map, pair_blocks=ev_pairs
            )
            diffs_ev = [preds["c_tot"][b] - batch["c_tot"][b] for b in range(len(items))]
            e_quad_ev = _eval_atomic_coulomb_plan(ev_plan, torch.cat(diffs_ev, dim=0))
            ek_vec_atomic = (0.5 * e_quad_ev.detach() * HA_TO_KCAL).cpu().tolist()

        for b in range(len(items)):
            ct_p = preds["c_tot"][b]
            ct_g = batch["c_tot"][b]
            if l_list is not None and l_list[b] is not None:
                u = torch.mv(l_list[b].t(), ct_p - ct_g)
                coulomb_kcal_vals.append(float((0.5 * torch.dot(u, u) * HA_TO_KCAL).detach().cpu()))
            elif ek_vec_atomic is not None:
                coulomb_kcal_vals.append(float(ek_vec_atomic[b]))

            ct_p_np = ct_p.detach().cpu().numpy()
            ct_g_np = items[b]["c_tot"]
            se_tot += float(np.sum((ct_p_np - ct_g_np) ** 2))
            sq_tot += float(np.sum(ct_g_np ** 2))
            n_tot += float(ct_g_np.size)

            cs_p = preds["c_spin"][b].detach().cpu().numpy()
            cs_g = items[b]["c_spin"]
            d_pos = float(np.sum((cs_p - cs_g) ** 2))
            d_neg = float(np.sum((cs_p + cs_g) ** 2))
            se_spin += d_pos if int(items[b]["spin"]) != 0 else min(d_pos, d_neg)
            n_spin += float(cs_g.size)

            is_d = bool(items[b]["is_diradical"])
            prob_b = float(probs[b])
            if bool(dmask_np[b]):
                y_dirad.append(1 if is_d else 0)
                p_dirad.append(prob_b)
                formulas_all.append(items[b].get("formula", ""))
                pred_d = bool(prob_b >= 0.5)
                if is_d and pred_d:
                    dirad_tp += 1
                elif (not is_d) and pred_d:
                    dirad_fp += 1
                elif (not is_d) and (not pred_d):
                    dirad_tn += 1
                else:
                    dirad_fn += 1

            ng = float(np.linalg.norm(cs_g))
            np_norm = float(np.linalg.norm(cs_p))
            if is_d:
                pred_spin_norms.append(np_norm)
                gt_spin_norms.append(ng)
                if ng > 1e-6 and np_norm > 1e-8:
                    dirad_cos.append(abs(float(np.dot(cs_p, cs_g))) / (np_norm * ng))
                if res is not None:
                    brs = res["c_spin_branches"][b].detach().cpu().numpy()
                    best_c = 0.0
                    best_n = np_norm
                    for br in brs:
                        bn = float(np.linalg.norm(br))
                        if ng > 1e-6 and bn > 1e-8:
                            cv = abs(float(np.dot(br, cs_g))) / (bn * ng)
                            if cv > best_c:
                                best_c = cv
                                best_n = bn
                    dirad_best_cos.append(best_c)
                    pred_best_spin_norms.append(best_n)

    # Intra-formula AUROC breakdown
    by_form: dict[str, tuple[list[int], list[float]]] = {}
    for fm, yv, pv in zip(formulas_all, y_dirad, p_dirad):
        by_form.setdefault(fm, ([], []))
        by_form[fm][0].append(yv)
        by_form[fm][1].append(pv)
    auroc_by_formula: dict[str, float] = {}
    mixed_weights: list[int] = []
    mixed_aurocs: list[float] = []
    for fm, (ys, ps) in sorted(by_form.items()):
        if any(y == 1 for y in ys) and any(y == 0 for y in ys):
            af = _compute_auroc(ys, ps)
            auroc_by_formula[fm] = af
            mixed_aurocs.append(af)
            mixed_weights.append(len(ys))
    intra_auroc = (
        float(np.average(mixed_aurocs, weights=mixed_weights)) if mixed_aurocs else 0.0
    )

    rmse_tot = float(np.sqrt(se_tot / max(1.0, n_tot)))
    rms_gt_tot = float(np.sqrt(sq_tot / max(1.0, n_tot)))
    rmse_spin = float(np.sqrt(se_spin / max(1.0, n_spin)))
    norm_ratio = (
        float(np.mean(pred_spin_norms) / max(1e-8, float(np.mean(gt_spin_norms))))
        if gt_spin_norms
        else 0.0
    )
    best_norm_ratio = (
        float(np.mean(pred_best_spin_norms) / max(1e-8, float(np.mean(gt_spin_norms))))
        if pred_best_spin_norms and gt_spin_norms
        else norm_ratio
    )
    return {
        "n": len(ds),
        "loss": float(np.mean(losses)) if losses else 0.0,
        "loss_dirad_bce": float(np.mean(dirad_bces)) if dirad_bces else 0.0,
        "ctot_rmse": rmse_tot,
        "ctot_rel_rmse": rmse_tot / max(1e-8, rms_gt_tot),
        "ctot_coulomb_kcal_med": float(np.median(coulomb_kcal_vals)) if coulomb_kcal_vals else 0.0,
        "ctot_coulomb_kcal_mean": float(np.mean(coulomb_kcal_vals)) if coulomb_kcal_vals else 0.0,
        "cspin_rmse": rmse_spin,
        "dirad_acc": float((dirad_tp + dirad_tn) / max(1, dirad_tp + dirad_tn + dirad_fp + dirad_fn)),
        "dirad_auroc": _compute_auroc(y_dirad, p_dirad),
        "intra_formula_auroc_mean": intra_auroc,
        "auroc_by_formula": auroc_by_formula,
        "dirad_recall": float(dirad_tp / max(1, dirad_tp + dirad_fn)),
        "dirad_precision": float(dirad_tp / max(1, dirad_tp + dirad_fp)),
        "dirad_tp": dirad_tp,
        "dirad_fp": dirad_fp,
        "dirad_tn": dirad_tn,
        "dirad_fn": dirad_fn,
        "dirad_cspin_cos_mean": float(np.mean(dirad_cos)) if dirad_cos else 0.0,
        "dirad_cspin_norm_ratio": norm_ratio,
        "best_of_m_cspin_cos_mean": float(np.mean(dirad_best_cos)) if dirad_best_cos else (float(np.mean(dirad_cos)) if dirad_cos else 0.0),
        "best_of_m_cspin_norm_ratio": best_norm_ratio,
    }


@torch.no_grad()
def evaluate_exact_j2c_split(
    net: JFitEquivariantNet,
    ds: JFitCoeffDataset,
    batch_size: int,
    device: torch.device,
    schema_path: str | Path | None = None,
    use_source_level: bool = False,
    num_workers: int = 8,
) -> dict[str, Any]:
    """Compute exact full-molecular PySCF int2c2e Coulomb energy errors 0.5*dc^T J2c dc (kcal/mol)."""
    from concurrent.futures import ThreadPoolExecutor

    net.eval()
    schema = load_jfit_schema(schema_path)
    z_to_sym = {int(m["Z"]): sym for sym, m in schema["elements"].items()}

    tasks: list[tuple[dict[str, Any], np.ndarray]] = []
    for i0 in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(i0, min(len(ds), i0 + batch_size))]
        batch = collate_jfit_batch(items, device=device)
        src_lvl = batch["source_level"] if use_source_level else None
        bb = net.forward_backbone(
            batch["z_atoms"],
            batch["pos"],
            batch["batch_idx"],
            batch["charge"],
            batch["spin"],
            batch["q_tot_target"],
            batch["q_spin_target"],
            pos_r=batch["pos_r"],
            pos_p=batch["pos_p"],
            has_rp=batch["has_rp"],
            source_level=src_lvl,
        )
        for b, it in enumerate(items):
            dc = bb["c_tot"][b].detach().cpu().numpy().astype(np.float64) - np.asarray(it["c_tot"], dtype=np.float64)
            tasks.append((it, dc))

    def _eval_one(pair: tuple[dict[str, Any], np.ndarray]) -> dict[str, Any]:
        it, dc = pair
        err_kcal = compute_exact_mol_j2c_coulomb_error_kcal(
            it["z"],
            it["pos"],
            dc,
            z_to_sym=z_to_sym,
            charge=int(it["charge"]),
            spin=int(it["spin"]),
        )
        return {
            "sample_id": str(it["sample_id"]),
            "natoms": int(len(it["z"])),
            "charge": int(it["charge"]),
            "spin": int(it["spin"]),
            "is_diradical": bool(it["is_diradical"]),
            "source_level": float(it.get("source_level", 0.0)),
            "exact_j2c_kcal": float(err_kcal),
        }

    if num_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(int(num_workers), len(tasks))) as ex:
            rows = list(ex.map(_eval_one, tasks))
    else:
        rows = [_eval_one(p) for p in tasks]

    vals = np.array([r["exact_j2c_kcal"] for r in rows], dtype=np.float64)
    by_lvl: dict[str, dict[str, Any]] = {}
    for lvl_val in sorted({float(r["source_level"]) for r in rows}):
        sub = np.array([r["exact_j2c_kcal"] for r in rows if float(r["source_level"]) == lvl_val], dtype=np.float64)
        by_lvl[f"level_{int(round(lvl_val))}"] = {
            "n": int(sub.size),
            "median_kcal": float(np.median(sub)),
            "mean_kcal": float(np.mean(sub)),
            "p90_kcal": float(np.percentile(sub, 90)),
            "max_kcal": float(np.max(sub)),
        }
    return {
        "n": int(vals.size),
        "median_kcal": float(np.median(vals)) if vals.size else 0.0,
        "mean_kcal": float(np.mean(vals)) if vals.size else 0.0,
        "p90_kcal": float(np.percentile(vals, 90)) if vals.size else 0.0,
        "p95_kcal": float(np.percentile(vals, 95)) if vals.size else 0.0,
        "max_kcal": float(np.max(vals)) if vals.size else 0.0,
        "by_source_level": by_lvl,
        "per_sample": rows,
    }


@torch.no_grad()
def export_predictions(
    net: JFitEquivariantNet,
    ds: JFitCoeffDataset,
    batch_size: int,
    device: torch.device,
    out_npz: Path,
    only_sample_ids: set[str] | None = None,
    flow_branches: int = 4,
    flow_steps: int = 6,
    noise_std: float = 0.06,
    use_source_level: bool = False,
) -> int:
    net.eval()
    payload: dict[str, np.ndarray] = {}
    count = 0
    for i0 in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(i0, min(len(ds), i0 + batch_size))]
        if only_sample_ids is not None:
            items = [it for it in items if it["sample_id"] in only_sample_ids]
        if not items:
            continue
        batch = collate_jfit_batch(items, device=device)
        src_lvl = batch["source_level"] if use_source_level else None
        if net.use_spin_flow:
            preds = net.sample_spin_branches(
                batch["z_atoms"],
                batch["pos"],
                batch["batch_idx"],
                batch["charge"],
                batch["spin"],
                batch["q_tot_target"],
                batch["q_spin_target"],
                pos_r=batch["pos_r"],
                pos_p=batch["pos_p"],
                has_rp=batch["has_rp"],
                n_branches=flow_branches,
                n_steps=flow_steps,
                noise_std=noise_std,
                seed=2026 + i0,
                source_level=src_lvl,
            )
        else:
            preds = net(
                batch["z_atoms"],
                batch["pos"],
                batch["batch_idx"],
                batch["charge"],
                batch["spin"],
                batch["q_tot_target"],
                batch["q_spin_target"],
                pos_r=batch["pos_r"],
                pos_p=batch["pos_p"],
                has_rp=batch["has_rp"],
                source_level=src_lvl,
            )
        probs = torch.sigmoid(preds["dirad_logits"]).detach().cpu().numpy()
        for b, it in enumerate(items):
            sid = it["sample_id"]
            payload[f"{sid}::c_tot"] = preds["c_tot"][b].detach().cpu().numpy().astype(np.float64)
            payload[f"{sid}::c_spin"] = preds["c_spin"][b].detach().cpu().numpy().astype(np.float64)
            if "c_spin_branches" in preds:
                payload[f"{sid}::c_spin_branches"] = (
                    preds["c_spin_branches"][b].detach().cpu().numpy().astype(np.float64)
                )
            payload[f"{sid}::dirad_prob"] = np.array([float(probs[b])], dtype=np.float64)
            count += 1
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="Train JFitEquivariantNet (V1 or V2 Coulomb+RP+Flow)")
    ap.add_argument("--train-dirs", nargs="+", required=True)
    ap.add_argument("--val-dirs", nargs="+", required=True)
    ap.add_argument("--test-dirs", nargs="+", default=None)
    ap.add_argument("--npz", nargs="*", default=None, help="Optional endpoint/geom .npz file(s); <dir>/geoms.npz auto-loaded")
    ap.add_argument("--j2c-npz", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden-s", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--spin-weight", type=float, default=2.0)
    ap.add_argument("--pos-spin-mult", type=float, default=5.0)
    ap.add_argument("--dirad-weight", type=float, default=0.25)
    ap.add_argument("--coulomb-weight", type=float, default=1.0)
    ap.add_argument("--amp-weight", type=float, default=0.25)
    ap.add_argument("--noise-std", type=float, default=0.06)
    ap.add_argument("--use-rp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rp-dropout", type=float, default=0.0, help="V3 R/P conditioning dropout prob (e.g. 0.30)")
    ap.add_argument("--schema", default=None, help="Optional expanded jfit element schema JSON (e.g. V3 B/Si/I)")
    ap.add_argument("--use-spin-flow", action="store_true")
    ap.add_argument("--decouple-spin-flow", action="store_true", help="V3 decoupled M_S=0 vs S>0 flow loss")
    ap.add_argument("--ms0-flow-weight", type=float, default=2.0)
    ap.add_argument("--spos-flow-weight", type=float, default=1.0)
    ap.add_argument("--isolate-dirad-ms0", action="store_true", help="V3 backprop dirad_head only on verified spin==0")
    ap.add_argument("--use-atomic-coulomb", action="store_true", help="Use O(N) Bochner-SPD exact atomic J_Z + erf LR Coulomb fallback (recommended, strictly SPD)")
    ap.add_argument("--use-pair-coulomb", action="store_true", help="[EXPERIMENTAL/DEPRECATED] Truncated neighbor-pair J_AB blocks (R_AB < cutoff) + LR monopole; spectrally indefinite (lambda_min < 0) on multi-atom molecules, prefer --use-atomic-coulomb")
    ap.add_argument("--pair-cutoff-ang", type=float, default=4.0, help="Neighbor-pair cutoff in Angstrom for exact J_AB blocks")
    ap.add_argument("--pair-cache-gb", type=float, default=4.0, help="RAM cap (GB) for cached fp16 neighbor-pair J_AB blocks")
    ap.add_argument("--pair-workers", type=int, default=8, help="ThreadPool workers for PySCF neighbor-pair J_AB build")
    ap.add_argument("--source-level-auto", action="store_true", help="V3.1 1-bit source_level conditioning (OMol25_* -> 1, T1x_* -> 0)")
    ap.add_argument("--oversample-bs-ratio", type=float, default=0.0, help="Weighted random oversampling ratio for tier1_ms0_bs per epoch (e.g. 0.25)")
    ap.add_argument("--fine-tune-v31", action="store_true", help="Warm-start V3.1 fine-tune from --resume-ckpt (strict=False, fresh epoch/LR/best_score)")
    ap.add_argument("--export-exact-j2c-json", nargs="?", const="AUTO", default=None, help="Export exact PySCF molecular J2c Coulomb error JSON on Val & Test splits")
    ap.add_argument("--eval-only", action="store_true", help="Skip training loop; evaluate/export --resume-ckpt directly")
    ap.add_argument("--flow-branches", type=int, default=4)
    ap.add_argument("--flow-steps", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--export-gate-20", action="store_true")
    ap.add_argument("--export-prefix", default="pred")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--exclude-rxn-ids-json", default=None, help="Optional JSON of reaction IDs / sample IDs to exclude from train_ds for zero-leakage retraining")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast on CUDA for GNN layers (fp32 loss)")
    ap.add_argument("--resume-ckpt", default=None, help="Optional checkpoint .pt path to warm-start / resume from")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    print(
        f"[train_jfit] device={device} hidden_s={args.hidden_s} n_layers={args.n_layers} "
        f"epochs={args.epochs} use_rp={args.use_rp} rp_drop={args.rp_dropout} "
        f"use_spin_flow={args.use_spin_flow} decouple={args.decouple_spin_flow} "
        f"isolate_dirad={args.isolate_dirad_ms0} source_level_auto={args.source_level_auto} "
        f"oversample_bs={args.oversample_bs_ratio} pair_coul={args.use_pair_coulomb} "
        f"ft_v31={args.fine_tune_v31} schema={args.schema} j2c_npz={args.j2c_npz}",
        flush=True,
    )

    train_ds = (
        JFitCoeffDataset(
            args.train_dirs,
            args.npz,
            schema_path=args.schema,
            j2c_npz=args.j2c_npz,
            load_rp=args.use_rp,
            auto_source_level=args.source_level_auto,
        )
        if not args.eval_only
        else None
    )
    if train_ds is not None and args.exclude_rxn_ids_json:
        train_ds.samples, n_excl = filter_samples_by_rxn_ids(train_ds.samples, Path(args.exclude_rxn_ids_json))
        print(f"[train_jfit] excluded {n_excl} overlapping reaction samples via {args.exclude_rxn_ids_json}; remaining={len(train_ds)}", flush=True)
    if train_ds is not None and args.max_train > 0 and len(train_ds) > args.max_train:
        sub_rng = np.random.default_rng(args.seed + 777)
        keep_idx = sorted(sub_rng.choice(len(train_ds), size=args.max_train, replace=False).tolist())
        train_ds.samples = [train_ds.samples[i] for i in keep_idx]
        print(f"[train_jfit] subsampled train -> {len(train_ds)} (max_train={args.max_train})", flush=True)
    val_ds = JFitCoeffDataset(
        args.val_dirs,
        args.npz,
        schema_path=args.schema,
        j2c_npz=args.j2c_npz,
        load_rp=args.use_rp,
        auto_source_level=args.source_level_auto,
    )
    test_ds = (
        JFitCoeffDataset(
            args.test_dirs,
            args.npz,
            schema_path=args.schema,
            j2c_npz=args.j2c_npz,
            load_rp=args.use_rp,
            auto_source_level=args.source_level_auto,
        )
        if args.test_dirs
        else None
    )
    if train_ds is not None:
        n_bs_tr = sum(1 for s in train_ds.samples if int(s["spin"]) == 0 and bool(s["is_diradical"]))
        n_lvl1_tr = sum(1 for s in train_ds.samples if float(s.get("source_level", 0.0)) > 0.5)
        print(
            f"[train_jfit] loaded train={len(train_ds)} (ms0_bs={n_bs_tr} [{100*n_bs_tr/max(1,len(train_ds)):.2f}%], "
            f"level1_omol25={n_lvl1_tr}) val={len(val_ds)} test={len(test_ds) if test_ds else 0}",
            flush=True,
        )
    else:
        print(f"[train_jfit] eval_only: val={len(val_ds)} test={len(test_ds) if test_ds else 0}", flush=True)

    net = JFitEquivariantNet(
        schema_path=args.schema, hidden_s=args.hidden_s, n_layers=args.n_layers, use_spin_flow=args.use_spin_flow
    ).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[train_jfit] model params={n_params:,}", flush=True)

    atomic_j2c = z_naux_map = None
    pair_cache: NeighborPairJ2CCache | None = None
    if args.use_atomic_coulomb or args.use_pair_coulomb:
        atomic_j2c, z_naux_map = build_atomic_j2c_table(schema_path=args.schema, device=device)
        print(f"[train_jfit] built atomic+LR Coulomb metric table ({len(atomic_j2c)} elements)", flush=True)
    if args.use_pair_coulomb:
        print(
            "[train_jfit][WARN] --use-pair-coulomb (hard-truncated R<cutoff J_AB + monopole LR) is spectrally "
            "indefinite (lambda_min < 0) on multi-atom molecules and can cause clamp-to-zero RMSE inflation; "
            "prefer strictly-SPD Bochner-capped --use-atomic-coulomb alone!",
            flush=True,
        )
        pair_cache = NeighborPairJ2CCache(
            schema_path=args.schema,
            pair_cutoff_ang=args.pair_cutoff_ang,
            max_cache_gb=args.pair_cache_gb,
            num_workers=args.pair_workers,
            store_fp16=True,
        )
        print(
            f"[train_jfit] enabled exact neighbor-pair J_AB blocks "
            f"(cutoff={args.pair_cutoff_ang:.2f} A, cache_cap={args.pair_cache_gb:.1f} GB, workers={args.pair_workers})",
            flush=True,
        )

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup_ep = max(0, min(int(args.warmup_epochs), max(0, args.epochs - 1)))
    if warmup_ep > 0:
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.05, end_factor=1.0, total_iters=warmup_ep),
                torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - warmup_ep), eta_min=1e-5),
            ],
            milestones=[warmup_ep],
        )
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-5)
    use_bf16 = bool(args.bf16 and device.type == "cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    best_ckpt = out_dir / "best_model.pt"
    history = []
    start_ep = 1

    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        rckpt = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        inc = net.load_state_dict(rckpt["model"], strict=False)
        print(
            f"[train_jfit] loaded weights from {args.resume_ckpt} "
            f"(missing={list(inc.missing_keys)}, unexpected={list(inc.unexpected_keys)})",
            flush=True,
        )
        if args.fine_tune_v31 or args.eval_only:
            start_ep = 1
            best_score = float("inf")
            if args.eval_only:
                torch.save(
                    {"model": net.state_dict(), "args": vars(args), "val_metrics": rckpt.get("val_metrics") or {}, "epoch": int(rckpt.get("epoch", 0))},
                    best_ckpt,
                )
            print(
                f"[train_jfit] V3.1 fine-tune/eval mode: fresh start_ep={start_ep}, "
                f"lr={opt.param_groups[0]['lr']:.2e}, cond_level_proj zero-init preserved",
                flush=True,
            )
        else:
            prev_ep = int(rckpt.get("epoch", 0))
            start_ep = prev_ep + 1
            for _ in range(prev_ep):
                sched.step()
            vm = rckpt.get("val_metrics") or {}
            if (args.j2c_npz or args.use_atomic_coulomb or args.use_pair_coulomb) and vm.get("ctot_coulomb_kcal_med", 0.0) > 0.0:
                auc_term = vm["intra_formula_auroc_mean"] if vm.get("intra_formula_auroc_mean", 0.0) > 0.0 else vm.get("dirad_auroc", 0.0)
                best_score = float(vm["ctot_coulomb_kcal_med"]) + 2.0 * float(vm.get("loss_dirad_bce", 0.0)) - 1.0 * float(auc_term)
            elif vm.get("ctot_rmse") is not None:
                best_score = float(vm["ctot_rmse"])
            if not best_ckpt.exists():
                torch.save(rckpt, best_ckpt)
            print(
                f"[train_jfit] resumed from {args.resume_ckpt} (prev_ep={prev_ep}, start_ep={start_ep}, "
                f"lr={opt.param_groups[0]['lr']:.2e}, best_score={best_score:.3f})",
                flush=True,
            )

    rng = np.random.default_rng(args.seed + start_ep)
    flow_gen = torch.Generator(device=device)
    flow_gen.manual_seed(args.seed + 101 + start_ep)
    t_start = time.perf_counter()

    if not args.eval_only:
        assert train_ds is not None
        for ep in range(start_ep, args.epochs + 1):
            net.train()
            if args.oversample_bs_ratio > 0.0:
                perm = build_bs_oversample_indices(train_ds.samples, args.oversample_bs_ratio, rng)
            else:
                perm = rng.permutation(len(train_ds))
            ep_losses, ep_tot, ep_spin, ep_dir, ep_ckcal = [], [], [], [], []
            t_ep = time.perf_counter()
            for i0 in range(0, len(perm), args.batch_size):
                idxs = perm[i0 : i0 + args.batch_size]
                items = [train_ds[int(k)] for k in idxs]
                batch = collate_jfit_batch(items, device=device)
                if args.rp_dropout > 0.0:
                    batch = apply_rp_dropout(batch, args.rp_dropout, generator=flow_gen)
                src_lvl = batch["source_level"] if args.source_level_auto else None
                batch_pairs = pair_cache.get_batch_pair_blocks(items) if pair_cache is not None else None
                opt.zero_grad()

                if args.use_spin_flow:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        bb = net.forward_backbone(
                            batch["z_atoms"],
                            batch["pos"],
                            batch["batch_idx"],
                            batch["charge"],
                            batch["spin"],
                            batch["q_tot_target"],
                            batch["q_spin_target"],
                            pos_r=batch["pos_r"],
                            pos_p=batch["pos_p"],
                            has_rp=batch["has_rp"],
                            source_level=src_lvl,
                        )
                    if use_bf16:
                        bb["c_tot"] = [t.float() for t in bb["c_tot"]]
                        bb["q_int_mols"] = [t.float() for t in bb["q_int_mols"]]
                        bb["dirad_logits"] = bb["dirad_logits"].float()
                    loss, st = compute_v2_flow_loss(
                        net,
                        bb,
                        batch,
                        coulomb_weight=args.coulomb_weight,
                        spin_weight=args.spin_weight,
                        dirad_weight=args.dirad_weight,
                        amp_weight=args.amp_weight,
                        noise_std=args.noise_std,
                        generator=flow_gen,
                        decouple_spin_flow=args.decouple_spin_flow,
                        ms0_flow_weight=args.ms0_flow_weight,
                        spos_flow_weight=args.spos_flow_weight,
                        isolate_dirad_ms0=args.isolate_dirad_ms0,
                        atomic_j2c=atomic_j2c,
                        z_naux_map=z_naux_map,
                        pair_blocks=batch_pairs,
                    )
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        preds = net(
                            batch["z_atoms"],
                            batch["pos"],
                            batch["batch_idx"],
                            batch["charge"],
                            batch["spin"],
                            batch["q_tot_target"],
                            batch["q_spin_target"],
                            pos_r=batch["pos_r"],
                            pos_p=batch["pos_p"],
                            has_rp=batch["has_rp"],
                            source_level=src_lvl,
                        )
                    loss, st = compute_equivariant_loss(
                        preds,
                        batch,
                        spin_weight=args.spin_weight,
                        dirad_weight=args.dirad_weight,
                        pos_spin_mult=args.pos_spin_mult,
                    )

                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), float(args.grad_clip))
                if not torch.isfinite(gnorm):
                    opt.zero_grad()
                    continue
                opt.step()
                ep_losses.append(st["loss_total"])
                ep_tot.append(st["loss_tot"])
                ep_spin.append(st["loss_spin"])
                ep_dir.append(st["loss_dirad"])
                ep_ckcal.append(st.get("coulomb_kcal_mean", 0.0))
            sched.step()

            tr_loss = float(np.mean(ep_losses))
            tr_tot = float(np.mean(ep_tot))
            tr_spin = float(np.mean(ep_spin))
            tr_dir = float(np.mean(ep_dir))
            tr_ckcal = float(np.mean(ep_ckcal))

            cur_lr = float(opt.param_groups[0]["lr"])
            do_eval = (ep == 1) or (ep % max(1, int(args.eval_every)) == 0) or (ep == args.epochs)
            if not do_eval:
                print(
                    f"ep={ep:3d}/{args.epochs} t={time.perf_counter()-t_ep:.1f}s lr={cur_lr:.2e} | "
                    f"tr_tot={tr_tot:.5f} tr_ckcal={tr_ckcal:.2f} tr_spin={tr_spin:.5f} tr_dir={tr_dir:.4f}",
                    flush=True,
                )
                continue

            val_m = evaluate(
                net,
                val_ds,
                args.batch_size,
                device,
                args.spin_weight,
                args.dirad_weight,
                args.pos_spin_mult,
                flow_branches=args.flow_branches,
                flow_steps=args.flow_steps,
                noise_std=args.noise_std,
                isolate_dirad_ms0=args.isolate_dirad_ms0,
                atomic_j2c=atomic_j2c,
                z_naux_map=z_naux_map,
                pair_cache=pair_cache,
                use_source_level=args.source_level_auto,
            )
            rec = {
                "epoch": ep,
                "train_loss": tr_loss,
                "train_loss_tot": tr_tot,
                "train_loss_spin": tr_spin,
                "train_loss_dirad": tr_dir,
                "train_coulomb_kcal_mean": tr_ckcal,
                "epoch_s": time.perf_counter() - t_ep,
                **val_m,
            }
            history.append(rec)

            if (args.j2c_npz or args.use_atomic_coulomb or args.use_pair_coulomb) and val_m["ctot_coulomb_kcal_med"] > 0.0:
                auc_term = (
                    val_m["intra_formula_auroc_mean"]
                    if val_m["intra_formula_auroc_mean"] > 0.0
                    else val_m["dirad_auroc"]
                )
                score = val_m["ctot_coulomb_kcal_med"] + 2.0 * val_m["loss_dirad_bce"] - 1.0 * auc_term
            else:
                score = val_m["ctot_rmse"]
            torch.save({"model": net.state_dict(), "args": vars(args), "val_metrics": val_m, "epoch": ep}, out_dir / "last_model.pt")
            if score < best_score:
                best_score = score
                torch.save({"model": net.state_dict(), "args": vars(args), "val_metrics": val_m, "epoch": ep}, best_ckpt)

            print(
                f"ep={ep:3d}/{args.epochs} t={rec['epoch_s']:.1f}s | "
                f"tr_tot={tr_tot:.5f} tr_ckcal={tr_ckcal:.2f} tr_spin={tr_spin:.5f} tr_dir={tr_dir:.4f} | "
                f"val_ckcal_med={val_m['ctot_coulomb_kcal_med']:.2f} "
                f"rmse={val_m['ctot_rmse']:.5f} "
                f"intra_auc={val_m['intra_formula_auroc_mean']:.3f} "
                f"glob_auc={val_m['dirad_auroc']:.3f} "
                f"(tp={val_m['dirad_tp']} fp={val_m['dirad_fp']} fn={val_m['dirad_fn']}) "
                f"best_cos={val_m['best_of_m_cspin_cos_mean']:.3f} "
                f"best_snr={val_m['best_of_m_cspin_norm_ratio']:.2f}",
                flush=True,
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model"], strict=False)

    best_val_metrics = ckpt.get("val_metrics") or evaluate(
        net,
        val_ds,
        args.batch_size,
        device,
        args.spin_weight,
        args.dirad_weight,
        args.pos_spin_mult,
        flow_branches=args.flow_branches,
        flow_steps=args.flow_steps,
        noise_std=args.noise_std,
        isolate_dirad_ms0=args.isolate_dirad_ms0,
        atomic_j2c=atomic_j2c,
        z_naux_map=z_naux_map,
        pair_cache=pair_cache,
        use_source_level=args.source_level_auto,
    )
    summary: dict[str, Any] = {
        "device": str(device),
        "n_params": n_params,
        "elapsed_s": time.perf_counter() - t_start,
        "best_val": best_val_metrics,
        "history": history,
    }
    if test_ds is not None:
        test_m = evaluate(
            net,
            test_ds,
            args.batch_size,
            device,
            args.spin_weight,
            args.dirad_weight,
            args.pos_spin_mult,
            flow_branches=args.flow_branches,
            flow_steps=args.flow_steps,
            noise_std=args.noise_std,
            isolate_dirad_ms0=args.isolate_dirad_ms0,
            atomic_j2c=atomic_j2c,
            z_naux_map=z_naux_map,
            pair_cache=pair_cache,
            use_source_level=args.source_level_auto,
        )
        summary["test"] = test_m
        c5_auc = test_m["auroc_by_formula"].get("C5H5NO", 0.0)
        c3_auc = test_m["auroc_by_formula"].get("C3H5NO2", 0.0)
        print(
            f"[TEST] ckcal_med={test_m['ctot_coulomb_kcal_med']:.2f} kcal "
            f"(mean={test_m['ctot_coulomb_kcal_mean']:.2f}) rmse={test_m['ctot_rmse']:.5f} | "
            f"intra_auc={test_m['intra_formula_auroc_mean']:.3f} "
            f"(C5H5NO={c5_auc:.3f}, C3H5NO2={c3_auc:.3f}) "
            f"(tp={test_m['dirad_tp']} fp={test_m['dirad_fp']} fn={test_m['dirad_fn']}) "
            f"best_cos={test_m['best_of_m_cspin_cos_mean']:.3f} "
            f"best_snr={test_m['best_of_m_cspin_norm_ratio']:.2f}",
            flush=True,
        )
        if args.export_gate_20:
            gate_ids = {f"T1x_sid{s}_TS" for s in GATE_SIDS}
            p_g20 = out_dir / f"{args.export_prefix}_gate20_v2.npz"
            p_all = out_dir / f"{args.export_prefix}_test_all_v2.npz"
            n_exp = export_predictions(
                net, test_ds, args.batch_size, device, p_g20, only_sample_ids=gate_ids,
                flow_branches=args.flow_branches, flow_steps=args.flow_steps, noise_std=args.noise_std,
                use_source_level=args.source_level_auto,
            )
            n_all = export_predictions(
                net, test_ds, args.batch_size, device, p_all,
                flow_branches=args.flow_branches, flow_steps=args.flow_steps, noise_std=args.noise_std,
                use_source_level=args.source_level_auto,
            )
            print(f"[EXPORT] gate20={n_exp} -> {p_g20.name}, test_all={n_all} -> {p_all.name}", flush=True)

    if args.export_exact_j2c_json is not None:
        j2c_out = (
            out_dir / "exact_j2c_coulomb_eval.json"
            if str(args.export_exact_j2c_json) == "AUTO"
            else Path(args.export_exact_j2c_json)
        )
        j2c_payload: dict[str, Any] = {
            "checkpoint": str(best_ckpt),
            "source_level_auto": bool(args.source_level_auto),
        }
        val_j2c = evaluate_exact_j2c_split(
            net, val_ds, args.batch_size, device, schema_path=args.schema,
            use_source_level=args.source_level_auto, num_workers=args.pair_workers,
        )
        j2c_payload["val"] = val_j2c
        summary["val_exact_j2c_kcal_med"] = val_j2c["median_kcal"]
        summary["val_exact_j2c_kcal_mean"] = val_j2c["mean_kcal"]
        print(
            f"[EXACT_J2C VAL n={val_j2c['n']}] med={val_j2c['median_kcal']:.2f} kcal "
            f"mean={val_j2c['mean_kcal']:.2f} p90={val_j2c['p90_kcal']:.2f} by_level={val_j2c['by_source_level']}",
            flush=True,
        )
        if test_ds is not None:
            test_j2c = evaluate_exact_j2c_split(
                net, test_ds, args.batch_size, device, schema_path=args.schema,
                use_source_level=args.source_level_auto, num_workers=args.pair_workers,
            )
            j2c_payload["test"] = test_j2c
            summary["test_exact_j2c_kcal_med"] = test_j2c["median_kcal"]
            summary["test_exact_j2c_kcal_mean"] = test_j2c["mean_kcal"]
            print(
                f"[EXACT_J2C TEST n={test_j2c['n']}] med={test_j2c['median_kcal']:.2f} kcal "
                f"mean={test_j2c['mean_kcal']:.2f} p90={test_j2c['p90_kcal']:.2f}",
                flush=True,
            )
        j2c_out.parent.mkdir(parents=True, exist_ok=True)
        j2c_out.write_text(json.dumps(j2c_payload, indent=2), encoding="utf-8")
        print(f"[EXACT_J2C] saved -> {j2c_out}", flush=True)

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
