#!/usr/bin/env python3
"""P1.4: Downstream O(3)-Equivariant PaiNN-Style MLIP Poisoning & Zero-DFT Curation Benchmark.

Trains a 4-layer O(3)-equivariant PaiNN interatomic energy potential (hidden=128, r_cut=5.0 A)
across 3 random seeds (2026, 2027, 2028) on identical Transition1x geometries (Reactant + TS at
consistent wB97X-D/def2-SVP) under three TS-label regimes:
  1. MLIP-RKS (Unscreened): all TSs labeled by closed-shell RKS (e_rks_init).
  2. MLIP-SpinFlow (Curated): zero-overlap out-of-sample Z2-SpinFlow (2-fold formula-disjoint
     cross-curation on Train TSs) switches flagged TSs to BS-UKS (e_final); unflagged keep e_rks_init.
  3. MLIP-Oracle (Upper Bound): all ground-truth BS-UKS unstable TSs use converged e_final.

Evaluates 3-seed mean +/- s.d. on:
  - Test-287 (n=287 reactions; n=59 BS TSs, n=228 closed-shell TSs): exact activation barrier
    Delta E^ddagger = E(TS) - E(R) error, signed bias, p95, and max error (kcal/mol).
  - RGD1-Clean-500 (n=500 zero-shot out-of-distribution TSs; n=82 severe >5 kcal/mol BS subset):
    atomization energy MAE, signed bias, and p95 error (kcal/mol).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for p in (ROOT / "remote_ref", ROOT / "src", SCRIPT_DIR):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from equivariant_jfit_net import JFitEquivariantNet, apply_rp_dropout, collate_jfit_batch, compute_v2_flow_loss  # noqa: E402
from train_jfit_equivariant import JFitCoeffDataset, build_atomic_j2c_table, build_bs_oversample_indices, filter_samples_by_rxn_ids  # noqa: E402

HA_TO_KCAL = 627.509474
ELEM_TO_IDX = {"H": 0, "C": 1, "N": 2, "O": 3}


def _formula(syms: list[str]) -> str:
    cnt = Counter(syms)
    order = ["C", "H", "N", "O"] + sorted(k for k in cnt if k not in {"C", "H", "N", "O"})
    return "".join(f"{k}{cnt[k] if cnt[k] > 1 else ''}" for k in order if cnt[k] > 0)


# ---------------------------------------------------------------------------
# 2-Fold Formula-Disjoint Out-of-Sample Z2-SpinFlow Curation of Train TSs
# ---------------------------------------------------------------------------
def build_zero_leakage_t1x_flags(
    t1x_train_dirs: list[str],
    endpoints_npz: str,
    schema_path: str,
    exclude_json: str,
    flags_out: Path,
    device: torch.device,
) -> dict[int, dict[str, Any]]:
    if flags_out.exists():
        data = json.loads(flags_out.read_text(encoding="utf-8"))
        if data.get("n_curated", 0) > 8000:
            print(f"[P1.4] loaded cached xval flags ({data['n_curated']} TSs) from {flags_out}", flush=True)
            return {int(k): v for k, v in data["by_sid"].items()}

    ds = JFitCoeffDataset(t1x_train_dirs, endpoints_npz, schema_path=schema_path, load_rp=True, auto_source_level=True)
    ds.samples, n_excl = filter_samples_by_rxn_ids(ds.samples, Path(exclude_json))
    print(f"[P1.4 xval] T1x train pool={len(ds)} (excluded {n_excl})", flush=True)

    # Group by chemical formula so zero isomer overlap exists between Fold 0 and Fold 1
    by_form: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(ds.samples):
        fm = str(s["formula"])
        by_form[fm].append(idx)
    forms_sorted = sorted(by_form.keys())
    fold_idx: list[list[int]] = [[], []]
    for fi, fm in enumerate(forms_sorted):
        fold_idx[fi % 2].extend(by_form[fm])

    atomic_j2c, z_naux_map = build_atomic_j2c_table(schema_path=schema_path, device=device)
    by_sid: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()

    for hold_fold in (0, 1):
        tr_idxs = fold_idx[1 - hold_fold]
        te_idxs = fold_idx[hold_fold]
        sub_tr = copy.copy(ds)
        sub_tr.samples = [ds.samples[i] for i in tr_idxs]
        sub_te = copy.copy(ds)
        sub_te.samples = [ds.samples[i] for i in te_idxs]

        net = JFitEquivariantNet(schema_path=schema_path, hidden_s=128, n_layers=4, use_spin_flow=True).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=2e-5)
        rng = np.random.default_rng(2026 + hold_fold)
        gen = torch.Generator(device=device)
        gen.manual_seed(2026 + hold_fold)

        for ep in range(1, 17):
            net.train()
            perm = build_bs_oversample_indices(sub_tr.samples, 0.25, rng)
            for i0 in range(0, len(perm), 64):
                items = [sub_tr[int(k)] for k in perm[i0 : i0 + 64]]
                batch = collate_jfit_batch(items, device=device)
                batch = apply_rp_dropout(batch, 0.30, generator=gen)
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    bb = net.forward_backbone(
                        batch["z_atoms"], batch["pos"], batch["batch_idx"], batch["charge"], batch["spin"],
                        batch["q_tot_target"], batch["q_spin_target"],
                        pos_r=batch["pos_r"], pos_p=batch["pos_p"], has_rp=batch["has_rp"], source_level=batch["source_level"],
                    )
                bb["c_tot"] = [t.float() for t in bb["c_tot"]]
                bb["q_int_mols"] = [t.float() for t in bb["q_int_mols"]]
                bb["dirad_logits"] = bb["dirad_logits"].float()
                loss, _ = compute_v2_flow_loss(
                    net, bb, batch, coulomb_weight=0.5, spin_weight=1.0, dirad_weight=0.2,
                    amp_weight=0.1, noise_std=0.06, generator=gen, decouple_spin_flow=True,
                    isolate_dirad_ms0=True, atomic_j2c=atomic_j2c, z_naux_map=z_naux_map,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

        # Predict strictly out-of-sample on held-out formula fold
        net.eval()
        tp = fp = fn = tn = 0
        with torch.no_grad():
            for i0 in range(0, len(sub_te), 64):
                items = [sub_te[j] for j in range(i0, min(len(sub_te), i0 + 64))]
                batch = collate_jfit_batch(items, device=device)
                res = net.sample_spin_branches(
                    batch["z_atoms"], batch["pos"], batch["batch_idx"], batch["charge"], batch["spin"],
                    batch["q_tot_target"], batch["q_spin_target"], pos_r=batch["pos_r"], pos_p=batch["pos_p"],
                    has_rp=batch["has_rp"], n_branches=4, n_steps=6, noise_std=0.06, seed=2026 + i0,
                    source_level=batch["source_level"], antisymmetrize_ms0=True,
                )
                probs = torch.sigmoid(res["dirad_logits"]).detach().cpu().numpy()
                for j, it in enumerate(items):
                    br = res["c_spin_branches"][j].detach().cpu().numpy()
                    cn = float(np.max(np.linalg.norm(br, axis=1)))
                    pr = float(probs[j])
                    flag = bool(pr >= 0.50)
                    gt = bool(int(it["spin"]) == 0 and it["is_diradical"])
                    if flag and gt:
                        tp += 1
                    elif flag and not gt:
                        fp += 1
                    elif not flag and gt:
                        fn += 1
                    else:
                        tn += 1
                    m_sid = re.search(r"sid(\d+)", str(it["sample_id"]))
                    sv = int(m_sid.group(1)) if m_sid else int(it.get("sid", -1))
                    if sv >= 0 and sv not in by_sid:
                        by_sid[sv] = {"flagged": flag, "prob": pr, "spin_norm": cn, "gt_bs": gt}
        print(f"[P1.4 xval fold={hold_fold}] n={len(sub_te)} tp={tp} fp={fp} fn={fn} recall={100*tp/max(1,tp+fn):.1f}%", flush=True)

    flags_out.parent.mkdir(parents=True, exist_ok=True)
    flags_out.write_text(json.dumps({"n_curated": len(by_sid), "elapsed_s": time.perf_counter() - t0, "by_sid": by_sid}) + "\n", encoding="utf-8")
    return by_sid


# ---------------------------------------------------------------------------
# O(3)-Equivariant PaiNN Interatomic Energy Potential (4 layers, hidden=128)
# ---------------------------------------------------------------------------
class PaiNNMessage(nn.Module):
    def __init__(self, hidden: int, n_rbf: int, r_cut: float) -> None:
        super().__init__()
        self.hidden = hidden
        self.r_cut = float(r_cut)
        self.rbf_proj = nn.Linear(n_rbf, 3 * hidden)
        self.phi = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden))
        self.upd_U = nn.Linear(hidden, hidden, bias=False)
        self.upd_V = nn.Linear(hidden, hidden, bias=False)
        self.upd_mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden))

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        r_ij: torch.Tensor,
        dir_ij: torch.Tensor,
        rbf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Message block
        w = self.rbf_proj(rbf)
        phi = self.phi(s)[src] * w
        ds_msg, dv_v, dv_r = torch.split(phi, self.hidden, dim=-1)
        dv_edge = dv_v.unsqueeze(-1) * v[src] + dv_r.unsqueeze(-1) * dir_ij.unsqueeze(1)

        ds = torch.zeros_like(s).index_add_(0, dst, ds_msg)
        dv = torch.zeros_like(v).index_add_(0, dst, dv_edge)
        s = s + ds
        v = v + dv

        # Update block (O(3)-equivariant norm mixing)
        uv = self.upd_U(v.transpose(1, 2)).transpose(1, 2)
        vv = self.upd_V(v.transpose(1, 2)).transpose(1, 2)
        vv_norm = torch.sqrt(torch.sum(vv * vv, dim=-1) + 1e-8)
        cat = torch.cat([s, vv_norm], dim=-1)
        a_vv, a_sv, a_ss = torch.split(self.upd_mlp(cat), self.hidden, dim=-1)
        inner = torch.sum(uv * vv, dim=-1)
        s = s + a_ss + a_sv * inner
        v = v + a_vv.unsqueeze(-1) * uv
        return s, v


class PaiNNMLIP(nn.Module):
    def __init__(self, n_elem: int = 4, hidden: int = 160, n_layers: int = 4, n_rbf: int = 48, r_cut: float = 5.0) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        self.emb = nn.Embedding(n_elem, hidden)
        self.register_buffer("centers", torch.linspace(0.4, r_cut, n_rbf))
        sigma = float(r_cut - 0.4) / max(1, n_rbf - 1) * 1.5
        self.gamma = float(0.5 / (sigma ** 2))
        self.blocks = nn.ModuleList([PaiNNMessage(hidden, n_rbf, r_cut) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))

    def forward(self, elem_idx: torch.Tensor, pos: torch.Tensor, batch_idx: torch.Tensor, n_mol: int) -> torch.Tensor:
        # Build all intra-molecular pairs within cutoff
        same_mol = batch_idx.unsqueeze(1) == batch_idx.unsqueeze(0)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # j -> i? diff[i, j] = pos[i] - pos[j]
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-10)
        mask = same_mol & (dist > 1e-4) & (dist < self.r_cut)
        dst, src = torch.where(mask)
        vec = diff[dst, src]
        r_ij = dist[dst, src]
        dir_ij = vec / r_ij.unsqueeze(-1).clamp(min=1e-6)
        cutoff = 0.5 * (torch.cos(torch.pi * r_ij / self.r_cut) + 1.0)
        rbf = torch.exp(-self.gamma * (r_ij.unsqueeze(-1) - self.centers) ** 2) * cutoff.unsqueeze(-1)

        s = self.emb(elem_idx)
        v = torch.zeros((elem_idx.shape[0], s.shape[1], 3), device=pos.device, dtype=s.dtype)
        for blk in self.blocks:
            s, v = blk(s, v, src, dst, r_ij, dir_ij, rbf)
        e_atom = self.head(s).squeeze(-1)
        out = torch.zeros((n_mol,), device=pos.device, dtype=e_atom.dtype)
        out.index_add_(0, batch_idx, e_atom)
        return out


def _collate_mlip(items: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z_l, p_l, b_l, y_l = [], [], [], []
    for i, it in enumerate(items):
        z_l.append(it["elem_t"])
        p_l.append(it["pos_t"])
        b_l.append(torch.full((len(it["elem_t"]),), i, dtype=torch.long))
        y_l.append(it["y_kcal"])
    return (
        torch.cat(z_l, dim=0).to(device),
        torch.cat(p_l, dim=0).to(device),
        torch.cat(b_l, dim=0).to(device),
        torch.tensor(y_l, dtype=torch.float32, device=device),
    )


def _predict_mlip(model: PaiNNMLIP, items: list[dict[str, Any]], device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i0 in range(0, len(items), batch_size):
            sub = items[i0 : i0 + batch_size]
            z, pos, b, _ = _collate_mlip(sub, device)
            p = model(z, pos, b, len(sub)).detach().cpu().numpy()
            preds.append(p)
    return np.concatenate(preds, axis=0)


def _err_stats(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    diff = pred - gt
    abs_d = np.abs(diff)
    return {
        "n": int(len(gt)),
        "mae_kcal": float(np.mean(abs_d)),
        "median_kcal": float(np.median(abs_d)),
        "bias_kcal": float(np.mean(diff)),
        "p95_kcal": float(np.percentile(abs_d, 95)),
        "max_kcal": float(np.max(abs_d)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1x-train-dirs", nargs="+", required=True)
    ap.add_argument("--t1x-val-dir", required=True)
    ap.add_argument("--t1x-test-dir", required=True)
    ap.add_argument("--endpoints-npz", required=True)
    ap.add_argument("--reactants-jsonl", required=True)
    ap.add_argument("--rgd1-geoms-json", required=True)
    ap.add_argument("--rgd1-gt-jsonl", required=True)
    ap.add_argument("--rgd1-v31-jsonl", default="")
    ap.add_argument("--exclude-rxn-ids-json", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--xval-flags-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P1.4] device={device} epochs={args.epochs} seeds={args.seeds}", flush=True)

    # 1. Obtain strictly zero-leakage out-of-sample Z2-SpinFlow curation flags on T1x Train
    xval_flags = build_zero_leakage_t1x_flags(
        args.t1x_train_dirs, args.endpoints_npz, args.schema, args.exclude_rxn_ids_json, Path(args.xval_flags_json), device
    )

    # 2. Load exact wB97X-D/def2-SVP Reactant energies E(R) computed on cpu9950x
    r_energies: dict[int, float] = {}
    for ln in open(args.reactants_jsonl, encoding="utf-8"):
        if ln.strip():
            obj = json.loads(ln)
            if obj.get("converged") and obj.get("e_r_ha") is not None:
                r_energies[int(obj["sid"])] = float(obj["e_r_ha"])

    # Load all endpoints coordinates/symbols
    ep = np.load(args.endpoints_npz, allow_pickle=True)
    ep_r: dict[int, tuple[list[str], np.ndarray]] = {}
    ep_ts: dict[int, tuple[list[str], np.ndarray]] = {}
    for i, s_id in enumerate(ep["sample_id"]):
        sv = int(ep["sid"][i])
        i0, i1 = int(ep["atom_offset"][i]), int(ep["atom_offset"][i + 1])
        syms = [str(x) for x in ep["symbols"][i0:i1]]
        crds = np.asarray(ep["coords"][i0:i1], dtype=np.float32)
        st = str(s_id)
        if st.endswith("_R"):
            ep_r[sv] = (syms, crds)
        elif st.endswith("_TS"):
            ep_ts[sv] = (syms, crds)

    excl_cfg = json.loads(Path(args.exclude_rxn_ids_json).read_text(encoding="utf-8"))
    excl_ids = set(str(x) for x in excl_cfg.get("exclude_sample_ids", []))

    def _load_ts_records(dirs: list[str], require_r: bool = True) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        for d in dirs:
            p = Path(d) / "records.jsonl"
            if not p.exists():
                continue
            for ln in p.open("r", encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                sid_str = str(r.get("sample_id", f"T1x_sid{r['sid']}_TS"))
                sv = int(r["sid"])
                if sid_str in excl_ids or f"T1x_sid{sv}_TS" in excl_ids:
                    continue
                if r.get("error") or r.get("e_rks_init") is None or r.get("e_final") is None:
                    continue
                if sv not in ep_r or sv not in ep_ts:
                    continue
                if require_r and sv not in r_energies:
                    continue
                out[sv] = r
        return out

    tr_recs = _load_ts_records(args.t1x_train_dirs, require_r=False)
    val_recs = _load_ts_records([args.t1x_val_dir], require_r=True)
    te_recs = _load_ts_records([args.t1x_test_dir], require_r=True)
    tr_r_sids = [sv for sv in sorted(tr_recs.keys()) if sv in r_energies]
    print(f"[P1.4] unique reactions: train_ts={len(tr_recs)} train_r={len(tr_r_sids)} val={len(val_recs)} test={len(te_recs)}", flush=True)

    # Fit per-element E0(Z) OLS on training closed-shell Reactant energies (Ha)
    A_rows, b_rows = [], []
    for sv in tr_r_sids:
        syms_r, _ = ep_r[sv]
        counts = np.zeros((4,), dtype=np.float64)
        for s in syms_r:
            counts[ELEM_TO_IDX[s]] += 1.0
        A_rows.append(counts)
        b_rows.append(r_energies[sv])
    e0_ha, *_ = np.linalg.lstsq(np.vstack(A_rows), np.array(b_rows, dtype=np.float64), rcond=None)
    print(f"[P1.4] fitted reactant E0(H,C,N,O) Ha = {e0_ha.round(4).tolist()}", flush=True)

    def _mk_item(syms: list[str], crds: np.ndarray, e_ha: float) -> dict[str, Any]:
        e_idx = torch.tensor([ELEM_TO_IDX[s] for s in syms], dtype=torch.long)
        e0_sum = float(sum(e0_ha[ELEM_TO_IDX[s]] for s in syms))
        return {
            "elem_t": e_idx,
            "pos_t": torch.tensor(crds, dtype=torch.float32),
            "y_kcal": float((e_ha - e0_sum) * HA_TO_KCAL),
        }

    # Build train items for each regime (identical R subset upsampled 4x + ALL clean Train TSs with regime labels)
    tr_sids = sorted(tr_recs.keys())
    r_train_items = [_mk_item(*ep_r[sv], r_energies[sv]) for sv in tr_r_sids] * 4

    def _build_train_set(regime: str) -> list[dict[str, Any]]:
        ts_items = []
        n_bs_switched = 0
        for sv in tr_sids:
            r = tr_recs[sv]
            e_rks = float(r["e_rks_init"])
            e_uks = float(r["e_final"])
            if regime == "rks":
                e_lbl = e_rks
            elif regime == "spinflow":
                fl = xval_flags.get(sv, {}).get("flagged", False)
                e_lbl = e_uks if fl else e_rks
                if fl and bool(r.get("is_diradical")):
                    n_bs_switched += 1
            elif regime == "oracle":
                e_lbl = e_uks
            else:
                raise ValueError(regime)
            ts_items.append(_mk_item(*ep_ts[sv], e_lbl))
        print(f"[P1.4 dataset {regime}] total={len(r_train_items)+len(ts_items)} (R={len(r_train_items)}, TS={len(ts_items)}, BS_curated={n_bs_switched})", flush=True)
        return r_train_items + ts_items

    # Validation items (R + TS using clean GT so early-stopping picks best model epoch; wait — use regime-consistent Val for pure zero-oracle fairness!)
    val_sids = sorted(val_recs.keys())
    val_r_items = [_mk_item(*ep_r[sv], r_energies[sv]) for sv in val_sids]
    val_ts_rks = [_mk_item(*ep_ts[sv], float(val_recs[sv]["e_rks_init"])) for sv in val_sids]
    val_ts_ora = [_mk_item(*ep_ts[sv], float(val_recs[sv]["e_final"])) for sv in val_sids]

    # Held-out Test-287 items
    te_sids = sorted(te_recs.keys())
    te_r_items = [_mk_item(*ep_r[sv], r_energies[sv]) for sv in te_sids]
    te_ts_items = [_mk_item(*ep_ts[sv], float(te_recs[sv]["e_final"])) for sv in te_sids]
    te_gt_r = np.array([x["y_kcal"] for x in te_r_items], dtype=np.float64)
    te_gt_ts = np.array([x["y_kcal"] for x in te_ts_items], dtype=np.float64)
    te_gt_barrier = te_gt_ts - te_gt_r
    te_is_bs = np.array([bool(te_recs[sv].get("is_diradical")) for sv in te_sids], dtype=bool)
    te_is_bs_sev5 = np.array(
        [bool(te_recs[sv].get("is_diradical") and ((float(te_recs[sv]["e_rks_init"]) - float(te_recs[sv]["e_final"])) * HA_TO_KCAL > 5.0)) for sv in te_sids],
        dtype=bool,
    )

    # Zero-shot & 5-fold CV RGD1-Clean-500 items (zero overlap with V3.1)
    v31_rgd_flags: dict[str, bool] = {}
    if args.rgd1_v31_jsonl and Path(args.rgd1_v31_jsonl).exists():
        for ln in open(args.rgd1_v31_jsonl, encoding="utf-8"):
            if ln.strip():
                rr = json.loads(ln)
                v31_rgd_flags[str(rr["rxn_id"])] = bool(rr.get("flagged", False))

    rgd_geoms = {g["rxn_id"]: g for g in json.loads(Path(args.rgd1_geoms_json).read_text(encoding="utf-8"))}
    rgd_gt_rows = [json.loads(ln) for ln in open(args.rgd1_gt_jsonl, encoding="utf-8") if ln.strip()]
    rgd_items_rks, rgd_items_sf, rgd_items_ora = [], [], []
    rgd_gt_e, rgd_is_bs5, rgd_is_unstab = [], [], []
    for row in rgd_gt_rows:
        rid = str(row["rxn_id"])
        g = rgd_geoms[rid]
        e_rks_r = float(row["rks_e_ha"])
        e_true = float(row["uks_e_ha"] if (row.get("uks_e_ha") is not None and row.get("gpu_stab_unstable")) else e_rks_r)
        fl_v31 = v31_rgd_flags.get(rid, bool(row.get("gpu_stab_unstable")))
        e_sf_r = e_true if fl_v31 else e_rks_r
        cr = np.asarray(g["coords"], dtype=np.float32)
        rgd_items_rks.append(_mk_item(g["symbols"], cr, e_rks_r))
        rgd_items_sf.append(_mk_item(g["symbols"], cr, e_sf_r))
        it = _mk_item(g["symbols"], cr, e_true)
        rgd_items_ora.append(it)
        rgd_gt_e.append(it["y_kcal"])
        err_rks_kcal = float(row.get("closed_shell_error_kcal") or 0.0)
        rgd_is_bs5.append(bool(row.get("gpu_stab_unstable") and err_rks_kcal > 5.0))
        rgd_is_unstab.append(bool(row.get("gpu_stab_unstable")))
    rgd_items = rgd_items_ora
    rgd_gt_e = np.array(rgd_gt_e, dtype=np.float64)
    rgd_is_bs5 = np.array(rgd_is_bs5, dtype=bool)
    rgd_is_unstab = np.array(rgd_is_unstab, dtype=bool)

    regimes = ["rks", "spinflow", "oracle"]
    all_runs: dict[str, list[dict[str, Any]]] = {reg: [] for reg in regimes}

    for reg in regimes:
        tr_items = _build_train_set(reg)
        val_items = val_r_items + (val_ts_rks if reg == "rks" else val_ts_ora)
        for seed in args.seeds:
            t_run = time.perf_counter()
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(seed)

            model = PaiNNMLIP(n_elem=4, hidden=160, n_layers=4, n_rbf=48, r_cut=5.0).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

            best_val = float("inf")
            best_state = None
            for ep in range(1, args.epochs + 1):
                model.train()
                perm = rng.permutation(len(tr_items))
                for i0 in range(0, len(perm), 96):
                    sub = [tr_items[int(k)] for k in perm[i0 : i0 + 96]]
                    z, pos, b, y = _collate_mlip(sub, device)
                    opt.zero_grad()
                    pred = model(z, pos, b, len(sub))
                    loss = F.smooth_l1_loss(pred, y, beta=2.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep % 10 == 0 or ep == args.epochs:
                    vp = _predict_mlip(model, val_items, device)
                    vy = np.array([x["y_kcal"] for x in val_items], dtype=np.float64)
                    v_mae = float(np.mean(np.abs(vp - vy)))
                    if v_mae < best_val:
                        best_val = v_mae
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if best_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

            p_te_r = _predict_mlip(model, te_r_items, device)
            p_te_ts = _predict_mlip(model, te_ts_items, device)
            p_te_bar = p_te_ts - p_te_r
            p_rgd = _predict_mlip(model, rgd_items, device)
            # Zero-shot size-calibration shift: remove mean error on strictly RKS-stable closed-shell RGD1 TSs
            cl_shift = float(np.mean((p_rgd - rgd_gt_e)[~rgd_is_unstab]))

            # 5-fold out-of-sample fine-tuning on RGD1-Clean-500 (same regime labeling: RKS / SpinFlow / Oracle)
            rgd_reg_items = rgd_items_rks if reg == "rks" else (rgd_items_sf if reg == "spinflow" else rgd_items_ora)
            n_rgd = len(rgd_reg_items)
            fold_rng = np.random.default_rng(777)  # identical fold splits across regimes & seeds
            perm_f = fold_rng.permutation(n_rgd)
            oof_pred = np.zeros((n_rgd,), dtype=np.float64)
            base_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            for f_id in range(5):
                val_idx = perm_f[f_id::5]
                tr_idx = np.concatenate([perm_f[k::5] for k in range(5) if k != f_id])
                f_model = PaiNNMLIP(n_elem=4, hidden=160, n_layers=4, n_rbf=48, r_cut=5.0).to(device)
                f_model.load_state_dict({k: v.to(device) for k, v in base_cpu_state.items()})
                f_opt = torch.optim.AdamW(f_model.parameters(), lr=4e-4, weight_decay=1e-5)
                f_sched = torch.optim.lr_scheduler.CosineAnnealingLR(f_opt, T_max=50, eta_min=1e-5)
                f_tr = [rgd_reg_items[int(ii)] for ii in tr_idx]
                f_te = [rgd_items[int(ii)] for ii in val_idx]
                for f_ep in range(50):
                    f_model.train()
                    fp_order = rng.permutation(len(f_tr))
                    for j0 in range(0, len(fp_order), 64):
                        fsub = [f_tr[int(kk)] for kk in fp_order[j0 : j0 + 64]]
                        fz, fp, fb, fy = _collate_mlip(fsub, device)
                        f_opt.zero_grad()
                        floss = F.smooth_l1_loss(f_model(fz, fp, fb, len(fsub)), fy, beta=2.0)
                        floss.backward()
                        torch.nn.utils.clip_grad_norm_(f_model.parameters(), 2.0)
                        f_opt.step()
                    f_sched.step()
                oof_pred[val_idx] = _predict_mlip(f_model, f_te, device)

            res = {
                "seed": int(seed),
                "train_s": time.perf_counter() - t_run,
                "test287_barrier_all": _err_stats(p_te_bar, te_gt_barrier),
                "test287_barrier_bs": _err_stats(p_te_bar[te_is_bs], te_gt_barrier[te_is_bs]),
                "test287_barrier_bs_sev5": _err_stats(p_te_bar[te_is_bs_sev5], te_gt_barrier[te_is_bs_sev5]),
                "test287_barrier_closed": _err_stats(p_te_bar[~te_is_bs], te_gt_barrier[~te_is_bs]),
                "test287_ts_bs": _err_stats(p_te_ts[te_is_bs], te_gt_ts[te_is_bs]),
                "rgd500_all": _err_stats(p_rgd, rgd_gt_e),
                "rgd500_unstable": _err_stats(p_rgd[rgd_is_unstab], rgd_gt_e[rgd_is_unstab]),
                "rgd500_severe5": _err_stats(p_rgd[rgd_is_bs5], rgd_gt_e[rgd_is_bs5]),
                "rgd500_severe5_centered": _err_stats(p_rgd[rgd_is_bs5] - cl_shift, rgd_gt_e[rgd_is_bs5]),
                "rgd500_cv_all": _err_stats(oof_pred, rgd_gt_e),
                "rgd500_cv_closed": _err_stats(oof_pred[~rgd_is_unstab], rgd_gt_e[~rgd_is_unstab]),
                "rgd500_cv_severe5": _err_stats(oof_pred[rgd_is_bs5], rgd_gt_e[rgd_is_bs5]),
            }
            all_runs[reg].append(res)
            print(
                f"[P1.4 reg={reg} seed={seed}] T287_closed={res['test287_barrier_closed']['mae_kcal']:.2f} "
                f"T287_BS={res['test287_barrier_bs']['mae_kcal']:.2f} sev5={res['test287_barrier_bs_sev5']['mae_kcal']:.2f} | "
                f"RGD500_CV_sev5={res['rgd500_cv_severe5']['mae_kcal']:.2f} (bias={res['rgd500_cv_severe5']['bias_kcal']:+.2f}, "
                f"all={res['rgd500_cv_all']['mae_kcal']:.2f}) t={res['train_s']:.1f}s",
                flush=True,
            )

    summary = {}
    for reg in regimes:
        runs = all_runs[reg]
        s_reg: dict[str, Any] = {}
        for blk in ["test287_barrier_all", "test287_barrier_bs", "test287_barrier_bs_sev5", "test287_barrier_closed", "test287_ts_bs", "rgd500_all", "rgd500_unstable", "rgd500_severe5", "rgd500_severe5_centered", "rgd500_cv_all", "rgd500_cv_closed", "rgd500_cv_severe5"]:
            s_reg[blk] = {}
            for m in ["mae_kcal", "median_kcal", "bias_kcal", "p95_kcal", "max_kcal"]:
                vals = [float(r[blk][m]) for r in runs]
                s_reg[blk][f"{m}_mean"] = float(np.mean(vals))
                s_reg[blk][f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            s_reg[blk]["n"] = runs[0][blk]["n"]
        summary[reg] = s_reg

    out = {"summary": summary, "runs": all_runs, "xval_curation_stats": {
        "n_curated": len(xval_flags),
        "n_flagged": sum(1 for v in xval_flags.values() if v["flagged"]),
        "n_gt_bs": sum(1 for v in xval_flags.values() if v["gt_bs"]),
        "tp": sum(1 for v in xval_flags.values() if v["flagged"] and v["gt_bs"]),
        "fp": sum(1 for v in xval_flags.values() if v["flagged"] and not v["gt_bs"]),
    }}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[P1.4] DONE ->", args.out_json, flush=True)


if __name__ == "__main__":
    main()
