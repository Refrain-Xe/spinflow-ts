#!/usr/bin/env python3
"""Export V3.1 odd-ODE neural predictions + latency on RGD1-Sample-150 (GPU)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "remote_ref", ROOT / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema  # noqa: E402


def _collate(items: list[dict[str, Any]], sym_to_z: dict[str, int], device: torch.device) -> dict[str, torch.Tensor]:
    zs, poss, bidxs, chrgs, spns, qts, qss = [], [], [], [], [], [], []
    for i, it in enumerate(items):
        syms = it["symbols"]
        zs.append(torch.tensor([sym_to_z[s] for s in syms], dtype=torch.long))
        poss.append(torch.as_tensor(it["coords"], dtype=torch.float32))
        bidxs.append(torch.full((len(syms),), i, dtype=torch.long))
        q = float(it.get("charge", 0))
        sp = int(it.get("spin", 0))
        chrgs.append(q)
        spns.append(sp)
        qts.append(-q)
        qss.append(float(sp))
    pos_cat = torch.cat(poss, dim=0).to(device)
    has_rp = torch.zeros((len(items),), dtype=torch.float32, device=device)
    return {
        "z_atoms": torch.cat(zs, dim=0).to(device),
        "pos": pos_cat,
        "batch_idx": torch.cat(bidxs, dim=0).to(device),
        "charge": torch.tensor(chrgs, dtype=torch.float32, device=device),
        "spin": torch.tensor(spns, dtype=torch.long, device=device),
        "q_tot_target": torch.tensor(qts, dtype=torch.float32, device=device),
        "q_spin_target": torch.tensor(qss, dtype=torch.float32, device=device),
        "pos_r": pos_cat,
        "pos_p": pos_cat,
        "has_rp": has_rp,
        "source_level": torch.zeros((len(items),), dtype=torch.float32, device=device),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geoms-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--hidden-s", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=50)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema = load_jfit_schema(args.schema)
    sym_to_z = {sym: int(meta["Z"]) for sym, meta in schema["elements"].items()}

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    net = JFitEquivariantNet(
        schema_path=args.schema,
        hidden_s=args.hidden_s,
        n_layers=args.n_layers,
        use_spin_flow=True,
    ).to(device)
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()

    geoms = json.loads(Path(args.geoms_json).read_text(encoding="utf-8"))

    # Warmup
    with torch.no_grad():
        wb = _collate(geoms[:8], sym_to_z, device)
        _ = net.sample_spin_branches(
            wb["z_atoms"], wb["pos"], wb["batch_idx"], wb["charge"], wb["spin"],
            wb["q_tot_target"], wb["q_spin_target"], pos_r=wb["pos_r"], pos_p=wb["pos_p"],
            has_rp=wb["has_rp"], n_branches=4, n_steps=6, noise_std=0.06, seed=2026,
            source_level=wb["source_level"], antisymmetrize_ms0=True,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Measure batched latency
    t0 = time.perf_counter()
    rxn_ids, probs, cnorms, flagged, nauxs, ctots, cbrs = [], [], [], [], [], [], []
    with torch.no_grad():
        for i0 in range(0, len(geoms), args.batch_size):
            sub = geoms[i0 : i0 + args.batch_size]
            b = _collate(sub, sym_to_z, device)
            res = net.sample_spin_branches(
                b["z_atoms"], b["pos"], b["batch_idx"], b["charge"], b["spin"],
                b["q_tot_target"], b["q_spin_target"], pos_r=b["pos_r"], pos_p=b["pos_p"],
                has_rp=b["has_rp"], n_branches=4, n_steps=6, noise_std=0.06, seed=2026,
                source_level=b["source_level"], antisymmetrize_ms0=True,
            )
            p_arr = torch.sigmoid(res["dirad_logits"]).detach().cpu().numpy()
            for j, g in enumerate(sub):
                ct = res["c_tot"][j].detach().cpu().numpy().astype(np.float32)
                br = res["c_spin_branches"][j].detach().cpu().numpy().astype(np.float32)
                norms = np.linalg.norm(br, axis=1)
                cn = float(np.max(norms))
                pr = float(p_arr[j])
                rxn_ids.append(str(g["rxn_id"]))
                probs.append(pr)
                cnorms.append(cn)
                flagged.append(bool(pr >= 0.30 and cn >= 0.10))
                nauxs.append(int(ct.shape[0]))
                ctots.append(ct)
                cbrs.append(br)
    if device.type == "cuda":
        torch.cuda.synchronize()
    batch_wall_s = time.perf_counter() - t0

    # Also measure single-molecule unbatched (bs=1) latency over 30 mols
    t1 = time.perf_counter()
    with torch.no_grad():
        for g in geoms[:30]:
            b1 = _collate([g], sym_to_z, device)
            _ = net.sample_spin_branches(
                b1["z_atoms"], b1["pos"], b1["batch_idx"], b1["charge"], b1["spin"],
                b1["q_tot_target"], b1["q_spin_target"], pos_r=b1["pos_r"], pos_p=b1["pos_p"],
                has_rp=b1["has_rp"], n_branches=4, n_steps=6, noise_std=0.06, seed=2026,
                source_level=b1["source_level"], antisymmetrize_ms0=True,
            )
    if device.type == "cuda":
        torch.cuda.synchronize()
    bs1_wall_s = time.perf_counter() - t1

    max_naux = max(nauxs)
    c_tot_pad = np.zeros((len(geoms), max_naux), dtype=np.float32)
    c_spin_pad = np.zeros((len(geoms), 4, max_naux), dtype=np.float32)
    for i, (ct, br, na) in enumerate(zip(ctots, cbrs, nauxs)):
        c_tot_pad[i, :na] = ct
        c_spin_pad[i, :, :na] = br

    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        rxn_id=np.array(rxn_ids, dtype=object),
        dirad_prob=np.array(probs, dtype=np.float32),
        c_spin_norm=np.array(cnorms, dtype=np.float32),
        flagged=np.array(flagged, dtype=bool),
        n_aux=np.array(nauxs, dtype=np.int32),
        c_tot=c_tot_pad,
        c_spin_branches=c_spin_pad,
    )
    meta = {
        "n_molecules": len(geoms),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "batch_size": int(args.batch_size),
        "nn_batch_wall_s": batch_wall_s,
        "nn_ms_per_mol_batched": 1000.0 * batch_wall_s / len(geoms),
        "nn_ms_per_mol_bs1": 1000.0 * bs1_wall_s / 30.0,
        "n_flagged": int(sum(flagged)),
    }
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
