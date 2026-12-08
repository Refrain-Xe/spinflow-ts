#!/usr/bin/env python3
"""Build strictly parent-reaction-disjoint RGD1-Clean-500 (429 clean + 71 fresh RGD1 replacements).

Every reaction in RGD1-Clean-500 (including its parent MR_<id> family) is guaranteed 0/500 overlap
with all V3/V3.1 OMol25 shards (train_chunk_00..15). Saves both TS (`coords`) and Reactant (`r_coords`)
geometries so any clean Top-30 barrier evaluation works seamlessly without needing RGD1_CHNO.h5 on GPU.
"""
from __future__ import annotations

import json
import random
import re
import tarfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
Z_TO_SYM = {1: "H", 6: "C", 7: "N", 8: "O"}
PAT_RGD_PARENT = re.compile(r"rgd_uks__(MR_\d+)_\d+_")


def main() -> None:
    # 1. Collect all parent MR_<id> families present in V3 train/val shards (chunk 00..15)
    train_parents: set[str] = set()
    for idx in range(16):
        tgz = WORKSPACE / f"data_local/v3_jfit/train_chunk_{idx:02d}.tgz"
        with tarfile.open(tgz, "r:gz") as tf:
            f_rec = tf.extractfile(f"train_chunk_{idx:02d}/records.jsonl")
            assert f_rec is not None
            for raw in f_rec:
                m = PAT_RGD_PARENT.search(raw.decode("utf-8", errors="ignore"))
                if m:
                    train_parents.add(m.group(1))
    print(f"[clean500] found {len(train_parents)} parent MR_<id> families in train_chunk_00..15")

    orig_geoms = json.loads((WORKSPACE / "data_local/rgd1_locked500_geoms.json").read_text(encoding="utf-8"))
    orig_ids = {str(g["rxn_id"]) for g in orig_geoms}
    clean_429 = [g for g in orig_geoms if "_".join(str(g["rxn_id"]).split("_")[:2]) not in train_parents]
    print(f"[clean500] kept {len(clean_429)}/500 strictly parent-disjoint original reactions")
    needed = 500 - len(clean_429)

    clean429_ids = {str(g["rxn_id"]) for g in clean_429}
    clean_71: list[dict[str, Any]] = []
    rg_map: dict[str, list[list[float]]] = {}

    with h5py.File(WORKSPACE / "data_local/RGD1_CHNO.h5", "r") as f:
        # First extract RG reactant coords for all clean_429 reactions
        for rid in clean429_ids:
            rg = np.asarray(f[rid]["RG"][:], dtype=np.float64)
            if rg.ndim == 3:
                rg = rg[0]
            rg_map[rid] = rg.tolist()

        # Continue deterministic seed=20261201 scan skipping all orig_500 and train_parents
        keys = sorted(f.keys())
        rng = random.Random(20261201)
        rng.shuffle(keys)
        for k in keys:
            rid = str(k)
            if rid in orig_ids:
                continue
            parent = "_".join(rid.split("_")[:2])
            if parent in train_parents:
                continue
            grp = f[rid]
            if "elements" not in grp or "TSG" not in grp or "RG" not in grp:
                continue
            elems = np.asarray(grp["elements"][:])
            if int(np.sum(elems > 1)) < 8:
                continue
            if any(int(z) not in Z_TO_SYM for z in elems):
                continue
            tsg = np.asarray(grp["TSG"][:], dtype=np.float64)
            rg = np.asarray(grp["RG"][:], dtype=np.float64)
            if tsg.ndim == 3:
                tsg = tsg[0]
            if rg.ndim == 3:
                rg = rg[0]
            if tsg.shape != (len(elems), 3) or rg.shape != (len(elems), 3):
                continue
            syms = [Z_TO_SYM[int(z)] for z in elems]
            clean_71.append({
                "rxn_id": rid,
                "symbols": syms,
                "coords": tsg.tolist(),
                "r_coords": rg.tolist(),
                "ts_coords": tsg.tolist(),
                "charge": 0,
                "spin": 0,
            })
            if len(clean_71) >= needed:
                break

    assert len(clean_71) == needed, f"Only found {len(clean_71)} replacements, expected {needed}"
    clean_429_enriched = []
    for g in clean_429:
        rid = str(g["rxn_id"])
        clean_429_enriched.append({
            "rxn_id": rid,
            "symbols": list(g["symbols"]),
            "coords": g["coords"],
            "r_coords": rg_map[rid],
            "ts_coords": g["coords"],
            "charge": int(g.get("charge", 0)),
            "spin": int(g.get("spin", 0)),
        })

    clean_500 = clean_429_enriched + clean_71
    # Final zero-overlap sanity check
    for g in clean_500:
        parent = "_".join(str(g["rxn_id"]).split("_")[:2])
        assert parent not in train_parents, f"Leakage detected: {g['rxn_id']}"

    (WORKSPACE / "data_local/rgd1_clean71_replacements.json").write_text(json.dumps(clean_71) + "\n", encoding="utf-8")
    (WORKSPACE / "data_local/rgd1_clean500_geoms.json").write_text(json.dumps(clean_500) + "\n", encoding="utf-8")
    print(f"[clean500] saved rgd1_clean71_replacements.json (n={len(clean_71)}) and rgd1_clean500_geoms.json (n={len(clean_500)}), 0/{len(clean_500)} parent MR overlap!")


if __name__ == "__main__":
    main()
