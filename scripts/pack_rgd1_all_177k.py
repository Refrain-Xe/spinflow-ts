#!/usr/bin/env python3
"""Compress all 176,992 RGD1 reactions (TS + R geometries + V3 train overlap mask) into ~35 MB .npz."""
from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path

import h5py
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
PAT_RGD_PARENT = re.compile(r"rgd_uks__(MR_\d+)_\d+_")
VALID_Z = {1, 6, 7, 8}


def main() -> None:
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

    rxn_ids: list[bytes] = []
    z_list: list[np.ndarray] = []
    ts_list: list[np.ndarray] = []
    r_list: list[np.ndarray] = []
    offsets: list[int] = [0]
    n_heavy_list: list[int] = []
    in_v3_list: list[bool] = []
    skipped = 0

    with h5py.File(WORKSPACE / "data_local/RGD1_CHNO.h5", "r") as f:
        keys = sorted(f.keys())
        for k in keys:
            grp = f[k]
            if "elements" not in grp or "TSG" not in grp or "RG" not in grp:
                skipped += 1
                continue
            elems = np.asarray(grp["elements"][:], dtype=np.uint8)
            if not set(elems.tolist()).issubset(VALID_Z):
                skipped += 1
                continue
            tsg = np.asarray(grp["TSG"][:], dtype=np.float32)
            rg = np.asarray(grp["RG"][:], dtype=np.float32)
            if tsg.ndim == 3:
                tsg = tsg[0]
            if rg.ndim == 3:
                rg = rg[0]
            if tsg.shape != (len(elems), 3) or rg.shape != (len(elems), 3):
                skipped += 1
                continue
            rid = str(k)
            par = "_".join(rid.split("_")[:2])
            rxn_ids.append(rid.encode("ascii"))
            z_list.append(elems)
            ts_list.append(tsg)
            r_list.append(rg)
            offsets.append(offsets[-1] + int(len(elems)))
            n_heavy_list.append(int(np.sum(elems > 1)))
            in_v3_list.append(par in train_parents)

    out_p = WORKSPACE / "data_local/rgd1_all_177k.npz"
    np.savez_compressed(
        out_p,
        rxn_id=np.asarray(rxn_ids, dtype="S20"),
        z_atoms=np.concatenate(z_list, axis=0),
        ts_coords=np.concatenate(ts_list, axis=0),
        r_coords=np.concatenate(r_list, axis=0),
        atom_offset=np.asarray(offsets, dtype=np.int32),
        n_heavy=np.asarray(n_heavy_list, dtype=np.uint8),
        in_v3_parent=np.asarray(in_v3_list, dtype=bool),
    )
    n_tot = len(rxn_ids)
    n_clean = n_tot - int(sum(in_v3_list))
    print(f"[pack_177k] packed={n_tot} skipped={skipped} zero_overlap={n_clean} ({100*n_clean/n_tot:.1f}%) size={out_p.stat().st_size/1e6:.2f} MB -> {out_p}")


if __name__ == "__main__":
    main()
