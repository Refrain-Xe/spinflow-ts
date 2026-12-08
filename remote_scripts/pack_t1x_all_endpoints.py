#!/usr/bin/env python
"""Pack ALL Transition1x (train/val/test) R/TS/P endpoints using final_cycle_v2 caliber
into a single compact pickle-free npz for A100 wB97X-D/def2-SVP label generation.

Crucial fix: HuggingFace Transition1x train shards (train-00000..00012-of-00013.parquet)
have reactions scattered across all 13 shards. We therefore stream via pyarrow.dataset
in bounded sid buckets so every reaction gets its COMPLETE fid trajectory before running
_detect_final_cycle / _extract_final_band_r_ts_p.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
from ase.data import chemical_symbols

from dft_scf_flow.io_datasets import _extract_final_band_r_ts_p
from dft_scf_flow.io_datasets_t1x import _detect_final_cycle

PARQUET_DIR = "data/Transition1x_hf/data"
OUT = "data/t1x_all_endpoints.npz"
COLS = ["sid", "fid", "natoms", "atomic_numbers", "pos", "y"]


def _extract_from_table(split: str, tbl, records: list[dict]) -> tuple[int, int]:
    if tbl.num_rows == 0:
        return 0, 0
    tbl = tbl.take(pc.sort_indices(tbl["sid"]))
    sid_arr = np.asarray(tbl["sid"].to_numpy())
    bounds = np.flatnonzero(np.diff(sid_arr)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(sid_arr)]))
    fid_arr = np.asarray(tbl["fid"].to_numpy())
    y_arr = np.asarray(tbl["y"].to_numpy())
    nat_col = tbl["natoms"].to_pylist()
    z_col = tbl["atomic_numbers"].to_pylist()
    pos_col = tbl["pos"]

    n_rxn = 0
    n_v2 = 0
    for i0, i1 in zip(starts, ends):
        sid = int(sid_arr[i0])
        order = np.argsort(fid_arr[i0:i1], kind="stable")
        sel = np.arange(i0, i1)[order]
        nat = int(nat_col[sel[0]])
        zs = [int(round(z)) for z in z_col[sel[0]]]
        if len(zs) != nat:
            raise ValueError(f"split={split} sid={sid}: natoms={nat} != len(zs)={len(zs)}")
        syms = [chemical_symbols[z] for z in zs]
        pos_seq = [np.asarray(x, dtype=np.float64) for x in pos_col.take(sel).to_pylist()]
        y_seq = y_arr[sel]

        kk = _detect_final_cycle(pos_seq, y_seq)
        if kk is not None:
            band_pos = pos_seq[-kk:]
            band_y = y_seq[-kk:]
            ts_rel = int(np.argmax(band_y))
            coords_r, coords_ts, coords_p = band_pos[0], band_pos[ts_rel], band_pos[-1]
            y_r, y_ts, y_p = float(band_y[0]), float(band_y[ts_rel]), float(band_y[-1])
            method = "final_cycle_v2"
            n_v2 += 1
        else:
            coords_r, coords_ts, coords_p = _extract_final_band_r_ts_p(pos_seq, y_seq)
            y_r = y_ts = y_p = float("nan")
            method = "legacy_fallback"

        n_rxn += 1
        for role, coords, y_ref in (("R", coords_r, y_r), ("TS", coords_ts, y_ts), ("P", coords_p, y_p)):
            records.append(
                {
                    "split": split,
                    "sample_id": f"T1x_sid{sid}_{role}",
                    "sid": sid,
                    "role": role,
                    "natoms": nat,
                    "symbols": syms,
                    "coords": np.asarray(coords, dtype=np.float64),
                    "endpoint_method": method,
                    "band_len": int(kk) if kk is not None else -1,
                    "e_ref_wb97x_eV": y_ref,
                }
            )
    return n_rxn, n_v2


def main() -> None:
    split_files = {
        "train": sorted(glob.glob(f"{PARQUET_DIR}/train-*.parquet")),
        "val": sorted(glob.glob(f"{PARQUET_DIR}/val-*.parquet")),
        "test": sorted(glob.glob(f"{PARQUET_DIR}/test-*.parquet")),
    }
    records: list[dict] = []
    for split, files in split_files.items():
        if not files:
            raise FileNotFoundError(f"No parquet files for split={split} in {PARQUET_DIR}")
        dset = ds.dataset(files, format="parquet")
        if split == "train":
            # Scan unique sids cheaply first (1 int64 column) then read in 2,500-sid buckets across all 13 shards
            sid_tbl = dset.to_table(columns=["sid"])
            uniq_sids = np.unique(sid_tbl["sid"].to_numpy())
            del sid_tbl
            rxn_tot = v2_tot = 0
            for b0 in range(0, len(uniq_sids), 2000):
                lo = int(uniq_sids[b0])
                hi = int(uniq_sids[min(len(uniq_sids) - 1, b0 + 2000 - 1)])
                flt = (pc.field("sid") >= lo) & (pc.field("sid") <= hi)
                tbl = dset.to_table(columns=COLS, filter=flt)
                nr, nv2 = _extract_from_table(split, tbl, records)
                rxn_tot += nr
                v2_tot += nv2
                del tbl
            print(f"  split={split}: {rxn_tot} rxns ({rxn_tot * 3} endpoints), final_cycle_v2={v2_tot}", flush=True)
        else:
            tbl = dset.to_table(columns=COLS)
            nr, nv2 = _extract_from_table(split, tbl, records)
            del tbl
            print(f"  split={split}: {nr} rxns ({nr * 3} endpoints), final_cycle_v2={nv2}", flush=True)

    split_ord = {"train": 0, "val": 1, "test": 2}
    role_ord = {"R": 0, "TS": 1, "P": 2}
    records.sort(key=lambda r: (split_ord[r["split"]], r["sid"], role_ord[r["role"]]))

    n = len(records)
    nats = np.array([r["natoms"] for r in records], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(nats)]).astype(np.int64)
    flat_sym: list[str] = []
    blocks: list[np.ndarray] = []
    for r in records:
        flat_sym.extend(r["symbols"])
        blocks.append(r["coords"])
    xyz = np.concatenate(blocks, axis=0)

    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT + ".tmp.npz"
    np.savez(
        tmp,
        split=np.array([r["split"] for r in records]),
        sample_id=np.array([r["sample_id"] for r in records]),
        sid=np.array([r["sid"] for r in records], dtype=np.int64),
        frame_role=np.array([r["role"] for r in records]),
        symbols=np.array(flat_sym),
        natoms=nats,
        atom_offset=offs,
        coords=xyz,
        charge=np.zeros(n, dtype=np.int64),
        spin=np.zeros(n, dtype=np.int64),
        endpoint_method=np.array([r["endpoint_method"] for r in records]),
        band_len=np.array([r["band_len"] for r in records], dtype=np.int64),
        e_ref_wb97x_eV=np.array([r["e_ref_wb97x_eV"] for r in records], dtype=np.float64),
    )
    os.replace(tmp, OUT)
    print(f"[pack_t1x_all] WROTE {n} endpoints -> {OUT} ({os.path.getsize(OUT) / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
