"""Phase 1-A loader: Transition1x full-dataset R/TS/P endpoint extraction.

Additive module (does not modify io_datasets.py). See load_transition1x_full
for the endpoint-extraction caliber ("final_cycle_v2").
"""

from __future__ import annotations

import glob
import numpy as np

from .io_datasets import ReactionSample, _extract_final_band_r_ts_p


def _detect_final_cycle(pos_seq, y_seq, max_k=96):
    """Detect the period K of the final converged CI-NEB band in fid order.

    The converged band repeats every K frames (one NEB iteration per K frames,
    images ordered along the reaction path). Consecutive iterations differ only
    marginally, so the last frame must match itself K and 2K frames back in
    position (<0.1 / <0.15 A) and energy (<5e-3 eV).
    """
    n = len(pos_seq)
    if n < 6:
        return None
    for kk in range(2, min(max_k, n // 2) + 1):
        if abs(float(y_seq[n - 1] - y_seq[n - 1 - kk])) >= 5e-3:
            continue
        if float(np.linalg.norm(pos_seq[n - 1] - pos_seq[n - 1 - kk])) >= 0.1:
            continue
        if n - 1 - 2 * kk >= 0 and float(np.linalg.norm(pos_seq[n - 1] - pos_seq[n - 1 - 2 * kk])) >= 0.15:
            continue
        return kk
    return None


def load_transition1x_full(parquet_source, sid_min=None, sid_max=None, limit_sids=None):
    """Load R/TS/P endpoint geometries for every Transition1x reaction in parquet shard(s).

    parquet_source: glob string or explicit file list (HF parquet shards).

    Endpoint extraction ("final_cycle_v2"): parquet rows are globally shuffled,
    but 'fid' is the per-reaction chronological frame counter (dense 0..n-1).
    In fid order the tail of each reaction repeats the converged CI-NEB band
    with period K (one NEB iteration = K frames, images ordered along the
    reaction path; verified empirically on 287 test-reaction sids: K=8 for 280,
    16/56 for 2, 5 reactions without a detectable period). Band endpoints:
    R = band[0], P = band[-1], TS = argmax(y) inside the band. Direction follows
    the Transition1x construction convention (NEB string built from reactant R
    to product P, fid ascending; iteration-0 first image is the optimized
    endpoint with |F| about 0.07 eV/A, confirming image-0 = fixed endpoint).
    Reactions without a detectable period (short/single-band paths) fall back to
    the phase-0 gate heuristic _extract_final_band_r_ts_p.

    charge=0, spin=0 (dataset caliber: all T1x species treated as closed-shell
    RKS, same as the phase-0 gate T1x loader).

    Returns 3 ReactionSample per reaction, ordered by (sid, R, TS, P), with
    sample_id T1x_sid{sid}_{role} and meta carrying sid/role/natoms/n_frames/
    band_len/endpoint_method/e_ref_wb97x_eV.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from ase.data import chemical_symbols

    if isinstance(parquet_source, str):
        files = sorted(glob.glob(parquet_source))
    else:
        files = sorted(str(x) for x in parquet_source)
    if not files:
        raise FileNotFoundError("No parquet files match: " + repr(parquet_source))

    samples = []
    seen = set()
    for fp in files:
        tbl = pq.read_table(fp, columns=["sid", "fid", "natoms", "atomic_numbers", "pos", "y"])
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

        for i0, i1 in zip(starts, ends):
            sid = int(sid_arr[i0])
            if sid in seen:
                continue
            if (sid_min is not None and sid < sid_min) or (sid_max is not None and sid > sid_max):
                continue
            if limit_sids is not None and len(seen) >= limit_sids:
                break
            seen.add(sid)

            order = np.argsort(fid_arr[i0:i1], kind="stable")
            sel = np.arange(i0, i1)[order]
            nat = int(nat_col[sel[0]])
            zs = [int(round(z)) for z in z_col[sel[0]]]
            if len(zs) != nat:
                raise ValueError("sid %d: natoms=%d but %d atomic_numbers" % (sid, nat, len(zs)))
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
            else:
                coords_r, coords_ts, coords_p = _extract_final_band_r_ts_p(pos_seq, y_seq)
                y_r = y_ts = y_p = float("nan")
                method = "legacy_fallback"

            base_meta = {
                "sid": sid,
                "natoms": nat,
                "n_frames": len(sel),
                "band_len": kk,
                "endpoint_method": method,
            }
            for role, coords, y_ref in (("R", coords_r, y_r), ("TS", coords_ts, y_ts), ("P", coords_p, y_p)):
                meta = dict(base_meta)
                meta["role"] = role
                meta["e_ref_wb97x_eV"] = y_ref
                samples.append(
                    ReactionSample(
                        sample_id="T1x_sid%d_%s" % (sid, role),
                        source="Transition1x",
                        symbols=syms,
                        coords_ts=coords,
                        charge=0,
                        spin=0,
                        meta=meta,
                    )
                )
        if limit_sids is not None and len(seen) >= limit_sids:
            break

    samples.sort(key=lambda s: (s.meta["sid"], {"R": 0, "TS": 1, "P": 2}[s.meta["role"]]))
    return samples
