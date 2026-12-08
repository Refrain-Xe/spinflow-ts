#!/usr/bin/env python
# Pack ALL test-parquet reaction endpoints (R/TS/P) into one compact npz for the
# A100 Phase 1-B pipeline (wB97X-D RKS->UKS biradical screening input).
# Pickle-free encoding: ragged symbols/coords are flattened with offsets.
# Keys:
#   sample_id (n,) str   e.g. T1x_sid98_TS
#   sid       (n,) int64 reaction id
#   frame_role (n,) str  R / TS / P
#   symbols   (total_atoms,) str   flattened element symbols
#   natoms    (n,) int64
#   atom_offset (n+1,) int64      coords[atom_offset[i]:atom_offset[i+1]] = geometry i (Angstrom)
#   coords    (total_atoms, 3) float64
#   charge (n,) int64  spin (n,) int64   (all 0: T1x closed-shell caliber)
#   endpoint_method (n,) str  band_len (n,) int64 (-1 = legacy fallback)
#   e_ref_wb97x_eV (n,) float64  original wB97x/def2-SVP frame energy from the dataset
import numpy as np
from dft_scf_flow.io_datasets_t1x import load_transition1x_full

P = "data/Transition1x_test.parquet"
OUT = "data/t1x_test_endpoints.npz"
samples = load_transition1x_full(P)
n = len(samples)
nats = np.array([len(s.symbols) for s in samples], dtype=np.int64)
offs = np.concatenate([[0], np.cumsum(nats)]).astype(np.int64)
flat_sym = []
blocks = []
for s in samples:
    flat_sym.extend(s.symbols)
    blocks.append(np.asarray(s.coords_ts, dtype=np.float64))
xyz = np.concatenate(blocks, axis=0)
band_len = [s.meta["band_len"] if s.meta["band_len"] is not None else -1 for s in samples]
np.savez(
    OUT,
    sample_id=np.array([s.sample_id for s in samples]),
    sid=np.array([s.meta["sid"] for s in samples], dtype=np.int64),
    frame_role=np.array([s.meta["role"] for s in samples]),
    symbols=np.array(flat_sym),
    natoms=nats,
    atom_offset=offs,
    coords=xyz,
    charge=np.array([s.charge for s in samples], dtype=np.int64),
    spin=np.array([s.spin for s in samples], dtype=np.int64),
    endpoint_method=np.array([s.meta["endpoint_method"] for s in samples]),
    band_len=np.array(band_len, dtype=np.int64),
    e_ref_wb97x_eV=np.array([s.meta["e_ref_wb97x_eV"] for s in samples], dtype=np.float64),
)
# round-trip check
with np.load(OUT) as z:
    assert z["sample_id"].shape[0] == n
    k = n // 2
    i0, i1 = int(z["atom_offset"][k]), int(z["atom_offset"][k + 1])
    rec = z["coords"][i0:i1]
    sid_k = str(z["sample_id"][k])
    syms_k = z["symbols"][i0:i1]
    n_rxn = len(set(str(x) for x in z["sid"]))
    role_k = str(z["frame_role"][k])
    nat_k = int(z["natoms"][k])
print("packed", n, "endpoints,", n_rxn, "reactions ->", OUT)
print("spot check:", sid_k, "natoms=", nat_k, "atoms:", " ".join(syms_k), "role:", role_k)
import os
print("size_bytes=", os.path.getsize(OUT))
