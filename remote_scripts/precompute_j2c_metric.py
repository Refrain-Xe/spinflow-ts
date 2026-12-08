#!/usr/bin/env python
"""Precompute lower Cholesky factors L of 2-center Coulomb metric J_aux = (P|Q)
in def2-universal-jfit for exact Coulomb-metric loss training and evaluation.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
from pyscf import gto

WORKSPACE = Path(__file__).resolve().parents[1]
try:
    from dft_scf_flow.aux_projector import build_auxmol
    from dft_scf_flow.equivariant_jfit_net import JFitCoeffDataset
except ImportError:
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))
    sys.path.insert(0, str(WORKSPACE / "src"))
    from aux_projector import build_auxmol
    from equivariant_jfit_net import JFitCoeffDataset


def main() -> None:
    ap = argparse.ArgumentParser(description="Precompute J_aux = L @ L.T Cholesky factors")
    ap.add_argument("--coeff-dirs", nargs="+", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--auxbasis", default="def2-universal-jfit")
    ap.add_argument("--reg", type=float, default=1e-10)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ds = JFitCoeffDataset(args.coeff_dirs, args.npz)
    print(f"[precompute_j2c] loaded {len(ds)} molecules", flush=True)

    # Reverse Z -> symbol map from endpoints schema
    with np.load(args.npz, allow_pickle=False) as zf:
        offs = zf["atom_offset"]
        sids = zf["sample_id"]
        syms = zf["symbols"]
        coords = zf["coords"]
        charges = zf["charge"]
        spins = zf["spin"]
        geom = {}
        for r in range(len(sids)):
            i0, i1 = int(offs[r]), int(offs[r + 1])
            geom[str(sids[r])] = (
                [str(s) for s in syms[i0:i1]],
                np.asarray(coords[i0:i1], dtype=np.float64),
                int(charges[r]),
                int(spins[r]),
            )

    payload: dict[str, np.ndarray] = {}
    max_spot_err = 0.0
    for idx, it in enumerate(ds.samples):
        sid = it["sample_id"]
        sym_list, pos, chg, spn = geom[sid]
        mol = gto.M(
            atom=list(zip(sym_list, pos.tolist())),
            basis="def2-SVP",
            charge=chg,
            spin=spn,
            unit="Angstrom",
            verbose=0,
        )
        auxmol = build_auxmol(mol, auxbasis=args.auxbasis)
        j2c = np.asarray(auxmol.intor("int2c2e"), dtype=np.float64)
        j2c_sym = 0.5 * (j2c + j2c.T) + float(args.reg) * np.eye(j2c.shape[0], dtype=np.float64)
        l_f64 = scipy.linalg.cholesky(j2c_sym, lower=True)
        l_f32 = l_f64.astype(np.float32)
        if idx < 10 or idx % 300 == 0:
            err = float(np.max(np.abs(l_f64 @ l_f64.T - j2c)))
            err32 = float(np.max(np.abs(l_f32.astype(np.float64) @ l_f32.astype(np.float64).T - j2c)))
            max_spot_err = max(max_spot_err, err32)
            assert err < 1e-7, f"float64 Cholesky check failed on {sid}: {err}"
        payload[f"{sid}::L"] = l_f32

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **payload)
    print(
        f"[precompute_j2c] saved {len(payload)} keys -> {out_path} in {time.perf_counter()-t0:.2f}s "
        f"(spot max|L32@L32.T - J|_inf={max_spot_err:.3e})",
        flush=True,
    )


if __name__ == "__main__":
    main()
