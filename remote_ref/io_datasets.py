"""Benchmark loaders for Transition1x_test.parquet, TRIP50, and ROST61."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
import numpy as np
import pyarrow.parquet as pq
from ase.data import chemical_symbols
from pyscf import gto


@dataclass
class ReactionSample:
    sample_id: str
    source: str
    symbols: list[str]
    coords_ts: np.ndarray
    charge: int
    spin: int  # 2S = nalpha - nbeta
    coords_r: np.ndarray | None = None
    coords_p: np.ndarray | None = None
    meta: dict | None = None

    def to_mol(self, basis: str = "def2-SVP") -> gto.Mole:
        atom = list(zip(self.symbols, self.coords_ts.tolist()))
        return gto.M(
            atom=atom,
            basis=basis,
            charge=self.charge,
            spin=self.spin,
            unit="Angstrom",
            verbose=0,
        )


def _extract_final_band_r_ts_p(pos_seq: list[np.ndarray], y_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify the final converged NEB band via the largest backward jump in pos_seq."""
    n = len(pos_seq)
    if n <= 8:
        ts_idx = int(np.argmax(y_seq))
        return pos_seq[0], pos_seq[ts_idx], pos_seq[-1]
    tail_start = max(0, n - 16)
    tail_pos = pos_seq[tail_start:]
    jumps = [float(np.linalg.norm(tail_pos[i] - tail_pos[i - 1])) for i in range(1, len(tail_pos))]
    jump_rel = int(np.argmax(jumps))
    band_start = tail_start + jump_rel + 1
    if n - band_start < 4:
        band_start = max(0, n - 8)
    band_pos = pos_seq[band_start:]
    band_y = y_seq[band_start:]
    ts_rel = int(np.argmax(band_y))
    return band_pos[0], band_pos[ts_rel], band_pos[-1]


def load_transition1x_test(parquet_path: str, limit: int = 20) -> list[ReactionSample]:
    """Load diverse reactions (R, TS, P) from Transition1x_test.parquet sorted deterministically."""
    table = pq.read_table(parquet_path, columns=["sid", "fid", "natoms", "atomic_numbers", "pos", "y"])
    sids = table["sid"].to_numpy()
    fids = table["fid"].to_numpy()
    ys = table["y"].to_numpy()
    natoms = table["natoms"].to_numpy()
    z_col = table["atomic_numbers"].to_pylist()
    pos_col = table["pos"].to_pylist()

    unique_sids = sorted(set(int(s) for s in sids))
    sid_meta = []
    for s in unique_sids:
        idx = np.where(sids == s)[0]
        sid_meta.append((int(natoms[idx[0]]), s, idx))
    sid_meta.sort(key=lambda x: (x[0], x[1]))
    if limit < len(sid_meta):
        sel_positions = np.linspace(0, len(sid_meta) - 1, limit, dtype=int)
        chosen = [sid_meta[i] for i in sel_positions]
    else:
        chosen = sid_meta

    samples: list[ReactionSample] = []
    for nat, sid_val, idx in chosen:
        order = np.argsort(fids[idx])
        ordered_idx = idx[order]
        zs = [int(round(z)) for z in z_col[int(ordered_idx[0])]]
        syms = [chemical_symbols[z] for z in zs]
        pos_seq = [np.asarray(pos_col[int(i)], dtype=np.float64) for i in ordered_idx]
        y_seq = ys[ordered_idx]
        coords_r, coords_ts, coords_p = _extract_final_band_r_ts_p(pos_seq, y_seq)
        samples.append(
            ReactionSample(
                sample_id=f"T1x_sid{sid_val}",
                source="Transition1x",
                symbols=syms,
                coords_ts=coords_ts,
                coords_r=coords_r,
                coords_p=coords_p,
                charge=0,
                spin=0,
                meta={"sid": sid_val, "natoms": nat, "n_frames": len(ordered_idx)},
            )
        )
    return samples


def load_trip50_ts(extxyz_path: str, limit: int = 15) -> list[ReactionSample]:
    """Load triplet transition-state frames from TRIP50 trip50.extxyz."""
    lines = open(extxyz_path, "r", encoding="utf-8").read().splitlines()
    i = 0
    ts_list: list[ReactionSample] = []
    while i < len(lines):
        nat = int(lines[i].strip())
        hdr = lines[i + 1]
        if "role=TS" in hdr:
            kv = {}
            for tok in hdr.split():
                if "=" in tok and not tok.startswith("pbc"):
                    k, v = tok.split("=", 1)
                    kv[k] = v
            syms = []
            coords = []
            for ln in lines[i + 2 : i + 2 + nat]:
                parts = ln.split()
                syms.append(parts[0])
                coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
            mult = int(kv.get("spin_multiplicity", 3))
            chrg = int(kv.get("charge", 0))
            sid = kv.get("species_id", f"trip_{len(ts_list)}")
            ts_list.append(
                ReactionSample(
                    sample_id=f"TRIP50_{sid}",
                    source="TRIP50",
                    symbols=syms,
                    coords_ts=np.asarray(coords, dtype=np.float64),
                    charge=chrg,
                    spin=mult - 1,
                    meta={"natoms": nat, "rxn": kv.get("rxn")},
                )
            )
        i += nat + 2

    ts_list.sort(key=lambda s: (len(s.symbols), s.sample_id))
    return ts_list[:limit]


_D3_METALS = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"}
_HEAVY_METALS = {
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
}


def load_rost61_3d(rost61_dir: str, limit: int = 15) -> list[ReactionSample]:
    """Load pure-3d open-shell (uhf > 0) complexes from ROST61 sorted by atom count."""
    items: list[ReactionSample] = []
    for md in sorted(glob.glob(os.path.join(rost61_dir, "m*"))):
        xyz_path = os.path.join(md, "mol.xyz")
        if not os.path.exists(xyz_path):
            continue
        lines = open(xyz_path, "r", encoding="utf-8").read().strip().splitlines()
        nat = int(lines[0].strip())
        syms: list[str] = []
        coords: list[list[float]] = []
        for ln in lines[2 : 2 + nat]:
            parts = ln.split()
            syms.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])

        if not any(s in _D3_METALS for s in syms) or any(s in _HEAVY_METALS for s in syms):
            continue
        chrg_p = os.path.join(md, ".CHRG")
        uhf_p = os.path.join(md, ".UHF")
        chrg = int(open(chrg_p).read().strip()) if os.path.exists(chrg_p) else 0
        uhf = int(open(uhf_p).read().strip()) if os.path.exists(uhf_p) else 0
        if uhf <= 0:
            continue

        metals = sorted(set(s for s in syms if s in _D3_METALS))
        items.append(
            ReactionSample(
                sample_id=f"ROST61_{os.path.basename(md)}",
                source="ROST61",
                symbols=syms,
                coords_ts=np.asarray(coords, dtype=np.float64),
                charge=chrg,
                spin=uhf,
                meta={"natoms": nat, "metals": metals},
            )
        )

    items.sort(key=lambda s: (len(s.symbols), s.sample_id))
    return items[:limit]
