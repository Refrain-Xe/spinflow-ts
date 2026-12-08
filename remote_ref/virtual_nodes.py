"""Fixed R U P active-bond virtual midpoint graph builder."""

from __future__ import annotations

from typing import Sequence
import numpy as np
from ase.data import atomic_numbers, covalent_radii
from pyscf import gto

DEFAULT_VIRTUAL_BASIS_STR = """
X S
   2.0000000    1.0000000
X S
   0.6000000    1.0000000
X S
   0.1800000    1.0000000
X P
   1.2000000    1.0000000
X P
   0.3500000    1.0000000
X D
   0.7000000    1.0000000
"""


def parse_virtual_basis(basis_str: str = DEFAULT_VIRTUAL_BASIS_STR) -> list:
    """Parse ghost-atom auxiliary basis string into PySCF internal format."""
    return gto.basis.parse(basis_str)


def _cov_radii(symbols: Sequence[str]) -> np.ndarray:
    return np.array([covalent_radii[atomic_numbers[s]] for s in symbols], dtype=np.float64)


def find_bond_pairs(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    scale: float = 1.25,
) -> set[tuple[int, int]]:
    """Detect bonded atom pairs using scaled covalent radii."""
    coords = np.asarray(coords_ang, dtype=np.float64)
    n = len(symbols)
    if n < 2:
        return set()
    radii = _cov_radii(symbols)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    cutoff = scale * (radii[:, None] + radii[None, :])
    ii, jj = np.where((dist < cutoff) & (np.triu(np.ones((n, n), dtype=bool), k=1)))
    return {(int(i), int(j)) for i, j in zip(ii, jj)}


def reaction_union_active_pairs(
    symbols: Sequence[str],
    coords_r_ang: np.ndarray,
    coords_p_ang: np.ndarray,
    scale: float = 1.25,
    mode: str = "reactive_only",
) -> list[tuple[int, int]]:
    """Return deterministic sorted bond pairs fixed across R, NEB/TS, and P.

    mode="reactive_only": bonds formed or broken between R and P (symmetric diff),
        falling back to all_union if no formal bond change occurs (e.g. conformational TS).
    mode="all_union": full R U P bond union.
    """
    bonds_r = find_bond_pairs(symbols, coords_r_ang, scale=scale)
    bonds_p = find_bond_pairs(symbols, coords_p_ang, scale=scale)
    if mode == "all_union":
        pairs = bonds_r | bonds_p
    elif mode == "reactive_only":
        pairs = bonds_r ^ bonds_p
        if not pairs:
            pairs = bonds_r | bonds_p
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return sorted(pairs)


def single_geom_stretched_bond_pairs(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    r_min_scale: float = 1.10,
    r_max_scale: float = 1.75,
) -> list[tuple[int, int]]:
    """Detect active stretched/forming bonds on single-TS inputs lacking R/P endpoints."""
    coords = np.asarray(coords_ang, dtype=np.float64)
    n = len(symbols)
    if n < 2:
        return []
    radii = _cov_radii(symbols)
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    r_sum = radii[:, None] + radii[None, :]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    mask = upper & (dist >= r_min_scale * r_sum) & (dist <= r_max_scale * r_sum)
    ii, jj = np.where(mask)
    pairs = sorted((int(i), int(j)) for i, j in zip(ii, jj))
    if not pairs:
        # Fallback: pick closest heavy-atom / heteronuclear bond if nothing is strongly stretched
        return sorted(find_bond_pairs(symbols, coords, scale=1.35))
    return pairs


def midpoint_coords(coords_ang: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """Compute midpoint coordinates (len(pairs), 3) in Angstrom."""
    coords = np.asarray(coords_ang, dtype=np.float64)
    if not pairs:
        return np.zeros((0, 3), dtype=np.float64)
    idx = np.asarray(pairs, dtype=np.int64)
    return 0.5 * (coords[idx[:, 0]] + coords[idx[:, 1]])
