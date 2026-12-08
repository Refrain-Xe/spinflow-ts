#!/usr/bin/env python
"""Sprint 3.2 (Wave 3A-Expanded): 16 Classic (4,4)-(8,8) Strongly Multireference Organic TSs.

Evaluates 4 families x 4 reactions (16 total) at def2-TZVP with identical active space
(nelecas, ncas) locked across Reactant (R) and Transition State (TS):
  1. Enediyne / enyne-allene aromatization (6,6)-(8,8):
     bergman_parent, bergman_difluoro, bergman_benzo, myers_saito
  2. [3,3] Cope rearrangements (6,6):
     cope_chair, cope_boat, semibullvalene_cope, barbaralane_cope
  3. Forbidden (2+2) / electrocyclic / TME diradicals (4,4):
     cyclobutene_disrot, ethylene_2p2_dirad, tfe_2p2_dimer, tme_rotation
  4. 1,3-Dipolar cycloadditions & quinodimethane biradical twist (6,6)-(8,8):
     ozone_ethylene, ozone_acetylene, n2o_ethylene, pxylylene_twist

Pipeline:
  Stage A (GPU, optional --skip-opt): Refine R (order=0) and TS (order=1, BS-UKS + CF-Guard)
    at wB97X-D/def2-SVP and verify TS imaginary mode (or keep refined saddle).
  Stage B (CPU multi-worker, def2-TZVP): Compare head-to-head:
    - Closed-shell DF-RKS vs DF-BS-UKS vs Yamaguchi AP-UKS
    - Canonical RKS frontier-MO -> CASSCF(nelecas, ncas) / FIC-NEVPT2
    - Zero-human BS-UNO (from BS-UKS / SpinFlow-initialized BS-UKS) -> CASSCF(nelecas, ncas) / FIC-NEVPT2
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics as st
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HA_TO_KCAL = 627.509474

_CFG: dict[str, Any] = {}


@dataclass(frozen=True)
class ClassicMRReaction:
    rxn_id: str
    family: str
    description: str
    symbols: list[str]
    coords_r_init: np.ndarray
    coords_ts_init: np.ndarray
    target_ncas: int
    charge: int = 0
    is_degenerate: bool = False


def _rot_z(pts: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return pts @ r.T


def _rot_x(pts: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    r = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    return pts @ r.T


def _rot_y(pts: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    r = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return pts @ r.T


def _build_bergman(sub: str = "H") -> tuple[list[str], np.ndarray, np.ndarray]:
    """(Z)-3,4-X2-hex-3-ene-1,5-diyne (sub='H' or 'F') R and Bergman TS."""
    r_sub = 1.09 if sub == "H" else 1.34
    # Reactant: C3=C4 along x at y=0, C2/C5 splayed out, C1/C6 acetylenic termini (~4.1 A apart)
    c3 = np.array([-0.675, 0.0, 0.0])
    c4 = np.array([+0.675, 0.0, 0.0])
    c2 = np.array([-1.41, 1.24, 0.0])
    c5 = np.array([+1.41, 1.24, 0.0])
    c1 = np.array([-2.04, 2.28, 0.0])
    c6 = np.array([+2.04, 2.28, 0.0])
    s3 = np.array([-1.22, -r_sub * 0.86, 0.0])
    s4 = np.array([+1.22, -r_sub * 0.86, 0.0])
    h1 = np.array([-2.60, 3.19, 0.0])
    h6 = np.array([+2.60, 3.19, 0.0])
    coords_r = np.vstack([c1, c2, c3, c4, c5, c6, s3, s4, h1, h6])

    # TS: C1...C6 closing to ~1.96 A, C2-C3-C4-C5 hexagonal ring forming
    tc3 = np.array([-0.70, -1.15, 0.0])
    tc4 = np.array([+0.70, -1.15, 0.0])
    tc2 = np.array([-1.36, 0.05, 0.0])
    tc5 = np.array([+1.36, 0.05, 0.0])
    tc1 = np.array([-0.98, 1.25, 0.0])
    tc6 = np.array([+0.98, 1.25, 0.0])
    ts3 = np.array([-1.25, -1.15 - r_sub * 0.87, 0.0])
    ts4 = np.array([+1.25, -1.15 - r_sub * 0.87, 0.0])
    th1 = np.array([-1.75, 2.00, 0.0])
    th6 = np.array([+1.75, 2.00, 0.0])
    coords_ts = np.vstack([tc1, tc2, tc3, tc4, tc5, tc6, ts3, ts4, th1, th6])
    syms = ["C", "C", "C", "C", "C", "C", sub, sub, "H", "H"]
    return syms, coords_r, coords_ts


def _build_bergman_benzo() -> tuple[list[str], np.ndarray, np.ndarray]:
    """o-Diethynylbenzene -> 1,4-dehydronaphthalene (C10H6, (8,8))."""
    # Fused benzene ring at y <= 0, two ethynyl arms at C3/C4 pointing +y
    # Benzene ring vertices centered at (0, -1.21, 0)
    r_cc = 1.40
    ang = [30, 90, 150, 210, 270, 330]
    # Place top bond horizontal between (-0.70, 0) and (+0.70, 0)
    b_pts = np.array(
        [
            [-0.70, 0.00, 0.0],   # C3 (fusion)
            [+0.70, 0.00, 0.0],   # C4 (fusion)
            [+1.40, -1.21, 0.0],  # C7
            [+0.70, -2.42, 0.0],  # C8
            [-0.70, -2.42, 0.0],  # C9
            [-1.40, -1.21, 0.0],  # C10
        ],
        dtype=np.float64,
    )
    h_benz = np.array(
        [
            [+2.49, -1.21, 0.0],
            [+1.25, -3.36, 0.0],
            [-1.25, -3.36, 0.0],
            [-2.49, -1.21, 0.0],
        ],
        dtype=np.float64,
    )
    # Reactant ethynyl arms splayed
    arms_r = np.array(
        [
            [-1.42, 1.24, 0.0],   # C2
            [+1.42, 1.24, 0.0],   # C5
            [-2.05, 2.28, 0.0],   # C1
            [+2.05, 2.28, 0.0],   # C6
            [-2.62, 3.19, 0.0],   # H1
            [+2.62, 3.19, 0.0],   # H6
        ],
        dtype=np.float64,
    )
    # TS closing C1...C6 ~ 1.96 A
    arms_ts = np.array(
        [
            [-1.36, 1.21, 0.0],   # C2
            [+1.36, 1.21, 0.0],   # C5
            [-0.98, 2.40, 0.0],   # C1
            [+0.98, 2.40, 0.0],   # C6
            [-1.76, 3.14, 0.0],   # H1
            [+1.76, 3.14, 0.0],   # H6
        ],
        dtype=np.float64,
    )
    syms = ["C"] * 10 + ["H"] * 6
    coords_r = np.vstack([b_pts, arms_r[:4], h_benz, arms_r[4:]])
    coords_ts = np.vstack([b_pts, arms_ts[:4], h_benz, arms_ts[4:]])
    return syms, coords_r, coords_ts


def _build_myers_saito() -> tuple[list[str], np.ndarray, np.ndarray]:
    """(Z)-hepta-1,2,4-trien-6-yne -> alpha,3-dehydrotoluene (C7H6, (6,6))."""
    # Reactant: C4=C5 along x, C3=C2=C1 allene on left, C6#C7 alkyne on right
    coords_r = np.array(
        [
            [-0.68, 0.00, 0.0],   # C4
            [+0.68, 0.00, 0.0],   # C5
            [-1.45, 1.23, 0.0],   # C3 (allene end)
            [-2.05, 2.38, 0.0],   # C2 (allene center)
            [-2.65, 3.53, 0.0],   # C1 (allene terminal CH2)
            [+1.41, 1.24, 0.0],   # C6 (alkyne)
            [+2.04, 2.28, 0.0],   # C7 (alkyne CH)
            [-1.22, -0.94, 0.0],  # H on C4
            [+1.22, -0.94, 0.0],  # H on C5
            [-2.06, 0.34, 0.0],   # H on C3
            [-2.65, 4.08, +0.93], # H on C1 (perp plane)
            [-2.65, 4.08, -0.93], # H on C1
            [+2.60, 3.19, 0.0],   # H on C7
        ],
        dtype=np.float64,
    )
    # TS: C2...C7 closing to ~2.05 A forming 6-membered ring + exocyclic CH2 (C1)
    coords_ts = np.array(
        [
            [-0.70, -1.15, 0.0],  # C4
            [+0.70, -1.15, 0.0],  # C5
            [-1.38, 0.07, 0.0],   # C3
            [-1.02, 1.32, 0.0],   # C2 (ring atom)
            [-2.02, 2.28, 0.0],   # C1 (exocyclic CH2)
            [+1.36, 0.05, 0.0],   # C6
            [+1.00, 1.28, 0.0],   # C7 (closing to C2 at 2.02 A)
            [-1.25, -2.09, 0.0],  # H on C4
            [+1.25, -2.09, 0.0],  # H on C5
            [-2.46, 0.02, 0.0],   # H on C3
            [-2.10, 2.86, +0.92], # H on C1
            [-2.10, 2.86, -0.92], # H on C1
            [+1.78, 2.03, 0.0],   # H on C7
        ],
        dtype=np.float64,
    )
    syms = ["C"] * 7 + ["H"] * 6
    return syms, coords_r, coords_ts


def _build_cope_15hexadiene(conformer: str = "chair") -> tuple[list[str], np.ndarray, np.ndarray]:
    """1,5-Hexadiene chair or boat [3,3] Cope rearrangement (C6H10, (6,6))."""
    # Reactant: open 1,5-hexadiene with C3-C4 single bond (1.53 A) and C1=C2, C5=C6 double bonds
    coords_r = np.array(
        [
            [-1.95, 1.15, 0.45],  # C1 (=C2)
            [-1.45, 0.00, -0.05], # C2
            [-0.76, -0.98, 0.84], # C3 (-C4)
            [+0.76, -0.98, 0.84], # C4
            [+1.45, 0.00, -0.05], # C5
            [+1.95, 1.15, 0.45],  # C6 (=C5)
            [-2.42, 1.85, -0.24], # H1a
            [-1.90, 1.42, 1.50],  # H1b
            [-1.53, -0.22, -1.11],# H2
            [-1.08, -1.99, 0.56], # H3a
            [-1.08, -0.78, 1.87], # H3b
            [+1.08, -1.99, 0.56], # H4a
            [+1.08, -0.78, 1.87], # H4b
            [+1.53, -0.22, -1.11],# H5
            [+2.42, 1.85, -0.24], # H6a
            [+1.90, 1.42, 1.50],  # H6b
        ],
        dtype=np.float64,
    )
    if conformer == "chair":
        # Two allyl radicals stacked in C2h chair: C1...C6 = 2.02 A, C3...C4 = 2.02 A
        coords_ts = np.array(
            [
                [-1.01, +1.20, +0.20], # C1
                [-1.42,  0.00, -0.38], # C2 (puckered down)
                [-1.01, -1.20, +0.20], # C3
                [+1.01, -1.20, -0.20], # C4
                [+1.42,  0.00, +0.38], # C5 (puckered up)
                [+1.01, +1.20, -0.20], # C6
                [-1.12, +1.28, +1.28], # H1a
                [-1.06, +2.13, -0.36], # H1b
                [-2.06,  0.00, -1.26], # H2
                [-1.12, -1.28, +1.28], # H3a
                [-1.06, -2.13, -0.36], # H3b
                [+1.12, -1.28, -1.28], # H4a
                [+1.06, -2.13, +0.36], # H4b
                [+2.06,  0.00, +1.26], # H5
                [+1.12, +1.28, -1.28], # H6a
                [+1.06, +2.13, +0.36], # H6b
            ],
            dtype=np.float64,
        )
    else:
        # C2v boat: both C2 and C5 puckered to +z
        coords_ts = np.array(
            [
                [-1.03, +1.20, -0.15], # C1
                [-1.45,  0.00, +0.48], # C2
                [-1.03, -1.20, -0.15], # C3
                [+1.03, -1.20, -0.15], # C4
                [+1.45,  0.00, +0.48], # C5
                [+1.03, +1.20, -0.15], # C6
                [-1.15, +1.26, -1.23], # H1a
                [-1.08, +2.14, +0.40], # H1b
                [-2.14,  0.00, +1.32], # H2
                [-1.15, -1.26, -1.23], # H3a
                [-1.08, -2.14, +0.40], # H3b
                [+1.15, -1.26, -1.23], # H4a
                [+1.08, -2.14, +0.40], # H4b
                [+2.14,  0.00, +1.32], # H5
                [+1.15, +1.26, -1.23], # H6a
                [+1.08, +2.14, +0.40], # H6b
            ],
            dtype=np.float64,
        )
    syms = ["C"] * 6 + ["H"] * 10
    return syms, coords_r, coords_ts


def _build_semibullvalene_or_barbaralane(with_ch2_bridge: bool = False) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Semibullvalene (C8H8) or Barbaralane (C9H10) degenerate Cope rearrangement (6,6).

    C2v symmetric TS has two equal ~2.00 A Cope bonds (C2...C8 and C4...C6), while R has
    a cyclopropane ring on one side (C2-C8 = 1.54 A) and open C4...C6 = 2.45 A.
    """
    # Bridgehead C1 at (0, 0, +1.30) and C5 at (0, 0, -1.30) for semibullvalene (direct C1-C5 bond ~1.53 A -> +/-0.765)
    # Wait: in semibullvalene, C1-C5 is a direct bond (length 1.52 A) linking the two allyl bridges!
    # In barbaralane, a CH2 (C9) sits between C1 and C5.
    if not with_ch2_bridge:
        z_bh = 0.77
        # C1(0, +y_bh, +z_bh) ... actually place C1-C5 along x at (0, 0, -0.77) and (0, 0, +0.77)
        # Let x be the Cope breaking/forming axis (left vs right), y be bridgehead separation, z be vertical.
        # C1 = (0, +0.76, +0.85), C5 = (0, -0.76, +0.85) -> |C1-C5| = 1.52 A
        # Left allyl (C2,C3,C4): C2=(-0.98, +1.25, -0.25), C3=(-1.45, 0.0, -0.60), C4=(-0.98, -1.25, -0.25)
        # Right allyl (C8,C7,C6): C8=(+0.98, +1.25, -0.25), C7=(+1.45, 0.0, -0.60), C6=(+0.98, -1.25, -0.25)
        # Check C1-C2 distance: sqrt(0.98^2 + 0.49^2 + 1.10^2) = 1.55 A! Exact!
        # Check C2-C3 distance: sqrt(0.47^2 + 1.25^2 + 0.35^2) = 1.38 A! Exact!
        # Check C2...C8 distance in TS: 1.96 A! Exact!
        ts_c = np.array(
            [
                [ 0.00, +0.76, +0.85], # C1
                [-0.98, +1.25, -0.25], # C2
                [-1.45,  0.00, -0.60], # C3
                [-0.98, -1.25, -0.25], # C4
                [ 0.00, -0.76, +0.85], # C5
                [+0.98, -1.25, -0.25], # C6
                [+1.45,  0.00, -0.60], # C7
                [+0.98, +1.25, -0.25], # C8
            ],
            dtype=np.float64,
        )
        # Reactant: C2-C8 contracts to 1.54 A (cyclopropane C1-C2-C8), C4...C6 expands to 2.38 A
        r_c = ts_c.copy()
        r_c[1, 0] = -0.77
        r_c[7, 0] = +0.77
        r_c[3, 0] = -1.19
        r_c[5, 0] = +1.19
        r_c[0, 1] = +0.82
        r_c[4, 1] = -0.72

        def _add_h_sb(c_arr: np.ndarray) -> np.ndarray:
            center = c_arr.mean(axis=0)
            hs = []
            for i in range(8):
                v = c_arr[i] - center
                if i in (0, 4):
                    v = np.array([0.0, 0.3 if i == 0 else -0.3, 1.0])
                v = v / np.linalg.norm(v)
                hs.append(c_arr[i] + 1.09 * v)
            return np.vstack([c_arr, np.asarray(hs)])

        return ["C"] * 8 + ["H"] * 8, _add_h_sb(r_c), _add_h_sb(ts_c)

    # Barbaralane (C9H10): C9(CH2) bridges C1 and C5 at (0, 0, +1.70)
    ts_c = np.array(
        [
            [ 0.00, +1.18, +0.82], # C1
            [-1.00, +1.30, -0.35], # C2
            [-1.48,  0.00, -0.65], # C3
            [-1.00, -1.30, -0.35], # C4
            [ 0.00, -1.18, +0.82], # C5
            [+1.00, -1.30, -0.35], # C6
            [+1.48,  0.00, -0.65], # C7
            [+1.00, +1.30, -0.35], # C8
            [ 0.00,  0.00, +1.72], # C9 (CH2 bridge)
        ],
        dtype=np.float64,
    )
    r_c = ts_c.copy()
    r_c[1, 0] = -0.78
    r_c[7, 0] = +0.78
    r_c[3, 0] = -1.22
    r_c[5, 0] = +1.22

    def _add_h_barb(c_arr: np.ndarray) -> np.ndarray:
        center = c_arr[:8].mean(axis=0)
        hs = []
        for i in range(8):
            v = c_arr[i] - center
            if i in (0, 4):
                v = np.array([0.0, 0.85 if i == 0 else -0.85, 0.50])
            v = v / np.linalg.norm(v)
            hs.append(c_arr[i] + 1.09 * v)
        # Two H on C9 pointing +/-x and +z
        hs.append(c_arr[8] + np.array([+0.89, 0.0, +0.63]))
        hs.append(c_arr[8] + np.array([-0.89, 0.0, +0.63]))
        return np.vstack([c_arr, np.asarray(hs)])

    return ["C"] * 9 + ["H"] * 10, _add_h_barb(r_c), _add_h_barb(ts_c)


def _build_cyclobutene_disrot() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Cyclobutene Woodward-Hoffmann forbidden disrotatory ring-opening TS (C4H6, (4,4))."""
    # Reactant: planar cyclobutene ring C1=C2 (1.34 A) at y=+0.76, C3-C4 (1.56 A) at y=-0.76
    coords_r = np.array(
        [
            [-0.67, +0.76, 0.00], # C1
            [+0.67, +0.76, 0.00], # C2
            [+0.78, -0.76, 0.00], # C3
            [-0.78, -0.76, 0.00], # C4
            [-1.36, +1.59, 0.00], # H1
            [+1.36, +1.59, 0.00], # H2
            [+1.26, -1.21, +0.88],# H3a
            [+1.26, -1.21, -0.88],# H3b
            [-1.26, -1.21, +0.88],# H4a
            [-1.26, -1.21, -0.88],# H4b
        ],
        dtype=np.float64,
    )
    # Disrotatory TS (strict Cs symmetry across mirror plane x=0): C3...C4 stretched to 2.24 A,
    # both CH2 groups rotate outward (+z/-z) symmetrically with H3b...H4b = 2.00 A (no steric clash).
    coords_ts = np.array(
        [
            [-0.695, +0.690,  0.000], # C1
            [+0.695, +0.690,  0.000], # C2
            [+1.120, -0.660,  0.000], # C3
            [-1.120, -0.660,  0.000], # C4
            [-1.360, +1.545,  0.000], # H1
            [+1.360, +1.545,  0.000], # H2
            [+2.050, -0.780, +0.550], # H3a (outward +z, disrotatory)
            [+1.000, -1.530, -0.630], # H3b (downward -z, H3b-H4b = 2.00 A)
            [-2.050, -0.780, +0.550], # H4a (Cs mirror of H3a)
            [-1.000, -1.530, -0.630], # H4b (Cs mirror of H3b)
        ],
        dtype=np.float64,
    )
    syms = ["C"] * 4 + ["H"] * 6
    return syms, coords_r, coords_ts


def _build_alkene_2p2(sub: str = "H") -> tuple[list[str], np.ndarray, np.ndarray]:
    """Forbidden (2+2) diradical cyclodimerization of C2H4 or C2F4 (4,4)."""
    r_cx = 1.09 if sub == "H" else 1.32
    ang = math.radians(60.0)
    dx, dy = r_cx * math.cos(ang), r_cx * math.sin(ang)

    def _monomer(cx: float, cy: float, cz: float, r_cc: float = 1.33) -> np.ndarray:
        h = 0.5 * r_cc
        return np.array(
            [
                [cx - h, cy, cz],
                [cx + h, cy, cz],
                [cx - h - dx, cy + dy, cz],
                [cx - h - dx, cy - dy, cz],
                [cx + h + dx, cy + dy, cz],
                [cx + h + dx, cy - dy, cz],
            ],
            dtype=np.float64,
        )

    # Reactant: two monomers separated by 6.0 A along z
    m1 = _monomer(0.0, 0.0, -3.0)
    m2 = _monomer(0.0, 0.0, +3.0)
    coords_r = np.vstack([m1[:2], m2[:2], m1[2:], m2[2:]])

    if sub == "F":
        # Real gauche (72 deg) tetramethylene diradical addition TS for C2F4 + C2F4:
        # C2...C3 = 1.88 A, C1-C2 = C3-C4 = 1.42 A, CF2 pyramidalized away from forming bond,
        # inter-monomer min F...F = 2.73 A (prevents collapse into 3.3 A vdW complex!).
        coords_ts = np.array(
            [
                [-1.3300,  0.0000, -1.4400], # C1
                [ 0.0000,  0.0000, -0.9400], # C2
                [ 0.0000,  0.0000, +0.9400], # C3 (C2...C3 = 1.88 A)
                [-0.4110, +1.2649, +1.4400], # C4
                [-1.9848, +1.1194, -1.6861], # F1a
                [-1.9848, -1.1194, -1.6861], # F1b
                [+0.6828, -1.0895, -1.2801], # F2a
                [+0.6828, +1.0895, -1.2801], # F2b
                [+1.2472, -0.3127, +1.2801], # F3a
                [-0.8251, -0.9861, +1.2801], # F3b
                [-1.6780, +1.5417, +1.6861], # F4a
                [+0.4513, +2.2335, +1.6861], # F4b
            ],
            dtype=np.float64,
        )
        syms = ["C"] * 4 + ["F"] * 8
        return syms, coords_r, coords_ts

    # Stepwise gauche tetramethylene diradical TS for C2H4 + C2H4: C2...C3 forming at ~2.05 A
    c1 = np.array([-1.41, 0.00, 0.00])
    c2 = np.array([ 0.00, 0.00, 0.00])
    c3 = np.array([ 0.00, 0.00, 2.05])
    c4 = np.array([+0.72, +1.20, 2.30])
    x_pts = np.array(
        [
            c1 + np.array([-dx, +dy, 0.0]),
            c1 + np.array([-dx, -dy, 0.0]),
            c2 + np.array([+0.42, +0.86, -0.50]) * (r_cx / 1.08),
            c2 + np.array([+0.42, -0.86, -0.50]) * (r_cx / 1.08),
            c3 + np.array([-0.82, -0.45, +0.55]) * (r_cx / 1.08),
            c3 + np.array([+0.58, -0.78, +0.48]) * (r_cx / 1.08),
            c4 + np.array([+0.98, +0.46, +0.10]) * (r_cx / 1.08),
            c4 + np.array([-0.08, +1.05, +0.25]) * (r_cx / 1.08),
        ],
        dtype=np.float64,
    )
    coords_ts = np.vstack([c1, c2, c3, c4, x_pts])
    syms = ["C"] * 4 + [sub] * 8
    return syms, coords_r, coords_ts


def _build_tme_rotation() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Tetramethyleneethane (TME, C6H8, (4,4)) orthogonal (90 deg) -> planar (0 deg) torsion TS."""
    def _allyl_half(x_center: float, sign: float, twist_deg: float) -> tuple[np.ndarray, np.ndarray]:
        # Central C at (x_center, 0, 0), two terminal CH2s at x_center + sign*0.72, y = +/-1.21
        c_loc = np.array(
            [
                [0.00,  0.00, 0.0],
                [sign * 0.72, +1.21, 0.0],
                [sign * 0.72, -1.21, 0.0],
            ],
            dtype=np.float64,
        )
        h_loc = np.array(
            [
                [sign * 1.80, +1.26, 0.0],
                [sign * 0.22, +2.17, 0.0],
                [sign * 1.80, -1.26, 0.0],
                [sign * 0.22, -2.17, 0.0],
            ],
            dtype=np.float64,
        )
        c_rot = _rot_x(c_loc, twist_deg) + np.array([x_center, 0.0, 0.0])
        h_rot = _rot_x(h_loc, twist_deg) + np.array([x_center, 0.0, 0.0])
        return c_rot, h_rot

    # R: orthogonal D2d (90 deg twist) around central C-C bond (1.48 A)
    c1_r, h1_r = _allyl_half(-0.74, -1.0, 0.0)
    c2_r, h2_r = _allyl_half(+0.74, +1.0, 90.0)
    coords_r = np.vstack([c1_r, c2_r, h1_r, h2_r])

    # TS: near-planar (12 deg slight relief from steric H-H clash, central C-C stretched to 1.52 A)
    c1_t, h1_t = _allyl_half(-0.76, -1.0, 0.0)
    c2_t, h2_t = _allyl_half(+0.76, +1.0, 15.0)
    coords_ts = np.vstack([c1_t, c2_t, h1_t, h2_t])
    syms = ["C"] * 6 + ["H"] * 8
    return syms, coords_r, coords_ts


def _build_dipolar_cycloaddition(dipole: str, dipolarophile: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """1,3-Dipolar cycloaddition: O3+C2H4, O3+C2H2, N2O+C2H4 (6,6)."""
    if dipole == "O3":
        d_syms = ["O", "O", "O"]
        # Bent O3: O-O = 1.27 A, angle = 117 deg -> terminal O at x=+/-1.08, y=0, central O at (0, +0.66)
        d_r = np.array([[-1.08, 0.0, +3.0], [0.0, +0.66, +3.0], [+1.08, 0.0, +3.0]], dtype=np.float64)
        d_ts = np.array([[-1.06, +2.10, 0.0], [0.0, +2.78, +0.35], [+1.06, +2.10, 0.0]], dtype=np.float64)
    else:  # N2O (linear N-N-O in R, bent in TS)
        d_syms = ["N", "N", "O"]
        d_r = np.array([[-1.13, 0.0, +3.0], [0.0, 0.0, +3.0], [+1.19, 0.0, +3.0]], dtype=np.float64)
        d_ts = np.array([[-1.05, +2.12, 0.0], [0.0, +2.68, +0.25], [+1.08, +2.02, 0.0]], dtype=np.float64)

    if dipolarophile == "C2H4":
        p_syms = ["C", "C", "H", "H", "H", "H"]
        p_r = np.array(
            [
                [-0.67, 0.0, -3.0],
                [+0.67, 0.0, -3.0],
                [-1.23, +0.93, -3.0],
                [-1.23, -0.93, -3.0],
                [+1.23, +0.93, -3.0],
                [+1.23, -0.93, -3.0],
            ],
            dtype=np.float64,
        )
        # In TS, C=C along x at y=0, H's splayed out along +/-z
        p_ts = np.array(
            [
                [-0.69, 0.00, 0.00],
                [+0.69, 0.00, 0.00],
                [-1.22, -0.22, +0.92],
                [-1.22, -0.22, -0.92],
                [+1.22, -0.22, +0.92],
                [+1.22, -0.22, -0.92],
            ],
            dtype=np.float64,
        )
    else:  # C2H2
        p_syms = ["C", "C", "H", "H"]
        p_r = np.array(
            [
                [-0.60, 0.0, -3.0],
                [+0.60, 0.0, -3.0],
                [-1.66, 0.0, -3.0],
                [+1.66, 0.0, -3.0],
            ],
            dtype=np.float64,
        )
        p_ts = np.array(
            [
                [-0.62, 0.00, 0.00],
                [+0.62, 0.00, 0.00],
                [-1.65, -0.28, 0.00],
                [+1.65, -0.28, 0.00],
            ],
            dtype=np.float64,
        )

    return d_syms + p_syms, np.vstack([d_r, p_r]), np.vstack([d_ts, p_ts])


def _build_pxylylene_twist() -> tuple[list[str], np.ndarray, np.ndarray]:
    """p-Quinodimethane (p-xylylene, C8H8, (8,8)) closed-shell quinoid R -> twisted diradical TS."""
    # Quinoid ring in xy plane, exocyclic CH2 groups at x = +/-2.78
    ring_c = np.array(
        [
            [-1.43,  0.00, 0.0], # C1 (para)
            [-0.68, +1.23, 0.0], # C2
            [+0.68, +1.23, 0.0], # C3
            [+1.43,  0.00, 0.0], # C4 (para)
            [+0.68, -1.23, 0.0], # C5
            [-0.68, -1.23, 0.0], # C6
        ],
        dtype=np.float64,
    )
    ring_h = np.array(
        [
            [-1.23, +2.17, 0.0],
            [+1.23, +2.17, 0.0],
            [+1.23, -2.17, 0.0],
            [-1.23, -2.17, 0.0],
        ],
        dtype=np.float64,
    )
    # R: planar closed-shell quinoid (C1=C7 = 1.35 A, H in xy plane)
    exo_r = np.array(
        [
            [-2.78,  0.00, 0.0], # C7
            [+2.78,  0.00, 0.0], # C8
            [-3.35, +0.93, 0.0], # H7a
            [-3.35, -0.93, 0.0], # H7b
            [+3.35, +0.93, 0.0], # H8a
            [+3.35, -0.93, 0.0], # H8b
        ],
        dtype=np.float64,
    )
    # TS: C7H2 and C8H2 twisted 90 deg into xz plane (C-C stretched to 1.44 A, aromatic benzenoid biradical!)
    ring_ts = np.array(
        [
            [-1.40,  0.00, 0.0],
            [-0.70, +1.21, 0.0],
            [+0.70, +1.21, 0.0],
            [+1.40,  0.00, 0.0],
            [+0.70, -1.21, 0.0],
            [-0.70, -1.21, 0.0],
        ],
        dtype=np.float64,
    )
    exo_ts = np.array(
        [
            [-2.84, 0.0,  0.00], # C7
            [+2.84, 0.0,  0.00], # C8
            [-3.40, 0.0, +0.93], # H7a (90 deg twist)
            [-3.40, 0.0, -0.93], # H7b
            [+3.40, 0.0, +0.93], # H8a
            [+3.40, 0.0, -0.93], # H8b
        ],
        dtype=np.float64,
    )
    syms = ["C"] * 8 + ["H"] * 8
    coords_r = np.vstack([ring_c, exo_r[:2], ring_h, exo_r[2:]])
    coords_ts = np.vstack([ring_ts, exo_ts[:2], ring_h, exo_ts[2:]])
    return syms, coords_r, coords_ts


def build_classic16_reactions() -> list[ClassicMRReaction]:
    """Return the locked 16 strongly multireference (4,4)-(8,8) reactions (4 families x 4)."""
    rxns: list[ClassicMRReaction] = []

    # Family 1: Enediyne / enyne-allene aromatization (6,6)-(8,8)
    for rid, desc, fn, ncas in [
        ("bergman_parent", "(Z)-hex-3-ene-1,5-diyne Bergman cyclization", lambda: _build_bergman("H"), 6),
        ("bergman_difluoro", "3,4-difluoro Bergman cyclization", lambda: _build_bergman("F"), 6),
        ("bergman_benzo", "o-diethynylbenzene benzannelated Bergman", _build_bergman_benzo, 8),
        ("myers_saito", "Myers-Saito enyne-allene cyclization", _build_myers_saito, 6),
    ]:
        s, cr, cts = fn()
        rxns.append(ClassicMRReaction(rid, "enediyne_aromatization", desc, s, cr, cts, target_ncas=ncas))

    # Family 2: [3,3] Cope rearrangements (6,6)
    for rid, desc, fn, degen in [
        ("cope_chair", "1,5-hexadiene chair [3,3] Cope", lambda: _build_cope_15hexadiene("chair"), True),
        ("cope_boat", "1,5-hexadiene boat [3,3] Cope", lambda: _build_cope_15hexadiene("boat"), True),
        ("semibullvalene_cope", "Semibullvalene degenerate Cope", lambda: _build_semibullvalene_or_barbaralane(False), True),
        ("barbaralane_cope", "Barbaralane degenerate Cope", lambda: _build_semibullvalene_or_barbaralane(True), True),
    ]:
        s, cr, cts = fn()
        rxns.append(ClassicMRReaction(rid, "cope_33", desc, s, cr, cts, target_ncas=6, is_degenerate=degen))

    # Family 3: Forbidden (2+2) / electrocyclic / TME (4,4)
    for rid, desc, fn in [
        ("cyclobutene_disrot", "Cyclobutene forbidden disrotatory ring-opening", _build_cyclobutene_disrot),
        ("ethylene_2p2_dirad", "Ethylene + ethylene forbidden (2+2) diradical", lambda: _build_alkene_2p2("H")),
        ("tfe_2p2_dimer", "Tetrafluoroethylene (2+2) diradical dimerization", lambda: _build_alkene_2p2("F")),
        ("tme_rotation", "Tetramethyleneethane (TME) diradical rotation", _build_tme_rotation),
    ]:
        s, cr, cts = fn()
        rxns.append(ClassicMRReaction(rid, "forbidden_2p2_tme", desc, s, cr, cts, target_ncas=4))

    # Family 4: 1,3-Dipolar cycloadditions & quinodimethane twist (6,6)-(8,8)
    for rid, desc, fn, ncas in [
        ("ozone_ethylene", "Ozone + ethylene 1,3-dipolar cycloaddition", lambda: _build_dipolar_cycloaddition("O3", "C2H4"), 6),
        ("ozone_acetylene", "Ozone + acetylene 1,3-dipolar cycloaddition", lambda: _build_dipolar_cycloaddition("O3", "C2H2"), 6),
        ("n2o_ethylene", "N2O + ethylene 1,3-dipolar cycloaddition", lambda: _build_dipolar_cycloaddition("N2O", "C2H4"), 6),
        ("pxylylene_twist", "p-Quinodimethane (p-xylylene) diradical twist", _build_pxylylene_twist, 8),
    ]:
        s, cr, cts = fn()
        rxns.append(ClassicMRReaction(rid, "dipolar_quinodimethane", desc, s, cr, cts, target_ncas=ncas))

    return rxns


CYCLOBUTENE_CS_MIRROR_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),  # C1 <-> C2
    (2, 3),  # C3 <-> C4
    (4, 5),  # H1 <-> H2
    (6, 8),  # H3a <-> H4a
    (7, 9),  # H3b <-> H4b
)


def symmetrize_cs_mirror_x(arr: np.ndarray, pairs: tuple[tuple[int, int], ...] = CYCLOBUTENE_CS_MIRROR_PAIRS) -> np.ndarray:
    """Project (N, 3) coordinates or forces onto the exact Cs mirror plane (x -> -x)."""
    out = np.asarray(arr, dtype=np.float64).copy()
    mx = np.array([-1.0, 1.0, 1.0], dtype=np.float64)
    for i, j in pairs:
        vi = 0.5 * (out[i] + mx * out[j])
        out[i] = vi
        out[j] = mx * vi
    return out


def validate_classic16_ts_geometry(
    rxn_id: str,
    coords_ts: np.ndarray,
    n_imag: int | None = None,
) -> tuple[bool, str]:
    """Check physical saddle sanity (prevents product/vdW geometry collapse on cyclobutene_disrot & tfe_2p2_dimer)."""
    pts = np.asarray(coords_ts, dtype=np.float64)
    if rxn_id == "cyclobutene_disrot":
        d_c3c4 = float(np.linalg.norm(pts[2] - pts[3]))
        if not (1.80 <= d_c3c4 <= 2.55):
            return False, f"cyclobutene_disrot C3-C4={d_c3c4:.3f}A outside [1.80, 2.55]A"
    elif rxn_id in ("tfe_2p2_dimer", "ethylene_2p2_dirad"):
        d_c2c3 = float(np.linalg.norm(pts[1] - pts[2]))
        if not (1.60 <= d_c2c3 <= 2.45):
            return False, f"{rxn_id} C2-C3={d_c2c3:.3f}A outside [1.60, 2.45]A (vdW collapse)"
    if n_imag is not None and int(n_imag) != 1:
        return False, f"{rxn_id} n_imag={n_imag} != 1"
    return True, "ok"


def compute_classic16_dft_barriers(
    e_r_rks: float,
    e_r_bs: float,
    s2_r_bs: float,
    e_ts_rks: float,
    e_ts_bs: float,
    e_ts_ap: float,
    e_r_ap: float | None = None,
) -> dict[str, float]:
    """Compute consistent DFT reaction barriers (fixes B5: pure RKS MUST subtract E_R(RKS)!)."""
    r_is_bs = float(s2_r_bs) > 0.05
    e_r_bs_ref = min(float(e_r_rks), float(e_r_bs)) if r_is_bs else float(e_r_rks)
    e_r_ap_ref = float(e_r_ap) if (r_is_bs and e_r_ap is not None) else e_r_bs_ref
    return {
        "barrier_rks_dft_kcal": (float(e_ts_rks) - float(e_r_rks)) * HA_TO_KCAL,
        "barrier_bs_dft_kcal": (float(e_ts_bs) - e_r_bs_ref) * HA_TO_KCAL,
        "barrier_ap_dft_kcal": (float(e_ts_ap) - e_r_ap_ref) * HA_TO_KCAL,
    }


def _predict_v3_for_reactions(
    rxns_tasks: list[dict[str, Any]],
    ckpt_path: str,
    schema_path: str,
    source_level: float = 0.0,
    flow_branches: int = 4,
    flow_steps: int = 6,
    noise_std: float = 0.06,
) -> dict[str, dict[str, Any]]:
    """Run blind SpinFlow-TS V3/V3.1 inference on TS and R geometries for all Classic-16 reactions."""
    import torch

    workspace = Path(__file__).resolve().parents[1]
    for p in (workspace / "src", workspace / "remote_ref"):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        from dft_scf_flow.equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema
    except ImportError:
        from equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cargs = ckpt.get("args", {})
    net = JFitEquivariantNet(
        schema_path=schema_path,
        hidden_s=int(cargs.get("hidden_s", 256)),
        n_layers=int(cargs.get("n_layers", 6)),
        use_spin_flow=bool(cargs.get("use_spin_flow", True)),
    ).to(device)
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()

    schema = load_jfit_schema(schema_path)
    sym_to_z = {sym: int(m["Z"]) for sym, m in schema["elements"].items()}

    def _infer_one(syms: list[str], coords: np.ndarray, charge: int) -> dict[str, Any]:
        z_t = torch.tensor([sym_to_z[s] for s in syms], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(coords, dtype=torch.float32, device=device)
        bidx = torch.zeros((len(syms),), dtype=torch.long, device=device)
        chrg = torch.tensor([float(charge)], dtype=torch.float32, device=device)
        spn = torch.tensor([0], dtype=torch.long, device=device)
        qt = torch.tensor([float(-charge)], dtype=torch.float32, device=device)
        qs = torch.tensor([0.0], dtype=torch.float32, device=device)
        has_rp = torch.zeros((1,), dtype=torch.float32, device=device)
        sl_t = torch.tensor([float(source_level)], dtype=torch.float32, device=device)
        with torch.no_grad():
            res = net.sample_spin_branches(
                z_t, pos_t, bidx, chrg, spn, qt, qs,
                pos_r=pos_t, pos_p=pos_t, has_rp=has_rp,
                n_branches=flow_branches, n_steps=flow_steps, noise_std=noise_std, seed=2026,
                source_level=sl_t,
            )
            c_tot = res["c_tot"][0].detach().cpu().numpy().astype(np.float64)
            branches = res["c_spin_branches"][0].detach().cpu().numpy().astype(np.float64)
            prob = float(torch.sigmoid(res["dirad_logits"][0]).detach().cpu())
        return {
            "c_tot": c_tot,
            "c_spin_branches": branches,
            "dirad_prob": prob,
        }

    preds: dict[str, dict[str, Any]] = {}
    for t in rxns_tasks:
        rid = str(t["rxn_id"])
        syms = list(t["symbols"])
        chg = int(t.get("charge", 0))
        preds[rid] = {
            "ts": _infer_one(syms, np.asarray(t["coords_ts"], dtype=np.float64), chg),
            "r": _infer_one(syms, np.asarray(t["coords_r"], dtype=np.float64), chg),
        }
    return preds


def _reconstruct_spinflow_bs_dm0_cpu(
    mol,
    c_tot: np.ndarray,
    c_spin: np.ndarray,
    xc: str,
    df_auxbasis: str,
) -> np.ndarray:
    """Reconstruct idempotent Step-0 BS-UKS density matrix on CPU from SpinFlow-TS (c_tot, c_spin)
    with adaptive spin-Zeeman pre-diagonalization (CPU twin of gpu_reconstruct_rsh_dm0)."""
    import scipy.linalg

    workspace = Path(__file__).resolve().parents[1]
    for p in (workspace / "src", workspace / "remote_ref"):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        from dft_scf_flow.aux_projector import aux_coeffs_to_dm0, build_auxmol
        from dft_scf_flow.sad_cache import ElementSADCache
    except ImportError:
        from aux_projector import aux_coeffs_to_dm0, build_auxmol
        from sad_cache import ElementSADCache

    aux = build_auxmol(mol, auxbasis="def2-universal-jfit")
    sad = ElementSADCache(method="atom")
    dm_sad = sad.get_dm_sad(mol)
    sad_shift = sad.get_sad_basis_shift(mol, "def2-SVP", str(mol.basis), auxbasis="def2-universal-jfit")
    c_tot_use = c_tot + sad_shift if sad_shift.size == c_tot.size else c_tot

    rec = aux_coeffs_to_dm0(
        mol,
        aux,
        c_tot_use,
        c_spin=c_spin,
        xc=xc,
        dm_sad=dm_sad,
        is_uks=True,
        hybrid_k_mode="pure_gga",
        with_df=True,
        df_auxbasis=df_auxbasis,
        grid_level=1,
    )
    fock = rec["fock"]
    s_ao = mol.intor("int1e_ovlp")
    na, nb = mol.nelec
    favg = 0.5 * (fock[0] + fock[1])
    fsp = 0.5 * (fock[0] - fock[1])
    best_dm = rec["dm0"]
    best_s2 = -1.0
    for lam in (1.0, 2.0, 3.0, 5.0):
        _, ca = scipy.linalg.eigh(favg + lam * fsp, s_ao)
        _, cb = scipy.linalg.eigh(favg - lam * fsp, s_ao)
        ov = ca[:, :na].T @ s_ao @ cb[:, :nb]
        s2_c = float(na - np.sum(ov * ov))
        if best_s2 < 0.0 or (s2_c <= 1.35 and s2_c > best_s2):
            best_s2 = s2_c
            best_dm = np.stack([ca[:, :na] @ ca[:, :na].T, cb[:, :nb] @ cb[:, :nb].T], axis=0)
        if 0.55 <= s2_c <= 1.35:
            break
    return best_dm


def _run_spinflow_bs_uks_cpu(
    mol,
    xc: str,
    df_auxbasis: str,
    rks_mo: np.ndarray,
    rks_e: float,
    v3_pred: dict[str, Any] | None,
    dirad_thresh: float = 0.35,
) -> dict[str, Any]:
    """Run BS-UKS initialized directly by SpinFlow-TS V3/V3.1 (with transparent classical fallback logging)."""
    from pyscf import dft
    from bench_apuks_uno_casscf import _compute_spin_avg_fock_cpu, _run_bs_uks

    if v3_pred is None:
        res = _run_bs_uks(mol, xc, df_auxbasis, rks_mo)
        res.update(
            {
                "used_spinflow_init": False,
                "v3_dirad_prob": None,
                "spinflow_bs_hit": False,
                "spinflow_fallback_used": False,
                "spinflow_cycles": 0,
            }
        )
        return res

    prob = float(v3_pred["dirad_prob"])
    branches = np.asarray(v3_pred["c_spin_branches"], dtype=np.float64)
    c_tot = np.asarray(v3_pred["c_tot"], dtype=np.float64)
    norms = np.linalg.norm(branches, axis=1)
    order = np.argsort(norms)[::-1]

    best_e = float(rks_e)
    best_s2 = 0.0
    best_dm: np.ndarray | None = None
    best_conv = False
    sf_cycles = 0
    sf_hit = False

    # Try up to 2 diverse SpinFlow branches directly on DF-UKS (even if prob is borderline, try branch 0!)
    try_indices = [int(order[0])]
    if len(order) > 1:
        b0 = branches[order[0]]
        n0 = max(1e-12, float(norms[order[0]]))
        best_div = int(order[1])
        min_cos = 2.0
        for idx_b in order[1:]:
            if float(norms[idx_b]) > 1e-4:
                cv = abs(float(np.dot(b0, branches[idx_b]))) / (n0 * float(norms[idx_b]))
                if cv < min_cos:
                    min_cos = cv
                    best_div = int(idx_b)
        try_indices.append(best_div)

    if prob >= float(dirad_thresh) or float(norms[order[0]]) > 0.05:
        for b_idx in try_indices:
            if float(norms[b_idx]) <= 1e-5:
                continue
            dm0_sf = _reconstruct_spinflow_bs_dm0_cpu(mol, c_tot, branches[b_idx], xc=xc, df_auxbasis=df_auxbasis)
            mf_u = dft.UKS(mol, xc=xc).density_fit(auxbasis=df_auxbasis)
            mf_u.grids.level = 3
            mf_u.conv_tol = 1e-8
            mf_u.max_cycle = 120
            mf_u.verbose = 0
            e_u = float(mf_u.kernel(dm0_sf))
            sf_cycles += int(mf_u.cycles)
            s2_u = float(mf_u.spin_square()[0]) if mf_u.converged else 0.0
            if mf_u.converged and s2_u > 0.05 and e_u < best_e - 1e-5:
                best_e = e_u
                best_s2 = s2_u
                best_dm = np.asarray(mf_u.make_rdm1(), dtype=np.float64)
                best_conv = True
                sf_hit = True
                break

    if sf_hit and best_dm is not None:
        dm_tot = best_dm[0] + best_dm[1] if best_dm.ndim == 3 else best_dm
        return {
            "e_tot": best_e,
            "s2": best_s2,
            "dm_tot": dm_tot,
            "dm": best_dm,
            "fock_avg": _compute_spin_avg_fock_cpu(mol, best_dm, xc=xc, df_auxbasis=df_auxbasis),
            "converged": best_conv,
            "used_spinflow_init": True,
            "v3_dirad_prob": prob,
            "spinflow_bs_hit": True,
            "spinflow_fallback_used": False,
            "spinflow_cycles": sf_cycles,
        }

    # Classical stability check / fallback (transparently logged so honest hit rate is reported!)
    cls_res = _run_bs_uks(mol, xc, df_auxbasis, rks_mo)
    cls_found_bs = bool(cls_res["converged"] and float(cls_res["s2"]) > 0.05 and float(cls_res["e_tot"]) < rks_e - 1e-5)
    cls_res.update(
        {
            "used_spinflow_init": True,
            "v3_dirad_prob": prob,
            "spinflow_bs_hit": False,
            "spinflow_fallback_used": cls_found_bs,
            "spinflow_cycles": sf_cycles,
        }
    )
    return cls_res


def _optimize_geoms_gpu(
    rxn: ClassicMRReaction,
    opt_basis: str = "def2-SVP",
    xc: str = "hyb_gga_xc_wb97x_d",
    df_auxbasis: str = "def2-universal-jkfit",
    steps: int = 100,
    fmax: float = 0.03,
) -> dict[str, Any]:
    """Refine R (order=0) and TS (order=1, UKS + CF-Guard) via Sella on GPU4PySCF.

    Fixes geometry collapse on cyclobutene_disrot (Cs symmetry enforcement + Step-0 exact GPU Hessian
    + tighter trust radius) and tfe_2p2_dimer (gauche diradical saddle start + Step-0 exact GPU Hessian),
    and certifies TS imaginary modes via analytical GPU Hessian.
    """
    import inspect
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from sella import Sella
    from dft_scf_flow.sella_bridge import BridgedPySCFCalculator, _cleanup_gpu

    class _CsMirrorCalcWrapper(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, inner: BridgedPySCFCalculator, pairs: tuple[tuple[int, int], ...]):
            super().__init__()
            self.inner = inner
            self.pairs = pairs

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, list(properties), system_changes)
            assert atoms is not None
            pos_sym = symmetrize_cs_mirror_x(atoms.get_positions(), self.pairs)
            atoms_sym = atoms.copy()
            atoms_sym.set_positions(pos_sym)
            self.inner.calculate(atoms_sym, properties=properties, system_changes=all_changes)
            self.results["energy"] = float(self.inner.results["energy"])
            if "forces" in self.inner.results:
                self.results["forces"] = symmetrize_cs_mirror_x(self.inner.results["forces"], self.pairs)

    def _compute_gpu_init_hess_ev_a2(calc: BridgedPySCFCalculator, atoms: Atoms) -> np.ndarray | None:
        """Compute exact Step-0 GPU analytical Hessian in eV/A^2 for small molecules (nat <= 20)."""
        if len(atoms) > 20:
            return None
        try:
            import cupy as cp
            from dft_scf_flow.sella_bridge import BOHR_TO_ANG, HA_TO_EV

            _ = atoms.get_forces()
            symbols = list(atoms.get_chemical_symbols())
            coords = np.asarray(atoms.get_positions(), dtype=np.float64)
            mol = calc._build_mol(symbols, coords)
            mf = calc._new_mf(mol)
            dm0_cp = None
            if calc._last_converged_dm is not None:
                dm0_cp = cp.asarray(calc._last_converged_dm, dtype=cp.float64)
            mf.kernel(dm0_cp)
            cp.cuda.Stream.null.synchronize()
            hess_raw = mf.Hessian().kernel()
            cp.cuda.Stream.null.synchronize()
            hess_np = cp.asnumpy(hess_raw) if hasattr(hess_raw, "get") else np.asarray(hess_raw, dtype=np.float64)
            n = mol.natm
            h3n = hess_np.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
            h3n = 0.5 * (h3n + h3n.T) * (HA_TO_EV / (BOHR_TO_ANG ** 2))
            if getattr(mf, "with_df", None) is not None:
                mf.with_df.reset()
            return h3n
        except Exception:
            return None

    def _run_opt(
        coords_in: np.ndarray,
        order: int,
        is_ts: bool,
        enforce_cs: bool = False,
        use_exact_h0: bool = False,
        delta0: float | None = None,
    ) -> dict[str, Any]:
        c_start = symmetrize_cs_mirror_x(coords_in) if enforce_cs else np.asarray(coords_in, dtype=np.float64)
        atoms = Atoms(symbols=rxn.symbols, positions=c_start)
        calc = BridgedPySCFCalculator(
            basis=opt_basis,
            xc=xc,
            df_auxbasis=df_auxbasis,
            charge=rxn.charge,
            spin=0,
            is_uks=bool(is_ts),
            mode="g_ext_diis",
            conv_tol=1e-8,
            conv_tol_grad=1e-5,
            grid_level=3,
            max_cycle=100,
            hessian_natoms_cutoff=25 if is_ts else 0,
            max_evals=220,
            enable_cf_guard=bool(is_ts),
            enable_rks_gap_cf_trigger=bool(is_ts),
        )
        atoms.calc = _CsMirrorCalcWrapper(calc, CYCLOBUTENE_CS_MIRROR_PAIRS) if enforce_cs else calc

        sella_kw: dict[str, Any] = {
            "order": order,
            "internal": False,
            "trajectory": None,
            "logfile": None,
        }
        sig = inspect.signature(Sella.__init__)
        if delta0 is not None and "delta0" in sig.parameters:
            sella_kw["delta0"] = float(delta0)
        if use_exact_h0:
            h0 = _compute_gpu_init_hess_ev_a2(calc, atoms)
            if h0 is not None:
                if "hessian_function" in sig.parameters:
                    sella_kw["hessian_function"] = lambda _a, _h=h0: _h.copy()
                elif "H0" in sig.parameters:
                    sella_kw["H0"] = h0

        opt = Sella(atoms, **sella_kw)
        calc.attach_to_sella(opt)
        conv = False
        fmax_out = None
        try:
            conv = bool(opt.run(fmax=float(fmax), steps=int(steps)))
            forces = atoms.get_forces()
            fmax_out = float(np.max(np.linalg.norm(forces, axis=1)))
            if fmax_out > float(fmax) * 1.5:
                conv = False
        except Exception:
            conv = False

        coords_out = np.asarray(atoms.get_positions(), dtype=np.float64)
        if enforce_cs:
            coords_out = symmetrize_cs_mirror_x(coords_out)
            atoms.set_positions(coords_out)

        cert: dict[str, Any] = {}
        if is_ts and len(atoms) <= 25:
            try:
                cert = calc.certify_saddle_hessian(atoms)
            except Exception as exc:
                cert = {"cert_error": f"{type(exc).__name__}: {exc}"}

        stats = calc.summary_stats()
        _cleanup_gpu()
        return {
            "coords": coords_out,
            "conv": conv,
            "steps": int(getattr(opt, "nsteps", 0)),
            "s2": stats.get("last_s2"),
            "fmax": fmax_out,
            "n_imag": cert.get("n_imag"),
            "imag_freqs_cm1": cert.get("imag_freqs_cm1"),
            "lowest_6_freqs_cm1": cert.get("lowest_6_freqs_cm1"),
        }

    r_res = _run_opt(rxn.coords_r_init, order=0, is_ts=False)
    is_cb = rxn.rxn_id == "cyclobutene_disrot"
    tight_saddle = rxn.rxn_id in ("cyclobutene_disrot", "tfe_2p2_dimer", "barbaralane_cope", "pxylylene_twist")
    ts_res = _run_opt(
        rxn.coords_ts_init,
        order=1,
        is_ts=True,
        enforce_cs=is_cb,
        use_exact_h0=tight_saddle,
        delta0=0.035 if is_cb else (0.045 if tight_saddle else None),
    )
    geom_valid, geom_note = validate_classic16_ts_geometry(
        rxn.rxn_id, ts_res["coords"], n_imag=ts_res.get("n_imag")
    )
    return {
        "coords_r": r_res["coords"],
        "coords_ts": ts_res["coords"],
        "r_opt_conv": r_res["conv"],
        "r_opt_steps": r_res["steps"],
        "ts_opt_conv": ts_res["conv"],
        "ts_opt_steps": ts_res["steps"],
        "ts_opt_s2": ts_res["s2"],
        "ts_opt_fmax": ts_res["fmax"],
        "ts_n_imag": ts_res.get("n_imag"),
        "ts_imag_freqs_cm1": ts_res.get("imag_freqs_cm1"),
        "ts_lowest_6_freqs_cm1": ts_res.get("lowest_6_freqs_cm1"),
        "ts_geom_valid": geom_valid,
        "ts_geom_note": geom_note,
    }


def _init_worker(cfg: dict[str, Any]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(cfg["omp_threads"])
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYSCF_MAX_MEMORY"] = "12000"
    global _CFG
    _CFG = cfg


def _eval_one_classic16(task: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_apuks_uno_casscf import (
        _run_bs_uks,
        _run_casscf_nevpt2,
        _run_df_rks,
        _run_hs_triplet_uks,
        compute_uno_orbitals,
        yamaguchi_ap_energy,
    )

    t0 = time.perf_counter()
    basis = str(_CFG["basis"])
    xc = str(_CFG["xc"])
    df_aux = str(_CFG["df_auxbasis"])
    symbols = task["symbols"]
    charge = int(task["charge"])
    target_ncas = int(task["target_ncas"])
    coords_r = np.asarray(task["coords_r"], dtype=np.float64)
    coords_ts = np.asarray(task["coords_ts"], dtype=np.float64)

    r_rks = _run_df_rks(symbols, coords_r, basis, xc, df_aux, charge=charge)
    ts_rks = _run_df_rks(symbols, coords_ts, basis, xc, df_aux, charge=charge)
    v3_dirad_thresh = float(_CFG.get("v3_dirad_thresh", 0.35))
    ts_bs = _run_spinflow_bs_uks_cpu(
        ts_rks["mol"], xc, df_aux, ts_rks["mo_coeff"], ts_rks["e_tot"],
        v3_pred=task.get("v3_pred_ts"), dirad_thresh=v3_dirad_thresh,
    )
    ts_hs = _run_hs_triplet_uks(symbols, coords_ts, basis, xc, df_aux, charge=charge)
    e_ts_ap, ap_w = yamaguchi_ap_energy(ts_bs["e_tot"], ts_bs["s2"], ts_hs["e_tot"], ts_hs["s2"])

    # Also check R BS-UKS (needed for TME orthogonal diradical ground state!)
    r_bs = _run_spinflow_bs_uks_cpu(
        r_rks["mol"], xc, df_aux, r_rks["mo_coeff"], r_rks["e_tot"],
        v3_pred=task.get("v3_pred_r"), dirad_thresh=v3_dirad_thresh,
    )
    e_r_ap: float | None = None
    if float(r_bs["s2"]) > 0.05:
        r_hs = _run_hs_triplet_uks(symbols, coords_r, basis, xc, df_aux, charge=charge)
        e_r_ap, _ = yamaguchi_ap_energy(r_bs["e_tot"], r_bs["s2"], r_hs["e_tot"], r_hs["s2"])

    # Lock identical (nelecas, ncas) across TS and R using Semi-Canonical BS-UNO (B6 fix!)
    uno_rks_ts = compute_uno_orbitals(
        ts_rks["dm"], ts_rks["s_ao"], min_ncas=target_ncas, max_ncas=8, fock_avg=ts_rks.get("fock_avg")
    )
    uno_bs_ts = compute_uno_orbitals(
        ts_bs["dm_tot"], ts_rks["s_ao"], min_ncas=target_ncas, max_ncas=8, fock_avg=ts_bs.get("fock_avg")
    )
    ncas = int(uno_bs_ts["ncas"])
    nelecas = int(uno_bs_ts["nelecas"])

    # For R and TS: use Semi-Canonical BS-UNO when broken-symmetry character exists (s2 > 0.05);
    # when s2 <= 0.05 (closed-shell concerted TS like Cope), D_tot is degenerate (occ=2.0/0.0)
    # so semi-canonicalized UNO reduces identically to canonical frontier RKS MOs!
    uno_r = compute_uno_orbitals(
        r_bs["dm_tot"], r_rks["s_ao"], min_ncas=ncas, max_ncas=ncas, fock_avg=r_bs.get("fock_avg")
    )
    r_mo_for_cas = uno_r["mo_uno"] if float(r_bs["s2"]) > 0.05 else r_rks["mo_coeff"]

    mc_ts_rks = _run_casscf_nevpt2(ts_rks["mol"], ts_rks["mo_coeff"], ncas, nelecas, df_aux, max_cycle_macro=80)
    if float(ts_bs["s2"]) > 0.05:
        mc_ts_uno = _run_casscf_nevpt2(ts_rks["mol"], uno_bs_ts["mo_uno"], ncas, nelecas, df_aux, max_cycle_macro=80)
    else:
        mc_ts_uno = dict(mc_ts_rks)
    mc_r = _run_casscf_nevpt2(r_rks["mol"], r_mo_for_cas, ncas, nelecas, df_aux, max_cycle_macro=80)

    # B5 fix: pure closed-shell RKS barrier subtracts E_R(RKS), NEVER E_R(BS-UKS)!
    bars = compute_classic16_dft_barriers(
        e_r_rks=float(r_rks["e_tot"]),
        e_r_bs=float(r_bs["e_tot"]),
        s2_r_bs=float(r_bs["s2"]),
        e_ts_rks=float(ts_rks["e_tot"]),
        e_ts_bs=float(ts_bs["e_tot"]),
        e_ts_ap=float(e_ts_ap),
        e_r_ap=e_r_ap,
    )
    bar_rks = bars["barrier_rks_dft_kcal"]
    bar_bs = bars["barrier_bs_dft_kcal"]
    bar_ap = bars["barrier_ap_dft_kcal"]

    bar_nevpt2_uno = None
    bar_nevpt2_rks = None
    rks_cas_root_err = None
    rks_nevpt2_err = None
    if mc_ts_uno["e_nevpt2"] is not None and mc_r["e_nevpt2"] is not None:
        bar_nevpt2_uno = (float(mc_ts_uno["e_nevpt2"]) - float(mc_r["e_nevpt2"])) * HA_TO_KCAL
    if mc_ts_rks["e_nevpt2"] is not None and mc_r["e_nevpt2"] is not None:
        bar_nevpt2_rks = (float(mc_ts_rks["e_nevpt2"]) - float(mc_r["e_nevpt2"])) * HA_TO_KCAL
    if mc_ts_rks["e_casscf"] is not None and mc_ts_uno["e_casscf"] is not None:
        rks_cas_root_err = (float(mc_ts_rks["e_casscf"]) - float(mc_ts_uno["e_casscf"])) * HA_TO_KCAL
    if bar_nevpt2_rks is not None and bar_nevpt2_uno is not None:
        rks_nevpt2_err = float(bar_nevpt2_rks - bar_nevpt2_uno)

    return {
        "rxn_id": task["rxn_id"],
        "family": task["family"],
        "description": task["description"],
        "natoms": len(symbols),
        "basis": basis,
        "xc": xc,
        "target_ncas": target_ncas,
        "ncas": ncas,
        "nelecas": nelecas,
        "r_opt_conv": task.get("r_opt_conv"),
        "ts_opt_conv": task.get("ts_opt_conv"),
        "ts_n_imag": task.get("ts_n_imag"),
        "ts_geom_valid": task.get("ts_geom_valid"),
        "ts_geom_note": task.get("ts_geom_note"),
        "used_spinflow_init": bool(ts_bs.get("used_spinflow_init", False)),
        "v3_dirad_prob_ts": ts_bs.get("v3_dirad_prob"),
        "v3_dirad_prob_r": r_bs.get("v3_dirad_prob"),
        "spinflow_ts_bs_hit": bool(ts_bs.get("spinflow_bs_hit", False)),
        "spinflow_ts_fallback_used": bool(ts_bs.get("spinflow_fallback_used", False)),
        "spinflow_ts_cycles": int(ts_bs.get("spinflow_cycles", 0)),
        "uno_semi_canonicalized": bool(uno_bs_ts.get("semi_canonicalized", False)),
        "e_r_rks": float(r_rks["e_tot"]),
        "e_r_bs": float(r_bs["e_tot"]),
        "e_r_ap": e_r_ap,
        "s2_r_bs": float(r_bs["s2"]),
        "e_ts_rks": float(ts_rks["e_tot"]),
        "e_ts_bs": float(ts_bs["e_tot"]),
        "s2_ts_bs": float(ts_bs["s2"]),
        "e_ts_hs": float(ts_hs["e_tot"]),
        "s2_ts_hs": float(ts_hs["s2"]),
        "e_ts_ap": float(e_ts_ap),
        "ap_weight": float(ap_w),
        "n_frac_rks": int(uno_rks_ts["n_frac"]),
        "n_frac_bs": int(uno_bs_ts["n_frac"]),
        "frac_occs_bs": uno_bs_ts["frac_occs"],
        "casscf_uno": mc_ts_uno,
        "casscf_rks": mc_ts_rks,
        "casscf_r": mc_r,
        "barrier_rks_dft_kcal": float(bar_rks),
        "barrier_bs_dft_kcal": float(bar_bs),
        "barrier_ap_dft_kcal": float(bar_ap),
        "barrier_uno_nevpt2_kcal": bar_nevpt2_uno,
        "barrier_rks_nevpt2_kcal": bar_nevpt2_rks,
        "rks_vs_uno_casscf_root_err_kcal": rks_cas_root_err,
        "rks_vs_uno_nevpt2_barrier_err_kcal": rks_nevpt2_err,
        "err_rks_dft_vs_nevpt2_kcal": None if bar_nevpt2_uno is None else float(bar_rks - bar_nevpt2_uno),
        "err_bs_dft_vs_nevpt2_kcal": None if bar_nevpt2_uno is None else float(bar_bs - bar_nevpt2_uno),
        "err_ap_dft_vs_nevpt2_kcal": None if bar_nevpt2_uno is None else float(bar_ap - bar_nevpt2_uno),
        "wall_s": float(time.perf_counter() - t0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sprint 3.2: 16 Classic (4,4)-(8,8) Multireference TS Benchmark")
    ap.add_argument("--basis", default="def2-TZVP")
    ap.add_argument("--opt-basis", default="def2-SVP")
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    ap.add_argument("--df-auxbasis", default="def2-universal-jkfit")
    ap.add_argument("--out", default="/content/work1/out/wave3a_classic16_mr_tzvp.jsonl")
    ap.add_argument("--geom-cache", default="/content/work1/out/wave3a_classic16_opt_geoms.json")
    ap.add_argument("--skip-opt", action="store_true", help="Skip Stage A GPU Sella refinement (use cached/init geoms)")
    ap.add_argument("--reopt-rxns", default="", help="Comma-separated rxn_ids to force Stage A re-optimization even if cached")
    ap.add_argument("--v3-ckpt", default=None, help="Optional SpinFlow-TS V3/V3.1 checkpoint .pt for Step-0 BS-UKS initialization")
    ap.add_argument("--v3-schema", default=None, help="Element schema JSON matching --v3-ckpt (e.g. jfit_element_schema_v3.json)")
    ap.add_argument("--v3-dirad-thresh", type=float, default=0.35)
    ap.add_argument("--v3-source-level", type=float, default=0.0, help="V3.1 1-bit level conditioning (0=wB97X-D/SVP, 1=wB97M-V/TZVPD)")
    ap.add_argument("--rxns", default="", help="Optional comma-separated subset of rxn_ids")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=3)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    rxns = build_classic16_reactions()
    if args.rxns.strip():
        wanted = {x.strip() for x in args.rxns.split(",") if x.strip()}
        rxns = [r for r in rxns if r.rxn_id in wanted]
    reopt_set = {x.strip() for x in args.reopt_rxns.split(",") if x.strip()}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    geom_cache_path = Path(args.geom_cache)
    geom_cache: dict[str, Any] = {}
    if geom_cache_path.exists():
        geom_cache = json.loads(geom_cache_path.read_text(encoding="utf-8"))

    done_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            rows.append(r)
            done_ids.add(str(r["rxn_id"]))
    elif not args.resume and out_path.exists():
        out_path.unlink()

    # Stage A: Refine geometries on GPU (cached per rxn_id)
    tasks: list[dict[str, Any]] = []
    for r in rxns:
        if r.rxn_id in done_ids:
            continue
        if r.rxn_id in geom_cache and r.rxn_id not in reopt_set:
            g = geom_cache[r.rxn_id]
        elif args.skip_opt:
            g = {
                "coords_r": r.coords_r_init.tolist(),
                "coords_ts": r.coords_ts_init.tolist(),
                "r_opt_conv": None,
                "ts_opt_conv": None,
            }
        else:
            print(f"[Stage A GPU opt] {r.rxn_id} ({r.family}, nat={len(r.symbols)})...", flush=True)
            res = _optimize_geoms_gpu(r, opt_basis=args.opt_basis, xc=args.xc, df_auxbasis=args.df_auxbasis)
            g = {
                "coords_r": np.round(res["coords_r"], 6).tolist(),
                "coords_ts": np.round(res["coords_ts"], 6).tolist(),
                "r_opt_conv": res["r_opt_conv"],
                "r_opt_steps": res["r_opt_steps"],
                "ts_opt_conv": res["ts_opt_conv"],
                "ts_opt_steps": res["ts_opt_steps"],
                "ts_opt_s2": res["ts_opt_s2"],
                "ts_opt_fmax": res.get("ts_opt_fmax"),
                "ts_n_imag": res.get("ts_n_imag"),
                "ts_imag_freqs_cm1": res.get("ts_imag_freqs_cm1"),
                "ts_lowest_6_freqs_cm1": res.get("ts_lowest_6_freqs_cm1"),
                "ts_geom_valid": res.get("ts_geom_valid"),
                "ts_geom_note": res.get("ts_geom_note"),
            }
            geom_cache[r.rxn_id] = g
            geom_cache_path.parent.mkdir(parents=True, exist_ok=True)
            geom_cache_path.write_text(json.dumps(geom_cache, indent=2), encoding="utf-8")
            print(
                f"  opt done: R_conv={g['r_opt_conv']}({g['r_opt_steps']}) "
                f"TS_conv={g['ts_opt_conv']}({g['ts_opt_steps']}) s2={g['ts_opt_s2']} "
                f"n_imag={g['ts_n_imag']} valid={g['ts_geom_valid']} ({g['ts_geom_note']})",
                flush=True,
            )

        tasks.append(
            {
                "rxn_id": r.rxn_id,
                "family": r.family,
                "description": r.description,
                "symbols": r.symbols,
                "charge": r.charge,
                "target_ncas": r.target_ncas,
                "coords_r": g["coords_r"],
                "coords_ts": g["coords_ts"],
                "r_opt_conv": g.get("r_opt_conv"),
                "ts_opt_conv": g.get("ts_opt_conv"),
                "ts_n_imag": g.get("ts_n_imag"),
                "ts_geom_valid": g.get("ts_geom_valid"),
                "ts_geom_note": g.get("ts_geom_note"),
            }
        )

    # Optional Stage A.5: Run blind SpinFlow-TS V3/V3.1 inference once on GPU before Stage B CPU workers!
    if tasks and args.v3_ckpt:
        schema_use = args.v3_schema or str(Path(__file__).resolve().parents[1] / "remote_ref" / "jfit_element_schema_v3.json")
        print(f"[Stage A.5 SpinFlow-TS init] ckpt={args.v3_ckpt} schema={schema_use} level={args.v3_source_level}", flush=True)
        v3_preds = _predict_v3_for_reactions(
            tasks, ckpt_path=args.v3_ckpt, schema_path=schema_use, source_level=args.v3_source_level
        )
        for t in tasks:
            vp = v3_preds[t["rxn_id"]]
            t["v3_pred_ts"] = vp["ts"]
            t["v3_pred_r"] = vp["r"]
            print(
                f"  [V3] {t['rxn_id']:<20s} ts_prob={vp['ts']['dirad_prob']:.3f} r_prob={vp['r']['dirad_prob']:.3f}",
                flush=True,
            )

    # Sort fastest reactions first (smaller active space & fewer atoms) and flush unordered!
    tasks.sort(key=lambda t: (int(t["target_ncas"]), len(t["symbols"])))
    print(
        f"[wave3a_classic16] basis={args.basis} target={len(rxns)} done={len(done_ids)} pending={len(tasks)} v3={bool(args.v3_ckpt)}",
        flush=True,
    )
    if tasks:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            args.workers,
            initializer=_init_worker,
            initargs=({
                "basis": args.basis,
                "xc": args.xc,
                "df_auxbasis": args.df_auxbasis,
                "omp_threads": args.omp_threads,
                "v3_dirad_thresh": args.v3_dirad_thresh,
            },),
        ) as pool:
            for row in pool.imap_unordered(_eval_one_classic16, tasks):
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                rows.append(row)
                cu = row["casscf_uno"]
                cr = row["casscf_rks"]
                print(
                    f"{row['rxn_id']:<20s} cas=({row['nelecas']},{row['ncas']}) s2_ts={row['s2_ts_bs']:.3f} "
                    f"UNO_conv={int(cu['converged'])}({cu['macro_steps']}m) RKS_conv={int(cr['converged'])}({cr['macro_steps']}m) "
                    f"root_err={row['rks_vs_uno_casscf_root_err_kcal']} bar(RKS/BS/AP/NEVPT2)="
                    f"{row['barrier_rks_dft_kcal']:.1f}/{row['barrier_bs_dft_kcal']:.1f}/"
                    f"{row['barrier_ap_dft_kcal']:.1f}/{row['barrier_uno_nevpt2_kcal']}",
                    flush=True,
                )

    if rows:
        uno_ok = sum(1 for r in rows if r["casscf_uno"]["converged"])
        rks_wrong_root = sum(
            1
            for r in rows
            if (not r["casscf_rks"]["converged"])
            or (
                r.get("rks_vs_uno_casscf_root_err_kcal") is not None
                and float(r["rks_vs_uno_casscf_root_err_kcal"]) > 8.0
            )
        )
        uno_higher_root = sum(
            1
            for r in rows
            if r.get("rks_vs_uno_casscf_root_err_kcal") is not None
            and float(r["rks_vs_uno_casscf_root_err_kcal"]) < -1.0
        )
        sf_used = [r for r in rows if r.get("used_spinflow_init")]
        sf_open = [r for r in sf_used if float(r.get("s2_ts_bs", 0.0)) > 0.05]
        sf_hits = sum(1 for r in sf_open if r.get("spinflow_ts_bs_hit"))
        print(
            f"\nWAVE3A_CLASSIC16 SUMMARY ({len(rows)}): UNO_CASSCF_conv={uno_ok}/{len(rows)} | "
            f"RKS_fail_or_higher_root(>+8kcal)={rks_wrong_root}/{len(rows)} ({100*rks_wrong_root/len(rows):.1f}%) | "
            f"UNO_higher_root(<-1kcal)={uno_higher_root}/{len(rows)} | "
            f"SpinFlow_BS_hits={sf_hits}/{len(sf_open)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
