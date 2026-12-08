#!/usr/bin/env python3
"""Sculpted Side-On 3D Headless PyMOL Studio Raytracer for Real PySCF .cube Spin Densities.

Upgrades:
  - Camera geometrically locked SIDE-ON to the .CH2 2p orbital axis on MR_573405_1
    so the classic 3D figure-8/hourglass nodal pinch of the real DFT 2p radical is unmistakable.
  - Camera geometrically locked FACE-ON (tilted 18 deg for 3D depth) to the phenyl ring of
    aniBB_023_5264 so all six aromatic bonds and the N...SiCl2 cleavage axis are completely clear.
  - Single sculpted 3D translucent isosurface (NO concentric double-shell ring artifacts!)
    paired with a whisper-thin matching 3D contour wireframe (`isomesh`, `mesh_width=0.28`)
    and directional studio specular rim lighting + hemisphere AO so the true 3D volumetric
    curvature of the real PySCF `.cube` grid reads instantaneously at any zoom level.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

WS = Path(__file__).resolve().parents[1]
ASSET_DIR = WS / "results" / "paper" / "pymol_assets"
XYZ_PATH = ASSET_DIR / "mr573405_ts.xyz"
CUBE_PATH = ASSET_DIR / "mr573405_spin.cube"
OUT_PNG = ASSET_DIR / "pymol_mr573405_ts.png"
PYMOL_BIN = Path(os.environ.get("PYMOL_BIN", shutil.which("pymol") or "pymol"))


STUDIO_HEADER_PML = """
bg_color white
set ray_opaque_background, off
set ray_trace_mode, 0
set antialias, 2
set ray_shadows, on
set ray_shadow_decay_factor, 0.25
set ray_shadow_decay_range, 2.8
set ambient_occlusion_mode, 2
set ambient_occlusion_scale, 22.0
set ambient_occlusion_smooth, 10
set depth_cue, 0
set orthoscopic, off
set field_of_view, 26

# Sculpted 3-point studio lighting (strong key + subtle rim for unmistakable 3D surface curvature)
set light_count, 3
set light,  [-0.50, -0.45, -0.74]
set light2, [ 0.72,  0.30, -0.62]
set light3, [ 0.05, -0.82,  0.55]
set ambient, 0.34
set direct,  0.58
set reflect, 0.44
set specular, 0.26
set spec_reflect, 0.30
set shininess, 32
set spec_power, 38
set two_sided_lighting, on
set transparency_mode, 2
set surface_quality, 4
set surface_smooth_edges, on
set mesh_quality, 2
set mesh_width, 0.20
set mesh_lighting, on

# Strictly muted NMI editorial palette
set_color col_c,        [0.278, 0.333, 0.412]
set_color col_h,        [0.925, 0.941, 0.961]
set_color col_n,        [0.220, 0.435, 0.620]
set_color col_o,        [0.730, 0.275, 0.220]
set_color col_si,       [0.765, 0.655, 0.520]
set_color col_cl,       [0.370, 0.560, 0.465]
set_color col_cu,       [0.715, 0.420, 0.215]
set_color col_stick,    [0.790, 0.825, 0.870]
set_color col_dash,     [0.320, 0.380, 0.455]
set_color col_pos,      [0.106, 0.369, 0.478]
set_color col_neg,      [0.769, 0.271, 0.212]
set_color col_pos_mesh, [0.065, 0.245, 0.335]
set_color col_neg_mesh, [0.560, 0.165, 0.125]
"""


def load_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    syms, coords = [], []
    for ln in lines[2 : 2 + n]:
        parts = ln.split()
        syms.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return syms, np.array(coords, dtype=float)


def _make_view(R_cam: np.ndarray, orig: np.ndarray, cam_dist: float = 18.0) -> list[float]:
    M = R_cam.T
    return [
        float(M[0, 0]), float(M[0, 1]), float(M[0, 2]),
        float(M[1, 0]), float(M[1, 1]), float(M[1, 2]),
        float(M[2, 0]), float(M[2, 1]), float(M[2, 2]),
        0.0, 0.0, -float(cam_dist),
        float(orig[0]), float(orig[1]), float(orig[2]),
        float(cam_dist - 12.0), float(cam_dist + 12.0), 26.0,
    ]


def _run_pymol_and_crop(pml: str, raw_png: Path, out_png: Path, pad: int = 26) -> Path:
    with tempfile.NamedTemporaryFile("w", suffix=".pml", delete=False) as tf:
        tf.write(pml)
        pml_path = Path(tf.name)
    try:
        res = subprocess.run([str(PYMOL_BIN), "-cq", str(pml_path)], capture_output=True, text=True, check=True)
        if res.stderr.strip():
            print("[PyMOL stderr]", res.stderr.strip()[:400])
    finally:
        pml_path.unlink(missing_ok=True)
    im = Image.open(raw_png).convert("RGBA")
    arr = np.asarray(im)
    ys, xs = np.where(arr[:, :, 3] > 6)
    cropped = im.crop((
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(im.width, int(xs.max()) + pad),
        min(im.height, int(ys.max()) + pad),
    ))
    cropped.save(out_png, dpi=(300, 300))
    raw_png.unlink(missing_ok=True)
    print(f"RENDERED_OK: {out_png.name} ({cropped.width}x{cropped.height}, {out_png.stat().st_size} B)")
    return out_png


def compute_mr573405_sideon_view(xyz: np.ndarray) -> list[float]:
    """Place 5C (.CH2) left, 7N (=N.) right, and align 5C's 2p orbital axis vertically (+Y) so its 3D figure-8 hourglass waist is viewed cleanly side-on!"""
    center = xyz.mean(axis=0)
    # 5C (idx 5) -> 7N (idx 7) horizontal axis (+X)
    ex = xyz[7] - xyz[5]
    ex = ex / np.linalg.norm(ex)
    # Exact 2p orbital normal of .CH2 (idx 5, bonded to H idx 16, 17 and C idx 2)
    d5 = np.linalg.norm(xyz - xyz[5], axis=1)
    nbrs = [i for i in np.argsort(d5) if 0 < d5[i] < 1.65]
    p_axis = np.cross(xyz[nbrs[0]] - xyz[5], xyz[nbrs[1]] - xyz[5])
    p_axis = p_axis / np.linalg.norm(p_axis)
    # Orient +Y along p_axis orthogonalized to ex
    ey = p_axis - np.dot(p_axis, ex) * ex
    ey = ey / np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    # Slight 16 deg pitch so epoxide ring (6O) & breaking O...N bond have clean 3D depth separation
    cp, sp = np.cos(np.deg2rad(16.0)), np.sin(np.deg2rad(16.0))
    R_tilt = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    R_cam = R_tilt @ np.vstack([ex, ey, ez])
    proj = (xyz - center) @ R_cam.T
    mid = np.array([0.5 * (proj[:, 0].min() + proj[:, 0].max()), 0.5 * (proj[:, 1].min() + proj[:, 1].max()), 0.0])
    orig = center + mid @ R_cam
    return _make_view(R_cam, orig, cam_dist=16.5)


def render_mr573405(with_spin: bool = True, width: int = 2400, height: int = 1800) -> Path:
    _, xyz = load_xyz(XYZ_PATH)
    view_str = ", ".join(f"{v:.6f}" for v in compute_mr573405_sideon_view(xyz))
    out_final = OUT_PNG if with_spin else (ASSET_DIR / "pymol_mr573405_geom_only.png")
    raw_tmp = out_final.with_name(out_final.stem + "_raw.png")

    spin_block = ""
    if with_spin:
        spin_block = f"""
load {CUBE_PATH.as_posix()}, spin_map
# Single sculpted 3D surface + whisper-thin matching 3D volumetric wireframe (real .cube!)
isosurface iso_pos, spin_map,  0.0150
isosurface iso_neg, spin_map, -0.0150
isomesh    msh_pos, spin_map,  0.0150
isomesh    msh_neg, spin_map, -0.0150
color col_pos, iso_pos
color col_neg, iso_neg
color col_pos_mesh, msh_pos
color col_neg_mesh, msh_neg
set transparency, 0.34, iso_pos
set transparency, 0.34, iso_neg
"""

    pml = f"""
reinitialize
load {XYZ_PATH.as_posix()}, ts
{STUDIO_HEADER_PML}
unbond id 7, id 8
unbond id 5, id 8
bond id 1, id 3, 1
bond id 1, id 7, 1
bond id 3, id 7, 1
bond id 3, id 6, 1
bond id 5, id 8, 2

hide everything, ts
show sticks, ts
show spheres, ts
set stick_radius, 0.110
set stick_ball, on
set stick_ball_ratio, 1.0
set stick_h_scale, 0.75
set valence, on
set valence_mode, 1
set valence_size, 0.082
set sphere_scale, 0.235, ts
set sphere_scale, 0.150, ts and elem H
set sphere_quality, 4
set stick_quality, 28
color col_c, ts and elem C
color col_h, ts and elem H
color col_n, ts and elem N
color col_o, ts and elem O
set stick_color, col_stick, ts

distance brk_bond, ts and id 7, ts and id 8
hide labels, brk_bond
set dash_color, col_dash, brk_bond
set dash_radius, 0.048, brk_bond
set dash_gap, 0.22, brk_bond
set dash_length, 0.20, brk_bond
set dash_round_ends, on, brk_bond
{spin_block}
set_view ({view_str})
zoom ts, buffer={'1.55' if with_spin else '1.15'}, complete=1
ray {width}, {height}
png {raw_tmp.as_posix()}, dpi=300
quit
"""
    return _run_pymol_and_crop(pml, raw_tmp, out_final, pad=26)


def render_anibb_5264(width: int = 2200, height: int = 1650) -> Path:
    """Orient ANI1xBB #5264 cleanly separating EtNH. (left) and Ph-SiCl2. (right) with unobstructed phenyl ring & N...Si gap."""
    xyz_path = ASSET_DIR / "aniBB_023_5264.xyz"
    cube_path = ASSET_DIR / "aniBB_023_5264_spin.cube"
    out_final = ASSET_DIR / "pymol_anibb_023_5264_spin.png"
    raw_tmp = out_final.with_name(out_final.stem + "_raw.png")

    syms, xyz = load_xyz(xyz_path)
    n_idx = next(i for i, s in enumerate(syms) if s == "N")
    si_idx = next(i for i, s in enumerate(syms) if s == "Si")

    # Separate the two radical fragments horizontally along N(9) -> Si(10), and orient phenyl ring C1..C6 UP (+Y)
    ex = xyz[si_idx] - xyz[n_idx]
    ex = ex / np.linalg.norm(ex)
    v_ph = xyz[:6].mean(axis=0) - xyz[si_idx]
    ey = v_ph - np.dot(v_ph, ex) * ex
    ey = ey / np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    # Yaw +26 deg so the hexagonal phenyl ring and both Cl atoms open cleanly without overlapping EtNH.
    cy, sy = np.cos(np.deg2rad(26.0)), np.sin(np.deg2rad(26.0))
    R_cam = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]) @ np.vstack([ex, ey, ez])
    orig = xyz.mean(axis=0)
    view_str = ", ".join(f"{v:.6f}" for v in _make_view(R_cam, orig, cam_dist=20.0))

    pml = f"""
reinitialize
load {xyz_path.as_posix()}, mol_obj
load {cube_path.as_posix()}, spin_map
{STUDIO_HEADER_PML}
# Explicit aromatic phenyl double bonds for crisp chemical readability
bond id 1, id 2, 2
bond id 3, id 5, 2
bond id 4, id 6, 2
hide everything, mol_obj
show sticks, mol_obj
show spheres, mol_obj
set stick_radius, 0.105
set stick_ball, on
set stick_ball_ratio, 1.0
set stick_h_scale, 0.75
set valence, on
set valence_mode, 1
set valence_size, 0.075
set sphere_scale, 0.225, mol_obj
set sphere_scale, 0.145, mol_obj and elem H
set sphere_scale, 0.290, mol_obj and elem Si
set sphere_scale, 0.265, mol_obj and elem Cl
set sphere_quality, 4
set stick_quality, 28
color col_c,  mol_obj and elem C
color col_h,  mol_obj and elem H
color col_n,  mol_obj and elem N
color col_si, mol_obj and elem Si
color col_cl, mol_obj and elem Cl
set stick_color, col_stick, mol_obj

distance rad_brk, mol_obj and id {n_idx+1}, mol_obj and id {si_idx+1}
hide labels, rad_brk
set dash_color, col_dash, rad_brk
set dash_radius, 0.044, rad_brk
set dash_gap, 0.24, rad_brk
set dash_length, 0.20, rad_brk
set dash_round_ends, on, rad_brk

# Single sculpted 3D surface + whisper-thin 3D contour wireframe
isosurface iso_pos, spin_map,  0.0120
isosurface iso_neg, spin_map, -0.0120
isomesh    msh_pos, spin_map,  0.0120
isomesh    msh_neg, spin_map, -0.0120
color col_pos, iso_pos
color col_neg, iso_neg
color col_pos_mesh, msh_pos
color col_neg_mesh, msh_neg
set transparency, 0.34, iso_pos
set transparency, 0.34, iso_neg

set_view ({view_str})
zoom mol_obj, buffer=1.35, complete=1
ray {width}, {height}
png {raw_tmp.as_posix()}, dpi=300
quit
"""
    return _run_pymol_and_crop(pml, raw_tmp, out_final, pad=22)


def render_hc1_active_site(width: int = 2200, height: int = 1800) -> Path:
    """Render Hemocyanin Cu2O2(His)6 TS1 with sculpted 3D volumetric O2 pi* mesh+surface."""
    xyz_path = ASSET_DIR / "Hc_1_BS_TS1.xyz"
    cube_path = ASSET_DIR / "Hc_1_BS_TS1_spin.cube"
    out_final = ASSET_DIR / "pymol_hc1_cu2_spin.png"
    raw_tmp = out_final.with_name(out_final.stem + "_raw.png")

    _, xyz = load_xyz(xyz_path)
    r_cu1, r_cu2 = xyz[48], xyz[49]
    r_o_mid = 0.5 * (xyz[50] + xyz[51])
    r_cu_mid = 0.5 * (r_cu1 + r_cu2)
    ex = (r_cu2 - r_cu1) / np.linalg.norm(r_cu2 - r_cu1)
    v_up = r_o_mid - r_cu_mid
    ey = v_up - np.dot(v_up, ex) * ex
    ey = ey / np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    ct, st = np.cos(np.deg2rad(16.0)), np.sin(np.deg2rad(16.0))
    R_cam = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]]) @ np.vstack([ex, ey, ez])
    orig = 0.65 * r_cu_mid + 0.35 * r_o_mid
    view_str = ", ".join(f"{v:.6f}" for v in _make_view(R_cam, orig, cam_dist=22.0))

    pml = f"""
reinitialize
load {xyz_path.as_posix()}, hc1
load {cube_path.as_posix()}, spin_map
{STUDIO_HEADER_PML}
bond id 51, id 52, 2
bond id 49, id 44, 1
bond id 49, id 28, 1
bond id 49, id 36, 1
bond id 50, id 20, 1
bond id 50, id 4, 1
bond id 50, id 12, 1

hide everything, hc1
show sticks, hc1
show spheres, hc1
set stick_radius, 0.105
set stick_ball, on
set stick_ball_ratio, 1.0
set stick_h_scale, 0.72
set valence, on
set valence_mode, 1
set valence_size, 0.075
set sphere_scale, 0.215, hc1
set sphere_scale, 0.135, hc1 and elem H
set sphere_scale, 0.395, hc1 and elem Cu
set sphere_scale, 0.270, hc1 and elem O
set sphere_quality, 4
set stick_quality, 28
color col_c,  hc1 and elem C
color col_h,  hc1 and elem H
color col_n,  hc1 and elem N
color col_o,  hc1 and elem O
color col_cu, hc1 and elem Cu
set stick_color, col_stick, hc1

distance cu_o1, hc1 and id 49, hc1 and id 51
distance cu_o2, hc1 and id 50, hc1 and id 51
hide labels, cu_o1
hide labels, cu_o2
set dash_color, col_dash, cu_o1
set dash_color, col_dash, cu_o2
set dash_radius, 0.044
set dash_gap, 0.22
set dash_length, 0.20
set dash_round_ends, on

# Single sculpted 3D volumetric O2 pi* isosurface + fine contour wireframe
isosurface iso_pos, spin_map,  0.0045
isosurface iso_neg, spin_map, -0.0045
isomesh    msh_pos, spin_map,  0.0045
isomesh    msh_neg, spin_map, -0.0045
color col_pos, iso_pos
color col_neg, iso_neg
color col_pos_mesh, msh_pos
color col_neg_mesh, msh_neg
set transparency, 0.26, iso_pos
set transparency, 0.26, iso_neg

set_view ({view_str})
zoom (id 49+50+51+52+4+12+20+28+36+44), buffer=3.4, complete=1
ray {width}, {height}
png {raw_tmp.as_posix()}, dpi=300
quit
"""
    return _run_pymol_and_crop(pml, raw_tmp, out_final, pad=24)


if __name__ == "__main__":
    render_mr573405(with_spin=True)
    render_mr573405(with_spin=False)
    render_anibb_5264()
    render_hc1_active_site()
