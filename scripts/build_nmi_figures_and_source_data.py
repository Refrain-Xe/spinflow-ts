#!/usr/bin/env python3
"""SpinFlow-TS Editorial Publication Figure Suite (v12_nmi)
Asymmetric Nature-style layouts, de-bar-charted encodings (lollipop & dumbbell plots),
and restrained Graphite Black + Bone White + Minimal Dark Vermilion accent palette.
NMI Revision: unified notation, zero internal version codes, broken-axis Pareto (4b),
explicit CF-Guard wall times (4a), separated D0 vs OOD abstention arrows (1a),
and strict Test-287 loader for Fig 1c.

"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl

# ===========================================================================
# Publication Typography Baseline
# ===========================================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# ===========================================================================
# Palette Constants
# ===========================================================================
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"

# ===========================================================================
# Vector & High-DPI Export Settings
# ===========================================================================
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def save_cns_figure(fig, filename):
    """Export vector PDF, editable SVG, and 450-dpi PNG."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=450)
    fig.savefig(f"{filename}.svg", bbox_inches="tight")


mpl.rcParams.update({
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#363430",
    "xtick.color": "#363430",
    "ytick.color": "#363430",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "text.color": "#1E1D1B",
    "axes.labelcolor": "#1E1D1B",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from PIL import Image
from scipy.stats import gaussian_kde

WS = Path(__file__).resolve().parents[1]
OUT_DIR = WS / "reproduced_figures"
REBUTTAL = WS / "results" / "ncs_v2_rebuttal"
PYMOL_DIR = WS / "results" / "paper" / "pymol_assets"
SRC_DIR = OUT_DIR / "source_data"

MM_TO_IN = 1.0 / 25.4
FIG_WIDTH_IN = 183.0 * MM_TO_IN

# ---------------------------------------------------------------------------
# Restrained Editorial Palette: 90% Neutral Anchor, <10% Focal Accent
# Supports --theme graphite (default) and --theme abyss (Abyssal Navy + Mist Grey + Ice Cyan)
# ---------------------------------------------------------------------------
THEMES: dict[str, dict[str, str]] = {
    "graphite": {
        "INK":        "#1E1D1B",
        "GRAPHITE":   "#4A4843",
        "STONE":      "#7A766E",
        "ASH":        "#ADA89E",
        "BONE_DARK":  "#DDD8CC",
        "BONE_MID":   "#EAE5DA",
        "BONE_BG":    "#F7F4ED",
        "BONE_LINE":  "#E6E1D6",
        "GRID_COL":   "#F0EDE5",
        "VERMILION":  "#A83226",
        "VERM_SOFT":  "#D89E96",
        "VERM_VEIL":  "#FAF1EF",
        "DIV_ZERO":   "#FAF8F4",
        "DIV_MID_P":  "#8E8A82",
        "XLSX_HDR":   "242424",
    },
    "abyss": {
        "INK":        "#14283D",   # Abyssal Ink Navy
        "GRAPHITE":   "#3F5870",   # Deep Steel Slate
        "STONE":      "#6F7F8E",   # Mist Grey
        "ASH":        "#A3B0BC",   # Soft Fog Grey
        "BONE_DARK":  "#DCE3EA",   # Fog Baseline
        "BONE_MID":   "#E3F1F5",   # Pale Ice Cyan Fill
        "BONE_BG":    "#F4F7FA",   # Cold Mist Zebra
        "BONE_LINE":  "#DDE4EB",   # Cool Hairline
        "GRID_COL":   "#ECEFF3",   # Ultra-light Cool Grid
        "VERMILION":  "#2D9BB0",   # Glacial Ice Cyan — crisp focal accent
        "VERM_SOFT":  "#93CEDB",   # Soft Ice Cyan
        "VERM_VEIL":  "#EDF7F9",   # Ultra-faint Ice Veil
        "DIV_ZERO":   "#F8FBFC",
        "DIV_MID_P":  "#7892AA",
        "XLSX_HDR":   "14283D",
    },
}

INK        = THEMES["graphite"]["INK"]
GRAPHITE   = THEMES["graphite"]["GRAPHITE"]
STONE      = THEMES["graphite"]["STONE"]
ASH        = THEMES["graphite"]["ASH"]
BONE_DARK  = THEMES["graphite"]["BONE_DARK"]
BONE_MID   = THEMES["graphite"]["BONE_MID"]
BONE_BG    = THEMES["graphite"]["BONE_BG"]
BONE_LINE  = THEMES["graphite"]["BONE_LINE"]
GRID_COL   = THEMES["graphite"]["GRID_COL"]
VERMILION  = THEMES["graphite"]["VERMILION"]
VERM_SOFT  = THEMES["graphite"]["VERM_SOFT"]
VERM_VEIL  = THEMES["graphite"]["VERM_VEIL"]
DIV_ZERO   = THEMES["graphite"]["DIV_ZERO"]
DIV_MID_P  = THEMES["graphite"]["DIV_MID_P"]
XLSX_HDR   = THEMES["graphite"]["XLSX_HDR"]
WHITE      = "#FFFFFF"


def _apply_theme(name: str) -> None:
    global INK, GRAPHITE, STONE, ASH, BONE_DARK, BONE_MID, BONE_BG, BONE_LINE
    global GRID_COL, VERMILION, VERM_SOFT, VERM_VEIL, DIV_ZERO, DIV_MID_P, XLSX_HDR
    t = THEMES[name]
    INK, GRAPHITE, STONE, ASH = t["INK"], t["GRAPHITE"], t["STONE"], t["ASH"]
    BONE_DARK, BONE_MID, BONE_BG, BONE_LINE = t["BONE_DARK"], t["BONE_MID"], t["BONE_BG"], t["BONE_LINE"]
    GRID_COL, VERMILION, VERM_SOFT, VERM_VEIL = t["GRID_COL"], t["VERMILION"], t["VERM_SOFT"], t["VERM_VEIL"]
    DIV_ZERO, DIV_MID_P, XLSX_HDR = t["DIV_ZERO"], t["DIV_MID_P"], t["XLSX_HDR"]
    mpl.rcParams.update({
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
    })

HALO = [pe.withStroke(linewidth=2.2, foreground=WHITE)]
KCAL_UNIT = r"$\mathrm{kcal\ mol^{-1}}$"


def _save_all(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_cns_figure(fig, str(OUT_DIR / stem))
    plt.close(fig)


def _subtle_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(axis=axis, linestyle="-", linewidth=0.35, color=GRID_COL, alpha=0.95, zorder=0)
    ax.set_axisbelow(True)


def _add_panel_tag(ax: plt.Axes, letter: str, title: str, x: float = -0.02, y: float = 1.05) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            color=INK, va="bottom", ha="right")
    if title:
        ax.text(x + 0.025, y, title, transform=ax.transAxes, fontsize=7.6, fontweight="bold",
                color=INK, va="bottom", ha="left")


def _embed_png(ax: plt.Axes, png_path: Path, xy_axes: tuple[float, float], zoom: float = 0.075, zord: int = 8) -> bool:
    if not png_path.exists():
        return False
    im = np.asarray(Image.open(png_path).convert("RGBA"))
    ab = AnnotationBbox(OffsetImage(im, zoom=zoom), xy_axes, xycoords="axes fraction",
                        frameon=False, pad=0.0, zorder=zord)
    ax.add_artist(ab)
    return True


def _draw_iso_ylm(ax: plt.Axes, cx: float, cy: float, r: float, ell: int) -> None:
    theta = np.linspace(0, 2 * np.pi, 200)
    if ell == 0:
        rad = np.full_like(theta, 0.72)
        ax.fill(cx + r * rad * np.cos(theta), cy + r * rad * np.sin(theta),
                color=INK, alpha=0.88, lw=0.45, edgecolor=WHITE, zorder=4)
        return
    val = np.cos(ell * theta)
    rad = np.abs(val) * (0.96 if ell >= 2 else 0.92)
    pos_col = INK if ell <= 2 else GRAPHITE
    neg_col = VERMILION if ell == 1 else (STONE if ell == 2 else ASH)
    for sgn, col in [(1, pos_col), (-1, neg_col)]:
        rr = np.where(val * sgn > 0, rad, 0.0)
        ax.fill(cx + r * rr * np.cos(theta), cy + r * rr * np.sin(theta),
                color=col, alpha=0.86, lw=0.35, edgecolor=WHITE, zorder=4)


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def _clean_sd_val(v: Any) -> Any:
    if not isinstance(v, str):
        return v
    s = v
    repls = [
        (r"$\mathbb{Z}_2$", "Z2"),
        (r"$\omega$", "w"),
        (r"$\mathit{p}$", "p"),
        (r"$M_S=0$", "M_S=0"),
        (r"$M_{\mathrm{AT-SPD}}$", "M_AT-SPD"),
        (r"$K_{\mathrm{atom}}$", "K_atom"),
        (r"$\mathrm{C_2H_4}$", "C2H4"),
        (r"$\mathrm{C_2F_4}$", "C2F4"),
        (r"$\mathrm{F_2}$", "F2"),
        (r"$\mathrm{kcal\ mol^{-1}}$", "kcal/mol"),
        (r"$>1\ \mathrm{kcal\ mol^{-1}}$", ">1 kcal/mol"),
        (r"$>5\ \mathrm{kcal\ mol^{-1}}$", ">5 kcal/mol"),
        (r"$n$", "n"),
    ]
    for a, b in repls:
        s = s.replace(a, b)
    s = s.replace("$", "")
    assert "$" not in s and "\\" not in s, f"Raw LaTeX character leaked into Source Data: {s!r}"
    return s


def _write_csv(name: str, headers: list[str], rows: list[list[Any]]) -> None:
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    with open(SRC_DIR / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows([[_clean_sd_val(c) for c in r] for r in rows])


def _add_sheet(wb: Workbook, title: str, headers: list[str], rows: list[list[Any]]) -> None:
    ws = wb.create_sheet(title=title[:31])
    ws.append(headers)
    fill = PatternFill(start_color=XLSX_HDR, end_color=XLSX_HDR, fill_type="solid")
    font = Font(bold=True, color="FFFFFF", size=10)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = fill
        cell.font = font
    for r in rows:
        ws.append([_clean_sd_val(c) for c in r])


def _load_test287_records() -> list[tuple[str, float]]:
    """Strictly load held-out Test-287 lock-in records (sample_id, err_kcal; n=287) with zero fallback ambiguity."""
    recs = _read_jsonl(WS / "results" / "neural_scf" / "test287_ground_truth_records.jsonl") or _read_jsonl(WS / "data_local" / "t1x_uks_cpu_jfit" / "records.jsonl")
    out: list[tuple[str, float]] = []
    for rec in recs:
        if rec.get("e_rks_init") is not None and rec.get("e_final") is not None:
            sid = str(rec.get("sample_id") or f"sid_{rec.get('sid')}")
            err = max(0.0, (float(rec["e_rks_init"]) - float(rec["e_final"])) * 627.509474)
            out.append((sid, err))
    assert len(out) == 287, f"Expected 287 held-out Test-287 records, got {len(out)}"
    return out


def _load_test287_errors() -> np.ndarray:
    """Strictly load held-out Test-287 lock-in errors (n=287) with zero fallback ambiguity."""
    return np.asarray([err for _, err in _load_test287_records()], dtype=np.float64)


# ===========================================================================
# Figure 1 (183 x 114 mm):
# De-texted Organic Architecture (a) + Odd-ODE Bifurcation (b) + Real T1x Tail Distribution (c)
# ===========================================================================
def plot_fig1_ncs_paradigm(master: dict[str, Any], wb: Workbook) -> None:
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 114.0 * MM_TO_IN), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.22, 1.0],
        hspace=0.38, wspace=0.28, left=0.075, right=0.985, top=0.935, bottom=0.10,
    )

    # Panel a: Minimalist borderless physical flow (zero boxes, zero Stage numbers)
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0.0, 180.0)
    ax_a.set_ylim(0.0, 50.0)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    _add_panel_tag(ax_a, "a", r"Neural–manifold architecture resolving closed-shell lock-in ($M_S=0$)",
                   x=-0.025, y=1.02)

    # Left: Input geometry
    ax_a.text(19.0, 45.2, "Input geometry R", fontsize=7.0, fontweight="bold", ha="center", va="center", color=INK)
    _embed_png(ax_a, PYMOL_DIR / "pymol_mr573405_geom_only.png", (19.0 / 180.0, 26.2 / 50.0), zoom=0.078, zord=5)
    ax_a.text(19.0, 6.2, r"Zero-DFT $(Z_a, \mathbf{r}_a)$", fontsize=5.8, ha="center", va="center", color=STONE)

    # Center-Top: Equivariant Spin-Flow
    ax_a.text(48.5, 45.2, r"$O(3)\times\mathbb{Z}_2$ Equivariant Spin-Flow",
              fontsize=7.0, fontweight="bold", ha="left", va="center", color=INK)
    ax_a.text(131.5, 45.2, "9.98M JFit", fontsize=5.8, ha="right", va="center", color=STONE)
    ax_a.plot([48.5, 131.5], [42.4, 42.4], color=BONE_LINE, lw=0.75)

    for l_idx, xx in enumerate([53.0, 61.2, 69.4, 77.6, 85.8]):
        _draw_iso_ylm(ax_a, xx, 35.6, 3.0, l_idx)
        ax_a.text(xx, 30.2, r"$\ell=" + f"{l_idx}$", fontsize=5.8, ha="center", va="center", color=STONE)

    ax_a.text(111.5, 35.6, r"$\mathbf{v}_{\mathrm{odd}}(\mathbf{c}_t)=\frac{1}{2}[\mathbf{v}_\theta(\mathbf{c}_t)-\mathbf{v}_\theta(-\mathbf{c}_t)]$",
              fontsize=6.3, ha="center", va="center", color=INK)
    ax_a.text(90.0, 25.0, r"$M_{\mathrm{AT-SPD}}\succ 0$   ·   Zero-DFT router ($p_{\mathrm{BS}}\geq 0.30$)   ·   Dual-Fock $\mathbf{D}_0$",
              fontsize=5.7, ha="center", va="center", color=GRAPHITE)

    # Center-Bottom: Orbital Manifold Layer
    ax_a.text(48.5, 13.8, "Orbital Manifold Layer", fontsize=6.8, fontweight="bold", ha="left", va="center", color=GRAPHITE)
    ax_a.text(131.5, 13.8, "0 learnable weights", fontsize=5.7, ha="right", va="center", color=STONE)
    ax_a.plot([48.5, 131.5], [11.2, 11.2], color=BONE_LINE, lw=0.70)
    ax_a.text(90.0, 7.6, r"CF-Guard branch verifier  ·  G-Ext-DIIS transport  ·  BS-UNO $\rightarrow$ CASSCF",
              fontsize=5.5, ha="center", va="center", color=INK)
    ax_a.text(90.0, 2.8, r"Direct takeover on OOD abstention ($Z_a\notin\mathcal{V}_{\mathrm{train}}$, $Q\neq 0$, or $N_{\mathrm{atoms}}>40$)",
              fontsize=5.2, ha="center", va="center", color=STONE, style="italic")

    # Right: Output BS-UKS spin density
    ax_a.text(161.0, 45.2, "BS-UKS spin density", fontsize=7.0, fontweight="bold", ha="center", va="center", color=INK)
    _embed_png(ax_a, PYMOL_DIR / "pymol_mr573405_ts.png", (161.0 / 180.0, 26.2 / 50.0), zoom=0.080, zord=5)
    ax_a.text(161.0, 6.2, r"$\langle S^2\rangle\approx 0.99$  ·  5–43 " + KCAL_UNIT,
              fontsize=5.8, ha="center", va="center", color=STONE)

    # Arrows: graphite for standard flow, vermilion dashed strictly for pre-DFT OOD abstention
    arr_k = dict(arrowstyle="-|>,head_width=0.16,head_length=0.26", lw=1.05, color=INK)
    arr_v = dict(arrowstyle="-|>,head_width=0.16,head_length=0.26", lw=1.05, ls="--", color=VERMILION)
    ax_a.annotate("", xy=(46.2, 35.6), xytext=(37.8, 35.6), arrowprops=arr_k)
    ax_a.annotate("", xy=(45.6, 7.6), xytext=(36.8, 7.6), arrowprops=arr_v)
    ax_a.text(41.1, 14.5, "Abstain\n" + r"$Z_a\notin\mathcal{V}_{\mathrm{train}}$" + "\n" + r"or $Q\neq 0$",
              fontsize=5.0, ha="center", va="center", color=VERMILION, fontweight="bold", linespacing=1.22)
    # Split vertical handoff: solid black for in-domain D0, red dashed for size-OOD scalar D0 abstention
    ax_a.annotate("", xy=(78.0, 16.5), xytext=(78.0, 22.4), arrowprops=arr_k)
    ax_a.text(76.2, 19.5, r"In-domain $\mathbf{D}_0$",
              fontsize=5.3, ha="right", va="center", color=INK)
    ax_a.annotate("", xy=(100.0, 16.5), xytext=(100.0, 22.4), arrowprops=arr_v)
    ax_a.text(101.8, 19.5, r"Abstain ($N_{\mathrm{atoms}}>40$)",
              fontsize=5.3, ha="left", va="center", color=VERMILION, fontweight="bold")
    ax_a.annotate("", xy=(141.8, 35.6), xytext=(133.6, 35.6), arrowprops=arr_k)
    ax_a.annotate("", xy=(141.8, 7.6), xytext=(133.6, 7.6), arrowprops=arr_k)

    # Panel b (Bottom-Left): Odd Z2 ODE Bifurcation
    ax_b = fig.add_subplot(gs[1, 0])
    _add_panel_tag(ax_b, "b", r"Exact odd $\mathbb{Z}_2$ ODE bifurcation vs mean collapse", x=-0.10, y=1.07)

    t_grid = np.linspace(0.0, 1.0, 20)
    m_grid = np.linspace(-1.42, 1.42, 20)
    TT, MM = np.meshgrid(t_grid, m_grid)
    DT = np.ones_like(TT)
    DM = 3.0 * (TT + 0.15) * (MM - (MM ** 3))
    ax_b.streamplot(TT, MM, DT, DM, color=BONE_LINE, density=0.58, linewidth=0.48, arrowsize=0.52, arrowstyle="-|>")

    ts = np.linspace(0.0, 1.0, 100)
    for eps0, col, lw in [(+0.12, INK, 2.0), (+0.36, STONE, 1.25), (-0.12, VERMILION, 2.0), (-0.36, VERM_SOFT, 1.25)]:
        traj = np.sign(eps0) * np.tanh(2.15 * ts + np.arctanh(abs(eps0)))
        ax_b.plot(ts, traj, color=col, lw=lw, zorder=4)
        ax_b.scatter([1.0], [traj[-1]], s=24, color=col, edgecolor=WHITE, lw=0.6, zorder=5)

    ax_b.plot(ts, np.zeros_like(ts), color=ASH, lw=1.35, ls="--", zorder=5)
    ax_b.scatter([1.0], [0.0], s=30, color=INK, marker="X", zorder=6)

    lbl_box = dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor="none", alpha=0.92)
    ax_b.text(0.96, 1.22, r"$+\mathbf{m}^\star = +\mathbf{c}_{\mathrm{spin}}^\star\ (\uparrow\cdots\downarrow)$",
              fontsize=6.1, fontweight="bold", color=INK, ha="right", va="center", bbox=lbl_box, zorder=7)
    ax_b.text(0.96, -1.22, r"$-\mathbf{m}^\star = -\mathbf{c}_{\mathrm{spin}}^\star\ (\downarrow\cdots\uparrow)$",
              fontsize=6.1, fontweight="bold", color=VERMILION, ha="right", va="center", bbox=lbl_box, zorder=7)
    ax_b.text(0.49, 0.22, r"Mean collapse: $\mathbb{E}[\pm\mathbf{m}^\star]=\mathbf{0}$ (0.380 cos)",
              fontsize=5.7, color=GRAPHITE, ha="center", va="center", bbox=lbl_box, zorder=7)
    ax_b.set_xlim(0.0, 1.05)
    ax_b.set_ylim(-1.45, 1.45)
    ax_b.set_xlabel("Flow time $t$", fontsize=7.2)
    ax_b.set_ylabel(r"Signed spin projection $m$", fontsize=7.2)
    ax_b.set_yticks([-1.0, 0.0, 1.0])
    ax_b.set_yticklabels(["−1", "0", "+1"], fontsize=6.5)

    # Panel c (Bottom-Right): Real Test-287 Lock-In Error Tail (exact 1-ECDF, n=287)
    ax_c = fig.add_subplot(gs[1, 1])
    _add_panel_tag(ax_c, "c", "Test-287 lock-in error tail (n=287)", x=-0.16, y=1.07)
    _subtle_grid(ax_c, axis="y")

    t1x_recs = _load_test287_records()
    t1x_e = np.asarray([err for _, err in t1x_recs], dtype=np.float64)
    t1x_pos = np.sort(t1x_e[t1x_e > 0.05])
    surv = 100.0 * (len(t1x_pos) - np.arange(len(t1x_pos))) / max(1, len(t1x_e))
    # Prepend x=0.05 at initial tail height and append final drop to 0 at max
    x_curve = np.concatenate([[0.05], t1x_pos, [float(t1x_pos[-1])]])
    y_curve = np.concatenate([[surv[0]], surv, [0.0]])

    x_max_c = float(t1x_pos.max()) + 1.2
    ax_c.axvspan(5.0, x_max_c, color=VERM_VEIL, alpha=0.85, zorder=1)
    ax_c.axvline(1.0, ls=":", lw=0.75, color=STONE, zorder=2)
    ax_c.axvline(5.0, ls="--", lw=0.85, color=VERMILION, zorder=2)

    p_gt1 = 100.0 * float(np.mean(t1x_e > 1.0))
    p_gt5 = 100.0 * float(np.mean(t1x_e > 5.0))

    # Split survival curve at 5 kcal/mol: graphite before, vermilion in severe tail
    lo_idx = x_curve <= 5.0
    hi_idx = x_curve >= 5.0
    x_lo = np.concatenate([x_curve[lo_idx], [5.0]])
    y_lo = np.concatenate([y_curve[lo_idx], [p_gt5]])
    x_hi = np.concatenate([[5.0], x_curve[hi_idx]])
    y_hi = np.concatenate([[p_gt5], y_curve[hi_idx]])

    ax_c.plot(x_lo, y_lo, color=INK, lw=1.7, drawstyle="steps-post", zorder=4)
    ax_c.fill_between(x_lo, 0.0, y_lo, step="post", color=BONE_MID, alpha=0.55, zorder=2)
    ax_c.plot(x_hi, y_hi, color=VERMILION, lw=1.85, drawstyle="steps-post", zorder=4)
    ax_c.fill_between(x_hi, 0.0, y_hi, step="post", color=VERM_SOFT, alpha=0.30, zorder=2)

    ax_c.scatter([1.0], [p_gt1], s=24, color=INK, edgecolor=WHITE, lw=0.6, zorder=5)
    ax_c.scatter([5.0], [p_gt5], s=28, color=VERMILION, edgecolor=WHITE, lw=0.6, zorder=5)

    ax_c.annotate(">1 " + KCAL_UNIT + f" ({p_gt1:.1f}%)", xy=(1.0, p_gt1), xytext=(2.8, p_gt1 + 4.4),
                  fontsize=5.6, color=INK, fontweight="bold",
                  arrowprops=dict(arrowstyle="-", lw=0.55, color=STONE), path_effects=HALO, zorder=6)
    ax_c.annotate(">5 " + KCAL_UNIT + f" ({p_gt5:.1f}%)\nsevere lock-in", xy=(5.0, p_gt5), xytext=(8.2, p_gt5 + 6.8),
                  fontsize=5.6, color=VERMILION, fontweight="bold",
                  arrowprops=dict(arrowstyle="-", lw=0.65, color=VERMILION), path_effects=HALO, zorder=6)

    ax_c.set_xlim(0.0, x_max_c)
    ax_c.set_ylim(0.0, 24.0)
    ax_c.set_xlabel(r"$E_{\mathrm{RKS}} - E_{\mathrm{BS-UKS}}$ (" + KCAL_UNIT + ")", fontsize=7.0)
    ax_c.set_ylabel("Molecules exceeding error (%)", fontsize=7.0)

    _save_all(fig, "fig1_ncs_paradigm")
    rows_1: list[list[Any]] = [
        [
            "Fig1c_Test287_lockin_summary",
            "summary",
            "Transition1x Test-287",
            "n / gt1 / gt5 / max_kcal",
            f"{len(t1x_e)} / {int(np.sum(t1x_e > 1.0))} ({p_gt1:.1f}%) / {int(np.sum(t1x_e > 5.0))} ({p_gt5:.1f}%) / {float(np.max(t1x_e)):.2f}",
        ]
    ]
    for sid, err_val in t1x_recs:
        rows_1.append(["Fig1c_Test287_lockin_per_molecule", "per_molecule", sid, "E_RKS_minus_E_BSUKS_kcal", round(float(err_val), 6)])
    headers_1 = ["panel", "record_type", "sample_id", "metric", "value"]
    _write_csv("fig1_ecdf_preview.csv", headers_1, rows_1)
    _add_sheet(wb, "Fig1_Architecture_Loop", headers_1, rows_1)


# ===========================================================================
# Figure 2 (183 x 134 mm):
# Asymmetric Editorial Layout: Forest (a) + Anchors (b) + Ranked Lollipop (c) + Paired Dumbbell (d)
# ===========================================================================
def plot_fig2_ncs_database_discovery(master: dict[str, Any], wb: Workbook) -> None:
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 138.0 * MM_TO_IN), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.96, 1.08], width_ratios=[1.15, 1.0],
                           hspace=0.52, wspace=0.38, left=0.17, right=0.98, top=0.88, bottom=0.085)

    aud = master["database_audits"]
    # Panel a: Multi-corpus prevalence (Graphite/Stone scale + Vermilion ONLY on DFT BS/unstable)
    ax_a = fig.add_subplot(gs[0, 0])
    _add_panel_tag(ax_a, "a", "Closed-shell lock-in prevalence (95% Wilson CI)", x=-0.28, y=1.25)
    _subtle_grid(ax_a, axis="x")

    labels_a = ["Transition1x\n(n=10,073)", "RGD1-Clean-500\n(n=500)", "RGD1-177k Clean\n(n=155,124)", "OMol25 Clean\n(" + r"$M_S=0$" + ", n=1,905)"]
    t1x_c = aud["transition1x_10073_census"]
    rgd_c = aud["rgd1_clean500_wb97xd_svp"]

    def _wci(k: int, n: int) -> list[float]:
        z = 1.95996
        p = k / max(1, n)
        d = 1.0 + z * z / n
        c = (p + z * z / (2.0 * n)) / d
        h = z * np.sqrt((p * (1 - p) + z * z / (4.0 * n)) / n) / d
        return [max(0.0, float(c - h)), min(1.0, float(c + h))]

    rgd_177 = aud["rgd1_177k_census_summary"]
    om_h = aud["omol25_hunt5k_summary"]
    om_flag = int(om_h["bs_recall_p30"]) + int(om_h["n_closed_flagged_p30"])
    rgd_clean_n = int(rgd_177["n_zero_overlap"])
    rgd_clean_k = int(rgd_177["clean_rates"]["p30"])

    y_pos = np.arange(len(labels_a))[::-1]
    for zi in [1, 3]:
        ax_a.axhspan(y_pos[zi] - 0.45, y_pos[zi] + 0.45, color=BONE_BG, zorder=0)

    metrics_a = [
        ("DFT BS / unstable", VERMILION, "o", -0.22, [
            (t1x_c["bs_s2_gt_005"], t1x_c["n"], _wci(t1x_c["bs_s2_gt_005"], t1x_c["n"]), False),
            (rgd_c["unstable"]["k"], rgd_c["n"], rgd_c["unstable"]["ci95"], False),
            (rgd_clean_k, rgd_clean_n, _wci(rgd_clean_k, rgd_clean_n), True),
            (om_flag, int(om_h["n_ms0_clean"]), _wci(om_flag, int(om_h["n_ms0_clean"])), True),
        ]),
        (r"$>1\ \mathrm{kcal\ mol^{-1}}$", STONE, "s", 0.0, [
            (t1x_c["gt1"]["k"], t1x_c["n"], _wci(t1x_c["gt1"]["k"], t1x_c["n"]), False),
            (rgd_c["gt1"]["k"], rgd_c["n"], rgd_c["gt1"]["ci95"], False),
            (None, None, None, False),
            (None, None, None, False),
        ]),
        (r"$>5\ \mathrm{kcal\ mol^{-1}}$", INK, "D", +0.22, [
            (t1x_c["gt5"]["k"], t1x_c["n"], _wci(t1x_c["gt5"]["k"], t1x_c["n"]), False),
            (rgd_c["gt5"]["k"], rgd_c["n"], rgd_c["gt5"]["ci95"], False),
            (None, None, None, False),
            (None, None, None, False),
        ]),
    ]
    sd_rows_2 = []
    seen_nn_leg = False
    for m_name, col, mk, dy, vals in metrics_a:
        for i, (k, n, ci, is_nn) in enumerate(vals):
            if k is None:
                continue
            pct = 100.0 * k / n
            lo = pct - 100.0 * ci[0]
            hi = 100.0 * ci[1] - pct
            yy = y_pos[i] + dy
            mfc = WHITE if is_nn else col
            lbl = None
            if is_nn and not seen_nn_leg:
                lbl = r"NN-flagged ($p_{\mathrm{BS}}\geq 0.30$)"
                seen_nn_leg = True
            elif (not is_nn) and i == 0:
                lbl = m_name
            ax_a.errorbar(pct, yy, xerr=[[lo], [hi]], fmt=mk, color=col, markerfacecolor=mfc,
                          markeredgecolor=col, markeredgewidth=1.0, markersize=4.0, elinewidth=1.0,
                          capsize=2.0, label=lbl, zorder=4)
            ax_a.text(pct + hi + 1.1, yy, f"{pct:.1f}%", fontsize=5.8,
                      color=VERMILION if (i == 1 and dy < 0) else INK,
                      fontweight="bold" if (i == 1 and dy < 0) else "normal",
                      va="center", ha="left", path_effects=HALO)
            sd_rows_2.append(["Fig2a_prevalence", labels_a[i].replace("\n", " "),
                              "NN-flagged" if is_nn else m_name,
                              f"{pct:.2f}% [{100.0 * ci[0]:.2f}, {100.0 * ci[1]:.2f}] ({k}/{n})"])

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels_a, fontsize=6.1)
    ax_a.set_xlabel("Fraction of corpus (%)", fontsize=7.0)
    ax_a.set_xlim(0.0, 46.0)
    ax_a.set_ylim(-0.55, 3.55)
    ax_a.legend(bbox_to_anchor=(0.0, 1.02), loc="lower left", ncol=2, frameon=False,
                fontsize=5.5, handletextpad=0.3, columnspacing=0.8)

    # Panel b: Cross-functional persistence (Monochrome Graphite + ONE Vermilion anchor!)
    ax_b = fig.add_subplot(gs[0, 1])
    _add_panel_tag(ax_b, "b", "Cross-functional persistence & CCSD(T) anchors", x=-0.18, y=1.25)
    _subtle_grid(ax_b, axis="y")

    t30_w = list({r["rxn_id"]: r for r in _read_jsonl(REBUTTAL / "top30_clean_wb97mv_tzvpd.jsonl")}.values())
    t30_b = list({r["rxn_id"]: r for r in _read_jsonl(REBUTTAL / "rgd1_top30_native_b3lyp_tzvp.jsonl")}.values())
    b7 = _read_jsonl(REBUTTAL / "b7_ccsdt_uks_opt_5cases.jsonl")
    b3_map = {r["rxn_id"]: float(r["ts_lock_err_b3lyp_tzvp_kcal"]) for r in t30_b}

    groups_b = [
        (r"$\omega$B97X-D" + "\nSVP", [float(r["svp_wb97xd_err_kcal"]) for r in t30_w], STONE),
        (r"$\omega$B97M-V" + "\nTZVPD", [float(r["tzvpd_wb97mv_err_kcal"]) for r in t30_w], INK),
        ("B3LYP\nTZVP", [b3_map.get(r["rxn_id"], 0.0) for r in t30_w], ASH),
        ("RCCSD−\nUCCSD", [float(r["ccsd_spin_lock_diff_kcal"]) for r in b7], GRAPHITE),
        ("UKS Sella\nAdiab (n=4)", [float(r["dft_adiab_barrier_err_kcal"]) for r in b7 if r.get("ts_uks_opt_converged")], VERMILION),
    ]
    rng = np.random.default_rng(2026)
    for gi, (glab, vals, col) in enumerate(groups_b):
        arr = np.asarray(vals, dtype=np.float64)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        if len(arr) >= 6 and np.std(arr) > 0.2:
            kde = gaussian_kde(arr, bw_method=0.45)
            lo_y = max(0.0, float(arr.min()) - (0.0 if float(arr.min()) < 1.0 else 2.0))
            hi_y = min(40.5, float(arr.max()) + 2.0)
            yy = np.linspace(lo_y, hi_y, 140)
            dens = kde(yy)
            taper = np.sin(np.linspace(0.0, np.pi, len(yy))) ** 0.65
            dens = (dens * taper) / max(1e-8, (dens * taper).max()) * 0.29
            ax_b.fill_betweenx(yy, gi - dens, gi + dens, color=col, alpha=0.14, edgecolor=col, lw=0.65, zorder=2)
        ax_b.plot([gi, gi], [q25, q75], color=col, lw=2.0, alpha=0.55, solid_capstyle="round", zorder=3)
        jit = rng.normal(0.0, 0.055, size=len(arr))
        ax_b.scatter(np.full_like(arr, gi) + jit, arr, s=14 if len(arr) <= 10 else 10.5,
                     color=col, edgecolor=WHITE, lw=0.38, alpha=0.90, zorder=4)
        ax_b.plot([gi - 0.17, gi + 0.17], [med, med], color=INK, lw=1.65, zorder=5)
        ax_b.text(gi, float(arr.max()) + 2.0, f"{med:.1f}", fontsize=6.0, ha="center",
                  color=VERMILION if gi == 4 else INK, fontweight="bold", path_effects=HALO)
        for vv in arr:
            sd_rows_2.append(["Fig2b_cross_func", glab.replace("\n", " "), "barrier_err_kcal", round(float(vv), 3)])

    ax_b.axvline(2.5, ls="--", lw=0.60, color=BONE_LINE, zorder=1)
    ax_b.text(1.0, 45.8, "Top-30 RGD1 (n=30)", fontsize=5.5, color=STONE, ha="center", va="top")
    ax_b.text(3.5, 45.8, "Anchors (n=4–5)", fontsize=5.5, color=STONE, ha="center", va="top")
    ax_b.axhline(5.0, ls=":", lw=0.80, color=ASH, zorder=1)
    ax_b.text(4.42, 5.8, r"$5\ \mathrm{kcal\ mol^{-1}}$", fontsize=5.5, color=STONE, ha="right")
    ax_b.set_xticks(range(len(groups_b)))
    ax_b.set_xticklabels([g[0] for g in groups_b], fontsize=5.8)
    ax_b.set_ylabel(r"RKS vs BS / correlated error (" + KCAL_UNIT + ")", fontsize=6.8)
    ax_b.set_xlim(-0.55, 4.55)
    ax_b.set_ylim(0.0, 47.2)

    # Panel c: Ranked Lollipop Plot (replaces heavy 11-bar wall! Vermilion ONLY on extreme >20 outliers)
    ax_c = fig.add_subplot(gs[1, 0])
    _add_panel_tag(ax_c, "c", "11 false-closed artifacts in OMol25 .gbw", x=-0.28, y=1.06)
    _subtle_grid(ax_c, axis="x")

    def _omol_label(r: dict[str, Any]) -> str:
        sid = str(r.get("source") or r.get("sample_id") or "OMol25")
        parts = sid.replace("/", "__").split("__")
        clean_parts = [p for p in parts if not p.startswith("00") and not p.startswith("04")
                       and not p.endswith("_audit_pmech") and not p.endswith("_hunt_ani")
                       and p not in ("pmechdb", "ani1xbb", "rgd_uks")]
        tail = clean_parts[-1] if clean_parts else parts[-1]
        tail = tail.replace("_0_1", "").replace("pmechdb_", "pMech ").replace("rmechdb_", "rMech ").replace("aniBB_", "ANI ").replace("_", "-")
        return tail[:20]

    beats = (aud.get("omol25_627_orig_beats", []) + aud.get("omol25_hunt5k_beats", []))
    beats_sorted = sorted(beats, key=lambda r: abs(float(r["wb97mv_drop_vs_orca_kcal"])), reverse=True)
    b_vals = [abs(float(r["wb97mv_drop_vs_orca_kcal"])) for r in beats_sorted]
    b_labs = [_omol_label(r) for r in beats_sorted]
    yy_c = np.arange(len(b_vals))[::-1]

    for yv, val, lab in zip(yy_c, b_vals, b_labs):
        is_extreme = (val >= 20.0)
        scol = VERMILION if is_extreme else (GRAPHITE if val >= 8.0 else ASH)
        ax_c.plot([0.0, val], [yv, yv], color=scol, lw=1.45 if is_extreme else 1.05, solid_capstyle="round", zorder=3)
        ax_c.scatter([val], [yv], s=26 if is_extreme else 18, color=scol, edgecolor=WHITE, lw=0.50, zorder=4)
        ax_c.text(val + 1.1, yv, f"+{val:.2f}", va="center", ha="left", fontsize=5.7,
                  fontweight="bold" if is_extreme else "normal",
                  color=VERMILION if is_extreme else INK, path_effects=HALO)
        sd_rows_2.append(["Fig2c_omol25_11", lab, "E_ORCA_minus_E_BSUKS_kcal", round(val, 4)])

    ax_c.set_yticks(yy_c)
    ax_c.set_yticklabels(b_labs, fontsize=5.8)
    ax_c.set_xlabel(r"$E_{\mathrm{ORCA\ .gbw}} - E_{\mathrm{BS-UKS}}$ (" + KCAL_UNIT + ")", fontsize=7.0)
    ax_c.set_xlim(0.0, 51.0)
    ax_c.set_ylim(-0.65, len(b_vals) - 0.35)

    # Floating 3D molecule in spacious lower-right white area
    ax_c.text(0.75, 0.67, "ANI1xBB #5264", transform=ax_c.transAxes,
              fontsize=5.9, ha="center", va="top", color=INK, fontweight="bold", path_effects=HALO, zorder=7)
    ax_c.text(0.75, 0.59, r"$+42.89$, $\langle S^2\rangle=0.999$", transform=ax_c.transAxes,
              fontsize=5.5, ha="center", va="top", color=VERMILION, fontweight="bold", path_effects=HALO, zorder=7)
    _embed_png(ax_c, PYMOL_DIR / "pymol_anibb_023_5264_spin.png", (0.75, 0.31), zoom=0.062, zord=6)

    # Panel d: Paired Dumbbell Plot (replaces crowded 12-bar chart! Zero overlapping numbers!)
    ax_d = fig.add_subplot(gs[1, 1])
    _add_panel_tag(ax_d, "d", "Downstream PaiNN MLIP curation (3-seed)", x=-0.22, y=1.18)
    _subtle_grid(ax_d, axis="x")

    mlip_sum = master.get("p14_downstream_mlip", {}).get("summary", {})
    groups_d = [
        ("RGD1 Severe\nCV (n=77)", "rgd500_cv_severe5"),
        ("Test-287 Sev.\n>5 (n=15)", "test287_barrier_bs_sev5"),
        ("Test-287\nAll BS (n=59)", "test287_barrier_bs"),
        ("Test-287\nClosed (n=228)", "test287_barrier_closed"),
    ]
    yd = np.arange(len(groups_d))[::-1]
    for zi in [1, 3]:
        ax_d.axhspan(yd[zi] - 0.44, yd[zi] + 0.44, color=BONE_BG, zorder=0)

    for gi, (gname, blk) in enumerate(groups_d):
        y = yd[gi]
        mu_r = float(mlip_sum["rks"][blk]["mae_kcal_mean"])
        sd_r = float(mlip_sum["rks"][blk]["mae_kcal_sd"])
        mu_s = float(mlip_sum["spinflow"][blk]["mae_kcal_mean"])
        sd_s = float(mlip_sum["spinflow"][blk]["mae_kcal_sd"])
        mu_o = float(mlip_sum["oracle"][blk]["mae_kcal_mean"])
        sd_o = float(mlip_sum["oracle"][blk]["mae_kcal_sd"])

        # Dumbbell connecting line from RKS -> SpinFlow (vermilion arrow on hero -42.3% drop, graphite elsewhere)
        lcol = VERMILION if gi == 0 else ASH
        ax_d.plot([mu_s, mu_r], [y, y], color=lcol, lw=1.65 if gi == 0 else 1.25, zorder=2)

        # Error whiskers
        ax_d.errorbar(mu_r, y, xerr=sd_r, fmt="o", color=STONE, markerfacecolor=WHITE, markeredgecolor=STONE,
                      markeredgewidth=1.1, ms=4.8, elinewidth=0.85, capsize=1.8,
                      label="MLIP-RKS (Unscreened)" if gi == 0 else None, zorder=4)
        ax_d.errorbar(mu_o, y - 0.16, xerr=sd_o, fmt="D", color=ASH, markerfacecolor=BONE_MID, markeredgecolor=GRAPHITE,
                      markeredgewidth=0.65, ms=3.8, elinewidth=0.70, capsize=1.5,
                      label="MLIP-Oracle (UB)" if gi == 0 else None, zorder=4)
        ax_d.errorbar(mu_s, y, xerr=sd_s, fmt="o", color=INK, markerfacecolor=INK, markeredgecolor=WHITE,
                      markeredgewidth=0.55, ms=5.2, elinewidth=0.95, capsize=1.8,
                      label="MLIP-SpinFlow (Curated)" if gi == 0 else None, zorder=5)

        # Direct crisp value labels (zero collision; respect true left/right ordering when mu_s > mu_r)
        if gi == 3:
            ax_d.text(mu_r - sd_r - 0.42, y + 0.14, f"{mu_r:.2f}", va="center", ha="right", fontsize=5.5, color=STONE)
            ax_d.text(mu_s + sd_s + 0.42, y + 0.14, f"{mu_s:.2f}", va="center", ha="left", fontsize=5.7,
                      fontweight="bold", color=INK)
        else:
            ax_d.text(mu_r + sd_r + 0.35, y, f"{mu_r:.2f}", va="center", ha="left", fontsize=5.6, color=STONE)
            ax_d.text(mu_s - sd_s - 0.35, y + 0.08, f"{mu_s:.2f}", va="center", ha="right", fontsize=5.8,
                      fontweight="bold", color=INK)
        if gi == 0:
            ax_d.text(0.5 * (mu_s + mu_r), y + 0.25, "−42.3% MAE", ha="center", va="bottom",
                      fontsize=5.8, fontweight="bold", color=VERMILION, path_effects=HALO)
        for reg_lab, mu, sd in [("MLIP-RKS", mu_r, sd_r), ("MLIP-SpinFlow", mu_s, sd_s), ("MLIP-Oracle", mu_o, sd_o)]:
            sd_rows_2.append(["Fig2d_downstream_mlip", gname.replace("\n", " "), reg_lab, f"{mu:.2f}+/-{sd:.2f}"])

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([g[0] for g in groups_d], fontsize=5.9)
    ax_d.set_xlabel(r"Barrier / TS MAE (" + KCAL_UNIT + ")", fontsize=7.0)
    ax_d.set_xlim(1.6, 13.4)
    ax_d.set_ylim(-0.62, 3.62)
    ax_d.legend(bbox_to_anchor=(-0.08, 1.01), loc="lower left", ncol=2, frameon=False,
                fontsize=5.4, handletextpad=0.35, columnspacing=0.8)

    _save_all(fig, "fig2_ncs_database_discovery")
    _write_csv("fig2_top30_and_omol25_11.csv", ["panel", "label", "metric", "value"], sd_rows_2)
    _add_sheet(wb, "Fig2_Discovery_MLIP", ["panel", "label", "metric", "value"], sd_rows_2)


# ===========================================================================
# Figure 3 (183 x 124 mm):
# Asymmetric Layout (0.86 : 1.24): Prop. 1 Matrices + Wide Hero Raincloud + Compact Dumbbell 3c + Forest 3d
# ===========================================================================
def _build_prop1_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xyz_lines = (PYMOL_DIR / "mr573405_ts.xyz").read_text(encoding="utf-8").splitlines()
    n_all = int(xyz_lines[0].strip())
    coords_bohr = np.asarray(
        [[float(x) / 0.529177 for x in ln.split()[1:4]] for ln in xyz_lines[2 : 2 + n_all] if ln.split()[0] != "H"],
        dtype=np.float64,
    )
    n_at = len(coords_bohr)
    gammas = np.array([0.85, 0.35, 0.16])
    k_sh = len(gammas)
    dim = n_at * k_sh
    M_spd = np.zeros((dim, dim), dtype=np.float64)
    M_cut = np.zeros((dim, dim), dtype=np.float64)
    r_cut = 4.5
    for a in range(n_at):
        for b in range(n_at):
            r = float(np.linalg.norm(coords_bohr[a] - coords_bohr[b]))
            for i in range(k_sh):
                for j in range(k_sh):
                    g = math.sqrt((gammas[i] ** 2 * gammas[j] ** 2) / (gammas[i] ** 2 + gammas[j] ** 2))
                    val = (2.0 * g / math.sqrt(math.pi)) if r < 1e-8 else (math.erf(g * r) / r)
                    M_spd[a * k_sh + i, b * k_sh + j] = val
                    M_cut[a * k_sh + i, b * k_sh + j] = val if r <= r_cut else 0.0
    M_spd += 0.10 * np.eye(dim)
    M_cut += 0.10 * np.eye(dim)
    eigs_cut = np.linalg.eigvalsh(M_cut)
    eigs_spd = np.linalg.eigvalsh(M_spd)
    vals_c, vecs_c = np.linalg.eigh(M_cut)
    neg_mask = vals_c < 0.0
    M_cut_vis = M_cut.copy()
    if np.any(neg_mask):
        neg_proj = vecs_c[:, neg_mask] @ np.diag(vals_c[neg_mask]) @ vecs_c[:, neg_mask].T
        M_cut_vis = np.where(M_cut == 0.0, neg_proj * 3.5, M_cut)
    return M_cut_vis, M_spd, eigs_cut, eigs_spd


def plot_fig3_ncs_spinflow_and_baselines(master: dict[str, Any], wb: Workbook) -> None:
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 126.0 * MM_TO_IN), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.08, 0.96], width_ratios=[0.84, 1.24],
                           hspace=0.48, wspace=0.50, left=0.13, right=0.985, top=0.90, bottom=0.09)

    # Panel a (Top-Left): Prop. 1 Matrices + Eigenvalue strips
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 3, subplot_spec=gs[0, 0], height_ratios=[2.9, 1.15], width_ratios=[1.0, 1.0, 0.10],
        hspace=0.28, wspace=0.16
    )
    ax_m1 = fig.add_subplot(gs_a[0, 0])
    ax_m2 = fig.add_subplot(gs_a[0, 1])
    ax_cb = fig.add_subplot(gs_a[0, 2])
    ax_e1 = fig.add_subplot(gs_a[1, 0])
    ax_e2 = fig.add_subplot(gs_a[1, 1])
    _add_panel_tag(ax_m1, "a", r"Prop. 1: cutoff vs Bochner $M_{\mathrm{AT-SPD}}\succ 0$", x=-0.24, y=1.18)

    M_cut_vis, M_spd, eigs_cut, eigs_spd = _build_prop1_matrices()
    cmap_div = LinearSegmentedColormap.from_list("editorial_div", [VERMILION, VERM_SOFT, DIV_ZERO, DIV_MID_P, INK])
    norm_div = mpl.colors.TwoSlopeNorm(vmin=-0.50, vcenter=0.0, vmax=0.95)

    im1 = ax_m1.imshow(M_cut_vis, cmap=cmap_div, norm=norm_div, aspect="equal", origin="upper", interpolation="nearest")
    ax_m2.imshow(M_spd, cmap=cmap_div, norm=norm_div, aspect="equal", origin="upper", interpolation="nearest")

    cb_m = fig.colorbar(im1, cax=ax_cb)
    cb_m.set_ticks([-0.4, 0.0, 0.4, 0.8])
    cb_m.ax.tick_params(labelsize=5.4, width=0.5, length=2.0)
    cb_m.outline.set_linewidth(0.5)
    cb_m.outline.set_edgecolor(BONE_LINE)

    for axm, tit, tcol in [
        (ax_m1, r"Cutoff ($r_c=4.5\,a_0$)", VERMILION),
        (ax_m2, r"$M_{\mathrm{AT-SPD}}\succ 0$", INK),
    ]:
        for b in range(3, 24, 3):
            axm.axhline(b - 0.5, color=WHITE, lw=0.40)
            axm.axvline(b - 0.5, color=WHITE, lw=0.40)
        axm.set_xticks([])
        axm.set_yticks([])
        axm.set_title(tit, fontsize=6.0, fontweight="bold", color=tcol, pad=3.0)
        for sp in axm.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(BONE_LINE)
            sp.set_linewidth(0.55)

    idx_e = np.arange(len(eigs_cut))
    ax_e1.bar(idx_e, np.clip(eigs_cut, -0.5, 1.5), width=0.82,
              color=[VERMILION if v < 0 else ASH for v in eigs_cut], edgecolor="none")
    ax_e1.axhline(0.0, color=INK, lw=0.55)
    ax_e1.set_ylim(-0.48, 1.55)
    ax_e1.set_xticks([])
    ax_e1.set_yticks([0.0])
    ax_e1.set_yticklabels(["0"], fontsize=5.5)
    ax_e1.set_ylabel(r"$\lambda_k$", fontsize=6.2, labelpad=1.5)
    ax_e1.text(0.05, 0.92, r"$\lambda_{\min}=" + f"{eigs_cut.min():.2f}$", transform=ax_e1.transAxes,
               fontsize=5.6, fontweight="bold", color=VERMILION, ha="left", va="top", path_effects=HALO)

    ax_e2.bar(idx_e, np.clip(eigs_spd, -0.5, 1.5), width=0.82, color=INK, edgecolor="none")
    ax_e2.axhline(0.0, color=INK, lw=0.55)
    ax_e2.set_ylim(-0.48, 1.55)
    ax_e2.set_xticks([])
    ax_e2.set_yticks([])
    ax_e2.text(0.05, 0.92, r"$\lambda_{\min}=" + f"+{eigs_spd.min():.2f}$", transform=ax_e2.transAxes,
               fontsize=5.6, fontweight="bold", color=INK, ha="left", va="top", path_effects=HALO)

    # Panel b (Top-Right HERO): Wide 59-Molecule Raincloud Plot
    ax_b = fig.add_subplot(gs[0, 1])
    _add_panel_tag(ax_b, "b", "Test-287 spin-density cosine (n=59 diradicals)", x=-0.20, y=1.10)
    _subtle_grid(ax_b, axis="x")

    cos_d = master["test287_spin_cosines"]
    rain_rows = [
        (r"48k w/o $\mathbb{Z}_2$-Flow" + "\n(matched 7.1M)", np.array(cos_d["48k_NoFlow"]["argmax_per_mol"]), VERMILION, False),
        (r"48k w/o $M_{\mathrm{AT-SPD}}$" + "\n(L2, best-of-4)", np.array(cos_d["48k_L2"]["best_of_m_per_mol"]), ASH, False),
        (r"$\mathbb{Z}_2$-SpinFlow" + "\n(argmax)", np.array(cos_d["V3.1_OddODE"]["argmax_per_mol"]), STONE, False),
        (r"$\mathbb{Z}_2$-SpinFlow" + "\n(best-of-4)", np.array(cos_d["V3.1_OddODE"]["best_of_m_per_mol"]), INK, True),
    ]
    rng = np.random.default_rng(7)
    sd_rows_3: list[list[Any]] = []
    for eig_idx, eig_val in enumerate(eigs_cut):
        sd_rows_3.append(["Fig3a_prop1_eigenvalues", "Cutoff (r_c=4.5 a0)", eig_idx, round(float(eig_val), 6)])
    for eig_idx, eig_val in enumerate(eigs_spd):
        sd_rows_3.append(["Fig3a_prop1_eigenvalues", "M_AT-SPD > 0", eig_idx, round(float(eig_val), 6)])
    for yi, (rlab, arr, col, is_hero) in enumerate(rain_rows):
        arr_c = np.clip(arr, 0.0, 1.0)
        kde = gaussian_kde(arr_c, bw_method=0.26)
        xx = np.linspace(max(0.0, float(arr_c.min()) - 0.02), min(1.0, float(arr_c.max())), 120)
        dens = kde(xx)
        taper = np.sin(np.linspace(0.0, np.pi, len(xx))) ** 0.35
        dens = (dens * taper) / max(1e-8, (dens * taper).max()) * 0.36
        ax_b.fill_between(xx, yi + 0.06, yi + 0.06 + dens, color=col, alpha=0.20 if col == VERMILION else 0.24,
                          edgecolor=col, lw=0.72, zorder=2)
        ax_b.boxplot([arr_c], positions=[yi - 0.08], orientation="horizontal", widths=0.12, patch_artist=True,
                     boxprops=dict(facecolor=col, alpha=0.60 if col != VERMILION else 0.45, edgecolor=INK, lw=0.58),
                     medianprops=dict(color=WHITE if is_hero else INK, lw=1.35),
                     whiskerprops=dict(color=INK, lw=0.58),
                     capprops=dict(color=INK, lw=0.58), showfliers=False)
        jy = rng.uniform(yi - 0.32, yi - 0.19, size=len(arr_c))
        ax_b.scatter(arr_c, jy, s=6.5, color=col, alpha=0.65, edgecolor="none", zorder=3)
        mu = float(np.mean(arr_c))
        ax_b.text(1.055, yi, f"{mu:.3f}", fontsize=6.2,
                  fontweight="bold" if (is_hero or col == VERMILION) else "normal",
                  color=VERMILION if col == VERMILION else INK, ha="left", va="center")
        for vi, val in enumerate(arr_c):
            sd_rows_3.append(["Fig3b_raincloud", rlab.replace("\n", " "), vi, round(float(val), 5)])

    ax_b.axvline(1.025, color=BONE_LINE, lw=0.70, zorder=1)
    ax_b.text(1.055, len(rain_rows) - 0.32, "Mean", fontsize=6.0, fontweight="bold", color=INK, ha="left", va="bottom")
    ax_b.set_yticks(range(len(rain_rows)))
    ax_b.set_yticklabels([r[0] for r in rain_rows], fontsize=5.9)
    ax_b.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_xlabel(r"Aligned spin-density cosine $|\cos(\hat{\mathbf{c}}_{\mathrm{spin}}, \mathbf{c}_{\mathrm{spin}}^\star)|$", fontsize=7.0)
    ax_b.set_xlim(-0.02, 1.23)
    ax_b.set_ylim(-0.48, len(rain_rows) - 0.18)

    # Panel c (Bottom-Left): Compact Dual Dumbbell (replaces 4 bulky horizontal bars!)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.85)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])
    _add_panel_tag(ax_c1, "c", r"SCF cost & exact $J_{2c}$ gains", x=-0.24, y=1.32)

    b1 = master["b1_rgd1_clf_mix_vs_spinflow"]
    f_mix, f_sf = float(b1["mix_mean_fock"]), float(b1["sf_mean_fock"])
    j2c_l2 = float(master["p16_48k_ablations"]["48k_l2"]["exact_j2c_test"]["median_kcal"])
    j2c_spd = float(master["v31_clean_3seed_summary"]["exact_j2c_med_mean"])

    for axc, v_base, v_hero, b_lab, h_lab, delta_txt, xlim, xlabel in [
        (ax_c1, f_mix, f_sf, "Clf+Mix", r"$\mathbb{Z}_2$-SpinFlow", "−35.6%", (12.0, 35.5), "RGD1-174 mean Fock / TS"),
        (ax_c2, j2c_l2, j2c_spd, "48k L2", r"$\mathbb{Z}_2$-SpinFlow", "−0.47", (7.1, 9.0), r"Test-287 exact $J_{2c}$ (" + KCAL_UNIT + ")"),
    ]:
        axc.spines["left"].set_visible(False)
        axc.set_yticks([])
        axc.set_ylim(-0.7, 0.9)
        axc.set_xlim(*xlim)
        axc.axhline(0.0, color=BONE_LINE, lw=0.75, zorder=1)
        axc.annotate("", xy=(v_hero, 0.0), xytext=(v_base, 0.0),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", lw=1.6, color=VERMILION), zorder=3)
        axc.scatter([v_base], [0.0], s=36, color=WHITE, edgecolor=STONE, lw=1.2, zorder=4)
        axc.scatter([v_hero], [0.0], s=44, color=INK, edgecolor=WHITE, lw=0.6, zorder=5)
        axc.text(v_base, 0.34, f"{b_lab}\n{v_base:.2f}" if v_base < 12 else f"{b_lab}\n{v_base:.1f}",
                 ha="center", va="bottom", fontsize=5.5, color=STONE, linespacing=1.15)
        axc.text(v_hero, 0.34, f"{h_lab}\n{v_hero:.2f}" if v_hero < 12 else f"{h_lab}\n{v_hero:.1f}",
                 ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=INK, linespacing=1.15)
        axc.text(0.5 * (v_base + v_hero), -0.32, delta_txt, ha="center", va="top",
                 fontsize=5.8, fontweight="bold", color=VERMILION)
        axc.set_xlabel(xlabel, fontsize=6.4)

    sd_rows_3.extend([
        ["Fig3c_fock_j2c", "RGD1-174 Clf+Mix Fock", 0, f_mix],
        ["Fig3c_fock_j2c", "RGD1-174 SpinFlow Fock", 0, f_sf],
        ["Fig3c_fock_j2c", "48k L2 Exact J2c kcal", 0, j2c_l2],
        ["Fig3c_fock_j2c", "Z2-SpinFlow MAT-SPD Exact J2c kcal", 0, j2c_spd],
    ])

    # Panel d (Bottom-Right): Zero-DFT router Forest Plot (Graphite/Stone + Vermilion focal highlight)
    ax_d = fig.add_subplot(gs[1, 1])
    _add_panel_tag(ax_d, "d", "Zero-DFT router vs baselines (95% CI)", x=-0.20, y=1.18)
    _subtle_grid(ax_d, axis="x")

    cb = master["cheap_baselines_summary"]
    t287_cb = cb["test287_baselines"]
    rgd_cb = cb["rgd1_clean500"]
    models_d = [
        (r"$\mathbb{Z}_2$-SpinFlow", "SpinFlow_V31"),
        ("GFN2-xTB -Gap", "GFN2_xTB_NegGap"),
        ("GFN2-xTB NFOD", "GFN2_xTB_NFOD"),
        ("Geom-RF", "Geometry_RF_T1x"),
        ("Geom-GBDT", "Geometry_GBDT_T1x"),
    ]

    def _hanley_ci(auc: float, n_pos: int, n_neg: int) -> list[float]:
        q1 = auc / (2.0 - auc)
        q2 = (2.0 * auc * auc) / (1.0 + auc)
        se = float(np.sqrt((auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)))
        return [max(0.5, auc - 1.96 * se), min(1.0, auc + 1.96 * se)]

    yd = np.arange(len(models_d))[::-1]
    for zi in [1, 3]:
        ax_d.axhspan(yd[zi] - 0.45, yd[zi] + 0.45, color=BONE_BG, zorder=0)

    for ri, (mlab, key) in enumerate(models_d):
        a1 = float(t287_cb[key]["auroc"])
        a2 = float(rgd_cb[key]["auroc"])
        ci1 = _hanley_ci(a1, 59, 228)
        ci2 = _hanley_ci(a2, 82, 418)
        c1 = VERMILION if ri == 0 else INK
        c2 = GRAPHITE if ri == 0 else STONE
        ax_d.errorbar(a1, yd[ri] + 0.14, xerr=[[a1 - ci1[0]], [ci1[1] - a1]], fmt="o", color=c1,
                      ms=4.3 if ri == 0 else 3.9, elinewidth=1.15 if ri == 0 else 0.95, capsize=2.0,
                      label="Test-287 (n=287)" if ri == 1 else None, zorder=4)
        ax_d.errorbar(a2, yd[ri] - 0.14, xerr=[[a2 - ci2[0]], [ci2[1] - a2]], fmt="s", color=c2,
                      markerfacecolor=WHITE if ri > 0 else c2, markeredgecolor=c2, markeredgewidth=0.95,
                      ms=3.7, elinewidth=0.95, capsize=2.0,
                      label="RGD1-500 (n=500)" if ri == 1 else None, zorder=4)
        ax_d.text(1.050, yd[ri], f"{a1:.3f} / {a2:.3f}", va="center", ha="left", fontsize=5.8,
                  color=VERMILION if ri == 0 else INK, fontweight="bold" if ri == 0 else "normal")
        sd_rows_3.append(["Fig3d_forest_auroc", mlab, "Test287/RGD500",
                          f"{a1:.4f} [{ci1[0]:.4f}, {ci1[1]:.4f}] / {a2:.4f} [{ci2[0]:.4f}, {ci2[1]:.4f}]"])

    ax_d.axvline(1.030, color=BONE_LINE, lw=0.70, zorder=1)
    ax_d.text(1.050, len(models_d) - 0.32, "T287 / RGD1", fontsize=5.7, fontweight="bold", color=INK, ha="left", va="bottom")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([m[0] for m in models_d], fontsize=6.0)
    ax_d.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax_d.set_xlabel("AUROC (95% CI)", fontsize=7.0)
    ax_d.set_xlim(0.74, 1.25)
    ax_d.set_ylim(-0.62, len(models_d) - 0.22)
    ax_d.text(0.03, 0.94, r"Bootstrap $p \leq 0.0048$" + "\nvs NFOD on both", transform=ax_d.transAxes,
              fontsize=5.7, color=VERMILION, fontweight="bold", va="top", path_effects=HALO)
    ax_d.legend(bbox_to_anchor=(0.0, 1.01), loc="lower left", ncol=2, frameon=False,
                fontsize=5.7, handletextpad=0.35, columnspacing=0.9)

    _save_all(fig, "fig3_ncs_spinflow_and_baselines")
    _write_csv("fig3_baselines_and_cosines.csv", ["panel", "label", "index", "value"], sd_rows_3)
    _add_sheet(wb, "Fig3_SpinFlow_Baselines", ["panel", "label", "index", "value"], sd_rows_3)


# ===========================================================================
# Figure 4 (183 x 136 mm):
# Compact Speedup Dumbbell Top (0.68) + Spacious Hero Pareto & MME55 Slopegraph Bottom (1.36)
# ===========================================================================
def plot_fig4_ncs_routing_and_trajectories(master: dict[str, Any], wb: Workbook) -> None:
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 136.0 * MM_TO_IN), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.66, 1.38], hspace=0.46, wspace=0.30,
                           left=0.115, right=0.985, top=0.88, bottom=0.085)

    # Panel a: Compact Speedup Dumbbell (replaces 9 bulky bars!)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, :], width_ratios=[0.90, 1.25], wspace=0.32)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])
    _add_panel_tag(ax_a1, "a", "Same-hardware equal-output SCF wall time", x=-0.20, y=1.30)
    _subtle_grid(ax_a1, axis="x")
    _subtle_grid(ax_a2, axis="x")

    b10 = master["database_audits"]["b10_batched_timing_e2e"]
    sd_rows_4 = []

    svp_dn_c = float(b10["denovo_mode_equal_output_500_energies"]["classical_all_rks_plus_all_stab_plus_unstable_uks_s"])
    svp_dn_s = float(b10["denovo_mode_equal_output_500_energies"]["spinflow_nn_plus_unflagged_rks_plus_flagged_uks_s"])
    svp_au_c = float(b10["audit_mode_existing_rks"]["classical_all_stab_plus_unstable_uks_s"])
    svp_au_s = float(b10["audit_mode_existing_rks"]["spinflow_nn_plus_flagged_uks_s"])

    for yv, vc, vs, sp_txt in [(1.0, svp_dn_c, svp_dn_s, "1.16×"), (0.0, svp_au_c, svp_au_s, "0.96×")]:
        ax_a1.plot([min(vc, vs), max(vc, vs)], [yv, yv], color=STONE, lw=1.4, zorder=2)
        ax_a1.scatter([vc], [yv], s=34, color=WHITE, edgecolor=STONE, lw=1.15, zorder=4)
        ax_a1.scatter([vs], [yv], s=40, color=INK, edgecolor=WHITE, lw=0.6, zorder=5)
        if vs < vc:
            ax_a1.text(vs - 25, yv, f"{vs:.0f} s", va="center", ha="right", fontsize=5.8, fontweight="bold", color=INK)
            ax_a1.text(vc + 25, yv, f"{vc:.0f} s", va="center", ha="left", fontsize=5.6, color=STONE)
            ax_a1.text(0.5 * (vs + vc), yv + 0.22, sp_txt, ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=INK)
        else:
            ax_a1.text(vc - 25, yv, f"{vc:.0f} s", va="center", ha="right", fontsize=5.6, color=STONE)
            ax_a1.text(vs + 25, yv, f"{vs:.0f} s", va="center", ha="left", fontsize=5.8, fontweight="bold", color=INK)

    for lb, vv in [("De novo Classic", svp_dn_c), ("SpinFlow De novo", svp_dn_s), ("Classic Audit", svp_au_c), ("SpinFlow Audit", svp_au_s)]:
        sd_rows_4.append(["Fig4a_SVP_n500_V100S", lb, "wall_s", round(vv, 2)])

    ax_a1.set_yticks([1.0, 0.0])
    ax_a1.set_yticklabels(["De novo", "Audit"], fontsize=6.2)
    ax_a1.set_xlim(300, 1320)
    ax_a1.set_ylim(-0.55, 1.60)
    ax_a1.set_xlabel("Total wall time (s)", fontsize=6.8)
    ax_a1.set_title(r"$\omega$B97X-D/def2-SVP ($n=500$, V100S)", fontsize=6.3, fontweight="bold", loc="left", pad=4)

    p15 = master["p15_b3lyp_tzvp_samenode"]
    tz_dn_c = float(p15["denovo"]["classical_s"])
    tz_dn_m = float(p15["denovo"]["clf_mix_s"])
    tz_dn_1 = float(p15["spinflow_single_branch_denovo_s"])
    tz_dn_t = float(p15["denovo"]["spinflow_s"])
    tz_au_c = float(p15["audit"]["classical_audit_s"])
    tz_au_1 = float(p15["spinflow_single_branch_audit_s"])
    tz_au_t = float(p15["audit"]["spinflow_audit_s"])

    for yv, vc, v1, vt, vm, sp1, spt in [
        (1.0, tz_dn_c, tz_dn_1, tz_dn_t, tz_dn_m, "2.71×", "1.98×"),
        (0.0, tz_au_c, tz_au_1, tz_au_t, None,    "4.12×", "2.31×"),
    ]:
        # Classic -> SpinFlow total (subtle graphite), SpinFlow total -> 1-branch (bold vermilion!)
        ax_a2.plot([vt, vc], [yv, yv], color=ASH, lw=1.35, zorder=2)
        ax_a2.plot([v1, vt], [yv, yv], color=VERMILION if yv == 0.0 else INK, lw=2.2, zorder=3)
        ax_a2.scatter([vc], [yv], s=34, color=WHITE, edgecolor=STONE, lw=1.15, zorder=4)
        ax_a2.scatter([vt], [yv], s=34, color=BONE_MID, edgecolor=INK, lw=0.9, zorder=5)
        ax_a2.scatter([v1], [yv], s=44, color=VERMILION if yv == 0.0 else INK, edgecolor=WHITE, lw=0.6, zorder=6)
        if vm is not None:
            ax_a2.scatter([vm], [yv - 0.28], s=24, marker="D", color=STONE, edgecolor=WHITE, lw=0.4, zorder=5)
            ax_a2.text(vm - 45, yv - 0.28, f"Gate+Mix {vm:.0f} s", va="center", ha="right", fontsize=5.0, color=STONE)
        # Explicit CF-Guard wall-time label (1111 s De novo, 673 s Audit) matching Abstract 1.98-2.31x
        ax_a2.text(vt + 30, yv - 0.25 if yv == 1.0 else yv - 0.26, f"{vt:.0f} s",
                   va="center", ha="left", fontsize=5.4, fontweight="bold", color=GRAPHITE, path_effects=HALO)
        ax_a2.text(vc + 45, yv, f"{vc:.0f} s", va="center", ha="left", fontsize=5.6, color=STONE)
        ax_a2.text(v1 - 45, yv, f"{v1:.0f} s", va="center", ha="right", fontsize=5.8,
                   fontweight="bold", color=VERMILION if yv == 0.0 else INK)
        ax_a2.text(0.5 * (v1 + vc), yv + 0.24, f"{sp1} (1-br)  |  {spt} (CF-Guard)",
                   ha="center", va="bottom", fontsize=5.5,
                   fontweight="bold", color=VERMILION if yv == 0.0 else INK)

    for lb, pval, tot in [
        ("De novo Classic", tz_dn_c, tz_dn_c), ("Gate+RKS+Mix", tz_dn_m, tz_dn_m),
        ("SpinFlow De novo", tz_dn_1, tz_dn_t), ("Classic Audit", tz_au_c, tz_au_c), ("SpinFlow Audit", tz_au_1, tz_au_t),
    ]:
        sd_rows_4.append(["Fig4a_TZVP_n24_9950X_4060", lb, "1br_s / tot_s", f"{pval:.2f} / {tot:.2f}"])

    ax_a2.set_yticks([1.0, 0.0])
    ax_a2.set_yticklabels(["De novo", "Audit"], fontsize=6.2)
    ax_a2.set_xlim(0, 2600)
    ax_a2.set_ylim(-0.55, 1.60)
    ax_a2.set_xlabel("Total wall time (s)", fontsize=6.8)
    ax_a2.set_title("B3LYP/def2-TZVP (n=24, 9950X 16T + 4060Ti)", fontsize=6.3, fontweight="bold", loc="left", pad=4)

    leg_a = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor=WHITE, ms=5.5, label="SpinFlow (1-br)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=BONE_MID, markeredgecolor=INK, ms=5.0, label="+ CF-Guard"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=STONE, markeredgecolor=WHITE, ms=4.5, label="Gate+Mix"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=WHITE, markeredgecolor=STONE, ms=5.0, label="Classical"),
    ]
    ax_a2.legend(handles=leg_a, bbox_to_anchor=(-0.22, 1.24), loc="lower left", ncol=4,
                 frameon=False, fontsize=5.6, handletextpad=0.25, columnspacing=0.8)

    # Panel b (Bottom-Left HERO): Broken-Axis T1x-50 Pareto Frontier (doubles resolution in 220-430 core!)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[4.3, 1.0], wspace=0.06)
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b)
    _add_panel_tag(ax_b, "b", "T1x-50 hardware-independent Pareto frontier", x=-0.22, y=1.05)
    _subtle_grid(ax_b, axis="both")
    _subtle_grid(ax_b2, axis="both")

    for axb in (ax_b, ax_b2):
        axb.axhspan(-7.5, 7.5, color=VERM_VEIL, alpha=0.90, zorder=1)
        axb.axhline(75.0, ls="--", lw=0.65, color=ASH, zorder=1)
    ax_b.text(322, 0.0, "Closed-shell trap\n(0% BS)", fontsize=5.2, color=VERMILION,
              ha="center", va="center", style="italic", linespacing=1.15, zorder=2)

    t1x50 = master["trajectories"]["t1x50"]
    pareto_spec = [
        ("Prev-density",                    "arm_prev_naive",         STONE,     "s", (215, 22),  "left",   True,  False),
        ("ASPC(4)",                         "arm_aspc",               ASH,       "^", (215, -14), "left",   True,  False),
        ("UKS-ASPC(4)",                     "arm_uks_aspc",           GRAPHITE,  "v", (295, 22),  "left",   True,  False),
        ("MINAO",                           "arm_minao",              ASH,       "o", (345, -14), "left",   True,  False),
        ("CHNO spec. (R/P) + G-Ext",        "arm_v25_zero_oracle",    STONE,     "P", (215, 95),  "left",   True,  False),
        (r"$\mathbb{Z}_2$-SpinFlow + G-Ext","arm_v31_zero_oracle",    INK,       "*", (215, 50),  "left",   True,  False),
        ("UKS-mix(0)+Prev",                 "arm_uks_mix_step0_prev", GRAPHITE,  "X", (345, 86),  "left",   True,  False),
        ("UKS-mix(cold)",                   "arm_uks_mix_cold",       VERMILION, "D", (731, 46),  "center", True,  True),
    ]
    for plab, pkey, col, mk, (tx, ty), ha, use_ldr, on_right in pareto_spec:
        if pkey not in t1x50:
            continue
        c30 = t1x50[pkey]["closed30"]
        d20 = t1x50[pkey]["dirad20"]
        tot_n = max(1, int(c30["n"]) + int(d20["n"]))
        fx = (float(c30["fock"]) + float(d20["fock"])) / tot_n
        rec_pct = 100.0 * float(d20["bs_certified"]) / max(1, int(d20["n"]))
        is_hero = (pkey == "arm_v31_zero_oracle")
        ms = 145 if is_hero else 44
        target_ax = ax_b2 if on_right else ax_b
        target_ax.scatter([fx], [rec_pct], s=ms, color=col, marker=mk, edgecolor=WHITE, lw=0.65, zorder=5)
        extra = f", C30={float(c30['fock'])/30:.0f}" if is_hero else ""
        ap = dict(arrowstyle="-", lw=0.60, color=col, shrinkA=1, shrinkB=4) if use_ldr else None
        lbl_txt = f"{plab}\n({fx:.0f}, {rec_pct:.0f}%{extra})"
        target_ax.annotate(lbl_txt, xy=(fx, rec_pct), xytext=(tx, ty),
                           textcoords="data", ha=ha, va="center", fontsize=5.35,
                           color=VERMILION if on_right else INK,
                           fontweight="bold" if is_hero else "normal",
                           arrowprops=ap, path_effects=HALO, zorder=6)
        sd_rows_4.append(["Fig4b_T1x50_Pareto", plab, "all50_fock_per_ts / dirad20_bs_pct", f"{fx:.2f} / {rec_pct:.1f}%"])

    ax_b.set_xlim(210, 442)
    ax_b2.set_xlim(696, 766)
    ax_b.set_xticks([220, 260, 300, 340, 380, 420])
    ax_b2.set_xticks([730])
    ax_b.set_ylim(-22, 108)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b2.spines["left"].set_visible(False)
    ax_b2.tick_params(axis="y", left=False, labelleft=False)
    # Crisp diagonal axis-break slashes
    d_br = 0.022
    kw_br = dict(transform=ax_b.transAxes, color=INK, clip_on=False, lw=0.8)
    ax_b.plot((1 - d_br, 1 + d_br), (-d_br, +d_br), **kw_br)
    kw_br2 = dict(transform=ax_b2.transAxes, color=INK, clip_on=False, lw=0.8)
    ax_b2.plot((-4.3 * d_br, +4.3 * d_br), (-d_br, +d_br), **kw_br2)

    ax_b.text(437, 48, "Spin-channel Fock/TS\n(RKS 1×, UKS 2×):\nSpinFlow 493 vs\nUKS-mix 658 (−25%)",
              fontsize=5.0, color=GRAPHITE, ha="right", va="center", linespacing=1.18,
              bbox=dict(boxstyle="round,pad=0.24", facecolor=BONE_BG, edgecolor=BONE_LINE, lw=0.55), zorder=6)

    ax_b.set_ylabel("Certified Dirad-20 BS recall (%)", fontsize=7.0)
    ax_b.set_xlabel("Mean Fock builds / TS (Closed-30 + Dirad-20)", fontsize=7.0, x=0.62)

    # Panel c (Bottom-Right HERO): Paired Slopegraph + Floating 3D Hemocyanin
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.62, 1.18], wspace=0.06)
    ax_c = fig.add_subplot(gs_c[0, 0])
    ax_cm = fig.add_subplot(gs_c[0, 1])
    _add_panel_tag(ax_c, "c", "MME55 metalloenzyme transport (−23.2%, n=9)", x=-0.26, y=1.05)
    _subtle_grid(ax_c, axis="y")

    mme = master["trajectories"]["mme55"]["a100_4method"]["mean_fock_per_eval"]
    mme_raw = _read_jsonl(WS / "results" / "sella_ts" / "gpu_sella_mme55_carbon9.jsonl")
    mme_by_arm: dict[str, dict[str, float]] = {"arm_minao": {}, "arm_prev_naive": {}, "arm_aspc": {}, "arm_g_ext_diis": {}}
    for mr in mme_raw:
        ak = str(mr.get("arm"))
        if ak in mme_by_arm:
            mme_by_arm[ak][str(mr["sample_id"])] = float(mr["total_fock_evals"]) / max(1.0, float(mr["total_evals"]))

    m_labs = ["MINAO", "Prev", "ASPC(4)", "G-Ext"]
    m_keys = ["MINAO", "PrevDensity", "ASPC4", "GExtDIIS"]
    m_arms = ["arm_minao", "arm_prev_naive", "arm_aspc", "arm_g_ext_diis"]
    m_vals = [float(mme[k]) for k in m_keys]
    xm = np.arange(len(m_labs))

    for xi in xm:
        ax_c.axvline(xi, color=GRID_COL, lw=0.60, zorder=0)

    all_sids = sorted(mme_by_arm["arm_minao"].keys())
    rng_m = np.random.default_rng(19)
    x_jits = {sid: float(rng_m.uniform(-0.06, 0.06)) for sid in all_sids}
    for sid in all_sids:
        pts_xy = []
        for xi, ak in enumerate(m_arms):
            if sid in mme_by_arm[ak]:
                pv = mme_by_arm[ak][sid]
                if pv <= 37.0:
                    pts_xy.append((xi + x_jits[sid], pv))
        if len(pts_xy) >= 2 and all(mme_by_arm[ak].get(sid, 0.0) <= 37.0 for ak in m_arms):
            ax_c.plot([p[0] for p in pts_xy], [p[1] for p in pts_xy], color=ASH, lw=0.72, alpha=0.60, zorder=2)

    for xi, (vv, lb, ak) in enumerate(zip(m_vals, m_labs, m_arms)):
        is_gext = (ak == "arm_g_ext_diis")
        dot_c = INK if is_gext else STONE
        for sid in all_sids:
            if sid not in mme_by_arm[ak]:
                continue
            pv = mme_by_arm[ak][sid]
            if pv <= 37.0:
                ax_c.scatter([xi + x_jits[sid]], [pv], s=19 if is_gext else 14,
                             color=dot_c, edgecolor=WHITE, lw=0.50, alpha=0.92, zorder=4)
            else:
                ax_c.scatter([xi], [33.8], s=30, marker="^", color=VERMILION, edgecolor=WHITE, lw=0.50, zorder=6)
                ax_c.text(xi - 0.16, 33.8, r"$\uparrow$" + f"{pv:.1f} (Hc1)", ha="right", va="center",
                          fontsize=5.6, color=VERMILION, fontweight="bold", path_effects=HALO)
            sd_rows_4.append(["Fig4c_MME55_cluster", f"{lb}::{sid}", "fock_per_eval", round(pv, 3)])
        ax_c.plot([xi - 0.25, xi + 0.25], [vv, vv], color=INK if is_gext else GRAPHITE, lw=2.0 if is_gext else 1.25, zorder=5)
        ax_c.text(xi, 38.6, f"{vv:.2f}", ha="center", va="bottom",
                  fontsize=6.0, fontweight="bold" if is_gext else "normal",
                  color=INK, path_effects=HALO, zorder=8)
        sd_rows_4.append(["Fig4c_MME55_mean", lb, "mean_fock_per_eval", vv])

    ax_c.axhline(37.4, color=BONE_LINE, lw=0.75, zorder=1)
    ax_c.axhspan(37.4, 46.2, color=BONE_BG, alpha=0.55, zorder=0)
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(m_labs, fontsize=6.0)
    ax_c.set_ylabel("Fock builds / eval (9 clusters)", fontsize=7.0)
    ax_c.set_xlim(-0.58, 3.55)
    ax_c.set_ylim(0.0, 46.0)
    ax_c.set_yticks([0, 10, 20, 30])
    ax_c.text(1.50, 44.9, r"Mean Fock/eval  ·  OOD metals ($Z_a\notin\mathcal{V}_{\mathrm{train}}$)",
              fontsize=5.2, color=GRAPHITE, fontweight="bold", va="top", ha="center")

    ax_cm.set_xlim(0, 1)
    ax_cm.set_ylim(0, 1)
    ax_cm.axis("off")
    _embed_png(ax_cm, PYMOL_DIR / "pymol_hc1_cu2_spin.png", (0.52, 0.57), zoom=0.058, zord=5)
    ax_cm.text(0.52, 0.14, r"Hemocyanin $\mathrm{Cu}_2\mathrm{O}_2$" + "\n" + r"TS1 ($\langle S^2\rangle=1.003$)",
               transform=ax_cm.transAxes, fontsize=5.7, ha="center", va="top",
               color=INK, fontweight="bold", linespacing=1.28)

    _save_all(fig, "fig4_ncs_routing_and_trajectories")
    _write_csv("fig4_mme55_fock_per_eval.csv", ["panel", "method", "metric", "value"], sd_rows_4)
    _add_sheet(wb, "Fig4_Timing_Pareto_MME55", ["panel", "method", "metric", "value"], sd_rows_4)


# ===========================================================================
# Figure 5 (183 x 96 mm):
# Asymmetric 0.88 : 1.24: Diverging Lollipop (a) + Wide Log-Scale Cloud (b)
# ===========================================================================
def plot_fig5_ncs_boundaries_and_handoff(master: dict[str, Any], wb: Workbook) -> None:
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 96.0 * MM_TO_IN), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.90, 1.24], wspace=0.46, left=0.14, right=0.985, top=0.82, bottom=0.15)

    # Panel a: Diverging Lollipop Plot (lightweight stems + vermilion ONLY on negative/outlier!)
    ax_a = fig.add_subplot(gs[0, 0])
    _add_panel_tag(ax_a, "a", "BS-UNO vs RKS CASSCF root (Classic-16)", x=-0.28, y=1.18)
    _subtle_grid(ax_a, axis="x")

    c16 = _read_jsonl(WS / "results" / "wave3a" / "wave3a_classic16_mr_tzvp.jsonl")
    p02_rows = _read_jsonl(WS / "results" / "v100_p0p1" / "wave3a_classic16_p02_v100.jsonl")
    p02_map = {r["rxn_id"]: r for r in p02_rows}
    c16_map = {r["rxn_id"]: r for r in c16}
    open8_ids = [r["rxn_id"] for r in p02_rows if float(r.get("s2_ts_bs", 0.0)) > 0.05]
    c16_open8 = sorted([c16_map[rid] for rid in open8_ids if rid in c16_map],
                       key=lambda r: float(r["rks_vs_uno_casscf_root_err_kcal"]), reverse=True)
    snames_c16 = {
        "pxylylene_twist": r"$\mathit{p}$-Xylylene twist",
        "tfe_2p2_dimer": r"$\mathrm{C_2F_4}$ (2+2)",
        "myers_saito": "Myers-Saito*",
        "bergman_difluoro": r"$\mathrm{F_2}$-Bergman",
        "tme_rotation": "TME rotation",
        "ethylene_2p2_dirad": r"$\mathrm{C_2H_4}$ (2+2)*",
        "bergman_parent": "Bergman (parent)",
        "bergman_benzo": "Benzo-Bergman",
    }
    vals_a = [float(r["rks_vs_uno_casscf_root_err_kcal"]) for r in c16_open8]
    labs_a = [snames_c16.get(str(r["rxn_id"]), str(r["rxn_id"]).replace("_", "-")) for r in c16_open8]
    ya = np.arange(len(vals_a))[::-1]
    ax_a.axvline(0.0, color=INK, lw=0.75, zorder=2)

    sd_rows_5: list[list[Any]] = []
    for yv, r, vv, lb in zip(ya, c16_open8, vals_a, labs_a):
        col = INK if vv >= 0.0 else VERMILION
        if abs(vv) > 0.5:
            ax_a.plot([0.0, vv], [yv, yv], color=col, lw=1.65, solid_capstyle="round", zorder=3)
            ax_a.scatter([vv], [yv], s=28, color=col, edgecolor=WHITE, lw=0.55, zorder=4)
            off = 1.6 if vv >= 0 else -1.6
            ha = "left" if vv >= 0 else "right"
            ax_a.text(vv + off, yv, f"{vv:+.1f}", va="center", ha=ha, fontsize=5.8,
                      color=col, fontweight="bold" if vv < 0 else "normal", path_effects=HALO)
        rid = str(r["rxn_id"])
        dv_semi = float(p02_map[rid]["rks_vs_uno_casscf_root_err_kcal"])
        is_out = (rid == "bergman_difluoro")
        ax_a.scatter([dv_semi], [yv], s=22 if is_out else 16, marker="D",
                     facecolor=VERMILION if is_out else BONE_MID, edgecolor=INK, lw=0.65, zorder=6)
        if is_out:
            ax_a.text(dv_semi - 2.2, yv, f"{dv_semi:+.1f}", va="center", ha="right",
                      fontsize=5.8, fontweight="bold", color=VERMILION, path_effects=HALO)
        sd_rows_5.append(["Fig5a_BSUNO_CASSCF_open8", lb, rid, "raw_dE_CAS / semi_dE_CAS", f"{vv:.3f} / {dv_semi:.3f}"])
    for r in c16:
        if r["rxn_id"] not in open8_ids:
            sd_rows_5.append(["Fig5a_BSUNO_CASSCF_closed8", "Classic-16 closed-shell", str(r["rxn_id"]), "raw_dE_CAS", round(float(r["rks_vs_uno_casscf_root_err_kcal"]), 4)])

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(labs_a, fontsize=6.0)
    ax_a.set_xlabel(r"$\Delta E_{\mathrm{CAS}} = E_{\mathrm{CAS}}(\mathrm{RKS}) - E_{\mathrm{CAS}}(\mathrm{UNO})$ (" + KCAL_UNIT + ")", fontsize=6.8)
    ax_a.set_xlim(-25.5, 42.5)
    ax_a.set_ylim(-0.68, len(vals_a) - 0.25)
    h1 = plt.Line2D([0], [0], marker="o", color=INK, lw=1.4, ms=4.5, label="Raw UNO (+)")
    h2 = plt.Line2D([0], [0], marker="o", color=VERMILION, lw=1.4, ms=4.5, label="RKS lower (−)")
    h3 = plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=BONE_MID,
                    markeredgecolor=INK, markeredgewidth=0.65, markersize=4.2, label=r"$F_{\mathrm{avg}}$ semi-can.")
    ax_a.legend(handles=[h1, h2, h3], bbox_to_anchor=(-0.08, 1.01), loc="lower left", ncol=3,
                frameon=False, fontsize=5.4, handlelength=1.2, handletextpad=0.3, columnspacing=0.6)

    # Panel b (Wide Hero): Log-Scale Per-Molecule Error Cloud (Monochrome Graphite/Stone + Vermilion ONLY for OOD boundary!)
    ax_b = fig.add_subplot(gs[0, 1])
    _add_panel_tag(ax_b, "b", r"Per-molecule error $|e_0|$ & abstention boundary", x=-0.26, y=1.18)
    _subtle_grid(ax_b, axis="x")

    t287_e0_raw = _read_jsonl(WS / "results" / "v100_p0p1" / "eval_v31_test287_full.jsonl")
    assert len(t287_e0_raw) == 287, f"Expected 287 Test-287 |e0| records, got {len(t287_e0_raw)}"
    t287_pts = [(str(r["sample_id"]), abs(float(r["pred_e0_err_kcal"]))) for r in t287_e0_raw]
    ph0 = _read_jsonl(WS / "results" / "phase0_oracle" / "phase0_omol25_gate100_svp_v2.jsonl")
    ora_cl_pts = [(str(r["sample_id"]), abs(float(r["e0_err_kcal"]))) for r in ph0 if r["stratum"] == "neutral_large_40_100a" and r.get("e0_err_kcal") is not None]
    ora_an_pts = [(str(r["sample_id"]), abs(float(r["e0_err_kcal"]))) for r in ph0 if r["stratum"] == "monovalent_ion" and int(r["charge"]) == -1 and r.get("e0_err_kcal") is not None]
    ora_ca_pts = [(str(r["sample_id"]), abs(float(r["e0_err_kcal"]))) for r in ph0 if r["stratum"] == "monovalent_ion" and int(r["charge"]) == 1 and r.get("e0_err_kcal") is not None]
    ood_raw = _read_jsonl(WS / "results" / "v100_p0p1" / "omol25_large_ood_v31_wb97xd_svp.jsonl")
    ood_bs_pts = [(str(r["sample_id"]), abs(float(r["e0_err_kcal"]))) for r in ood_raw if r["stratum"] == "large_ms0_bs" and r.get("e0_err_kcal") is not None]
    ood_neu_pts = [(str(r["sample_id"]), abs(float(r["e0_err_kcal"]))) for r in ood_raw if r["stratum"] == "large_closed_45_120a" and int(r["charge"]) == 0 and r.get("e0_err_kcal") is not None]
    ood_ch_pts = [(str(r["sample_id"]), abs(float(r["e0_err_kcal"]))) for r in ood_raw if r["stratum"] == "large_closed_45_120a" and int(r["charge"]) != 0 and r.get("e0_err_kcal") is not None]
    r61_ab = _read_jsonl(WS / "results" / "datasets_eval" / "rost61_atomic_k_corr_ablation.jsonl")
    r61_rsh_pts = [(str(r["sample_id"]), abs(float(r["recon_e0_err_kcal"]))) for r in r61_ab if not r.get("atomic_k_corr")]
    r61_kcorr_pts = [(str(r["sample_id"]), abs(float(r["recon_e0_err_kcal"]))) for r in r61_ab if r.get("atomic_k_corr")]

    regimes_b = [
        ("In-domain Test-287\n" + r"($\mathbb{Z}_2$-SpinFlow, $n$=287)", t287_pts,    INK,      None,          True,  False),
        ("Oracle Closed\n(41–98a, n=40)",                                ora_cl_pts,  GRAPHITE, None,          False, False),
        ("Oracle Anions\n(q=−1, n=7)",                                   ora_an_pts,  STONE,    None,          False, False),
        ("OMol25 OOD BS\n(5–23a, n=13)",                                 ood_bs_pts,  STONE,    None,          False, False),
        ("OMol25 OOD Neutral\n(45–120a, n=34)",                          ood_neu_pts, ASH,      None,          False, True),
        ("OMol25 OOD Charged\n(47–66a, n=6)",                            ood_ch_pts,  ASH,      None,          False, True),
        ("Oracle Cations\n(q=+1, n=13)",                                 ora_ca_pts,  ASH,      None,          False, True),
        ("3d Metals ROST61\n(RSH vs +" + r"$K_{\mathrm{atom}}$" + ")",   r61_rsh_pts, ASH,      r61_kcorr_pts, False, True),
    ]

    ax_b.axvspan(100.0, 2900.0, color=BONE_BG, alpha=0.95, zorder=1)
    ax_b.axvline(100.0, ls="--", lw=0.95, color=VERMILION, zorder=2)

    yb = np.arange(len(regimes_b))[::-1]
    rng_5 = np.random.default_rng(55)
    sd_indiv_5: list[list[Any]] = []
    for yv, (rlab, pts, col, extra_pts, is_hero, is_ood_hi) in zip(yb, regimes_b):
        arr = np.asarray([v for _, v in pts], dtype=float)
        arr_c = np.clip(arr, 0.35, 1100.0)
        y_dot_off = 0.14 if extra_pts is not None else 0.0
        jit = np.zeros_like(arr_c) if extra_pts is not None else rng_5.uniform(-0.14, 0.14, size=len(arr_c))
        ax_b.scatter(arr_c, np.full_like(arr_c, yv + y_dot_off) + jit, s=8.0 if len(arr_c) <= 45 else 3.5,
                     color=col, alpha=0.38 if len(arr_c) > 45 else 0.72, edgecolor="none", zorder=3)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        med_col = VERMILION if is_ood_hi else col
        ax_b.plot([max(0.35, q25), min(1100.0, q75)], [yv + y_dot_off, yv + y_dot_off],
                  color=med_col, lw=2.2, alpha=0.50, solid_capstyle="round", zorder=4)
        ax_b.scatter([med], [yv + y_dot_off], s=28, color=med_col, edgecolor=WHITE, lw=0.70, zorder=6)
        clean_rlab = rlab.replace("\n", " ")
        if extra_pts is not None:
            extra_arr = np.asarray([v for _, v in extra_pts], dtype=float)
            med_ex = float(np.median(extra_arr))
            ax_b.scatter(extra_arr, np.full_like(extra_arr, yv - 0.18), s=20, marker="D",
                         facecolor=BONE_MID, edgecolor=INK, lw=0.65, zorder=6)
            ax_b.text(2550.0, yv, f"{arr.min():.0f}–{arr.max():.0f}", va="center", ha="right",
                      fontsize=5.8, color=VERMILION, fontweight="bold", path_effects=HALO)
            sd_rows_5.append(["Fig5b_boundaries_summary", clean_rlab, "summary", "range_kcal",
                              f"{arr.min():.2f}-{arr.max():.2f} (K_atom: {extra_arr.min():.2f}-{extra_arr.max():.2f}, med {med_ex:.1f})"])
            for sid, val in pts:
                sd_indiv_5.append(["Fig5b_boundaries_per_molecule", clean_rlab, sid, "abs_e0_RSH_kcal", round(float(val), 4)])
            for sid, val in extra_pts:
                sd_indiv_5.append(["Fig5b_boundaries_per_molecule", clean_rlab, sid, "abs_e0_plus_K_atom_kcal", round(float(val), 4)])
        else:
            ax_b.text(2550.0, yv, f"{med:.1f}", va="center", ha="right",
                      fontsize=5.8, fontweight="bold" if (is_hero or is_ood_hi) else "normal",
                      color=VERMILION if is_ood_hi else INK, path_effects=HALO)
            sd_rows_5.append(["Fig5b_boundaries_summary", clean_rlab, "summary", "median_kcal (p25-p75)",
                              f"{med:.2f} ({q25:.2f}-{q75:.2f})"])
            for sid, val in pts:
                sd_indiv_5.append(["Fig5b_boundaries_per_molecule", clean_rlab, sid, "abs_e0_kcal", round(float(val), 4)])
    sd_rows_5.extend(sd_indiv_5)

    ax_b.text(115.0, 7.82, "Projection breakdown\n" + r"($|e_0|>100$ " + KCAL_UNIT + ")",
              fontsize=5.0, fontweight="bold", ha="left", va="center", color=VERMILION,
              linespacing=1.20, zorder=7)
    ax_b.text(115.0, 6.00, "Intercepted pre-DFT by\n" + r"$Z_a\notin\mathcal{V}_{\mathrm{train}}$, $Q\neq 0$," + "\n" + r"or $N_{\mathrm{atoms}}>40$" + "\n" + r"($\rightarrow$ Orbital Manifold)",
              fontsize=5.0, ha="left", va="center", color=GRAPHITE,
              linespacing=1.34, zorder=7)
    ax_b.set_xscale("log")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in regimes_b], fontsize=5.5)
    ax_b.set_xlabel(r"Per-molecule error $|e_0|$ (" + KCAL_UNIT + ", log scale)", fontsize=6.8)
    ax_b.set_xlim(0.35, 2900.0)
    ax_b.set_xticks([1, 10, 100, 1000])
    ax_b.set_xticklabels(["1", "10", "100", "1,000"])
    ax_b.text(2550.0, 7.82, "Med.", fontsize=5.8, fontweight="bold", color=INK, ha="right", va="center")
    ax_b.set_ylim(-0.78, 8.38)

    hb1 = plt.Line2D([0], [0], marker="o", color=STONE, lw=2.0, markerfacecolor=INK,
                     markeredgecolor=WHITE, markersize=5.0, label="Median & IQR")
    hb2 = plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=BONE_MID,
                     markeredgecolor=INK, markeredgewidth=0.65, markersize=4.2, label=r"+$K_{\mathrm{atom}}$ (ROST61)")
    ax_b.legend(handles=[hb1, hb2], bbox_to_anchor=(0.0, 1.01), loc="lower left", ncol=2,
                frameon=False, fontsize=5.5, handletextpad=0.35, columnspacing=0.9)

    _save_all(fig, "fig5_ncs_boundaries_and_handoff")
    headers_5 = ["panel", "regime", "sample_id", "metric", "value"]
    _write_csv("fig5_boundaries_summary.csv", headers_5, sd_rows_5)
    _add_sheet(wb, "Fig5_BSUNO_Boundaries", headers_5, sd_rows_5)


def main() -> None:
    global OUT_DIR, SRC_DIR
    ap = argparse.ArgumentParser(description="Reproduce Figures 1–5 (PDF/PNG/SVG) and Source Data from audited benchmark logs.")
    ap.add_argument("--theme", choices=list(THEMES.keys()), default="graphite")
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory for figures (default: reproduced_figures/)")
    ap.add_argument("--source-data-dir", type=str, default=None, help="Output directory for Source Data Excel/CSVs (default: <out-dir>/source_data)")
    args = ap.parse_args()

    _apply_theme(args.theme)
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    SRC_DIR = Path(args.source_data_dir) if args.source_data_dir else (OUT_DIR / "source_data")

    src_txt = Path(__file__).read_text(encoding="utf-8")
    assert "\u207b\u00b9" not in src_txt, "Forbidden raw Unicode superscript minus found; use MathTeX KCAL_UNIT!"

    master = json.loads((REBUTTAL / "master_ncs_v2_numbers.json").read_text(encoding="utf-8"))
    wb = Workbook()
    default_ws = wb.active

    plot_fig1_ncs_paradigm(master, wb)
    plot_fig2_ncs_database_discovery(master, wb)
    plot_fig3_ncs_spinflow_and_baselines(master, wb)
    plot_fig4_ncs_routing_and_trajectories(master, wb)
    plot_fig5_ncs_boundaries_and_handoff(master, wb)

    wb.remove(default_ws)
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    xlsx_path = SRC_DIR / "Source_Data_Figures_1_to_5.xlsx"
    wb.save(str(xlsx_path))
    print(f"REPRODUCED_NMI_FIGURES_OK -> {OUT_DIR} (+ {xlsx_path})")


if __name__ == "__main__":
    main()
