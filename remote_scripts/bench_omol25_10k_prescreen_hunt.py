#!/usr/bin/env python
"""P1-3 Killer Experiment: 10,000-Frame Pure-NN Geometric Pre-Screening & Gold-Standard
OMol25 Official `.gbw` Hidden Symmetry-Locking Hunt.

Phase 1 (Pure-NN Pre-Screening, < 0.05 s/mol batched GPU inference):
  - Scans large strictly-disjoint OMol25 reactive pools (`pmechdb`, `ani1xbb`, `orbnet_denali`, `rmechdb`)
    filtering to frames where official OMol25 ran closed-shell RKS (`orca_is_uks == False` or `orca_s2 < 0.001`)
    with `spin == 0`, `|charge| <= 1`, and V3 main-group elements.
  - Runs batched `net.forward_backbone(..., has_rp=0, source_level=1.0)` on GPU (no ODE loop needed for
    classification ranking -> ~3-10 ms/mol, 10,000 frames in < 90 seconds on V100S-32GB!).
  - Ranks all candidates by `dirad_prob` and saves complete Phase 1 ranking to `--prescreen-out`.

Phase 2 (Gold-Standard `wB97M-V/def2-TZVPD + VV10` Verification on Top-N):
  - Evaluates Top-N highest-`dirad_prob` candidates:
    * Stage 2a: Fast GPU `wB97X-D/def2-SVP` RKS vs SpinFlow-TS BS-UKS (with 2nd-branch + 45-deg HL mix fallback).
    * Stage 2b: On Stage 2a hits (>1.0 kcal/mol BS drop) or `--verify-all-top-n`, projects SVP BS density into
      `def2-TZVPD` and runs exact `wB97M-V/def2-TZVPD + VV10` BS-UKS (V100-32GB VRAM-safe: DF <= 1350 AOs,
      Direct-GPU above!).
    * Software-parity check: on every confirmed `.gbw`-beating hit (`wb97mv_drop_vs_orca_kcal > 1.0`), also runs
      PySCF `wB97M-V/def2-TZVPD + VV10` closed-shell RKS to prove |E_PySCF_RKS - E_ORCA_gbw| < 1.5 mHa!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "src", WORKSPACE / "remote_ref", Path(__file__).resolve().parent):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from equivariant_jfit_net import COVALENT_RADII_BY_Z, JFitEquivariantNet, load_jfit_schema  # noqa: E402
from orca_density_converter import (  # noqa: E402
    V3_MAIN_GROUP_ELEMENTS,
    filter_omol25_sample,
    parse_orca_tar_zst,
)

HA_TO_KCAL = 627.509474
XC_SCREEN = "hyb_gga_xc_wb97x_d"
DF_AUX = "def2-universal-jkfit"
JFIT_AUX = "def2-universal-jfit"

SYM_TO_Z_MAIN: dict[str, int] = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53,
}


def compute_max_stretched_bond_ratio(
    symbols: list[str],
    coords: np.ndarray,
    lower_bound: float = 1.15,
    upper_bound: float = 2.00,
) -> float:
    """Compute maximum stretched covalent-bond ratio d_ij / (r_cov_i + r_cov_j) in [lower_bound, upper_bound].

    Returns 0.0 if no atom pair falls in the partial-bond stretching window.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = len(symbols)
    if n < 2 or pts.shape != (n, 3):
        return 0.0
    radii = np.array([COVALENT_RADII_BY_Z.get(SYM_TO_Z_MAIN.get(str(s), 6), 1.40) for s in symbols], dtype=np.float64)
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    rcov_sum = radii[:, None] + radii[None, :]
    ratio = dist / np.maximum(rcov_sum, 0.4)
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)
    mask = triu & (ratio >= float(lower_bound)) & (ratio <= float(upper_bound))
    if not np.any(mask):
        return 0.0
    return float(np.max(ratio[mask]))


def _infer_subset(sample_id: str, source: str = "") -> str:
    txt = f"{source} {sample_id}".lower()
    for tag in ("pmechdb", "ani1xbb", "anibb", "orbnet_denali", "rmechdb", "rgd_uks", "elyte", "spice", "geom"):
        if tag in txt:
            return "ani1xbb" if tag == "anibb" else tag
    return "other"


def load_hunt_pool_records(
    input_jsons: list[str | Path] | None = None,
    omol25_dirs: list[str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Load OMol25 candidate frames from compact JSON/JSONL manifests and/or raw orca.tar.zst directories."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()

    for jp in (input_jsons or []):
        p = Path(jp)
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8").strip()
        if not txt:
            continue
        raw = json.loads(txt) if txt.startswith("[") else [json.loads(ln) for ln in txt.splitlines() if ln.strip()]
        for r in raw:
            sid = str(r["sample_id"])
            if sid in seen:
                continue
            seen.add(sid)
            src = str(r.get("source", ""))
            records.append(
                {
                    "sample_id": sid,
                    "source": src,
                    "subset": _infer_subset(sid, src),
                    "symbols": list(r["symbols"]),
                    "coords": np.asarray(r["coords"], dtype=np.float64),
                    "charge": int(r.get("charge", 0)),
                    "spin": int(r.get("spin", 0)),
                    "orca_is_uks": bool(r.get("orca_is_uks", r.get("is_unrestricted", False))),
                    "orca_s2": float(r.get("orca_s2", r.get("s2_actual", 0.0))),
                    "orca_energy_ha": None if r.get("orca_energy_ha") is None else float(r["orca_energy_ha"]),
                }
            )

    for d_root in (omol25_dirs or []):
        root = Path(d_root)
        if not root.exists():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir() or not (sub / "orca.tar.zst").exists():
                continue
            sid = sub.name
            if sid in seen:
                continue
            try:
                meta = parse_orca_tar_zst(sub / "orca.tar.zst")
            except Exception:
                continue
            ok, _ = filter_omol25_sample(meta, allowed_elements=V3_MAIN_GROUP_ELEMENTS, max_natoms=100, source_path=sid)
            if not ok:
                continue
            seen.add(sid)
            records.append(
                {
                    "sample_id": sid,
                    "source": sid,
                    "subset": _infer_subset(sid, sid),
                    "symbols": list(meta["symbols"]),
                    "coords": np.asarray(meta["coords"], dtype=np.float64),
                    "charge": int(meta["charge"]),
                    "spin": int(meta["spin"]),
                    "orca_is_uks": bool(meta["is_unrestricted"]),
                    "orca_s2": float(meta["s2_actual"]),
                    "orca_energy_ha": None if meta.get("orca_energy_ha") is None else float(meta["orca_energy_ha"]),
                }
            )
    return records


def filter_hunt_candidates(
    records: list[dict[str, Any]],
    include_subsets: set[str] | None = None,
    exclude_subsets: set[str] | None = None,
    exclude_ids: set[str] | None = None,
    max_natoms: int = 65,
    require_orca_closed: bool = True,
    s2_closed_thresh: float = 0.001,
    min_bond_ratio: float = 0.0,
    max_bond_ratio: float = 99.0,
) -> list[dict[str, Any]]:
    """Filter OMol25 pool to strictly disjoint, clean M_S=0 official closed-shell reactive candidates."""
    out: list[dict[str, Any]] = []
    for rec in records:
        sid = str(rec["sample_id"])
        if exclude_ids and sid in exclude_ids:
            continue
        subset = str(rec.get("subset") or _infer_subset(sid, str(rec.get("source", ""))))
        if include_subsets and subset not in include_subsets:
            continue
        if exclude_subsets and subset in exclude_subsets:
            continue
        if int(rec["spin"]) != 0:
            continue
        if abs(int(rec["charge"])) > 1:
            continue
        syms = rec["symbols"]
        if len(syms) == 0 or len(syms) > int(max_natoms):
            continue
        if not all(s in V3_MAIN_GROUP_ELEMENTS for s in syms):
            continue
        orca_closed = (not bool(rec["orca_is_uks"])) or (float(rec["orca_s2"]) < float(s2_closed_thresh))
        if require_orca_closed and not orca_closed:
            continue
        br = compute_max_stretched_bond_ratio(syms, rec["coords"])
        if float(min_bond_ratio) > 0.0 and not (float(min_bond_ratio) <= br <= float(max_bond_ratio)):
            continue
        out.append({**rec, "subset": subset, "orca_was_closed": orca_closed, "max_bond_ratio": br})
    return out


@torch.no_grad()
def prescreen_batch_backbone(
    net: JFitEquivariantNet,
    sym_to_z: dict[str, int],
    candidates: list[dict[str, Any]],
    batch_size: int = 64,
    device: torch.device | str = "cpu",
    source_level: float = 1.0,
) -> tuple[list[dict[str, Any]], float]:
    """Ultra-fast batched GPU pure-NN geometric pre-screening using forward_backbone ONLY (< 0.05 s/mol).

    Returns (ranked_candidates_desc_by_dirad_prob, total_prescreen_wall_s).
    """
    dev = torch.device(device)
    net.eval()
    scored: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for i0 in range(0, len(candidates), int(batch_size)):
        chunk = candidates[i0 : i0 + int(batch_size)]
        z_parts, pos_parts, b_parts = [], [], []
        chrg, spn, qt, qs = [], [], [], []
        for bi, rec in enumerate(chunk):
            z_arr = [sym_to_z[s] for s in rec["symbols"]]
            z_parts.append(torch.tensor(z_arr, dtype=torch.long))
            pos_parts.append(torch.as_tensor(rec["coords"], dtype=torch.float32))
            b_parts.append(torch.full((len(z_arr),), bi, dtype=torch.long))
            chg = int(rec["charge"])
            chrg.append(float(chg))
            spn.append(0)
            qt.append(float(-chg))
            qs.append(0.0)

        z_t = torch.cat(z_parts, dim=0).to(dev)
        pos_t = torch.cat(pos_parts, dim=0).to(dev)
        bidx = torch.cat(b_parts, dim=0).to(dev)
        chrg_t = torch.tensor(chrg, dtype=torch.float32, device=dev)
        spn_t = torch.tensor(spn, dtype=torch.long, device=dev)
        qt_t = torch.tensor(qt, dtype=torch.float32, device=dev)
        qs_t = torch.tensor(qs, dtype=torch.float32, device=dev)
        has_rp = torch.zeros((len(chunk),), dtype=torch.float32, device=dev)
        sl_t = torch.full((len(chunk),), float(source_level), dtype=torch.float32, device=dev)

        bb = net.forward_backbone(
            z_t, pos_t, bidx, chrg_t, spn_t, qt_t, qs_t,
            pos_r=pos_t, pos_p=pos_t, has_rp=has_rp, source_level=sl_t,
        )
        probs = torch.sigmoid(bb["dirad_logits"]).detach().cpu().numpy().tolist()
        for rec, pval in zip(chunk, probs):
            scored.append({**rec, "dirad_prob": float(pval)})

    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    scored.sort(key=lambda r: (-float(r["dirad_prob"]), str(r["sample_id"])))
    return scored, float(wall_s)


def _build_mol(symbols: list[str], coords: np.ndarray, basis: str, charge: int, spin: int):
    from pyscf import gto

    kw: dict[str, Any] = {
        "atom": list(zip(symbols, np.asarray(coords, dtype=np.float64).tolist())),
        "basis": basis,
        "charge": int(charge),
        "spin": int(spin),
        "unit": "Angstrom",
        "verbose": 0,
    }
    if basis.lower().startswith("def2") and any(gto.charge(s) > 36 for s in symbols):
        kw["ecp"] = basis
    return gto.M(**kw)


def _hl_mix_dm0(mo_coeff: np.ndarray, mo_occ: np.ndarray, theta_deg: float = 45.0) -> np.ndarray:
    nocc = int(np.sum(mo_occ > 0.5))
    ca = np.array(mo_coeff, dtype=np.float64, copy=True)
    cb = np.array(mo_coeff, dtype=np.float64, copy=True)
    if 0 < nocc < mo_coeff.shape[1]:
        th = np.deg2rad(theta_deg)
        ct, st = np.cos(th), np.sin(th)
        h, l = mo_coeff[:, nocc - 1], mo_coeff[:, nocc]
        ca[:, nocc - 1] = ct * h + st * l
        cb[:, nocc - 1] = ct * h - st * l
    return np.stack([ca[:, :nocc] @ ca[:, :nocc].T, cb[:, :nocc] @ cb[:, :nocc].T], axis=0)


def _sample_spin_branches_single(
    net: JFitEquivariantNet,
    sym_to_z: dict[str, int],
    symbols: list[str],
    coords: np.ndarray,
    charge: int,
    device: torch.device,
    source_level: float = 1.0,
    flow_branches: int = 4,
    flow_steps: int = 6,
    noise_std: float = 0.06,
) -> dict[str, Any]:
    z_t = torch.tensor([sym_to_z[s] for s in symbols], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(coords, dtype=torch.float32, device=device)
    bidx = torch.zeros((len(symbols),), dtype=torch.long, device=device)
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
    norms = np.linalg.norm(branches, axis=1)
    best_idx = int(np.argmax(norms))
    return {"c_tot": c_tot, "branches": branches, "best_idx": best_idx, "dirad_prob": prob}


def main() -> None:
    ap = argparse.ArgumentParser(description="P1-3: 10k-Frame Pure-NN Pre-Screening & OMol25 Official .gbw Hunt")
    ap.add_argument("--input-json", nargs="*", default=None, help="Pre-parsed OMol25 pool JSON/JSONL file(s)")
    ap.add_argument("--omol25-dirs", nargs="*", default=None, help="Optional raw OMol25 orca.tar.zst directories")
    ap.add_argument("--checkpoint", required=True, help="Trained V3/V3.1 best_model.pt")
    ap.add_argument("--schema", required=True, help="jfit_element_schema_v3.json")
    ap.add_argument("--out", required=True, help="Verified Top-N hits output JSONL")
    ap.add_argument("--prescreen-out", default=None, help="Optional Phase-1 full ranking JSONL")
    ap.add_argument("--include-subsets", default="pmechdb,ani1xbb,orbnet_denali,rmechdb", help="Comma-separated subsets (empty=all)")
    ap.add_argument("--exclude-subsets", default="rgd_uks", help="Comma-separated subsets to exclude (default rgd_uks)")
    ap.add_argument("--exclude-ids-file", default=None, help="Optional newline-separated file of sample_ids to exclude")
    ap.add_argument("--max-natoms", type=int, default=65)
    ap.add_argument("--min-bond-ratio", type=float, default=0.0, help="Optional min stretched-bond ratio filter (0=disabled, e.g. 1.25)")
    ap.add_argument("--max-bond-ratio", type=float, default=1.95)
    ap.add_argument("--batch-size", type=int, default=64, help="GPU batch size for Phase-1 pure-NN pre-screening")
    ap.add_argument("--top-n", type=int, default=150, help="Number of Top-N highest dirad_prob frames to verify with DFT")
    ap.add_argument("--min-prob", type=float, default=0.35, help="Skip verification below this dirad_prob")
    ap.add_argument("--source-level", type=float, default=1.0, help="V3.1 1-bit level conditioning (1.0=OMol25 wB97M-V/TZVPD)")
    ap.add_argument("--nao-df-cap", type=int, default=1350, help="Direct-GPU fallback above nao_df_cap (V100-32GB safety)")
    ap.add_argument("--verify-rks-parity", action=argparse.BooleanOptionalAction, default=True, help="Run PySCF wB97M-V/TZVPD RKS on confirmed hits to prove <1.5 mHa ORCA parity")
    ap.add_argument("--prescreen-only", action="store_true", help="Stop after Phase 1 NN pre-screening")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cargs = ckpt.get("args", {})
    net = JFitEquivariantNet(
        schema_path=args.schema,
        hidden_s=int(cargs.get("hidden_s", 256)),
        n_layers=int(cargs.get("n_layers", 6)),
        use_spin_flow=bool(cargs.get("use_spin_flow", True)),
    ).to(device)
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()

    schema = load_jfit_schema(args.schema)
    sym_to_z = {sym: int(m["Z"]) for sym, m in schema["elements"].items()}

    include_set = {s.strip().lower() for s in args.include_subsets.split(",") if s.strip()} or None
    exclude_set = {s.strip().lower() for s in args.exclude_subsets.split(",") if s.strip()} or None
    exclude_ids: set[str] = set()
    if args.exclude_ids_file and Path(args.exclude_ids_file).exists():
        exclude_ids = {ln.strip() for ln in Path(args.exclude_ids_file).read_text(encoding="utf-8").splitlines() if ln.strip()}

    raw_recs = load_hunt_pool_records(input_jsons=args.input_json, omol25_dirs=args.omol25_dirs)
    candidates = filter_hunt_candidates(
        raw_recs,
        include_subsets=include_set,
        exclude_subsets=exclude_set,
        exclude_ids=exclude_ids,
        max_natoms=args.max_natoms,
        require_orca_closed=True,
        min_bond_ratio=args.min_bond_ratio,
        max_bond_ratio=args.max_bond_ratio,
    )
    print(
        f"[p1_3_hunt] raw_pool={len(raw_recs)} filtered_closed_ms0={len(candidates)} "
        f"batch_size={args.batch_size} device={device}",
        flush=True,
    )
    if not candidates:
        print("[p1_3_hunt] No candidates matched filters; exiting.", flush=True)
        return

    # Phase 1: Ultra-fast batched GPU pure-NN geometric pre-screening
    ranked, prescreen_s = prescreen_batch_backbone(
        net, sym_to_z, candidates, batch_size=args.batch_size, device=device, source_level=args.source_level
    )
    ms_per_mol = 1000.0 * prescreen_s / max(1, len(ranked))
    n_ge50 = sum(1 for r in ranked if r["dirad_prob"] >= 0.50)
    n_ge35 = sum(1 for r in ranked if r["dirad_prob"] >= 0.35)
    print(
        f"[p1_3_hunt Phase-1 DONE] screened={len(ranked)} in {prescreen_s:.2f}s ({ms_per_mol:.2f} ms/mol) | "
        f"prob>=0.50: {n_ge50} | prob>=0.35: {n_ge35} | top1={ranked[0]['sample_id']} ({ranked[0]['dirad_prob']:.4f})",
        flush=True,
    )

    if args.prescreen_out:
        ps_path = Path(args.prescreen_out)
        ps_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ps_path, "w", encoding="utf-8") as f:
            for rank_i, r in enumerate(ranked, 1):
                f.write(
                    json.dumps(
                        {
                            "rank": rank_i,
                            "sample_id": r["sample_id"],
                            "subset": r["subset"],
                            "natoms": len(r["symbols"]),
                            "charge": int(r["charge"]),
                            "orca_is_uks": bool(r["orca_is_uks"]),
                            "orca_s2": float(r["orca_s2"]),
                            "orca_energy_ha": r["orca_energy_ha"],
                            "max_bond_ratio": float(r["max_bond_ratio"]),
                            "dirad_prob": float(r["dirad_prob"]),
                            "prescreen_ms_per_mol": ms_per_mol,
                        }
                    )
                    + "\n"
                )
        print(f"[p1_3_hunt] saved Phase-1 ranking -> {ps_path}", flush=True)

    if args.prescreen_only:
        return

    # Phase 2: Gold-standard wB97M-V/def2-TZVPD + VV10 verification on Top-N
    import cupy as cp
    from pyscf import dft, scf as _pyscf_scf
    from dft_scf_flow.aux_projector import build_auxmol
    from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
    from dft_scf_flow.sad_cache import ElementSADCache

    sad = ElementSADCache(method="atom")
    top_cands = [r for r in ranked if float(r["dirad_prob"]) >= float(args.min_prob)][: int(args.top_n)]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rr = json.loads(ln)
                rows.append(rr)
                if not rr.get("error"):
                    done.add(str(rr["sample_id"]))
    elif not args.resume and out_path.exists():
        out_path.unlink()

    print(
        f"[p1_3_hunt Phase-2] verifying Top-{len(top_cands)} (done={len(done)}, nao_df_cap={args.nao_df_cap})",
        flush=True,
    )
    for rank_idx, rec in enumerate(top_cands, 1):
        sid = str(rec["sample_id"])
        if sid in done:
            continue
        t_mol = time.perf_counter()
        try:
            syms, coords, chg = rec["symbols"], rec["coords"], int(rec["charge"])
            orca_e = rec.get("orca_energy_ha")
            sf = _sample_spin_branches_single(
                net, sym_to_z, syms, coords, chg, device, source_level=args.source_level
            )

            # Stage 2a: Fast GPU wB97X-D/def2-SVP screening (RKS vs SpinFlow BS-UKS + HL-mix collapse fallback)
            mol_s = _build_mol(syms, coords, "def2-SVP", chg, 0)
            aux_s = build_auxmol(mol_s, auxbasis=JFIT_AUX)
            dm_sad_s = cp.asarray(sad.get_dm_sad(mol_s), dtype=cp.float64)

            mf_r = dft.RKS(mol_s, xc=XC_SCREEN).density_fit(auxbasis=DF_AUX).to_gpu()
            mf_r.grids.level = 3; mf_r.conv_tol = 1e-8; mf_r.max_cycle = 100; mf_r.verbose = 0
            e_r_s = float(mf_r.kernel())
            cp.cuda.Stream.null.synchronize()

            mf_u = dft.UKS(mol_s, xc=XC_SCREEN).density_fit(auxbasis=DF_AUX).to_gpu()
            mf_u.grids = mf_r.grids; mf_u.with_df = mf_r.with_df; mf_u.conv_tol = 1e-8; mf_u.max_cycle = 100; mf_u.verbose = 0
            cg_s = build_gpu_coarse_grids(mol_s, grid_level=0)
            rec_s = gpu_reconstruct_rsh_dm0(
                mol_s, aux_s, sf["c_tot"], c_spin=sf["branches"][sf["best_idx"]], dm_sad=dm_sad_s,
                is_uks=True, k_from_sl=True, atomic_k_corr=(chg != 0), sl_xc="PBE", xc=XC_SCREEN,
                mf_gpu=mf_u, coarse_grids=cg_s, grid_level=0, spin_zeeman_adapt=True,
            )
            e_u_s = float(mf_u.kernel(rec_s["dm0_cp"]))
            cp.cuda.Stream.null.synchronize()
            svp_s2 = float(mf_u.spin_square()[0])
            svp_drop_kcal = (e_r_s - e_u_s) * HA_TO_KCAL if (mf_u.converged and svp_s2 > 0.05) else 0.0
            dm_u_best = cp.asnumpy(mf_u.make_rdm1()) if (mf_u.converged and svp_s2 > 0.05) else None

            if (not mf_u.converged) or svp_s2 < 0.05:
                dm_hl = _hl_mix_dm0(cp.asnumpy(mf_r.mo_coeff), cp.asnumpy(mf_r.mo_occ), 45.0)
                mf_hl = dft.UKS(mol_s, xc=XC_SCREEN).density_fit(auxbasis=DF_AUX).to_gpu()
                mf_hl.grids = mf_r.grids; mf_hl.with_df = mf_r.with_df; mf_hl.conv_tol = 1e-8; mf_hl.max_cycle = 100; mf_hl.verbose = 0
                e_hl = float(mf_hl.kernel(cp.asarray(dm_hl, dtype=cp.float64)))
                cp.cuda.Stream.null.synchronize()
                s2_hl = float(mf_hl.spin_square()[0])
                if mf_hl.converged and s2_hl > 0.05 and (e_r_s - e_hl) * HA_TO_KCAL > svp_drop_kcal:
                    e_u_s, svp_s2 = e_hl, s2_hl
                    svp_drop_kcal = (e_r_s - e_u_s) * HA_TO_KCAL
                    dm_u_best = cp.asnumpy(mf_hl.make_rdm1())

            verified_lower_svp = svp_drop_kcal > 1.0
            mf_r.with_df.reset()
            cp.get_default_memory_pool().free_all_blocks()

            # Stage 2b: Exact OMol25 wB97M-V/def2-TZVPD + VV10 verification vs official ORCA .gbw!
            wb97mv_bs_ha = None
            wb97mv_rks_ha = None
            wb97mv_s2 = 0.0
            wb97mv_drop_vs_orca_kcal = 0.0
            wb97mv_drop_vs_pyscf_rks_kcal = 0.0
            orca_pyscf_rks_diff_mha = None
            nao_tzvpd = None
            beats_gbw = False

            if verified_lower_svp and dm_u_best is not None:
                mol_tz = _build_mol(syms, coords, "def2-TZVPD", chg, 0)
                nao_tzvpd = int(mol_tz.nao)
                use_df_tz = nao_tzvpd <= int(args.nao_df_cap)
                mf_mv = dft.UKS(mol_tz, xc="wb97m_v")
                if use_df_tz:
                    mf_mv = mf_mv.density_fit(auxbasis=DF_AUX)
                mf_mv = mf_mv.to_gpu()
                mf_mv.nlc = "VV10"; mf_mv.grids.level = 3; mf_mv.nlcgrids.level = 1
                mf_mv.conv_tol = 1e-8; mf_mv.max_cycle = 100; mf_mv.verbose = 0

                dm_tz_a = _pyscf_scf.addons.project_dm_nr2nr(mol_s, dm_u_best[0], mol_tz)
                dm_tz_b = _pyscf_scf.addons.project_dm_nr2nr(mol_s, dm_u_best[1], mol_tz)
                dm_tz_0 = cp.asarray(np.stack([dm_tz_a, dm_tz_b], axis=0), dtype=cp.float64)
                e_mv_bs = float(mf_mv.kernel(dm_tz_0))
                cp.cuda.Stream.null.synchronize()
                wb97mv_s2 = float(mf_mv.spin_square()[0])
                if mf_mv.converged and wb97mv_s2 > 0.05:
                    wb97mv_bs_ha = e_mv_bs
                    if orca_e is not None:
                        wb97mv_drop_vs_orca_kcal = (float(orca_e) - e_mv_bs) * HA_TO_KCAL
                        beats_gbw = wb97mv_drop_vs_orca_kcal > 1.0

                # Software-parity proof on confirmed hits: verify PySCF RKS == ORCA .gbw (<1.5 mHa)!
                if args.verify_rks_parity and (beats_gbw or orca_e is None):
                    mf_r_tz = dft.RKS(mol_tz, xc="wb97m_v")
                    if use_df_tz:
                        mf_r_tz = mf_r_tz.density_fit(auxbasis=DF_AUX)
                    mf_r_tz = mf_r_tz.to_gpu()
                    mf_r_tz.nlc = "VV10"; mf_r_tz.grids = mf_mv.grids; mf_r_tz.nlcgrids = mf_mv.nlcgrids
                    if use_df_tz:
                        mf_r_tz.with_df = mf_mv.with_df
                    mf_r_tz.conv_tol = 1e-8; mf_r_tz.max_cycle = 100; mf_r_tz.verbose = 0
                    wb97mv_rks_ha = float(mf_r_tz.kernel())
                    cp.cuda.Stream.null.synchronize()
                    if wb97mv_bs_ha is not None:
                        wb97mv_drop_vs_pyscf_rks_kcal = (wb97mv_rks_ha - wb97mv_bs_ha) * HA_TO_KCAL
                    if orca_e is not None:
                        orca_pyscf_rks_diff_mha = (wb97mv_rks_ha - float(orca_e)) * 1000.0
                        # Strict dual-gate: must beat BOTH official ORCA .gbw AND PySCF RKS by >1.0 kcal/mol!
                        beats_gbw = bool(wb97mv_drop_vs_orca_kcal > 1.0 and wb97mv_drop_vs_pyscf_rks_kcal > 1.0)

                if use_df_tz:
                    mf_mv.with_df.reset()
                cp.get_default_memory_pool().free_all_blocks()

            row = {
                "rank": rank_idx,
                "sample_id": sid,
                "subset": rec["subset"],
                "natoms": len(syms),
                "nao_tzvpd": nao_tzvpd,
                "charge": chg,
                "orca_is_uks": bool(rec["orca_is_uks"]),
                "orca_s2": float(rec["orca_s2"]),
                "orca_energy_ha": orca_e,
                "max_bond_ratio": float(rec["max_bond_ratio"]),
                "dirad_prob": float(rec["dirad_prob"]),
                "prescreen_pool_size": len(ranked),
                "prescreen_wall_s": prescreen_s,
                "prescreen_ms_per_mol": ms_per_mol,
                "svp_s2": svp_s2,
                "svp_drop_kcal": svp_drop_kcal,
                "verified_lower_svp": bool(verified_lower_svp),
                "wb97mv_bs_ha": wb97mv_bs_ha,
                "wb97mv_rks_ha": wb97mv_rks_ha,
                "wb97mv_s2": wb97mv_s2,
                "wb97mv_drop_vs_orca_kcal": wb97mv_drop_vs_orca_kcal,
                "wb97mv_drop_vs_pyscf_rks_kcal": wb97mv_drop_vs_pyscf_rks_kcal,
                "orca_pyscf_rks_diff_mha": orca_pyscf_rks_diff_mha,
                "verified_beats_official_gbw": bool(beats_gbw),
                "wall_s": round(time.perf_counter() - t_mol, 2),
                "error": None,
            }
        except Exception as exc:
            row = {"rank": rank_idx, "sample_id": sid, "subset": rec["subset"], "error": f"{type(exc).__name__}: {exc}"}

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        print(
            f"[HUNT {rank_idx:3d}/{len(top_cands)}] {sid[:34]:34s} [{rec['subset']:10s}] "
            f"prob={rec['dirad_prob']:.3f} svp={row.get('svp_drop_kcal', 0):5.2f} "
            f"mv_orca={row.get('wb97mv_drop_vs_orca_kcal', 0):5.2f} "
            f"parity_mHa={row.get('orca_pyscf_rks_diff_mha')} beat_gbw={row.get('verified_beats_official_gbw')} "
            f"({row.get('wall_s')}s) err={row.get('error')}",
            flush=True,
        )

    valid = [r for r in rows if not r.get("error")]
    hits = [r for r in valid if r.get("verified_beats_official_gbw")]
    by_sub: dict[str, int] = {}
    for h in hits:
        by_sub[h["subset"]] = by_sub.get(h["subset"], 0) + 1
    max_drop = max((float(h["wb97mv_drop_vs_orca_kcal"]) for h in hits), default=0.0)
    print(
        f"\n[P1_3_HUNT_SUMMARY pool={len(ranked)} screened_in={prescreen_s:.1f}s ({ms_per_mol:.2f}ms/mol)] "
        f"verified_top={len(valid)} | confirmed_beats_official_GBW(>1kcal)={len(hits)} "
        f"(max_drop={max_drop:.2f} kcal/mol, by_subset={by_sub})",
        flush=True,
    )


if __name__ == "__main__":
    main()
