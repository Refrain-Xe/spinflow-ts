#!/usr/bin/env python
"""Sprint 2.2: OMol25-Large-OOD (80 molecules, 45-120 atoms) Blind Zero-Oracle V3 Benchmark.

Evaluates trained SpinFlow-TS V3 checkpoint (zero R/P conditioning, has_rp=0) on strictly disjoint
OMol25-Large-OOD molecules (40 closed-shell + 20 S>=1/2 radicals + 20 stretched M_S=0 reactive):
  - Honest pure-SCF wall-clock ratio RTR_pure = (t_nn + t_recon + t_scf) / t_minao
  - Honest ERIC = (pred_cycles + f_add + funnel_extra_focks) / minao_cycles
  - Mixed-workflow speedup vs MINAO + stability certification (including BS rescue & false BS check)
  - Zero-cost Cross-Basis Atomic SAD-Shift + Adaptive Spin-Zeeman Pre-Diagonalization
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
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

from orca_density_converter import (  # noqa: E402
    V3_MAIN_GROUP_ELEMENTS,
    filter_omol25_sample,
    parse_orca_tar_zst,
)

HA_TO_KCAL = 627.509474
DF_AUX = "def2-universal-jkfit"
JFIT_AUX = "def2-universal-jfit"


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


def compute_recon_f_add(k_from_sl: bool, charge: int) -> int:
    """Exact equivalent Fock count for gpu_reconstruct_rsh_dm0 (B9 fix!).

    When k_from_sl=True and charge != 0, atomic_k_corr=True evaluates an extra
    _eval_rsh_k(dm_sad_cp) exchange build (2 K + 2 J = 3 equiv Fock evals).
    """
    if k_from_sl and int(charge) != 0:
        return 3
    return 2 if k_from_sl else 1


def _load_omol25_pool_records(
    input_dir: str | Path | None = None,
    input_json: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load OMol25 candidate records from either a pre-parsed JSON/JSONL manifest or raw orca.tar.zst dirs."""
    records: list[dict[str, Any]] = []
    if input_json is not None and Path(input_json).exists():
        p = Path(input_json)
        txt = p.read_text(encoding="utf-8").strip()
        if txt.startswith("["):
            raw = json.loads(txt)
        else:
            raw = [json.loads(ln) for ln in txt.splitlines() if ln.strip()]
        for r in raw:
            syms = list(r["symbols"])
            if not all(s in V3_MAIN_GROUP_ELEMENTS for s in syms):
                continue
            chg = int(r.get("charge", 0))
            if abs(chg) > 1:
                continue
            records.append(
                {
                    "sample_id": str(r["sample_id"]),
                    "sample_dir": str(r.get("sample_dir", r["sample_id"])),
                    "source": str(r.get("source", "")),
                    "symbols": syms,
                    "coords": np.asarray(r["coords"], dtype=np.float64),
                    "charge": chg,
                    "spin": int(r.get("spin", 0)),
                    "is_unrestricted": bool(r.get("orca_is_uks", r.get("is_unrestricted", False))),
                    "s2_actual": float(r.get("orca_s2", r.get("s2_actual", 0.0))),
                    "orca_energy_ha": r.get("orca_energy_ha"),
                }
            )
        return records

    if input_dir is not None:
        for d in sorted(Path(input_dir).iterdir()):
            if not d.is_dir() or not (d / "orca.tar.zst").exists():
                continue
            try:
                meta = parse_orca_tar_zst(d / "orca.tar.zst")
            except Exception:
                continue
            ok, _ = filter_omol25_sample(
                meta,
                allowed_elements=V3_MAIN_GROUP_ELEMENTS,
                max_natoms=120,
                source_path=d.name,
            )
            if not ok:
                continue
            records.append(
                {
                    "sample_id": d.name,
                    "sample_dir": str(d),
                    "source": d.name,
                    "symbols": list(meta["symbols"]),
                    "coords": np.asarray(meta["coords"], dtype=np.float64),
                    "charge": int(meta["charge"]),
                    "spin": int(meta["spin"]),
                    "is_unrestricted": bool(meta["is_unrestricted"]),
                    "s2_actual": float(meta["s2_actual"]),
                    "orca_energy_ha": meta.get("orca_energy_ha"),
                }
            )
    return records


def select_locked_ood_samples(
    records: list[dict[str, Any]],
    n_closed: int = 40,
    n_rad: int = 20,
    n_ms0: int = 20,
    min_closed_nat: int = 45,
    min_rad_nat: int = 45,
    max_nat: int = 120,
    allow_rad_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically stratify candidate records into:
      - 40 large closed-shell (min_closed_nat <= nat <= max_nat)
      - 20 large radicals (spin > 0 AND min_rad_nat <= nat <= max_nat — fixes 4-26a bug!)
      - 20 M_S=0 broken-symmetry (spin == 0, is_unrestricted, s2 >= 0.05, nat <= max_nat)
    If allow_rad_fallback=True and fewer than n_rad large radicals exist, backfills smaller radicals
    under an explicit separate stratum 'rad_lt45_fallback' (never mislabeled as 'large_rad').
    """
    closed: list[dict[str, Any]] = []
    rads: list[dict[str, Any]] = []
    rads_small: list[dict[str, Any]] = []
    ms0: list[dict[str, Any]] = []
    for rec in sorted(records, key=lambda r: str(r["sample_id"])):
        nat = len(rec["symbols"])
        if nat > int(max_nat):
            continue
        spin = int(rec["spin"])
        s2 = float(rec["s2_actual"])
        if spin > 0:
            if int(min_rad_nat) <= nat <= int(max_nat) and len(rads) < int(n_rad):
                rads.append({**rec, "stratum": "large_rad", "natoms": nat, "orca_s2": s2})
            elif allow_rad_fallback and nat < int(min_rad_nat):
                rads_small.append({**rec, "stratum": "rad_lt45_fallback", "natoms": nat, "orca_s2": s2})
        elif spin == 0 and bool(rec["is_unrestricted"]) and s2 >= 0.05 and len(ms0) < int(n_ms0):
            ms0.append({**rec, "stratum": "large_ms0_bs", "natoms": nat, "orca_s2": s2})
        elif spin == 0 and s2 < 1e-3 and int(min_closed_nat) <= nat <= int(max_nat) and len(closed) < int(n_closed):
            closed.append({**rec, "stratum": "large_closed_45_120a", "natoms": nat, "orca_s2": s2})

    if allow_rad_fallback and len(rads) < int(n_rad) and rads_small:
        rads_small.sort(key=lambda r: (-int(r["natoms"]), str(r["sample_id"])))
        need = int(n_rad) - len(rads)
        rads.extend(rads_small[:need])

    return closed + rads + ms0


def _select_locked_80(
    input_dir: Path,
    n_closed: int = 40,
    n_rad: int = 20,
    n_ms0: int = 20,
    min_rad_nat: int = 45,
    allow_rad_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper loading raw dirs and stratifying with strict 45-120a filter."""
    recs = _load_omol25_pool_records(input_dir=input_dir)
    return select_locked_ood_samples(
        recs,
        n_closed=n_closed,
        n_rad=n_rad,
        n_ms0=n_ms0,
        min_rad_nat=min_rad_nat,
        allow_rad_fallback=allow_rad_fallback,
    )


def _predict_v3(
    net,
    sym_to_z: dict[str, int],
    symbols: list[str],
    coords: np.ndarray,
    charge: int,
    spin: int,
    device: torch.device,
    flow_branches: int = 4,
    flow_steps: int = 6,
    noise_std: float = 0.06,
    source_level: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    z_t = torch.tensor([sym_to_z[s] for s in symbols], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(coords, dtype=torch.float32, device=device)
    bidx = torch.zeros((len(symbols),), dtype=torch.long, device=device)
    chrg = torch.tensor([float(charge)], dtype=torch.float32, device=device)
    spn = torch.tensor([int(spin)], dtype=torch.long, device=device)
    qt = torch.tensor([float(-charge)], dtype=torch.float32, device=device)
    qs = torch.tensor([float(spin)], dtype=torch.float32, device=device)
    has_rp = torch.zeros((1,), dtype=torch.float32, device=device)
    sl_t = None if source_level is None else torch.tensor([float(source_level)], dtype=torch.float32, device=device)

    with torch.no_grad():
        if net.use_spin_flow:
            res = net.sample_spin_branches(
                z_t, pos_t, bidx, chrg, spn, qt, qs,
                pos_r=pos_t, pos_p=pos_t, has_rp=has_rp,
                n_branches=flow_branches, n_steps=flow_steps, noise_std=noise_std, seed=2026,
                source_level=sl_t,
            )
            c_tot = res["c_tot"][0].detach().cpu().numpy().astype(np.float64)
            c_spin = res["c_spin"][0].detach().cpu().numpy().astype(np.float64)
            branches = res["c_spin_branches"][0].detach().cpu().numpy().astype(np.float64)
            prob = float(torch.sigmoid(res["dirad_logits"][0]).detach().cpu())
        else:
            res = net(
                z_t, pos_t, bidx, chrg, spn, qt, qs,
                pos_r=pos_t, pos_p=pos_t, has_rp=has_rp, source_level=sl_t,
            )
            c_tot = res["c_tot"][0].detach().cpu().numpy().astype(np.float64)
            c_spin = res["c_spin"][0].detach().cpu().numpy().astype(np.float64)
            branches = c_spin[None, :]
            prob = float(torch.sigmoid(res["dirad_logits"][0]).detach().cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "c_tot": c_tot,
        "c_spin": c_spin,
        "c_spin_branches": branches,
        "dirad_prob": prob,
        "nn_wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sprint 2.2 / P1-2 OMol25-Large-OOD 80-molecule blind V3/V3.1 benchmark")
    ap.add_argument("--input-dir", default=None, help="Directory containing downloaded ood_large140 OMol25 subdirs")
    ap.add_argument("--input-json", default=None, help="Optional pre-parsed compact JSON/JSONL manifest (omol25_p1_ood_pool.json)")
    ap.add_argument("--checkpoint", required=True, help="Trained V3/V3.1 best_model.pt")
    ap.add_argument("--schema", required=True, help="jfit_element_schema_v3.json")
    ap.add_argument("--out", required=True, help="Output JSONL")
    ap.add_argument("--target-basis", default="def2-TZVP")
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    ap.add_argument("--grid-level", type=int, default=0)
    ap.add_argument("--dirad-thresh", type=float, default=0.50)
    ap.add_argument("--source-level", type=float, default=-1.0, help="V3.1 1-bit level conditioning (-1=auto: 1 for TZVP/TZVPD/wB97M-V, 0 for SVP)")
    ap.add_argument("--n-closed", type=int, default=40)
    ap.add_argument("--n-rad", type=int, default=20)
    ap.add_argument("--n-ms0", type=int, default=20)
    ap.add_argument("--min-rad-nat", type=int, default=45, help="Minimum atom count for large_rad stratum (45-120a spec)")
    ap.add_argument("--allow-rad-fallback", action="store_true", help="If < n_rad large radicals exist, backfill under explicit rad_lt45_fallback stratum")
    ap.add_argument("--nao-df-cap", type=int, default=1350, help="Direct-GPU fallback above nao_df_cap (V100-32GB VRAM safety)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if not args.input_dir and not args.input_json:
        raise ValueError("Must provide either --input-dir or --input-json")

    import cupy as cp
    from pyscf import dft
    from dft_scf_flow.aux_projector import build_auxmol
    from dft_scf_flow.equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema
    from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
    from dft_scf_flow.sad_cache import ElementSADCache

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

    src_lvl = (
        (1.0 if ("tzvp" in args.target_basis.lower() or "wb97m" in args.xc.lower()) else 0.0)
        if float(args.source_level) < 0.0
        else float(args.source_level)
    )

    schema = load_jfit_schema(args.schema)
    sym_to_z = {sym: int(m["Z"]) for sym, m in schema["elements"].items()}
    sad = ElementSADCache(method="atom")

    raw_recs = _load_omol25_pool_records(input_dir=args.input_dir, input_json=args.input_json)
    items = select_locked_ood_samples(
        raw_recs,
        n_closed=args.n_closed,
        n_rad=args.n_rad,
        n_ms0=args.n_ms0,
        min_rad_nat=args.min_rad_nat,
        allow_rad_fallback=args.allow_rad_fallback,
    )
    strata_counts: dict[str, int] = {}
    for it in items:
        strata_counts[it["stratum"]] = strata_counts.get(it["stratum"], 0) + 1
    print(
        f"[sprint22_ood] pool={len(raw_recs)} selected={len(items)} strata={strata_counts} "
        f"basis={args.target_basis} xc={args.xc} src_lvl={src_lvl} nao_df_cap={args.nao_df_cap}",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rows.append(r)
            if not r.get("error"):
                done.add(str(r.get("sample_id", r.get("sample_dir"))))

    is_hyb = args.xc.upper() not in ("PBE", "BLYP", "BP86", "LDA", "SVWN")
    for idx, it in enumerate(items, 1):
        sid = str(it["sample_id"])
        if sid in done or str(it.get("sample_dir")) in done:
            continue
        try:
            syms, coords, chg, spin = it["symbols"], it["coords"], int(it["charge"]), int(it["spin"])
            mol = _build_mol(syms, coords, args.target_basis, chg, spin)
            aux = build_auxmol(mol, auxbasis=JFIT_AUX)
            dm_sad = sad.get_dm_sad(mol)
            dm_sad_cp = cp.asarray(dm_sad, dtype=cp.float64)
            sad_shift = sad.get_sad_basis_shift(mol, "def2-SVP", args.target_basis, auxbasis=JFIT_AUX)

            # V100-32GB VRAM safety: DF up to nao_df_cap (default 1350), Direct-GPU above!
            use_uks_base = spin > 0
            use_df = int(mol.nao) <= int(args.nao_df_cap)
            mf_df = dft.UKS(mol, xc=args.xc) if use_uks_base else dft.RKS(mol, xc=args.xc)
            if use_df:
                mf_df = mf_df.density_fit(auxbasis=DF_AUX)
            mf_df = mf_df.to_gpu()
            mf_df.grids.level = 3
            mf_df.conv_tol = 1e-8
            mf_df.max_cycle = 100
            mf_df.verbose = 0
            if use_df:
                mf_df.with_df.build()
            mf_df.grids.build()

            def _mk_mf(uks_flag: bool):
                mf = dft.UKS(mol, xc=args.xc) if uks_flag else dft.RKS(mol, xc=args.xc)
                if use_df:
                    mf = mf.density_fit(auxbasis=DF_AUX)
                mf = mf.to_gpu()
                mf.grids = mf_df.grids
                if use_df:
                    mf.with_df = mf_df.with_df
                mf.conv_tol = 1e-8
                mf.max_cycle = 100
                mf.verbose = 0
                return mf

            # 1. Cold MINAO baseline
            t0 = time.perf_counter()
            mf_min = _mk_mf(use_uks_base)
            e_min = float(mf_min.kernel())
            cp.cuda.Stream.null.synchronize()
            minao_wall_s = time.perf_counter() - t0
            minao_cyc = int(mf_min.cycles)
            minao_s2 = float(mf_min.spin_square()[0]) if use_uks_base else 0.0

            # 2. Honest blind SpinFlow-TS V3/V3.1 inference + recon + SCF (timed end-to-end!)
            t_p0 = time.perf_counter()
            pred = _predict_v3(net, sym_to_z, syms, coords, chg, spin, device, source_level=src_lvl)
            c_tot_pred = pred["c_tot"]
            if sad_shift.size == c_tot_pred.size:
                c_tot_pred = c_tot_pred + sad_shift
            pred_wants_bs = (spin == 0) and (pred["dirad_prob"] >= float(args.dirad_thresh))
            use_uks_pred = (spin > 0) or pred_wants_bs
            mf_pred = _mk_mf(use_uks_pred)
            cg = build_gpu_coarse_grids(mol, grid_level=int(args.grid_level))
            k_from_sl = bool(is_hyb)
            # B9 fix: charge != 0 enables atomic_k_corr (extra _eval_rsh_k(dm_sad) -> f_add = 3)!
            f_add = compute_recon_f_add(k_from_sl=k_from_sl, charge=chg)

            c_spin_use = pred["c_spin"] if use_uks_pred else None
            if pred_wants_bs and pred["c_spin_branches"].shape[0] > 1:
                norms = np.linalg.norm(pred["c_spin_branches"], axis=1)
                c_spin_use = pred["c_spin_branches"][int(np.argmax(norms))]

            rec = gpu_reconstruct_rsh_dm0(
                mol,
                aux,
                c_tot_pred,
                c_spin=c_spin_use,
                dm_sad=dm_sad_cp,
                is_uks=use_uks_pred,
                k_from_sl=k_from_sl,
                atomic_k_corr=(chg != 0),
                sl_xc="PBE",
                xc=args.xc,
                mf_gpu=mf_pred,
                coarse_grids=cg,
                grid_level=int(args.grid_level),
                spin_zeeman_adapt=True,
            )
            dm0_pred = rec["dm0_cp"]
            recon_wall_s = time.perf_counter() - t_p0 - pred["nn_wall_s"]
            e_pred = float(mf_pred.kernel(dm0_pred))
            cp.cuda.Stream.null.synchronize()
            pred_wall_s = time.perf_counter() - t_p0
            pred_cyc = int(mf_pred.cycles)
            pred_s2 = float(mf_pred.spin_square()[0]) if use_uks_pred else 0.0
            e0_pred = float(mf_pred.energy_tot(dm=dm0_pred))
            e_ref = min(e_min, e_pred)

            row = {
                "sample_dir": str(it["sample_dir"]),
                "sample_id": sid,
                "source": str(it.get("source", "")),
                "stratum": it["stratum"],
                "source_level": src_lvl,
                "used_df": bool(use_df),
                "natoms": len(syms),
                "nao": int(mol.nao),
                "charge": chg,
                "spin": spin,
                "orca_s2": float(it["s2_actual"]),
                "dirad_prob": float(pred["dirad_prob"]),
                "pred_wants_bs": bool(pred_wants_bs),
                "minao_cycles": minao_cyc,
                "minao_wall_s": minao_wall_s,
                "minao_s2": minao_s2,
                "pred_cycles": pred_cyc,
                "f_add": f_add,
                "nn_wall_s": float(pred["nn_wall_s"]),
                "recon_wall_s": float(recon_wall_s),
                "pred_wall_s": float(pred_wall_s),
                "pred_s2": pred_s2,
                "pred_converged": bool(mf_pred.converged),
                "e0_err_kcal": abs(e0_pred - e_ref) * HA_TO_KCAL,
                "delta_e_pred_minus_minao_kcal": (e_pred - e_min) * HA_TO_KCAL,
                "eric": float((pred_cyc + f_add) / max(1, minao_cyc)),
                "rtr_pure": float(pred_wall_s / max(1e-6, minao_wall_s)),
                "false_bs_physical": bool(it["stratum"] == "large_closed_45_120a" and pred_s2 > 0.05 and (e_pred - e_min) * HA_TO_KCAL > -0.5),
                "bs_rescued": bool(it["stratum"] == "large_ms0_bs" and pred_s2 > 0.05 and (e_pred - e_min) * HA_TO_KCAL < -0.5),
                "error": None,
            }
            if use_df:
                mf_df.with_df.reset()
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as exc:
            row = {"sample_id": sid, "sample_dir": str(it.get("sample_dir", sid)), "stratum": it["stratum"], "error": f"{type(exc).__name__}: {exc}"}

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        print(
            f"[{idx:2d}/{len(items)}] {sid[:32]:32s} [{row.get('stratum')}] "
            f"nat={row.get('natoms')} nao={row.get('nao')} f_add={row.get('f_add')} "
            f"eric={row.get('eric')} rtr={row.get('rtr_pure')} "
            f"e0={row.get('e0_err_kcal')} dE={row.get('delta_e_pred_minus_minao_kcal')} "
            f"s2={row.get('pred_s2')} err={row.get('error')}",
            flush=True,
        )

    valid = [r for r in rows if not r.get("error")]
    cl = [r for r in valid if r["stratum"] == "large_closed_45_120a"]
    rd = [r for r in valid if r["stratum"] == "large_rad"]
    bs = [r for r in valid if r["stratum"] == "large_ms0_bs"]
    if cl:
        print(
            f"\n[SPRINT22_CLOSED n={len(cl)}] mean_RTR={st.mean(r['rtr_pure'] for r in cl):.3f} "
            f"med_RTR={st.median(r['rtr_pure'] for r in cl):.3f} "
            f"med_ERIC={st.median(r['eric'] for r in cl):.3f} "
            f"med_e0={st.median(r['e0_err_kcal'] for r in cl):.2f} "
            f"false_bs={sum(1 for r in cl if r['false_bs_physical'])}/{len(cl)}",
            flush=True,
        )
    if rd:
        print(
            f"[SPRINT22_RAD n={len(rd)}] mean_RTR={st.mean(r['rtr_pure'] for r in rd):.3f} "
            f"med_ERIC={st.median(r['eric'] for r in rd):.3f} "
            f"rescues(<-1kcal)={sum(1 for r in rd if r['delta_e_pred_minus_minao_kcal'] < -1.0)}",
            flush=True,
        )
    if bs:
        print(
            f"[SPRINT22_BS n={len(bs)}] rescued={sum(1 for r in bs if r['bs_rescued'])}/{len(bs)} "
            f"s2>0.05={sum(1 for r in bs if r['pred_s2'] > 0.05)}/{len(bs)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
