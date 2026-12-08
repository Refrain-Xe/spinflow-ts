#!/usr/bin/env python
"""Sprint 2.3 (NCS Killer Experiment): 1,000-Reaction Hidden Symmetry-Locking Audit.

Audits two 500-reaction benchmarks using trained SpinFlow-TS V3 (zero R/P conditioning, has_rp=0):
  1. `--mode rgd1`: 500 uniformly sampled original RGD1 transition states with >= 8 heavy atoms
     (from RGD1_CHNO.h5). Compares closed-shell RKS (MINAO) vs blind SpinFlow-TS V3 UKS rescue
     at wB97X-D/def2-SVP, quantifying exact fraction of reactions with closed-shell error > 5 kcal/mol.
     Hard Gate: > 12% (> 60/500) with > 5 kcal/mol closed-shell symmetry-locking error.
  2. `--mode omol25`: 500 strictly disjoint OMol25-Reactivity OOD M_S=0 frames (`ood_audit650`).
     Flags frames where OMol25's official calculation converged to closed-shell (s2_actual < 0.01)
     yet SpinFlow-TS V3 predicts diradical/BS character; verifies true lower-energy BS ground state
     at BOTH wB97X-D/def2-SVP AND exact ORCA-matched wB97M-V/def2-TZVPD + VV10!
     Hard Gate: >= 15 verified cases strictly lower in energy than official OMol25 `.gbw` energy.
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
XC_TARGET = "hyb_gga_xc_wb97x_d"
DF_AUX = "def2-universal-jkfit"
JFIT_AUX = "def2-universal-jfit"

Z_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I",
}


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


def select_diverse_spin_branch_index(branches: np.ndarray, primary_idx: int) -> int | None:
    """Pick the most angularly diverse secondary spin branch (minimum |cos| to primary_idx)."""
    arr = np.asarray(branches, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return None
    norms = np.linalg.norm(arr, axis=1)
    n0 = float(norms[primary_idx])
    best_i: int | None = None
    best_cos = 2.0
    for i in range(arr.shape[0]):
        if i == primary_idx or float(norms[i]) <= 1e-6:
            continue
        cv = abs(float(np.dot(arr[primary_idx], arr[i]))) / max(1e-12, n0 * float(norms[i]))
        if cv < best_cos:
            best_cos = cv
            best_i = i
    return best_i


def _homo_lumo_mix_dm0(mo_coeff: np.ndarray, mo_occ: np.ndarray, theta_deg: float = 45.0) -> np.ndarray:
    """45-degree HOMO/LUMO spin-symmetry-breaking guess from RKS orbitals (zero extra RKS cost)."""
    nocc = int(np.sum(mo_occ > 0.5))
    c_a = np.array(mo_coeff, dtype=np.float64, copy=True)
    c_b = np.array(mo_coeff, dtype=np.float64, copy=True)
    if 0 < nocc < mo_coeff.shape[1]:
        th = np.deg2rad(theta_deg)
        ct, st = np.cos(th), np.sin(th)
        h = mo_coeff[:, nocc - 1]
        l = mo_coeff[:, nocc]
        c_a[:, nocc - 1] = ct * h + st * l
        c_b[:, nocc - 1] = ct * h - st * l
    dm_a = c_a[:, :nocc] @ c_a[:, :nocc].T
    dm_b = c_b[:, :nocc] @ c_b[:, :nocc].T
    return np.stack([dm_a, dm_b], axis=0)


def _predict_v3_blind(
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
        res = net.sample_spin_branches(
            z_t, pos_t, bidx, chrg, spn, qt, qs,
            pos_r=pos_t, pos_p=pos_t, has_rp=has_rp,
            n_branches=flow_branches, n_steps=flow_steps, noise_std=noise_std, seed=2026,
            source_level=sl_t,
        )
        c_tot = res["c_tot"][0].detach().cpu().numpy().astype(np.float64)
        branches = res["c_spin_branches"][0].detach().cpu().numpy().astype(np.float64)
        prob = float(torch.sigmoid(res["dirad_logits"][0]).detach().cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    norms = np.linalg.norm(branches, axis=1)
    best_idx = int(np.argmax(norms))
    return {
        "c_tot": c_tot,
        "c_spin": branches[best_idx],
        "c_spin_branches": branches,
        "best_branch_idx": best_idx,
        "c_spin_norm": float(norms[best_idx]),
        "dirad_prob": prob,
        "nn_wall_s": time.perf_counter() - t0,
    }


def load_rgd1_large_sample(h5_path: Path, n_samples: int = 500, min_heavy: int = 8, seed: int = 20261201) -> list[dict[str, Any]]:
    """Uniformly sample `n_samples` original RGD1 transition states with >= `min_heavy` heavy atoms (or pre-extracted .json)."""
    if str(h5_path).endswith(".json"):
        raw = json.loads(h5_path.read_text(encoding="utf-8"))
        return [
            {
                "rxn_id": str(r["rxn_id"]),
                "symbols": list(r["symbols"]),
                "coords": np.asarray(r["coords"], dtype=np.float64),
                "charge": int(r.get("charge", 0)),
                "spin": int(r.get("spin", 0)),
            }
            for r in raw[:n_samples]
        ]
    import h5py

    cands: list[tuple[str, list[str], np.ndarray]] = []
    with h5py.File(h5_path, "r") as f:
        keys = sorted(f.keys())
        rng = random.Random(seed)
        rng.shuffle(keys)
        for k in keys:
            grp = f[k]
            if "elements" not in grp or "TSG" not in grp:
                continue
            elems = np.asarray(grp["elements"][:])
            n_heavy = int(np.sum(elems > 1))
            if n_heavy < min_heavy:
                continue
            if any(int(z) not in Z_TO_SYM for z in elems):
                continue
            tsg = np.asarray(grp["TSG"][:], dtype=np.float64)
            if tsg.ndim == 3:
                tsg = tsg[0]
            if tsg.shape != (len(elems), 3):
                continue
            syms = [Z_TO_SYM[int(z)] for z in elems]
            cands.append((str(k), syms, tsg))
            if len(cands) >= n_samples:
                break
    return [{"rxn_id": k, "symbols": syms, "coords": coords, "charge": 0, "spin": 0} for k, syms, coords in cands]


def run_rgd1_audit(args, net, sym_to_z, device) -> None:
    import cupy as cp
    from pyscf import dft
    from dft_scf_flow.aux_projector import build_auxmol
    from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
    from dft_scf_flow.sad_cache import ElementSADCache

    sad = ElementSADCache(method="atom")
    items = load_rgd1_large_sample(Path(args.rgd1_h5), n_samples=args.limit, min_heavy=args.min_heavy, seed=args.seed)
    if args.num_shards > 1:
        items = [it for i, it in enumerate(items) if i % args.num_shards == args.shard_idx]
    print(
        f"[audit_rgd1] loaded={len(items)} min_heavy={args.min_heavy} thresh={args.dirad_thresh} "
        f"shard={args.shard_idx}/{args.num_shards}",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows.append(r)
                if not r.get("error"):
                    done.add(str(r["rxn_id"]))

    try:
        gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8", errors="ignore")
    except Exception:
        gpu_name = "cuda"
    src_lvl = 0.0 if float(args.source_level) < 0 else float(args.source_level)

    for idx, it in enumerate(items, 1):
        rid = str(it["rxn_id"])
        if rid in done:
            continue
        try:
            syms, coords = it["symbols"], it["coords"]
            pred = _predict_v3_blind(net, sym_to_z, syms, coords, 0, 0, device, source_level=src_lvl)
            mol = _build_mol(syms, coords, args.target_basis, 0, 0)
            aux = build_auxmol(mol, auxbasis=JFIT_AUX)
            dm_sad_cp = cp.asarray(sad.get_dm_sad(mol), dtype=cp.float64)
            sad_shift = sad.get_sad_basis_shift(mol, "def2-SVP", args.target_basis, auxbasis=JFIT_AUX)
            c_tot = pred["c_tot"] + sad_shift if sad_shift.size == pred["c_tot"].size else pred["c_tot"]

            t_df0 = time.perf_counter()
            mf_df = dft.RKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
            mf_df.grids.level = 3; mf_df.conv_tol = 1e-8; mf_df.max_cycle = 100; mf_df.verbose = 0
            mf_df.with_df.build(); mf_df.grids.build()
            cp.cuda.Stream.null.synchronize()
            df_build_s = time.perf_counter() - t_df0

            # 1. Closed-shell RKS baseline
            t0 = time.perf_counter()
            mf_rks = dft.RKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
            mf_rks.grids = mf_df.grids; mf_rks.with_df = mf_df.with_df; mf_rks.conv_tol = 1e-8; mf_rks.max_cycle = 100; mf_rks.verbose = 0
            e_rks = float(mf_rks.kernel())
            cp.cuda.Stream.null.synchronize()
            rks_wall_s = time.perf_counter() - t0
            rks_cyc = int(mf_rks.cycles)

            # Optional same-GPU rks_gpu.stability() timing (for apples-to-apples comparison on identical GPU!)
            gpu_stab_wall_s = None
            gpu_stab_unstable = None
            if args.gpu_stab:
                t_st = time.perf_counter()
                try:
                    rks_st = dft.RKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
                    rks_st.grids.level = 1; rks_st.verbose = 0
                    rks_st.with_df = mf_df.with_df
                    rks_st.mo_coeff = mf_rks.mo_coeff
                    rks_st.mo_occ = mf_rks.mo_occ
                    rks_st.mo_energy = mf_rks.mo_energy
                    rks_st.e_tot = float(e_rks)
                    _, _, _, stable_g = rks_st.stability(
                        internal=False, external=True, return_status=True, nroots=1, tol=1e-3
                    )
                    cp.cuda.Stream.null.synchronize()
                    gpu_stab_unstable = not bool(stable_g)
                except Exception:
                    gpu_stab_unstable = None
                gpu_stab_wall_s = time.perf_counter() - t_st

            # 2. If V3 flags potential BS (dirad_prob >= thresh), run zero-oracle BS-UKS reconstruction
            #    + automatic 2nd-branch / 45-deg HOMO-LUMO mix fallback if single branch collapses (s2 < 0.05)!
            flagged = pred["dirad_prob"] >= float(args.dirad_thresh)
            e_uks = e_rks
            uks_s2 = 0.0
            uks_cyc = 0
            uks_wall_s = 0.0
            recon_wall_s = 0.0
            fallback_wall_s = 0.0
            fallback_stage = "none"
            uks_conv = True
            if flagged:
                t1 = time.perf_counter()
                mf_uks = dft.UKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
                mf_uks.grids = mf_df.grids; mf_uks.with_df = mf_df.with_df; mf_uks.conv_tol = 1e-8; mf_uks.max_cycle = 100; mf_uks.verbose = 0
                cg = build_gpu_coarse_grids(mol, grid_level=0)
                rec = gpu_reconstruct_rsh_dm0(
                    mol, aux, c_tot, c_spin=pred["c_spin"], dm_sad=dm_sad_cp,
                    is_uks=True, k_from_sl=True, sl_xc="PBE", xc=XC_TARGET,
                    mf_gpu=mf_uks, coarse_grids=cg, grid_level=0, spin_zeeman_adapt=True,
                )
                recon_wall_s = time.perf_counter() - t1
                e_uks = float(mf_uks.kernel(rec["dm0_cp"]))
                cp.cuda.Stream.null.synchronize()
                uks_wall_s = time.perf_counter() - t1
                uks_cyc = int(mf_uks.cycles)
                uks_s2 = float(mf_uks.spin_square()[0])
                uks_conv = bool(mf_uks.converged)

                # Automatic collapse guard for flagged reactions where single branch collapsed to closed shell
                if args.enable_branch_fallback and (not uks_conv or uks_s2 < 0.05):
                    t_fb0 = time.perf_counter()
                    sec_idx = select_diverse_spin_branch_index(pred["c_spin_branches"], int(pred["best_branch_idx"]))
                    if sec_idx is not None:
                        mf_u2 = dft.UKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
                        mf_u2.grids = mf_df.grids; mf_u2.with_df = mf_df.with_df; mf_u2.conv_tol = 1e-8; mf_u2.max_cycle = 100; mf_u2.verbose = 0
                        rec2 = gpu_reconstruct_rsh_dm0(
                            mol, aux, c_tot, c_spin=pred["c_spin_branches"][sec_idx], dm_sad=dm_sad_cp,
                            is_uks=True, k_from_sl=True, sl_xc="PBE", xc=XC_TARGET,
                            mf_gpu=mf_u2, coarse_grids=cg, grid_level=0, spin_zeeman_adapt=True,
                        )
                        e_u2 = float(mf_u2.kernel(rec2["dm0_cp"]))
                        cp.cuda.Stream.null.synchronize()
                        s2_u2 = float(mf_u2.spin_square()[0])
                        uks_cyc += int(mf_u2.cycles)
                        if mf_u2.converged and s2_u2 > 0.05 and e_u2 < e_uks - 1e-5:
                            e_uks, uks_s2, uks_conv = e_u2, s2_u2, True
                            fallback_stage = "branch2"

                    if (not uks_conv) or uks_s2 < 0.05:
                        mo_c_r = cp.asnumpy(mf_rks.mo_coeff)
                        mo_occ_r = cp.asnumpy(mf_rks.mo_occ)
                        dm_hl = _homo_lumo_mix_dm0(mo_c_r, mo_occ_r, 45.0)
                        mf_hl = dft.UKS(mol, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
                        mf_hl.grids = mf_df.grids; mf_hl.with_df = mf_df.with_df; mf_hl.conv_tol = 1e-8; mf_hl.max_cycle = 100; mf_hl.verbose = 0
                        e_hl = float(mf_hl.kernel(cp.asarray(dm_hl, dtype=cp.float64)))
                        cp.cuda.Stream.null.synchronize()
                        s2_hl = float(mf_hl.spin_square()[0])
                        uks_cyc += int(mf_hl.cycles)
                        if mf_hl.converged and s2_hl > 0.05 and e_hl < e_uks - 1e-5:
                            e_uks, uks_s2, uks_conv = e_hl, s2_hl, True
                            fallback_stage = "hl_mix"
                    fallback_wall_s = time.perf_counter() - t_fb0
                    uks_wall_s += fallback_wall_s

            err_kcal = max(0.0, (e_rks - e_uks) * HA_TO_KCAL) if (flagged and uks_conv and uks_s2 > 0.05) else 0.0
            row = {
                "rxn_id": rid,
                "gpu_name": gpu_name,
                "source_level": src_lvl,
                "natoms": len(syms),
                "n_heavy": sum(1 for s in syms if s != "H"),
                "dirad_prob": float(pred["dirad_prob"]),
                "c_spin_norm": float(pred["c_spin_norm"]),
                "nn_wall_s": float(pred["nn_wall_s"]),
                "df_build_s": float(df_build_s),
                "recon_wall_s": float(recon_wall_s),
                "fallback_wall_s": float(fallback_wall_s),
                "fallback_stage": fallback_stage,
                "flagged": bool(flagged),
                "rks_e_ha": e_rks,
                "rks_cycles": rks_cyc,
                "rks_wall_s": rks_wall_s,
                "rks_converged": bool(mf_rks.converged),
                "gpu_stab_wall_s": gpu_stab_wall_s,
                "gpu_stab_unstable": gpu_stab_unstable,
                "uks_e_ha": e_uks,
                "uks_cycles": uks_cyc,
                "uks_wall_s": uks_wall_s,
                "uks_s2": uks_s2,
                "uks_converged": uks_conv,
                "closed_shell_error_kcal": err_kcal,
                "error": None,
            }
            mf_df.with_df.reset()
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as exc:
            row = {"rxn_id": rid, "gpu_name": gpu_name, "error": f"{type(exc).__name__}: {exc}"}

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        if idx % 10 == 0 or row.get("closed_shell_error_kcal", 0.0) > 5.0 or idx == len(items):
            print(
                f"[RGD1 {idx:3d}/{len(items)}] {rid} nat={row.get('natoms')} prob={row.get('dirad_prob', 0):.3f} "
                f"s2={row.get('uks_s2', 0):.2f} err_kcal={row.get('closed_shell_error_kcal', 0):.2f} err={row.get('error')}",
                flush=True,
            )

    valid = [r for r in rows if not r.get("error")]
    gt1 = sum(1 for r in valid if r["closed_shell_error_kcal"] > 1.0)
    gt5 = sum(1 for r in valid if r["closed_shell_error_kcal"] > 5.0)
    gt10 = sum(1 for r in valid if r["closed_shell_error_kcal"] > 10.0)
    gt20 = sum(1 for r in valid if r["closed_shell_error_kcal"] > 20.0)
    print(
        f"\n[AUDIT_RGD1 SUMMARY n={len(valid)}] >1kcal={gt1} ({100*gt1/max(1,len(valid)):.1f}%) | "
        f">5kcal={gt5} ({100*gt5/max(1,len(valid)):.1f}%) | >10kcal={gt10} | >20kcal={gt20}",
        flush=True,
    )


def run_omol25_audit(args, net, sym_to_z, device) -> None:
    import cupy as cp
    from pyscf import dft
    from dft_scf_flow.aux_projector import build_auxmol
    from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
    from dft_scf_flow.sad_cache import ElementSADCache

    sad = ElementSADCache(method="atom")
    in_dir = Path(args.omol25_dir)
    dirs = sorted([d for d in in_dir.iterdir() if d.is_dir() and (d / "orca.tar.zst").exists()])

    # Filter to up to `limit` clean M_S=0 reactive samples
    items = []
    for d in dirs:
        try:
            meta = parse_orca_tar_zst(d / "orca.tar.zst")
            ok, _ = filter_omol25_sample(meta, allowed_elements=V3_MAIN_GROUP_ELEMENTS, max_natoms=100, source_path=d.name)
            if ok and int(meta["spin"]) == 0:
                items.append((d, meta))
                if len(items) >= int(args.limit):
                    break
        except Exception:
            continue
    print(f"[audit_omol25] selected={len(items)} clean M_S=0 reactive frames (thresh={args.dirad_thresh})", flush=True)
    if args.num_shards > 1:
        items = [it for i, it in enumerate(items) if i % args.num_shards == args.shard_idx]
        print(f"[audit_omol25] shard {args.shard_idx}/{args.num_shards} -> {len(items)} frames", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows.append(r)
                if not r.get("error"):
                    done.add(str(r["sample_id"]))

    try:
        gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8", errors="ignore")
    except Exception:
        gpu_name = "cuda"
    src_lvl = 1.0 if float(args.source_level) < 0 else float(args.source_level)

    for idx, (sdir, meta) in enumerate(items, 1):
        sid = sdir.name
        if sid in done:
            continue
        try:
            syms, coords, chg = meta["symbols"], meta["coords"], int(meta["charge"])
            orca_s2 = float(meta["s2_actual"])
            orca_e = float(meta["orca_energy_ha"]) if meta.get("orca_energy_ha") is not None else None
            pred = _predict_v3_blind(net, sym_to_z, syms, coords, chg, 0, device, source_level=src_lvl)

            # Audit target: frames where OMol25 official calculation was closed-shell (orca_s2 < 0.01)
            # AND SpinFlow-TS V3 flags hidden BS instability (dirad_prob >= thresh)!
            orca_was_closed = orca_s2 < 0.01
            flagged = pred["dirad_prob"] >= float(args.dirad_thresh)
            verified_lower_svp = False
            verified_lower_wb97mv = False
            svp_drop_kcal = 0.0
            wb97mv_drop_kcal = 0.0
            svp_s2 = 0.0
            wb97mv_s2 = 0.0
            df_build_s = 0.0

            if orca_was_closed and flagged:
                # Stage 1: Fast wB97X-D/def2-SVP screening (RKS vs SpinFlow-V3 BS-UKS)
                mol_s = _build_mol(syms, coords, "def2-SVP", chg, 0)
                aux_s = build_auxmol(mol_s, auxbasis=JFIT_AUX)
                dm_sad_s = cp.asarray(sad.get_dm_sad(mol_s), dtype=cp.float64)
                c_tot_s = pred["c_tot"]

                t_df0 = time.perf_counter()
                mf_r = dft.RKS(mol_s, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
                mf_r.grids.level = 3; mf_r.conv_tol = 1e-8; mf_r.max_cycle = 100; mf_r.verbose = 0
                mf_r.with_df.build(); mf_r.grids.build()
                cp.cuda.Stream.null.synchronize()
                df_build_s = time.perf_counter() - t_df0
                e_r_s = float(mf_r.kernel())

                mf_u = dft.UKS(mol_s, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
                mf_u.grids = mf_r.grids; mf_u.with_df = mf_r.with_df; mf_u.conv_tol = 1e-8; mf_u.max_cycle = 100; mf_u.verbose = 0
                cg_s = build_gpu_coarse_grids(mol_s, grid_level=0)
                rec_s = gpu_reconstruct_rsh_dm0(
                    mol_s, aux_s, c_tot_s, c_spin=pred["c_spin"], dm_sad=dm_sad_s,
                    is_uks=True, k_from_sl=True, atomic_k_corr=(chg != 0), sl_xc="PBE", xc=XC_TARGET,
                    mf_gpu=mf_u, coarse_grids=cg_s, grid_level=0, spin_zeeman_adapt=True,
                )
                e_u_s = float(mf_u.kernel(rec_s["dm0_cp"]))
                svp_s2 = float(mf_u.spin_square()[0])
                svp_drop_kcal = (e_r_s - e_u_s) * HA_TO_KCAL if (mf_u.converged and svp_s2 > 0.05) else 0.0
                if args.enable_branch_fallback and (not mf_u.converged or svp_s2 < 0.05):
                    dm_hl = _homo_lumo_mix_dm0(cp.asnumpy(mf_r.mo_coeff), cp.asnumpy(mf_r.mo_occ), 45.0)
                    mf_hl = dft.UKS(mol_s, xc=XC_TARGET).density_fit(auxbasis=DF_AUX).to_gpu()
                    mf_hl.grids = mf_r.grids; mf_hl.with_df = mf_r.with_df; mf_hl.conv_tol = 1e-8; mf_hl.max_cycle = 100; mf_hl.verbose = 0
                    e_hl = float(mf_hl.kernel(cp.asarray(dm_hl, dtype=cp.float64)))
                    s2_hl = float(mf_hl.spin_square()[0])
                    if mf_hl.converged and s2_hl > 0.05 and (e_r_s - e_hl) * HA_TO_KCAL > svp_drop_kcal:
                        mf_u, e_u_s, svp_s2 = mf_hl, e_hl, s2_hl
                        svp_drop_kcal = (e_r_s - e_u_s) * HA_TO_KCAL
                verified_lower_svp = svp_drop_kcal > 1.0
                dm_u_svp_np = cp.asnumpy(mf_u.make_rdm1()) if verified_lower_svp else None
                mf_r.with_df.reset()
                cp.get_default_memory_pool().free_all_blocks()

                # Stage 2: Exact OMol25 level-of-theory verification (wB97M-V/def2-TZVPD + VV10) vs official ORCA E!
                if verified_lower_svp and orca_e is not None and len(syms) <= 65:
                    from pyscf import scf as _pyscf_scf

                    mol_tz = _build_mol(syms, coords, "def2-TZVPD", chg, 0)
                    use_df_tz = int(mol_tz.nao) <= int(args.nao_df_cap)
                    mf_mv = dft.UKS(mol_tz, xc="wb97m_v")
                    if use_df_tz:
                        mf_mv = mf_mv.density_fit(auxbasis=DF_AUX)
                    mf_mv = mf_mv.to_gpu()
                    mf_mv.nlc = "VV10"; mf_mv.grids.level = 3; mf_mv.nlcgrids.level = 1
                    mf_mv.conv_tol = 1e-8; mf_mv.max_cycle = 100; mf_mv.verbose = 0
                    dm_tz_a = _pyscf_scf.addons.project_dm_nr2nr(mol_s, dm_u_svp_np[0], mol_tz)
                    dm_tz_b = _pyscf_scf.addons.project_dm_nr2nr(mol_s, dm_u_svp_np[1], mol_tz)
                    dm_tz_0 = cp.asarray(np.stack([dm_tz_a, dm_tz_b], axis=0), dtype=cp.float64)
                    e_mv_bs = float(mf_mv.kernel(dm_tz_0))
                    wb97mv_s2 = float(mf_mv.spin_square()[0])
                    if mf_mv.converged and wb97mv_s2 > 0.05:
                        wb97mv_drop_kcal = (orca_e - e_mv_bs) * HA_TO_KCAL
                        verified_lower_wb97mv = wb97mv_drop_kcal > 1.0
                    if use_df_tz:
                        mf_mv.with_df.reset()
                    cp.get_default_memory_pool().free_all_blocks()

            row = {
                "sample_id": sid,
                "gpu_name": gpu_name,
                "source_level": src_lvl,
                "natoms": len(syms),
                "charge": chg,
                "orca_is_uks": bool(meta["is_unrestricted"]),
                "orca_s2": orca_s2,
                "orca_energy_ha": orca_e,
                "orca_was_closed": bool(orca_was_closed),
                "dirad_prob": float(pred["dirad_prob"]),
                "c_spin_norm": float(pred["c_spin_norm"]),
                "nn_wall_s": float(pred["nn_wall_s"]),
                "df_build_s": float(df_build_s),
                "flagged": bool(flagged),
                "svp_s2": svp_s2,
                "svp_drop_kcal": svp_drop_kcal,
                "verified_lower_svp": bool(verified_lower_svp),
                "wb97mv_s2": wb97mv_s2,
                "wb97mv_drop_vs_orca_kcal": wb97mv_drop_kcal,
                "verified_beats_official_gbw": bool(verified_lower_wb97mv),
                "error": None,
            }
        except Exception as exc:
            row = {"sample_id": sid, "gpu_name": gpu_name, "error": f"{type(exc).__name__}: {exc}"}

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        if idx % 20 == 0 or row.get("verified_beats_official_gbw") or row.get("verified_lower_svp") or idx == len(items):
            print(
                f"[OMol25 {idx:3d}/{len(items)}] {sid[:34]:34s} orca_s2={row.get('orca_s2', 0):.2f} "
                f"prob={row.get('dirad_prob', 0):.3f} svp_drop={row.get('svp_drop_kcal', 0):.2f} "
                f"mv_drop={row.get('wb97mv_drop_vs_orca_kcal', 0):.2f} beat_gbw={row.get('verified_beats_official_gbw')} err={row.get('error')}",
                flush=True,
            )

    valid = [r for r in rows if not r.get("error")]
    n_closed_orca = sum(1 for r in valid if r["orca_was_closed"])
    n_svp = sum(1 for r in valid if r["verified_lower_svp"])
    n_gbw = sum(1 for r in valid if r["verified_beats_official_gbw"])
    print(
        f"\n[AUDIT_OMOL25 SUMMARY n={len(valid)}] orca_closed={n_closed_orca} | "
        f"verified_lower_SVP(>1kcal)={n_svp} | verified_beats_official_GBW(>1kcal)={n_gbw}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Sprint 2.3: 1,000-Reaction Symmetry-Locking Audit")
    ap.add_argument("--mode", choices=["rgd1", "omol25"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rgd1-h5", default="/content/work1/data/RGD1_CHNO.h5")
    ap.add_argument("--omol25-dir", default="/content/work1/omol25/chunks/ood_audit650")
    ap.add_argument("--target-basis", default="def2-SVP")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--min-heavy", type=int, default=8)
    ap.add_argument("--dirad-thresh", type=float, default=0.35)
    ap.add_argument("--source-level", type=float, default=-1.0, help="V3.1 1-bit level conditioning (-1=auto: 0 for rgd1, 1 for omol25)")
    ap.add_argument("--gpu-stab", action=argparse.BooleanOptionalAction, default=False, help="Also time same-GPU rks_gpu.stability() on RGD1 for apples-to-apples timing")
    ap.add_argument("--enable-branch-fallback", action=argparse.BooleanOptionalAction, default=True, help="Try 2nd spin branch + 45-deg HL mix when flagged single branch collapses (s2 < 0.05)")
    ap.add_argument("--nao-df-cap", type=int, default=1350, help="Direct-GPU fallback above nao_df_cap for V100-32GB VRAM safety")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    from dft_scf_flow.equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema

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

    if args.mode == "rgd1":
        run_rgd1_audit(args, net, sym_to_z, device)
    else:
        run_omol25_audit(args, net, sym_to_z, device)


if __name__ == "__main__":
    main()
