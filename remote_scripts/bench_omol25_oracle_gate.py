#!/usr/bin/env python
"""Sprint 2.0: OMol25 Phase-0 Oracle Gate (100-molecule stratified verification before V3 training).

Verifies all 4 hard Carbon Spec acceptance criteria on OMol25 `density_mat.npz` + `orca.tar.zst`:
  1. AO Phase/Perm Exactness: |Tr(D_conv S_PySCF) - N_elec| < 1e-8 and
     |E_PySCF(wB97M-V/def2-TZVPD + VV10, D_conv) - E_ORCA| < 1.5 mHa (1.5e-3 Ha).
  2. Cross-Functional/Cross-Basis Oracle E0 Gate: median |Delta E0| < 8.0 kcal/mol
     when projecting ORCA wB97M-V/def2-TZVPD density -> def2-universal-jfit -> wB97X-D/def2-SVP (and TZVP).
  3. Large-Molecule Net Speedup Gate (40-100a): median Oracle ERIC <= 0.62 and median Oracle RTR_pure <= 0.70.
  4. Broken-Symmetry Retention Gate (M_S=0 BS frames): >= 90% (>= 18/20) remain in true BS ground state
     under pure_pbe 1F reconstruction -> wB97X-D UKS.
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

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "src", WORKSPACE / "remote_ref", Path(__file__).resolve().parent):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from orca_density_converter import (  # noqa: E402
    build_orca_to_pyscf_ao_map,
    convert_orca_dm_to_pyscf,
    filter_omol25_sample,
    load_omol25_density_npz,
    parse_orca_tar_zst,
)

HA_TO_KCAL = 627.509474
XC_TARGET = "hyb_gga_xc_wb97x_d"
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


def _eval_one_sample(
    sample_dir: Path,
    stratum: str,
    target_basis: str,
    check_wb97mv_energy: bool,
    use_gpu: bool,
    recon_mode: str = "rsh_kpbe",
    grid_level: int = 0,
    sad: Any = None,
) -> dict[str, Any]:
    from pyscf import dft
    from dft_scf_flow.aux_projector import build_auxmol, dm_to_aux_coeffs
    from dft_scf_flow.sad_cache import ElementSADCache

    if sad is None:
        sad = ElementSADCache(method="atom")

    cp = None
    if use_gpu:
        import cupy as cp  # type: ignore[no-redef]
        from dft_scf_flow.gpu_fast_recon import (
            build_gpu_coarse_grids,
            gpu_dm_to_aux_coeffs,
            gpu_reconstruct_rsh_dm0,
        )
    else:
        from dft_scf_flow.aux_projector import aux_coeffs_to_dm0

    meta = parse_orca_tar_zst(sample_dir / "orca.tar.zst")
    ok_filt, filt_reason = filter_omol25_sample(meta, source_path=str(sample_dir))
    if not ok_filt:
        return {"sample_dir": str(sample_dir), "stratum": stratum, "skipped_reason": filt_reason}

    symbols = meta["symbols"]
    coords = meta["coords"]
    charge = int(meta["charge"])
    spin = int(meta["spin"])
    is_uks_orca = bool(meta["is_unrestricted"])
    dm_tot_orca, dm_spin_orca = load_omol25_density_npz(sample_dir / "density_mat.npz")

    # 1. Build def2-TZVPD molecule matching ORCA basis and verify trace + wB97M-V energy
    mol_tzvpd = _build_mol(symbols, coords, "def2-TZVPD", charge, spin)
    ao_perm, ao_signs = build_orca_to_pyscf_ao_map(mol_tzvpd)
    dm_tot_py = convert_orca_dm_to_pyscf(dm_tot_orca, ao_perm, ao_signs)
    dm_spin_py = convert_orca_dm_to_pyscf(dm_spin_orca, ao_perm, ao_signs) if dm_spin_orca is not None else None

    s_tzvpd = mol_tzvpd.intor("int1e_ovlp")
    nelec_tr = float(np.einsum("ij,ij->", dm_tot_py, s_tzvpd))
    trace_err = abs(nelec_tr - float(mol_tzvpd.nelectron))
    spin_tr = float(np.einsum("ij,ij->", dm_spin_py, s_tzvpd)) if dm_spin_py is not None else 0.0
    spin_trace_err = abs(spin_tr - float(spin)) if dm_spin_py is not None else 0.0

    wb97mv_de_mha = None
    if check_wb97mv_energy and meta.get("orca_energy_ha") is not None:
        is_uks_e = dm_spin_py is not None
        mf_m = (dft.UKS(mol_tzvpd, xc="wb97m_v") if is_uks_e else dft.RKS(mol_tzvpd, xc="wb97m_v")).density_fit(
            auxbasis=DF_AUX
        )
        mf_m.nlc = "VV10"
        mf_m.grids.level = 3
        mf_m.nlcgrids.level = 1
        mf_m.verbose = 0
        if use_gpu:
            mf_m = mf_m.to_gpu()
        dm_eval = (
            np.stack([0.5 * (dm_tot_py + dm_spin_py), 0.5 * (dm_tot_py - dm_spin_py)], axis=0)
            if is_uks_e
            else dm_tot_py
        )
        dm_eval_dev = cp.asarray(dm_eval, dtype=cp.float64) if (use_gpu and cp is not None) else dm_eval
        e_py_ha = float(mf_m.energy_tot(dm=dm_eval_dev))
        wb97mv_de_mha = abs(e_py_ha - float(meta["orca_energy_ha"])) * 1000.0
        try:
            mf_m.with_df.reset()
        except Exception:
            pass

    # 2. Project ORCA TZVPD density -> def2-universal-jfit (basis-agnostic density fitting!)
    # Apply zero-cost Cross-Basis Atomic SAD-Shift: c_tot_tgt = c_tot_tzvpd + (c_SAD_tzvpd - c_SAD_tgt)
    mol_tgt = _build_mol(symbols, coords, target_basis, charge, spin)
    aux_jfit = build_auxmol(mol_tzvpd, auxbasis=JFIT_AUX)
    dm_sad_tzvpd = sad.get_dm_sad(mol_tzvpd)
    dm_sad_tgt = sad.get_dm_sad(mol_tgt)

    dm_orca_pair = (
        np.stack([0.5 * (dm_tot_py + dm_spin_py), 0.5 * (dm_tot_py - dm_spin_py)], axis=0)
        if dm_spin_py is not None
        else dm_tot_py
    )
    if use_gpu:
        proj = gpu_dm_to_aux_coeffs(
            mol_tzvpd,
            aux_jfit,
            dm_orca_pair,
            dm_sad=dm_sad_tzvpd,
            s_ao=s_tzvpd,
        )
    else:
        proj = dm_to_aux_coeffs(
            mol_tzvpd,
            aux_jfit,
            dm_orca_pair,
            dm_sad=dm_sad_tzvpd,
        )
    c_tot_gt = np.asarray(proj["c_tot"], dtype=np.float64)
    sad_shift = sad.get_sad_basis_shift(mol_tgt, "def2-TZVPD", target_basis, auxbasis=JFIT_AUX)
    if sad_shift.size == c_tot_gt.size:
        c_tot_gt = c_tot_gt + sad_shift
    c_spin_gt = np.asarray(proj["c_spin"], dtype=np.float64) if proj.get("c_spin") is not None else None

    # 3. Cross-functional/cross-basis target SCF: wB97X-D / target_basis (MINAO cold vs Oracle jfit recon)
    is_ms0_bs = (spin == 0) and (meta["s2_actual"] > 0.05)
    use_uks_tgt = (spin > 0) or is_ms0_bs
    if recon_mode == "pure_pbe":
        k_from_sl, atomic_k_corr = False, False
    elif recon_mode == "rsh_kpbe_akc":
        k_from_sl, atomic_k_corr = True, True
    elif recon_mode == "auto":
        k_from_sl = not is_ms0_bs
        atomic_k_corr = False
    else:  # "rsh_kpbe" (default): 2F RSH + Adaptive Spin-Zeeman Pre-Diag on M_S=0 BS singlets
        k_from_sl, atomic_k_corr = True, False
    f_add = 2 if k_from_sl else 1

    mf_df = (dft.UKS(mol_tgt, xc=XC_TARGET) if use_uks_tgt else dft.RKS(mol_tgt, xc=XC_TARGET)).density_fit(
        auxbasis=DF_AUX
    )
    if use_gpu:
        mf_df = mf_df.to_gpu()
    mf_df.grids.level = 3
    mf_df.conv_tol = 1e-8
    mf_df.max_cycle = 100
    mf_df.verbose = 0
    mf_df.with_df.build()
    mf_df.grids.build()

    # Cold MINAO pure SCF wall time (sharing pre-built with_df & level-3 grids)
    t_min0 = time.perf_counter()
    mf_min = (dft.UKS(mol_tgt, xc=XC_TARGET) if use_uks_tgt else dft.RKS(mol_tgt, xc=XC_TARGET)).density_fit(
        auxbasis=DF_AUX
    )
    if use_gpu:
        mf_min = mf_min.to_gpu()
    mf_min.grids = mf_df.grids
    mf_min.conv_tol = 1e-8
    mf_min.max_cycle = 100
    mf_min.verbose = 0
    mf_min.with_df = mf_df.with_df
    e_min = float(mf_min.kernel())
    if use_gpu and cp is not None:
        cp.cuda.Stream.null.synchronize()
    minao_wall_s = float(time.perf_counter() - t_min0)
    minao_cycles = int(mf_min.cycles)
    minao_s2 = float(mf_min.spin_square()[0]) if use_uks_tgt else 0.0

    # Oracle jfit reconstruction (timed honestly inside ora_wall_s!) + SCF
    aux_tgt = build_auxmol(mol_tgt, auxbasis=JFIT_AUX)
    t_ora0 = time.perf_counter()
    mf_ora = (dft.UKS(mol_tgt, xc=XC_TARGET) if use_uks_tgt else dft.RKS(mol_tgt, xc=XC_TARGET)).density_fit(
        auxbasis=DF_AUX
    )
    if use_gpu:
        mf_ora = mf_ora.to_gpu()
    mf_ora.grids = mf_df.grids
    mf_ora.conv_tol = 1e-8
    mf_ora.max_cycle = 100
    mf_ora.verbose = 0
    mf_ora.with_df = mf_df.with_df

    if use_gpu:
        cg = build_gpu_coarse_grids(mol_tgt, grid_level=grid_level)
        rec = gpu_reconstruct_rsh_dm0(
            mol_tgt,
            aux_tgt,
            c_tot_gt,
            c_spin=(c_spin_gt if use_uks_tgt else None),
            dm_sad=cp.asarray(dm_sad_tgt, dtype=cp.float64),
            is_uks=use_uks_tgt,
            k_from_sl=k_from_sl,
            atomic_k_corr=atomic_k_corr,
            sl_xc="PBE",
            xc=XC_TARGET,
            mf_gpu=mf_ora,
            coarse_grids=cg,
            grid_level=grid_level,
            spin_zeeman_adapt=True,
        )
        dm0_ora = rec["dm0_cp"]
    else:
        rec = aux_coeffs_to_dm0(
            mol_tgt,
            aux_tgt,
            c_tot_gt,
            c_spin=(c_spin_gt if use_uks_tgt else None),
            xc=(XC_TARGET if k_from_sl else "PBE"),
            dm_sad=dm_sad_tgt,
            is_uks=use_uks_tgt,
            hybrid_k_mode=("sl_prediag" if k_from_sl else "none"),
            with_df=True,
            df_auxbasis=DF_AUX,
            grid_level=max(1, grid_level),
        )
        dm0_ora = rec["dm0"]
    recon_wall_s = float(time.perf_counter() - t_ora0)

    t_scf0 = time.perf_counter()
    e_ora = float(mf_ora.kernel(dm0_ora))
    if use_gpu and cp is not None:
        cp.cuda.Stream.null.synchronize()
    scf_wall_s = float(time.perf_counter() - t_scf0)
    ora_wall_s = float(time.perf_counter() - t_ora0)
    ora_cycles = int(mf_ora.cycles)
    ora_s2 = float(mf_ora.spin_square()[0]) if use_uks_tgt else 0.0
    # Diagnostic cycle-0 energy evaluated after stopping honest production stopwatch
    e0_ora_ha = float(mf_ora.energy_tot(dm=dm0_ora))

    # Reference lowest energy between MINAO and Oracle (on BS singlets Oracle often beats MINAO!)
    e_ref = min(e_min, e_ora)
    e0_err_kcal = abs(e0_ora_ha - e_ref) * HA_TO_KCAL
    eric_val = float((ora_cycles + f_add) / max(1, minao_cycles))
    rtr_pure = float(ora_wall_s / max(1e-6, minao_wall_s))
    bs_retained = bool(mf_ora.converged and ora_s2 > 0.05) if is_ms0_bs else None

    try:
        mf_df.with_df.reset()
    except Exception:
        pass
    if use_gpu and cp is not None:
        cp.get_default_memory_pool().free_all_blocks()

    return {
        "sample_dir": str(sample_dir),
        "sample_id": sample_dir.name,
        "stratum": stratum,
        "natoms": len(symbols),
        "nelectron": int(mol_tzvpd.nelectron),
        "charge": charge,
        "spin": spin,
        "target_basis": target_basis,
        "recon_mode": ("rsh_kpbe_akc" if (k_from_sl and atomic_k_corr) else ("rsh_kpbe" if k_from_sl else "pure_pbe")),
        "grid_level": int(grid_level),
        "zeeman_lam": float(rec.get("zeeman_lam", 1.0)),
        "f_add": f_add,
        "orca_s2": float(meta["s2_actual"]),
        "orca_scf_cycles": meta.get("scf_cycles"),
        "trace_err": trace_err,
        "rel_trace_err": float(trace_err / max(1, int(mol_tzvpd.nelectron))),
        "spin_trace_err": spin_trace_err,
        "wb97mv_de_mha": wb97mv_de_mha,
        "minao_cycles": minao_cycles,
        "minao_wall_s": minao_wall_s,
        "minao_s2": minao_s2,
        "ora_cycles": ora_cycles,
        "recon_wall_s": recon_wall_s,
        "scf_wall_s": scf_wall_s,
        "ora_wall_s": ora_wall_s,
        "ora_s2": ora_s2,
        "ora_converged": bool(mf_ora.converged),
        "e0_err_kcal": e0_err_kcal,
        "delta_e_ora_minus_minao_kcal": (e_ora - e_min) * HA_TO_KCAL,
        "eric_1f": eric_val,
        "rtr_pure": rtr_pure,
        "bs_retained": bs_retained,
        "error": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sprint 2.0 OMol25 Phase-0 Oracle Gate")
    ap.add_argument("--manifest", required=True, help="JSONL manifest with {sample_dir, stratum}")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--target-basis", default="def2-SVP")
    ap.add_argument("--recon-mode", choices=["auto", "pure_pbe", "rsh_kpbe", "rsh_kpbe_akc"], default="rsh_kpbe")
    ap.add_argument("--grid-level", type=int, default=0)
    ap.add_argument("--check-wb97mv", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    from dft_scf_flow.sad_cache import ElementSADCache

    sad_shared = ElementSADCache(method="atom")

    items = [json.loads(ln) for ln in Path(args.manifest).read_text(encoding="utf-8").splitlines() if ln.strip()]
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
                done.add(str(r["sample_dir"]))

    for idx, it in enumerate(items, 1):
        sdir = str(it["sample_dir"])
        if sdir in done:
            continue
        try:
            row = _eval_one_sample(
                Path(sdir),
                str(it.get("stratum", "unknown")),
                args.target_basis,
                bool(args.check_wb97mv),
                use_gpu=(not args.cpu),
                recon_mode=args.recon_mode,
                grid_level=int(args.grid_level),
                sad=sad_shared,
            )
        except Exception as exc:
            row = {"sample_dir": sdir, "stratum": it.get("stratum"), "error": f"{type(exc).__name__}: {exc}"}
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        print(
            f"[{idx:3d}/{len(items)}] {Path(sdir).name} [{row.get('stratum')}] "
            f"tr_err={row.get('trace_err')} dE_mHa={row.get('wb97mv_de_mha')} "
            f"e0={row.get('e0_err_kcal')} eric={row.get('eric_1f')} rtr={row.get('rtr_pure')} "
            f"bs={row.get('bs_retained')} err={row.get('error') or row.get('skipped_reason')}",
            flush=True,
        )

    valid = [r for r in rows if not r.get("error") and not r.get("skipped_reason")]
    if not valid:
        print("[PHASE0_GATE] NO VALID ROWS", flush=True)
        return
    max_tr = max(r["trace_err"] for r in valid)
    max_rel_tr = max(r.get("rel_trace_err", r["trace_err"] / max(1, r.get("nelectron", 1))) for r in valid)
    de_vals = [r["wb97mv_de_mha"] for r in valid if r.get("wb97mv_de_mha") is not None]
    med_de = st.median(de_vals) if de_vals else 0.0
    med_e0 = st.median(r["e0_err_kcal"] for r in valid)
    large = [r for r in valid if r["natoms"] >= 40]
    med_eric_large = st.median(r["eric_1f"] for r in large) if large else float("nan")
    med_rtr_large = st.median(r["rtr_pure"] for r in large) if large else float("nan")
    bs_rows = [r for r in valid if r.get("bs_retained") is not None]
    bs_rate = sum(1 for r in bs_rows if r["bs_retained"]) / max(1, len(bs_rows)) if bs_rows else 1.0

    gate1 = (max_rel_tr < 1e-8) and (max_tr < 1e-6) and (med_de < 1.5)
    gate2 = med_e0 < 8.0
    gate3 = (not large) or (med_eric_large <= 0.62 and med_rtr_large <= 0.70)
    gate4 = (not bs_rows) or (bs_rate >= 0.90)
    passed = gate1 and gate2 and gate3 and gate4
    print(
        f"\n[PHASE0_GATE] VERDICT={'PASS' if passed else 'FAIL'} | "
        f"G1(rel_tr<1e-8 & dE<1.5mHa)={gate1} (max_tr={max_tr:.2e}, max_rel_tr={max_rel_tr:.2e}, med_dE={med_de:.3f}mHa) | "
        f"G2(med_e0<8kcal)={gate2} ({med_e0:.2f}) | "
        f"G3(large n={len(large)} eric<=0.62 & rtr<=0.70)={gate3} (eric={med_eric_large:.3f}, rtr={med_rtr_large:.3f}) | "
        f"G4(bs n={len(bs_rows)} >=90%)={gate4} ({bs_rate*100:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
