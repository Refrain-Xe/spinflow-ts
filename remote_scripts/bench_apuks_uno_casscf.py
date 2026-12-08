#!/usr/bin/env python
"""Wave 3A: Yamaguchi AP-UKS Spin Projection + Zero-Human BS-UNO -> CASSCF / FIC-NEVPT2
Multireference Barrier Calibration on Transition1x Diradical Reactions.

Evaluates:
  1. Closed-shell DF-RKS (collapsed singlet TS vs true R/P);
  2. Broken-symmetry DF-BS-UKS (with spin contamination <S^2>_BS);
  3. Yamaguchi Approximate Spin Projection (AP-UKS) using a single triplet HS-UKS calc;
  4. Zero-human Unpaired Natural Orbital (UNO) automatic active-space selection -> CASSCF + FIC-NEVPT2
     compared head-to-head against canonical RKS frontier-MO initialization.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HA_TO_KCAL = 627.509474

_CFG: dict[str, Any] = {}


def yamaguchi_ap_energy(
    e_bs: float,
    s2_bs: float,
    e_hs: float,
    s2_hs: float,
) -> tuple[float, float]:
    """Compute Yamaguchi spin-projected energy E_AP and projection weight w.

    For singlet broken-symmetry state coupled with the next-higher spin (triplet):
        w = <S^2>_BS / max(1e-8, <S^2>_HS - <S^2>_BS)
        E_AP = E_BS + w * (E_BS - E_HS)
    If <S^2>_BS < 1e-4 (closed shell) or <S^2>_HS <= <S^2>_BS + 0.05 (degenerate/invalid),
    returns (e_bs, 0.0) safely.
    """
    if float(s2_bs) < 1e-4 or float(s2_hs) <= float(s2_bs) + 0.05:
        return float(e_bs), 0.0
    w = float(s2_bs) / max(1e-8, float(s2_hs) - float(s2_bs))
    e_ap = float(e_bs) + w * (float(e_bs) - float(e_hs))
    return float(e_ap), float(w)


def compute_uno_orbitals(
    dm_tot: np.ndarray,
    s_ao: np.ndarray,
    occ_low: float = 0.02,
    occ_high: float = 1.98,
    min_ncas: int = 2,
    max_ncas: int = 8,
    eig_floor: float = 1e-12,
    fock_avg: np.ndarray | None = None,
) -> dict[str, Any]:
    """Construct S-orthonormal Unrestricted Natural Orbitals (UNOs) from a total
    density matrix D_tot = D_alpha + D_beta and select a symmetric CASSCF active window
    centered on the Fermi level (nocc = nelec // 2) containing all fractional occupations.

    When `fock_avg` = 0.5 * (F_alpha + F_beta) is provided (B6 fix), performs strict
    spin-averaged Fock matrix semi-canonicalization inside the doubly occupied
    (occ > occ_high) and virtual (occ < occ_low) subspaces while preserving the
    fractional-occupation core (occ_low <= occ <= occ_high) verbatim. This guarantees
    exact S-orthonormality (C^T S C = I) and selects true frontier valence pi/pi* orbitals
    rather than UHF spin-polarized sigma/2p' intruders whenever target_ncas > n_frac
    (fixing pxylylene_twist (8,8)).
    """
    dm_sym = 0.5 * (np.asarray(dm_tot, dtype=np.float64) + np.asarray(dm_tot, dtype=np.float64).T)
    s_sym = 0.5 * (np.asarray(s_ao, dtype=np.float64) + np.asarray(s_ao, dtype=np.float64).T)
    nao = int(s_sym.shape[0])

    sv, svec = np.linalg.eigh(s_sym)
    sv = np.maximum(sv, float(eig_floor))
    sqrt_sv = np.sqrt(sv)
    s_half = (svec * sqrt_sv[None, :]) @ svec.T
    s_inv_half = (svec / sqrt_sv[None, :]) @ svec.T

    p_orth = s_half @ dm_sym @ s_half
    p_orth = 0.5 * (p_orth + p_orth.T)
    occ_asc, v_asc = np.linalg.eigh(p_orth)
    order = np.argsort(occ_asc)[::-1]
    occ_uno = np.clip(occ_asc[order], 0.0, 2.0)
    v_desc = v_asc[:, order]
    mo_uno = s_inv_half @ v_desc

    nelec_est = max(0, int(round(float(np.trace(dm_sym @ s_sym)))))
    nocc = nelec_est // 2
    max_sym_ncas = max(0, 2 * min(nocc, nao - nocc))

    frac_mask = (occ_uno >= float(occ_low)) & (occ_uno <= float(occ_high))
    n_frac = int(np.sum(frac_mask))
    frac_occs = [float(x) for x in occ_uno[frac_mask]]

    semi_canonicalized = False
    mo_energy_sc: np.ndarray | None = None
    if fock_avg is not None:
        f_arr = np.asarray(fock_avg, dtype=np.float64)
        if f_arr.ndim == 3 and f_arr.shape[0] == 2:
            f_arr = 0.5 * (f_arr[0] + f_arr[1])
        f_sym = 0.5 * (f_arr + f_arr.T)
        if f_sym.shape == (nao, nao):
            # Symmetrically partition into doubly occupied D, fractional core A0, and virtual V
            # around the Fermi level nocc so D and V are strictly S-orthogonal to A0.
            k_occ = int(np.sum(occ_uno[:nocc] <= float(occ_high)))
            k_virt = int(np.sum(occ_uno[nocc:] >= float(occ_low)))
            k_frac = min(nocc, nao - nocc, max(k_occ, k_virt))
            n_d = nocc - k_frac
            n_a0_end = nocc + k_frac

            mo_sc = mo_uno.copy()
            if n_d > 1:
                c_d = mo_uno[:, :n_d]
                f_d = c_d.T @ f_sym @ c_d
                f_d = 0.5 * (f_d + f_d.T)
                _, u_d = np.linalg.eigh(f_d)  # ascending energy -> highest-energy frontier occupied closest to A0!
                mo_sc[:, :n_d] = c_d @ u_d
            if (nao - n_a0_end) > 1:
                c_v = mo_uno[:, n_a0_end:]
                f_v = c_v.T @ f_sym @ c_v
                f_v = 0.5 * (f_v + f_v.T)
                _, u_v = np.linalg.eigh(f_v)  # ascending energy -> lowest-energy frontier virtuals closest to A0!
                mo_sc[:, n_a0_end:] = c_v @ u_v

            mo_uno = mo_sc
            # Recompute diagonal natural occupations & semi-canonical Fock energies in rotated basis
            sd_s = s_sym @ dm_sym @ s_sym
            occ_uno = np.clip(np.einsum("ip,ij,jp->p", mo_uno, sd_s, mo_uno), 0.0, 2.0)
            mo_energy_sc = np.einsum("ip,ij,jp->p", mo_uno, f_sym, mo_uno)
            semi_canonicalized = True

    target_ncas = max(int(min_ncas), 2 * ((n_frac + 1) // 2))
    ncas = min(int(max_ncas), int(max_sym_ncas), target_ncas)
    if ncas % 2 != 0:
        ncas = max(0, ncas - 1)

    ncore = max(0, nocc - ncas // 2)
    active_indices = list(range(ncore, ncore + ncas))
    nelecas = int(ncas)

    return {
        "mo_uno": mo_uno,
        "occ_uno": occ_uno,
        "n_frac": n_frac,
        "frac_occs": frac_occs,
        "ncas": int(ncas),
        "nelecas": nelecas,
        "active_indices": active_indices,
        "semi_canonicalized": semi_canonicalized,
        "mo_energy_sc": mo_energy_sc,
    }


def _init_worker(cfg: dict[str, Any]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(cfg["omp_threads"])
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYSCF_MAX_MEMORY"] = "8000"
    global _CFG
    _CFG = cfg


def _homo_lumo_mix_dm(mo_c: np.ndarray, nelec_tot: int, nao: int) -> np.ndarray:
    nocc = int(nelec_tot) // 2
    if 0 < nocc < int(mo_c.shape[1]):
        c_occ = mo_c[:, :nocc]
        c_a = c_occ.copy()
        c_b = c_occ.copy()
        inv_s2 = 1.0 / np.sqrt(2.0)
        c_a[:, nocc - 1] = inv_s2 * (mo_c[:, nocc - 1] + mo_c[:, nocc])
        c_b[:, nocc - 1] = inv_s2 * (mo_c[:, nocc - 1] - mo_c[:, nocc])
        return np.stack([c_a @ c_a.T, c_b @ c_b.T], axis=0)
    c_occ = mo_c[:, :nocc] if nocc > 0 else np.zeros((nao, 0), dtype=np.float64)
    dm = c_occ @ c_occ.T
    return np.stack([dm, dm.copy()], axis=0)


def _run_df_rks(symbols: list[str], coords: np.ndarray, basis: str, xc: str, df_auxbasis: str, charge: int = 0) -> dict[str, Any]:
    from pyscf import dft, gto

    mol = gto.M(atom=list(zip(symbols, coords.tolist())), basis=basis, charge=charge, spin=0, unit="Angstrom", verbose=0)
    mf = dft.RKS(mol, xc=xc).density_fit(auxbasis=df_auxbasis)
    mf.grids.level = 3
    mf.conv_tol = 1e-8
    mf.max_cycle = 120
    mf.verbose = 0
    e_tot = float(mf.kernel())
    dm_r = np.asarray(mf.make_rdm1(), dtype=np.float64)
    fock_r = np.asarray(mf.get_fock(dm=dm_r), dtype=np.float64)
    return {
        "mol": mol,
        "e_tot": e_tot,
        "converged": bool(mf.converged),
        "cycles": int(mf.cycles),
        "mo_coeff": np.asarray(mf.mo_coeff, dtype=np.float64),
        "dm": dm_r,
        "fock_avg": 0.5 * (fock_r + fock_r.T),
        "s_ao": np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64),
    }


def _compute_spin_avg_fock_cpu(mol, dm: np.ndarray, xc: str, df_auxbasis: str) -> np.ndarray:
    """Compute exact spin-averaged Fock matrix 0.5*(F_a + F_b) for semi-canonical UNO selection."""
    from pyscf import dft

    dm_arr = np.asarray(dm, dtype=np.float64)
    is_uks = dm_arr.ndim == 3 and dm_arr.shape[0] == 2
    mf = (dft.UKS(mol, xc=xc) if is_uks else dft.RKS(mol, xc=xc)).density_fit(auxbasis=df_auxbasis)
    mf.grids.level = 3
    mf.verbose = 0
    fock = np.asarray(mf.get_fock(dm=dm_arr), dtype=np.float64)
    if fock.ndim == 3 and fock.shape[0] == 2:
        fock = 0.5 * (fock[0] + fock[1])
    return 0.5 * (fock + fock.T)


def _run_bs_uks(mol, xc: str, df_auxbasis: str, rks_mo: np.ndarray) -> dict[str, Any]:
    from pyscf import dft

    workspace = Path(__file__).resolve().parents[1]
    for p in (workspace / "src", workspace / "remote_ref"):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        from dft_scf_flow.stability import run_stabilized_scf
    except ImportError:
        from stability import run_stabilized_scf

    st_res = run_stabilized_scf(
        mol, xc=xc, is_uks=False, check_rks_to_uks=True, max_stab_cycles=3,
        with_df=True, df_auxbasis=df_auxbasis, grid_level=3, max_cycle=120, conv_tol=1e-8, stab_grid_level=1,
    )
    best_e = float(st_res["e_final"])
    best_s2 = float(st_res["s2_final"])
    best_dm = np.asarray(st_res["dm_final"], dtype=np.float64)
    best_conv = bool(st_res["final_converged"])

    if (not best_conv) or best_s2 < 1e-3:
        dm_mix = _homo_lumo_mix_dm(rks_mo, int(mol.nelectron), int(mol.nao))
        mf_u = dft.UKS(mol, xc=xc).density_fit(auxbasis=df_auxbasis)
        mf_u.grids.level = 3
        mf_u.conv_tol = 1e-8
        mf_u.max_cycle = 120
        mf_u.damp = 0.20
        mf_u.level_shift = 0.10
        mf_u.verbose = 0
        e_mix = float(mf_u.kernel(dm_mix))
        if mf_u.converged:
            mf_u2 = dft.UKS(mol, xc=xc).density_fit(auxbasis=df_auxbasis)
            mf_u2.grids.level = 3
            mf_u2.conv_tol = 1e-8
            mf_u2.max_cycle = 80
            mf_u2.verbose = 0
            e_mix = float(mf_u2.kernel(mf_u.make_rdm1()))
            mf_u = mf_u2
        s2_mix = float(mf_u.spin_square()[0])
        if mf_u.converged and (not best_conv or (s2_mix > 1e-3 and e_mix < best_e - 1e-6)):
            best_e = e_mix
            best_s2 = s2_mix
            best_dm = np.asarray(mf_u.make_rdm1(), dtype=np.float64)
            best_conv = True

    if best_dm.ndim == 2:
        dm_tot = best_dm
    else:
        dm_tot = best_dm[0] + best_dm[1]

    fock_avg = _compute_spin_avg_fock_cpu(mol, best_dm, xc=xc, df_auxbasis=df_auxbasis)
    return {
        "e_tot": best_e,
        "s2": best_s2,
        "dm_tot": dm_tot,
        "dm": best_dm,
        "fock_avg": fock_avg,
        "converged": best_conv,
    }


def _run_hs_triplet_uks(symbols: list[str], coords: np.ndarray, basis: str, xc: str, df_auxbasis: str, charge: int = 0) -> dict[str, Any]:
    from pyscf import dft, gto

    mol_hs = gto.M(atom=list(zip(symbols, coords.tolist())), basis=basis, charge=charge, spin=2, unit="Angstrom", verbose=0)
    mf_hs = dft.UKS(mol_hs, xc=xc).density_fit(auxbasis=df_auxbasis)
    mf_hs.grids.level = 3
    mf_hs.conv_tol = 1e-8
    mf_hs.max_cycle = 120
    mf_hs.verbose = 0
    e_hs = float(mf_hs.kernel())
    s2_hs = float(mf_hs.spin_square()[0]) if mf_hs.converged else 2.0
    return {"e_tot": e_hs, "s2": s2_hs, "converged": bool(mf_hs.converged)}


def _run_casscf_nevpt2(
    mol,
    mo_init: np.ndarray,
    ncas: int,
    nelecas: int,
    df_auxbasis: str,
    max_cycle_macro: int = 60,
    run_nevpt2: bool = True,
) -> dict[str, Any]:
    from pyscf import mcscf, mrpt, scf

    t0 = time.perf_counter()
    mf_hf = scf.RHF(mol).density_fit(auxbasis=df_auxbasis)
    mf_hf.verbose = 0
    mf_hf.build()
    mf_hf.with_df.build()
    mf_hf.mo_coeff = np.asarray(mo_init, dtype=np.float64)

    mc = mcscf.CASSCF(mf_hf, int(ncas), int(nelecas))
    mc.conv_tol = 1e-7
    mc.max_cycle_macro = int(max_cycle_macro)
    mc.verbose = 0
    macro_steps = [0]
    mc.callback = lambda _envs: macro_steps.__setitem__(0, macro_steps[0] + 1)

    e_casscf = None
    e_nevpt2 = None
    e_corr = None
    converged = False
    err = None
    try:
        e_tot, _, _, _, _ = mc.kernel(np.asarray(mo_init, dtype=np.float64))
        converged = bool(mc.converged)
        e_casscf = float(e_tot)
        if converged and run_nevpt2:
            e_corr = float(mrpt.NEVPT(mc).kernel())
            e_nevpt2 = float(e_casscf + e_corr)
    except Exception as exc:
        err = f"{type(exc).__name__}: {str(exc)[:180]}"

    return {
        "converged": converged,
        "macro_steps": int(macro_steps[0]),
        "e_casscf": e_casscf,
        "e_corr_nevpt2": e_corr,
        "e_nevpt2": e_nevpt2,
        "wall_s": float(time.perf_counter() - t0),
        "error": err,
    }


def _eval_one_reaction(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    basis = str(_CFG["basis"])
    xc = str(_CFG["xc"])
    df_aux = str(_CFG["df_auxbasis"])
    max_ncas = int(_CFG["max_ncas"])
    charge = int(task.get("charge", 0))
    symbols = task["symbols"]

    r_rks = _run_df_rks(symbols, task["coords_r"], basis, xc, df_aux, charge=charge)
    p_rks = _run_df_rks(symbols, task["coords_p"], basis, xc, df_aux, charge=charge)
    ts_rks_res = _run_df_rks(symbols, task["coords_ts_rks"], basis, xc, df_aux, charge=charge)

    if np.allclose(task["coords_ts_bs"], task["coords_ts_rks"], atol=1e-6):
        ts_bs_rks_ref = ts_rks_res
    else:
        ts_bs_rks_ref = _run_df_rks(symbols, task["coords_ts_bs"], basis, xc, df_aux, charge=charge)

    ts_bs_res = _run_bs_uks(ts_bs_rks_ref["mol"], xc, df_aux, ts_bs_rks_ref["mo_coeff"])
    ts_hs_res = _run_hs_triplet_uks(symbols, task["coords_ts_bs"], basis, xc, df_aux, charge=charge)
    e_ts_ap, ap_w = yamaguchi_ap_energy(
        ts_bs_res["e_tot"], ts_bs_res["s2"], ts_hs_res["e_tot"], ts_hs_res["s2"]
    )

    uno_rks = compute_uno_orbitals(
        ts_bs_rks_ref["dm"], ts_bs_rks_ref["s_ao"], max_ncas=max_ncas, fock_avg=ts_bs_rks_ref.get("fock_avg")
    )
    uno_bs = compute_uno_orbitals(
        ts_bs_res["dm_tot"], ts_bs_rks_ref["s_ao"], max_ncas=max_ncas, fock_avg=ts_bs_res.get("fock_avg")
    )
    ncas = int(uno_bs["ncas"])
    nelecas = int(uno_bs["nelecas"])

    mc_ts_uno = _run_casscf_nevpt2(ts_bs_rks_ref["mol"], uno_bs["mo_uno"], ncas, nelecas, df_aux)
    mc_ts_rks = _run_casscf_nevpt2(ts_bs_rks_ref["mol"], ts_bs_rks_ref["mo_coeff"], ncas, nelecas, df_aux)
    mc_r = _run_casscf_nevpt2(r_rks["mol"], r_rks["mo_coeff"], ncas, nelecas, df_aux)
    mc_p = _run_casscf_nevpt2(p_rks["mol"], p_rks["mo_coeff"], ncas, nelecas, df_aux)

    e_r_rks = float(r_rks["e_tot"])
    e_p_rks = float(p_rks["e_tot"])
    bar_fwd_rks = (ts_rks_res["e_tot"] - e_r_rks) * HA_TO_KCAL
    bar_fwd_bs = (ts_bs_res["e_tot"] - e_r_rks) * HA_TO_KCAL
    bar_fwd_ap = (e_ts_ap - e_r_rks) * HA_TO_KCAL

    bar_fwd_nevpt2 = None
    err_rks_kcal = err_bs_kcal = err_ap_kcal = None
    if mc_ts_uno["e_nevpt2"] is not None and mc_r["e_nevpt2"] is not None:
        bar_fwd_nevpt2 = (mc_ts_uno["e_nevpt2"] - mc_r["e_nevpt2"]) * HA_TO_KCAL
        err_rks_kcal = bar_fwd_rks - bar_fwd_nevpt2
        err_bs_kcal = bar_fwd_bs - bar_fwd_nevpt2
        err_ap_kcal = bar_fwd_ap - bar_fwd_nevpt2

    return {
        "sample_id": task["sample_id"],
        "sid": int(task["sid"]),
        "natoms": len(symbols),
        "basis": basis,
        "xc": xc,
        "e_r_rks": e_r_rks,
        "e_p_rks": e_p_rks,
        "e_ts_rks": float(ts_rks_res["e_tot"]),
        "e_ts_bs": float(ts_bs_res["e_tot"]),
        "s2_ts_bs": float(ts_bs_res["s2"]),
        "e_ts_hs": float(ts_hs_res["e_tot"]),
        "s2_ts_hs": float(ts_hs_res["s2"]),
        "e_ts_ap": float(e_ts_ap),
        "ap_weight": float(ap_w),
        "n_frac_rks": int(uno_rks["n_frac"]),
        "n_frac_bs": int(uno_bs["n_frac"]),
        "frac_occs_bs": uno_bs["frac_occs"],
        "ncas": ncas,
        "nelecas": nelecas,
        "casscf_uno": mc_ts_uno,
        "casscf_rks": mc_ts_rks,
        "casscf_r": mc_r,
        "casscf_p": mc_p,
        "barrier_fwd_rks_kcal": float(bar_fwd_rks),
        "barrier_fwd_bs_kcal": float(bar_fwd_bs),
        "barrier_fwd_ap_kcal": float(bar_fwd_ap),
        "barrier_fwd_nevpt2_kcal": None if bar_fwd_nevpt2 is None else float(bar_fwd_nevpt2),
        "err_rks_vs_nevpt2_kcal": err_rks_kcal,
        "err_bs_vs_nevpt2_kcal": err_bs_kcal,
        "err_ap_vs_nevpt2_kcal": err_ap_kcal,
        "wall_s": float(time.perf_counter() - t0),
    }


def _select_dirad_20_sids(test_records_path: str) -> list[int]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_t1x_e2e_v25 import _select_50_sids

    _, dirad_20 = _select_50_sids(test_records_path)
    return dirad_20


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 3A: AP-UKS + UNO -> CASSCF / FIC-NEVPT2 Benchmark")
    ap.add_argument("--endpoints-npz", default="/content/work/data/t1x_all_endpoints.npz")
    ap.add_argument("--test-records", default="/content/work/data/t1x_uks_cpu_jfit/records.jsonl")
    ap.add_argument("--sella-jsonl", default=None)
    ap.add_argument("--basis", default="def2-TZVP")
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    ap.add_argument("--df-auxbasis", default="def2-universal-jkfit")
    ap.add_argument("--max-ncas", type=int, default=6)
    ap.add_argument("--out", default="/content/work/out/wave3a_apuks_uno_casscf.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=3)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sella_bench_common import append_jsonl_row, load_t1x_triples_by_sid

    dirad_20 = _select_dirad_20_sids(args.test_records)
    specs = load_t1x_triples_by_sid(args.endpoints_npz, dirad_20)

    sella_coords_by_sid: dict[int, dict[str, np.ndarray]] = {}
    if args.sella_jsonl and Path(args.sella_jsonl).exists():
        for ln in Path(args.sella_jsonl).read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            sv = r.get("sid")
            if sv is None:
                continue
            c = r.get("final_coords")
            if c is not None:
                sella_coords_by_sid.setdefault(int(sv), {})[str(r.get("arm", ""))] = np.asarray(c, dtype=np.float64)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    done_sids: set[int] = set()
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            rows.append(r)
            done_sids.add(int(r["sid"]))
    elif not args.resume and out_path.exists():
        out_path.unlink()

    tasks = []
    for sv in dirad_20:
        if sv in done_sids or sv not in specs:
            continue
        sp = specs[sv]
        sc = sella_coords_by_sid.get(sv, {})
        c_ts_rks = sc.get("arm_minao", sp["coords_ts"])
        c_ts_bs = sc.get("arm_v25_zero_oracle", sc.get("arm_v25_gext_cfguard", sp["coords_ts"]))
        tasks.append(
            {
                "sid": sv,
                "sample_id": sp["sample_id"],
                "symbols": sp["symbols"],
                "charge": int(sp.get("charge", 0)),
                "coords_r": sp["coords_r"],
                "coords_p": sp["coords_p"],
                "coords_ts_rks": c_ts_rks,
                "coords_ts_bs": c_ts_bs,
            }
        )

    print(
        f"[wave3a] basis={args.basis} xc={args.xc} target={len(dirad_20)} done={len(done_sids)} pending={len(tasks)}",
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
                "max_ncas": args.max_ncas,
                "omp_threads": args.omp_threads,
            },),
        ) as pool:
            for r in pool.imap(_eval_one_reaction, tasks):
                append_jsonl_row(out_path, r)
                rows.append(r)
                cu = r["casscf_uno"]
                cr = r["casscf_rks"]
                print(
                    f"{r['sample_id']:<15s} nat={r['natoms']:2d} n_frac(rks/bs)={r['n_frac_rks']}/{r['n_frac_bs']} "
                    f"cas=({r['nelecas']},{r['ncas']}) s2_bs={r['s2_ts_bs']:.3f} "
                    f"uno_conv={int(cu['converged'])}({cu['macro_steps']}m) rks_conv={int(cr['converged'])}({cr['macro_steps']}m) "
                    f"err(rks/bs/ap)={r['err_rks_vs_nevpt2_kcal']}/{r['err_bs_vs_nevpt2_kcal']}/{r['err_ap_vs_nevpt2_kcal']}",
                    flush=True,
                )

    if rows:
        u_conv = sum(1 for r in rows if r["casscf_uno"]["converged"])
        r_conv = sum(1 for r in rows if r["casscf_rks"]["converged"])
        errs_r = [abs(r["err_rks_vs_nevpt2_kcal"]) for r in rows if r["err_rks_vs_nevpt2_kcal"] is not None]
        errs_b = [abs(r["err_bs_vs_nevpt2_kcal"]) for r in rows if r["err_bs_vs_nevpt2_kcal"] is not None]
        errs_a = [abs(r["err_ap_vs_nevpt2_kcal"]) for r in rows if r["err_ap_vs_nevpt2_kcal"] is not None]
        print(
            f"\nSUMMARY ({len(rows)}): CASSCF_conv UNO={u_conv}/{len(rows)} RKS={r_conv}/{len(rows)}; "
            f"mean_frac(rks/bs)={st.mean(r['n_frac_rks'] for r in rows):.2f}/{st.mean(r['n_frac_bs'] for r in rows):.2f}; "
            + (
                f"MAE_vs_NEVPT2(RKS/BS/AP)={st.mean(errs_r):.2f}/{st.mean(errs_b):.2f}/{st.mean(errs_a):.2f} kcal"
                if errs_r
                else "no NEVPT2 barriers"
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
