#!/usr/bin/env python
"""Wave 3B: Real 58-116 Atom 3d-Transition-Metal Metalloenzyme Clusters (MME55).

Himo quantum-chemical active-site cluster protocol:
  - Load real MME55 geometries (Cu2, Ni, Fe, Mn, Co active sites; 58-116 atoms),
    charges (.CHRG, missing/empty -> 0), and spin multiplicities (.UHF -> 2S, missing/empty -> 0);
  - Freeze outer protein/ligand truncation shell via ASE FixAtoms and keep the inner
    metal coordination core free (~24 atoms closest to transition-metal center(s));
  - Perturb ONLY the free inner active-site core by 0.08 A RMSD;
  - Benchmark SCF Fock calls & convergence along Sella optimization in Cartesian
    coordinates (internal=False, hessian_natoms_cutoff=0):
      1. arm_minao     (cold MINAO guess per step)
      2. arm_prev_naive (naive density propagation)
      3. arm_g_ext_diis (Grassmann-DIIS wavefunction continuity)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TRANSITION_METALS = frozenset(
    {
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
        "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au",
    }
)

CARBON9_TRUE_TS_IDS: tuple[str, ...] = (
    "NiSOD_TS4",
    "Hc_3_TS1",
    "Hc_3_TS2",
    "Hc_1_BS_TS1",
    "AAP_ts1",
    "AAP_ts3",
    "PTE_ts1",
    "WFOR_ts1",
    "AH_ts2",
)

# Exact MME55 reactant pairings & Himo DLPNO-CCSD(T)/CBS reference barriers (kcal/mol) from MME55/ref.csv
CARBON9_REACTANT_MAP: dict[str, dict[str, Any]] = {
    "NiSOD_TS4": {"reactant_id": "NiSOD_4_triplet", "ref_barrier_kcal": 27.773, "mme55_rxn_id": 19},
    "Hc_3_TS1": {"reactant_id": "Hc_3_1", "ref_barrier_kcal": 5.229, "mme55_rxn_id": 25},
    "Hc_3_TS2": {"reactant_id": "Hc_3_2a", "ref_barrier_kcal": 4.165, "mme55_rxn_id": 26},
    "Hc_1_BS_TS1": {"reactant_id": "Hc_1_1", "ref_barrier_kcal": None, "mme55_rxn_id": None},
    "AAP_ts1": {"reactant_id": "AAP_r", "ref_barrier_kcal": 8.797, "mme55_rxn_id": 31},
    "AAP_ts3": {"reactant_id": "AAP_int2", "ref_barrier_kcal": 1.706, "mme55_rxn_id": 33},
    "PTE_ts1": {"reactant_id": "PTE_r", "ref_barrier_kcal": 6.652, "mme55_rxn_id": 36},
    "WFOR_ts1": {"reactant_id": "WFOR_r", "ref_barrier_kcal": 14.272, "mme55_rxn_id": 49},
    "AH_ts2": {"reactant_id": "AH_int2", "ref_barrier_kcal": 14.660, "mme55_rxn_id": 44},
}

HA_TO_KCAL = 627.509474


def build_sella_fixatoms_kwargs(
    sella_cls: Any,
    sella_order: int,
    has_fixatoms: bool,
    init_hessian_ev_a2: np.ndarray | None = None,
    delta0: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Construct Sella kwargs safely under FixAtoms constraints (B4 fix):
    explicitly disables conflicting rigid-body rotation/translation projection when FixAtoms is active!"""
    import inspect

    sig = inspect.signature(sella_cls.__init__)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    pes_params: dict[str, Any] = {}
    try:
        from sella.peswrapper import PES as _SellaPES

        pes_params = dict(inspect.signature(_SellaPES.__init__).parameters)
    except Exception:
        pes_params = {}

    kw: dict[str, Any] = {
        "order": int(sella_order),
        "internal": False,
        "trajectory": None,
        "logfile": None,
    }
    if has_fixatoms:
        # Disable global rigid-body projection modes that conflict with FixAtoms frozen outer shells!
        # In Sella >= 2.6, proj_rot & proj_trans are forwarded through Sella.__init__(**kwargs) -> PES.__init__.
        for flag_name in ("proj_rot", "proj_trans"):
            if flag_name in params or (has_var_kw and (not pes_params or flag_name in pes_params)):
                kw[flag_name] = False
        if "rotations" in params:
            kw["rotations"] = False
        if "use_TRICs" in params:
            kw["use_TRICs"] = False
    if delta0 is not None and "delta0" in params:
        kw["delta0"] = float(delta0)

    used_xtb_hess = False
    if init_hessian_ev_a2 is not None:
        h0_arr = np.asarray(init_hessian_ev_a2, dtype=np.float64)
        if "hessian_function" in params:
            kw["hessian_function"] = lambda _atoms, _h=h0_arr: _h.copy()
            used_xtb_hess = True
        elif "H0" in params:
            kw["H0"] = h0_arr
            used_xtb_hess = True
    return kw, used_xtb_hess


def compute_mme55_barrier_mae(
    ts_energies_ha: dict[str, float],
    reactant_energies_ha: dict[str, float],
    reactant_map: dict[str, dict[str, Any]] = CARBON9_REACTANT_MAP,
) -> dict[str, Any]:
    """Compute wB97X-D reaction barriers and exact MAE vs Himo DLPNO-CCSD(T)/CBS reference barriers."""
    per_rxn: list[dict[str, Any]] = []
    abs_errs: list[float] = []
    signed_errs: list[float] = []
    for ts_id, meta in reactant_map.items():
        r_id = str(meta["reactant_id"])
        ref_kcal = meta.get("ref_barrier_kcal")
        if ts_id not in ts_energies_ha or r_id not in reactant_energies_ha:
            continue
        bar_kcal = (float(ts_energies_ha[ts_id]) - float(reactant_energies_ha[r_id])) * HA_TO_KCAL
        err_kcal = None if ref_kcal is None else float(bar_kcal - float(ref_kcal))
        if err_kcal is not None:
            abs_errs.append(abs(err_kcal))
            signed_errs.append(err_kcal)
        per_rxn.append(
            {
                "ts_id": ts_id,
                "reactant_id": r_id,
                "e_ts_ha": float(ts_energies_ha[ts_id]),
                "e_r_ha": float(reactant_energies_ha[r_id]),
                "dft_barrier_kcal": float(bar_kcal),
                "ref_dlpno_ccsdt_kcal": None if ref_kcal is None else float(ref_kcal),
                "err_kcal": err_kcal,
            }
        )
    return {
        "n_paired": len(per_rxn),
        "n_with_dlpno_ref": len(abs_errs),
        "mae_kcal": float(np.mean(abs_errs)) if abs_errs else None,
        "me_kcal": float(np.mean(signed_errs)) if signed_errs else None,
        "max_abs_err_kcal": float(np.max(abs_errs)) if abs_errs else None,
        "per_reaction": per_rxn,
    }


@dataclass(frozen=True)
class MME55Cluster:
    sample_id: str
    symbols: list[str]
    coords: np.ndarray
    charge: int
    spin: int
    metal_indices: list[int]
    is_bs_singlet: bool = False


def _read_optional_int(path: Path, default: int = 0) -> int:
    if not path.exists():
        return int(default)
    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        return int(default)
    return int(txt.splitlines()[0].strip())


def load_mme55_cluster(cluster_dir: str | Path) -> MME55Cluster:
    """Load an MME55 metalloenzyme cluster directory (mol.xyz + optional .CHRG/.UHF)."""
    cdir = Path(cluster_dir)
    xyz_path = cdir / "mol.xyz"
    lines = xyz_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"Malformed xyz file (too few lines): {xyz_path}")

    nat = int(lines[0].strip().split()[0])
    atom_lines = [ln.strip() for ln in lines[2 : 2 + nat] if ln.strip()]
    if len(atom_lines) != nat:
        raise ValueError(f"Expected {nat} atoms in {xyz_path}, parsed {len(atom_lines)}")

    symbols: list[str] = []
    coords = np.zeros((nat, 3), dtype=np.float64)
    for idx, ln in enumerate(atom_lines):
        parts = ln.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed coordinate line {idx + 3} in {xyz_path}: {ln!r}")
        symbols.append(parts[0])
        coords[idx, 0] = float(parts[1])
        coords[idx, 1] = float(parts[2])
        coords[idx, 2] = float(parts[3])

    charge = _read_optional_int(cdir / ".CHRG", default=0)
    spin = _read_optional_int(cdir / ".UHF", default=0)
    metal_indices = [i for i, sym in enumerate(symbols) if sym in TRANSITION_METALS]
    return MME55Cluster(
        sample_id=cdir.name,
        symbols=symbols,
        coords=coords,
        charge=charge,
        spin=spin,
        metal_indices=metal_indices,
    )


def discover_mme55_clusters(
    mme55_root: str | Path,
    include_hc1_bs: bool = False,
    targets: list[str] | None = None,
) -> list[MME55Cluster]:
    """Load MME55 clusters under a directory, optionally synthesizing Hc_1_BS_TS1
    (antiferromagnetic Cu2(II) M_S=0 broken-symmetry singlet from Hc_3_TS1)."""
    root = Path(mme55_root)
    by_id: dict[str, MME55Cluster] = {}
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and (sub / "mol.xyz").exists():
            cl = load_mme55_cluster(sub)
            by_id[cl.sample_id] = cl

    wants_hc1_bs = bool(include_hc1_bs) or bool(
        targets and any(t.strip().lower() in ("carbon9", "hc_1_bs_ts1") for t in targets)
    )
    if wants_hc1_bs and "Hc_3_TS1" in by_id and "Hc_1_BS_TS1" not in by_id:
        hc3 = by_id["Hc_3_TS1"]
        by_id["Hc_1_BS_TS1"] = MME55Cluster(
            sample_id="Hc_1_BS_TS1",
            symbols=list(hc3.symbols),
            coords=hc3.coords.copy(),
            charge=int(hc3.charge),
            spin=0,
            metal_indices=list(hc3.metal_indices),
            is_bs_singlet=True,
        )

    if targets:
        wanted: list[str] = []
        for t in targets:
            tok = t.strip()
            if not tok:
                continue
            if tok.lower() == "carbon9":
                wanted.extend(CARBON9_TRUE_TS_IDS)
            elif tok.lower() == "all":
                return sorted(by_id.values(), key=lambda c: (len(c.symbols), c.sample_id))
            else:
                wanted.append(tok)
        seen: set[str] = set()
        selected: list[MME55Cluster] = []
        for sid in wanted:
            if sid in by_id and sid not in seen:
                selected.append(by_id[sid])
                seen.add(sid)
        return selected

    clusters = list(by_id.values())
    clusters.sort(key=lambda c: (len(c.symbols), c.sample_id))
    return clusters


def select_himo_active_core(
    symbols: list[str],
    coords: np.ndarray,
    target_free: int = 24,
    max_free_frac: float = 0.45,
) -> dict[str, Any]:
    """Select an inner metal-centered free active core and freeze outer truncation atoms.

    Follows Himo cluster methodology: all transition-metal centers (d=0) and their
    nearest coordination/reactive shell up to n_free atoms remain free, while outer
    backbone/capping atoms are frozen at crystallographic positions.
    """
    pts = np.asarray(coords, dtype=np.float64)
    nat = len(symbols)
    if pts.shape != (nat, 3):
        raise ValueError(f"coords shape {pts.shape} does not match {nat} symbols")
    if nat == 0:
        return {"free_indices": [], "frozen_indices": [], "metal_indices": [], "core_radius_a": 0.0}

    metal_indices = [i for i, sym in enumerate(symbols) if sym in TRANSITION_METALS]
    if metal_indices:
        anchors = pts[metal_indices]
        dists = np.linalg.norm(pts[:, None, :] - anchors[None, :, :], axis=2).min(axis=1)
    else:
        center = pts.mean(axis=0, keepdims=True)
        dists = np.linalg.norm(pts - center, axis=1)

    n_free = min(nat, max(1, min(int(target_free), max(len(metal_indices), int(math.floor(max_free_frac * nat))))))
    n_free = max(n_free, min(nat, len(metal_indices)))

    # Break exact ties deterministically by atom index.
    order = np.lexsort((np.arange(nat), dists))
    free_set = set(int(i) for i in order[:n_free])
    free_indices = sorted(free_set)
    frozen_indices = [i for i in range(nat) if i not in free_set]
    core_radius_a = float(np.max(dists[free_indices])) if free_indices else 0.0

    return {
        "free_indices": free_indices,
        "frozen_indices": frozen_indices,
        "metal_indices": metal_indices,
        "core_radius_a": core_radius_a,
    }


def perturb_free_core(
    coords: np.ndarray,
    free_indices: list[int] | np.ndarray,
    seed: int,
    target_rmsd: float = 0.08,
) -> tuple[np.ndarray, float]:
    """Perturb ONLY free active-core atoms to a prescribed core RMSD; frozen shell stays exact."""
    pts = np.asarray(coords, dtype=np.float64).copy()
    free = np.asarray(free_indices, dtype=np.int64)
    if free.size == 0 or float(target_rmsd) <= 0.0:
        return pts, 0.0

    rng = np.random.default_rng(int(seed))
    disp = rng.normal(0.0, 1.0, size=(free.size, 3))
    if free.size > 1:
        disp = disp - disp.mean(axis=0, keepdims=True)
    cur_rmsd = float(np.sqrt(np.mean(np.sum(disp * disp, axis=1))))
    if cur_rmsd < 1e-12:
        disp[:, 0] = 1.0
        if free.size > 1:
            disp = disp - disp.mean(axis=0, keepdims=True)
        cur_rmsd = float(np.sqrt(np.mean(np.sum(disp * disp, axis=1))))
    disp *= float(target_rmsd) / max(cur_rmsd, 1e-12)
    pts[free] += disp
    realized_free_rmsd = float(np.sqrt(np.mean(np.sum((pts[free] - coords[free]) ** 2, axis=1))))
    return pts, realized_free_rmsd


def compute_xtb_core_hessian_ev_a2(
    symbols: list[str],
    coords: np.ndarray,
    free_indices: list[int],
    charge: int = 0,
    spin: int = 0,
    delta_a: float = 0.005,
) -> np.ndarray | None:
    """Compute a CPU GFN2-xTB finite-difference Hessian (eV/A^2) on the free active core.

    Returns a (3*n_free, 3*n_free) symmetric matrix if `tblite` is installed and converges,
    or None otherwise so Sella cleanly falls back to its default initial Hessian.
    """
    try:
        from ase import Atoms
        from tblite.ase import TBLite
    except Exception:
        return None

    free = [int(i) for i in free_indices]
    n_free = len(free)
    if n_free == 0:
        return None

    base_pos = np.asarray(coords, dtype=np.float64)
    atoms = Atoms(symbols=symbols, positions=base_pos.copy())
    atoms.info["charge"] = int(charge)
    atoms.info["spin"] = int(spin) + 1  # TBLite multiplicity = 2S + 1
    try:
        atoms.calc = TBLite(method="GFN2-xTB", charge=float(charge), multiplicity=int(spin) + 1, verbosity=0)
        _ = atoms.get_forces()
    except Exception:
        return None

    ndof_free = 3 * n_free
    hess_free = np.zeros((ndof_free, ndof_free), dtype=np.float64)
    try:
        for k, aidx in enumerate(free):
            for axis in range(3):
                col = 3 * k + axis
                pos_p = base_pos.copy()
                pos_p[aidx, axis] += float(delta_a)
                atoms.set_positions(pos_p)
                f_p = atoms.get_forces()[free].reshape(-1)

                pos_m = base_pos.copy()
                pos_m[aidx, axis] -= float(delta_a)
                atoms.set_positions(pos_m)
                f_m = atoms.get_forces()[free].reshape(-1)

                # H = d^2E / dx_i dx_j = -dF_i / dx_j
                hess_free[:, col] = -(f_p - f_m) / (2.0 * float(delta_a))
    except Exception:
        return None

    hess_free = 0.5 * (hess_free + hess_free.T)
    nat = len(symbols)
    hess_full = np.eye(3 * nat, dtype=np.float64)
    dof_idx = [3 * a + ax for a in free for ax in range(3)]
    hess_full[np.ix_(dof_idx, dof_idx)] = hess_free
    return 0.5 * (hess_full + hess_full.T)


def run_mme55_arm(
    *,
    cluster: MME55Cluster,
    coords_init: np.ndarray,
    free_indices: list[int],
    frozen_indices: list[int],
    init_free_rmsd: float,
    arm_name: str,
    mode: str,
    basis: str = "def2-SVP",
    xc: str = "hyb_gga_xc_wb97x_d",
    df_auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    conv_tol: float = 1e-7,
    conv_tol_grad: float = 1e-4,
    max_cycle: int = 80,
    steps: int = 100,
    fmax: float = 0.05,
    max_evals: int = 160,
    max_arm_wall_s: int = 3600,
    enable_cf_guard: bool = False,
    force_uks: bool = False,
    init_hessian_ev_a2: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run one Sella arm on a constrained MME55 cluster with SIGALRM wall guard."""
    from ase import Atoms
    from ase.constraints import FixAtoms
    from sella import Sella

    from dft_scf_flow.sella_bridge import (
        BridgedPySCFCalculator,
        _cleanup_gpu,
        compute_free_fmax,
        verify_strict_convergence,
    )

    sella_order = 1 if "_TS" in cluster.sample_id.upper() else 0
    use_uks = bool(force_uks or cluster.spin != 0 or cluster.is_bs_singlet)
    has_fixatoms = bool(frozen_indices)
    atoms = Atoms(symbols=cluster.symbols, positions=np.asarray(coords_init, dtype=np.float64))
    if has_fixatoms:
        atoms.set_constraint(FixAtoms(indices=frozen_indices))

    calc = BridgedPySCFCalculator(
        basis=basis,
        xc=xc,
        df_auxbasis=df_auxbasis,
        charge=int(cluster.charge),
        spin=int(cluster.spin),
        is_uks=use_uks,
        mode=mode,
        conv_tol=float(conv_tol),
        conv_tol_grad=float(conv_tol_grad),
        grid_level=int(grid_level),
        max_cycle=int(max_cycle),
        hessian_natoms_cutoff=0,
        max_evals=int(max_evals),
        enable_cf_guard=bool(enable_cf_guard),
        enable_rks_gap_cf_trigger=bool(enable_cf_guard and cluster.is_bs_singlet),
        g_ext_max_disp=0.05,
        g_ext_max_eig_dev=0.10,
        g_ext_max_l1=1.6,
        g_ext_min_weight=-0.25,
        g_ext_max_res_ratio=0.80,
        use_local_frames_on_lane_c=not has_fixatoms,
    )
    atoms.calc = calc
    sella_kwargs, used_xtb_hess = build_sella_fixatoms_kwargs(
        Sella,
        sella_order=sella_order,
        has_fixatoms=has_fixatoms,
        init_hessian_ev_a2=init_hessian_ev_a2,
    )
    opt = Sella(atoms, **sella_kwargs)
    calc.attach_to_sella(opt)

    # Sella's PES.converged() already evaluates max per-atom Euclidean force norm on free atoms
    # (when FixAtoms zeroes frozen forces and rotations=False disables rigid-body projection);
    # verify_strict_convergence() independently re-checks exact free-core Euclidean fmax < fmax.
    fmax_sella_target = float(fmax)

    def _timeout_handler(signum: int, frame: Any) -> None:
        raise TimeoutError(f"MME55 arm {arm_name} timed out after {max_arm_wall_s}s")

    prev_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(int(max_arm_wall_s))
    t0 = time.perf_counter()
    sella_raw_converged = False
    opt_converged = False
    false_conv_rejected = False
    n_restarts = 0
    total_opt_steps = 0
    error: str | None = None
    fmax_free_eV_A: float | None = None
    fmax_comp_eV_A: float | None = None
    final_energy_ha: float | None = None
    final_coords: list[list[float]] | None = None
    free_core_rmsd_to_ref_a: float | None = None

    def _log_step(cur_opt: Any = opt) -> None:
        try:
            st = int(getattr(cur_opt, "nsteps", 0))
            if st == 0 or st % 5 == 0:
                f_arr = calc.results.get("forces")
                fm = compute_free_fmax(f_arr, free_indices if has_fixatoms else None)[0] if f_arr is not None else float("nan")
                fk = sum(int(e.get("fock_evals", e.get("scf_cycles", 0))) for e in calc.eval_history)
                print(
                    f"    [{cluster.sample_id} {arm_name}] step={st} evals={len(calc.eval_history)} "
                    f"fmax_free={fm:.4f} fock={fk} t={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
        except Exception:
            pass

    opt.attach(_log_step)
    try:
        sella_raw_converged = bool(opt.run(fmax=fmax_sella_target, steps=int(steps)))
        total_opt_steps = int(getattr(opt, "nsteps", 0))
        forces = atoms.get_forces()
        fmax_free_eV_A, fmax_comp_eV_A = compute_free_fmax(forces, free_indices if has_fixatoms else None)

        # If Sella exited early (e.g. trust-radius collapse) with fmax_free >= fmax, run 1 clean restart!
        rem_steps = int(steps) - total_opt_steps
        rem_evals = int(max_evals) - len(calc.eval_history)
        if sella_raw_converged and fmax_free_eV_A >= float(fmax) and rem_steps >= 5 and rem_evals >= 10:
            n_restarts = 1
            restart_kw, _ = build_sella_fixatoms_kwargs(
                Sella, sella_order=sella_order, has_fixatoms=has_fixatoms, delta0=0.035
            )
            opt2 = Sella(atoms, **restart_kw)
            calc.attach_to_sella(opt2)
            opt2.attach(lambda: _log_step(opt2))
            sella_raw_converged = bool(opt2.run(fmax=fmax_sella_target, steps=rem_steps))
            total_opt_steps += int(getattr(opt2, "nsteps", 0))
            forces = atoms.get_forces()
            fmax_free_eV_A, fmax_comp_eV_A = compute_free_fmax(forces, free_indices if has_fixatoms else None)

        opt_converged = verify_strict_convergence(
            sella_converged=sella_raw_converged,
            fmax_free_eV_A=fmax_free_eV_A,
            fmax_thresh=float(fmax),
            error=None,
        )
        false_conv_rejected = bool(sella_raw_converged and not opt_converged)
        final_energy_ha = float(atoms.get_potential_energy() / 27.211386245988)
        pos_final = np.asarray(atoms.get_positions(), dtype=np.float64)
        final_coords = np.round(pos_final, 6).tolist()
        if free_indices:
            disp_ref = pos_final[free_indices] - cluster.coords[free_indices]
            free_core_rmsd_to_ref_a = float(np.sqrt(np.mean(np.sum(disp_ref * disp_ref, axis=1))))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        try:
            total_opt_steps = max(total_opt_steps, int(getattr(opt, "nsteps", 0)))
            pos_final = np.asarray(atoms.get_positions(), dtype=np.float64)
            final_coords = np.round(pos_final, 6).tolist()
            if free_indices:
                disp_ref = pos_final[free_indices] - cluster.coords[free_indices]
                free_core_rmsd_to_ref_a = float(np.sqrt(np.mean(np.sum(disp_ref * disp_ref, axis=1))))
            if "energy" in calc.results:
                final_energy_ha = float(calc.results["energy"] / 27.211386245988)
            if "forces" in calc.results:
                fmax_free_eV_A, fmax_comp_eV_A = compute_free_fmax(
                    calc.results["forces"], free_indices if has_fixatoms else None
                )
        except Exception:
            pass
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)

    wall_s = float(time.perf_counter() - t0)
    stats = calc.summary_stats()
    try:
        _cleanup_gpu()
    except Exception:
        pass

    return {
        "sample_id": cluster.sample_id,
        "arm": arm_name,
        "mode": mode,
        "is_uks": bool(use_uks),
        "is_bs_singlet": bool(cluster.is_bs_singlet),
        "enable_cf_guard": bool(enable_cf_guard),
        "used_xtb_init_hess": bool(used_xtb_hess),
        "natoms": len(cluster.symbols),
        "n_free": len(free_indices),
        "n_frozen": len(frozen_indices),
        "metal_symbols": [cluster.symbols[i] for i in cluster.metal_indices],
        "charge": int(cluster.charge),
        "spin": int(cluster.spin),
        "sella_order": int(sella_order),
        "basis": basis,
        "xc": xc,
        "df_auxbasis": df_auxbasis,
        "init_free_rmsd_a": float(init_free_rmsd),
        "free_core_rmsd_to_ref_a": free_core_rmsd_to_ref_a,
        "sella_raw_converged": bool(sella_raw_converged),
        "opt_converged": bool(opt_converged),
        "false_convergence_rejected": bool(false_conv_rejected),
        "n_trust_restarts": int(n_restarts),
        "n_opt_steps": int(total_opt_steps),
        "fmax_free_eV_A": fmax_free_eV_A,
        "fmax_comp_eV_A": fmax_comp_eV_A,
        "fmax_final": fmax_free_eV_A,
        "final_energy_ha": final_energy_ha,
        "final_coords": final_coords,
        "wall_s": wall_s,
        "error": error,
        **stats,
    }


def _eval_single_point_mme55_gpu(
    cluster: MME55Cluster,
    basis: str = "def2-SVP",
    xc: str = "hyb_gga_xc_wb97x_d",
    df_auxbasis: str = "def2-universal-jkfit",
    grid_level: int = 3,
    conv_tol: float = 1e-8,
    max_cycle: int = 120,
    nao_df_cap: int = 1350,
    check_bs_singlet: bool = False,
) -> dict[str, Any]:
    """Run single-point GPU4PySCF DFT energy on an MME55 cluster (auto def2-ECP + V100 DF cap)."""
    import cupy as cp
    from pyscf import dft, gto
    from dft_scf_flow.sella_bridge import _cleanup_gpu, make_homo_lumo_mix_dm0_gpu, needs_def2_ecp

    t0 = time.perf_counter()
    kw: dict[str, Any] = {
        "atom": list(zip(cluster.symbols, np.asarray(cluster.coords, dtype=np.float64).tolist())),
        "basis": basis,
        "charge": int(cluster.charge),
        "spin": int(cluster.spin),
        "unit": "Angstrom",
        "verbose": 0,
    }
    if basis.lower().startswith("def2") and needs_def2_ecp(cluster.symbols):
        kw["ecp"] = basis
    mol = gto.M(**kw)
    use_df = int(mol.nao) <= int(nao_df_cap)
    use_uks = int(cluster.spin) != 0

    mf = dft.UKS(mol, xc=xc) if use_uks else dft.RKS(mol, xc=xc)
    if use_df:
        mf = mf.density_fit(auxbasis=df_auxbasis)
    mf = mf.to_gpu()
    mf.grids.level = int(grid_level)
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = int(max_cycle)
    mf.verbose = 0
    e_base = float(mf.kernel())
    cp.cuda.Stream.null.synchronize()
    s2_base = float(mf.spin_square()[0]) if use_uks else 0.0
    conv_base = bool(mf.converged)

    e_bs = None
    s2_bs = None
    bs_conv = None
    bs_drop_kcal = None
    if check_bs_singlet and int(cluster.spin) == 0:
        dm_mix_cp, _ = make_homo_lumo_mix_dm0_gpu(
            mol, xc=xc, df_auxbasis=df_auxbasis, grid_level=grid_level,
            with_df=mf.with_df if use_df else None, from_rks_converged=True,
        )
        mf_u = dft.UKS(mol, xc=xc)
        if use_df:
            mf_u = mf_u.density_fit(auxbasis=df_auxbasis)
        mf_u = mf_u.to_gpu()
        mf_u.grids = mf.grids
        if use_df:
            mf_u.with_df = mf.with_df
        mf_u.conv_tol = float(conv_tol)
        mf_u.max_cycle = int(max_cycle)
        mf_u.verbose = 0
        e_u = float(mf_u.kernel(dm_mix_cp))
        cp.cuda.Stream.null.synchronize()
        s2_u = float(mf_u.spin_square()[0])
        if mf_u.converged and s2_u > 0.05 and e_u < e_base - 1e-5:
            e_bs = e_u
            s2_bs = s2_u
            bs_conv = True
            bs_drop_kcal = (e_base - e_u) * HA_TO_KCAL
        else:
            e_bs = e_u
            s2_bs = s2_u
            bs_conv = bool(mf_u.converged)
            bs_drop_kcal = max(0.0, (e_base - e_u) * HA_TO_KCAL)

    if use_df and getattr(mf, "with_df", None) is not None:
        mf.with_df.reset()
    _cleanup_gpu()
    return {
        "sample_id": cluster.sample_id,
        "natoms": len(cluster.symbols),
        "nao": int(mol.nao),
        "used_df": bool(use_df),
        "charge": int(cluster.charge),
        "spin": int(cluster.spin),
        "basis": basis,
        "xc": xc,
        "e_ha": e_base,
        "s2": s2_base,
        "converged": conv_base,
        "e_bs_ha": e_bs,
        "s2_bs": s2_bs,
        "bs_converged": bs_conv,
        "same_geom_bs_drop_kcal": bs_drop_kcal,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_eval_reactants_mode(args) -> None:
    """Evaluate Carbon-9 reactant minima & reference TSs and compute exact wB97X-D barrier MAE vs DLPNO-CCSD(T)."""
    root = Path(args.mme55_dir)
    out_path = Path(args.reactants_out or args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    needed_r = sorted({str(m["reactant_id"]) for m in CARBON9_REACTANT_MAP.values()})
    needed_ts = list(CARBON9_TRUE_TS_IDS)

    # Load all clusters including synthesized Hc_1_BS_TS1
    all_clusters = {c.sample_id: c for c in discover_mme55_clusters(root, include_hc1_bs=True, targets=["all"])}
    rows: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if args.resume and out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows.append(r)
                if not r.get("error"):
                    done_ids.add(str(r["sample_id"]))
    elif not args.resume and out_path.exists():
        out_path.unlink()

    eval_ids = needed_r + needed_ts
    print(
        f"[mme55_eval_reactants] basis={args.basis} xc={args.xc} targets={len(eval_ids)} done={len(done_ids)}",
        flush=True,
    )
    for sid in eval_ids:
        if sid in done_ids or sid not in all_clusters:
            continue
        cl = all_clusters[sid]
        is_bs = bool(cl.is_bs_singlet or sid in ("Hc_1_1", "Hc_1_BS_TS1"))
        try:
            row = _eval_single_point_mme55_gpu(
                cl,
                basis=args.basis,
                xc=args.xc,
                df_auxbasis=args.df_auxbasis,
                grid_level=args.grid_level,
                nao_df_cap=args.nao_df_cap,
                check_bs_singlet=is_bs,
            )
            row["role"] = "reactant" if sid in needed_r else "ref_ts"
            row["error"] = None
        except Exception as exc:
            row = {"sample_id": sid, "role": "reactant" if sid in needed_r else "ref_ts", "error": f"{type(exc).__name__}: {exc}"}
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
        rows.append(row)
        print(
            f"  [SP {row['role']:8s}] {sid:<18s} nat={row.get('natoms')} nao={row.get('nao')} "
            f"e={row.get('e_ha')} s2={row.get('s2')} bs_drop={row.get('same_geom_bs_drop_kcal')} "
            f"({row.get('wall_s')}s) err={row.get('error')}",
            flush=True,
        )

    r_e = {}
    ts_ref_e = {}
    for r in rows:
        if r.get("error") or r.get("e_ha") is None:
            continue
        e_use = float(r["e_bs_ha"]) if (r.get("e_bs_ha") is not None and float(r.get("s2_bs") or 0.0) > 0.05 and float(r["e_bs_ha"]) < float(r["e_ha"])) else float(r["e_ha"])
        if r.get("role") == "reactant":
            r_e[str(r["sample_id"])] = e_use
        else:
            ts_ref_e[str(r["sample_id"])] = e_use

    summary: dict[str, Any] = {"basis": args.basis, "xc": args.xc, "ref_geom_barriers": compute_mme55_barrier_mae(ts_ref_e, r_e)}
    print(
        f"\n[MME55 REF-GEOM BARRIER MAE vs DLPNO-CCSD(T)] "
        f"n={summary['ref_geom_barriers']['n_with_dlpno_ref']} "
        f"MAE={summary['ref_geom_barriers']['mae_kcal']} kcal/mol "
        f"ME={summary['ref_geom_barriers']['me_kcal']} kcal/mol",
        flush=True,
    )

    if args.ts_jsonl and Path(args.ts_jsonl).exists():
        by_arm: dict[str, dict[str, float]] = {}
        for ln in Path(args.ts_jsonl).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            tr = json.loads(ln)
            if tr.get("opt_converged") and tr.get("final_energy_ha") is not None:
                by_arm.setdefault(str(tr["arm"]), {})[str(tr["sample_id"])] = float(tr["final_energy_ha"])
        summary["opt_ts_barriers_by_arm"] = {}
        for arm_name, ts_map in sorted(by_arm.items()):
            bm = compute_mme55_barrier_mae(ts_map, r_e)
            summary["opt_ts_barriers_by_arm"][arm_name] = bm
            print(
                f"  [OPT-TS {arm_name:<16s}] n_conv_ref={bm['n_with_dlpno_ref']} "
                f"MAE={bm['mae_kcal']} kcal/mol ME={bm['me_kcal']} kcal/mol",
                flush=True,
            )

    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[mme55_eval_reactants] saved barrier summary -> {summary_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 3B: MME55 Metalloenzyme True-TS Sella Benchmark")
    ap.add_argument("--mme55-dir", default="/content/work/data/MME55")
    ap.add_argument("--out", default="/content/work/out/gpu_sella_mme55_clusters.jsonl")
    ap.add_argument(
        "--targets",
        default="carbon9",
        help="Target selection: 'carbon9' (9 locked true TSs), 'all', or comma-separated cluster IDs",
    )
    ap.add_argument(
        "--arms",
        default="arm_minao,arm_prev_naive,arm_aspc,arm_g_ext_diis",
        help="Comma-separated arms from: arm_minao,arm_prev_naive,arm_aspc,arm_g_ext_diis,arm_g_ext_cfguard",
    )
    ap.add_argument("--basis", default="def2-SVP")
    ap.add_argument("--xc", default="hyb_gga_xc_wb97x_d")
    ap.add_argument("--df-auxbasis", default="def2-universal-jkfit")
    ap.add_argument("--grid-level", type=int, default=3)
    ap.add_argument("--conv-tol", type=float, default=1e-7)
    ap.add_argument("--conv-tol-grad", type=float, default=1e-4)
    ap.add_argument("--max-cycle", type=int, default=80)
    ap.add_argument("--target-free", type=int, default=24)
    ap.add_argument("--max-free-frac", type=float, default=0.45)
    ap.add_argument("--perturb-rmsd", type=float, default=0.08)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--max-evals", type=int, default=160)
    ap.add_argument("--max-arm-wall-s", type=int, default=3600)
    ap.add_argument("--max-natoms", type=int, default=0)
    ap.add_argument("--force-uks", action="store_true")
    ap.add_argument("--xtb-init-hess", action="store_true", help="Compute Step-0 CPU GFN2-xTB free-core initial Hessian")
    ap.add_argument("--eval-reactants", action="store_true", help="Evaluate MME55 Carbon-9 reactant minima & ref TSs and compute exact wB97X-D barrier MAE vs DLPNO-CCSD(T)")
    ap.add_argument("--reactants-out", default=None, help="Output JSONL for --eval-reactants mode (defaults to --out)")
    ap.add_argument("--ts-jsonl", default=None, help="Optional converged TS optimization JSONL to pair with --eval-reactants for per-arm barrier MAE")
    ap.add_argument("--nao-df-cap", type=int, default=1350, help="Direct-GPU fallback above nao_df_cap (V100-32GB VRAM safety)")
    ap.add_argument("--only-clusters", default="", help="Optional comma-separated subset of targets to run while preserving canonical carbon9 perturbation seeds")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if args.eval_reactants:
        run_eval_reactants_mode(args)
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sella_bench_common import append_jsonl_row, load_resume_jsonl

    target_list = [t.strip() for t in str(args.targets).split(",") if t.strip()]
    clusters = discover_mme55_clusters(args.mme55_dir, include_hc1_bs=True, targets=target_list)
    if args.max_natoms > 0:
        clusters = [c for c in clusters if len(c.symbols) <= args.max_natoms]

    out_path = Path(args.out)
    rows, done = load_resume_jsonl(out_path) if args.resume else ([], set())
    if not args.resume and out_path.exists():
        out_path.unlink()

    arm_catalog = {
        "arm_minao": ("minao", False),
        "arm_prev_naive": ("prev_naive", False),
        "arm_aspc": ("aspc", False),
        "arm_g_ext_diis": ("g_ext_diis", False),
        "arm_g_ext_cfguard": ("g_ext_diis", True),
    }
    arms: list[tuple[str, str, bool]] = []
    for tok in str(args.arms).split(","):
        name = tok.strip()
        if not name:
            continue
        if name not in arm_catalog:
            raise ValueError(f"Unknown MME55 arm: {name!r}; choices={sorted(arm_catalog)}")
        mode, cf = arm_catalog[name]
        arms.append((name, mode, cf))

    print(
        f"[wave3b_mme55] clusters={len(clusters)} targets={args.targets} arms={[a[0] for a in arms]} "
        f"basis={args.basis} xc={args.xc} steps={args.steps} max_evals={args.max_evals} "
        f"xtb_hess={args.xtb_init_hess} done_arms={len(done)} max_arm_wall_s={args.max_arm_wall_s}",
        flush=True,
    )

    only_order: list[str] = [t.strip() for t in str(args.only_clusters).split(",") if t.strip()]
    only_file = out_path.parent / "only_clusters.txt"
    if not only_order and only_file.exists():
        only_order = [t.strip() for t in only_file.read_text(encoding="utf-8").replace("\n", ",").split(",") if t.strip()]

    # Always preserve canonical 1-based carbon9 seed regardless of subset ordering!
    canon_idx_map = {cid: i for i, cid in enumerate(CARBON9_TRUE_TS_IDS, 1)}
    run_clusters = clusters
    if only_order:
        by_cid = {c.sample_id: c for c in clusters}
        run_clusters = [by_cid[cid] for cid in only_order if cid in by_cid]

    for run_pos, cl in enumerate(run_clusters, 1):
        idx = canon_idx_map.get(cl.sample_id, run_pos)
        core = select_himo_active_core(
            cl.symbols,
            cl.coords,
            target_free=args.target_free,
            max_free_frac=args.max_free_frac,
        )
        free_idx = core["free_indices"]
        frozen_idx = core["frozen_indices"]
        coords_init, init_rmsd = perturb_free_core(
            cl.coords,
            free_idx,
            seed=9000 + idx,
            target_rmsd=args.perturb_rmsd,
        )
        if all((cl.sample_id, a[0]) in done for a in arms):
            continue

        xtb_h0 = None
        if args.xtb_init_hess:
            t_xh = time.perf_counter()
            xtb_h0 = compute_xtb_core_hessian_ev_a2(
                cl.symbols,
                coords_init,
                free_idx,
                charge=cl.charge,
                spin=cl.spin,
            )
            print(
                f"  [xtb_hess] {cl.sample_id}: {'ok ' + str(xtb_h0.shape) if xtb_h0 is not None else 'skipped'} "
                f"({time.perf_counter() - t_xh:.1f}s)",
                flush=True,
            )

        print(
            f"\n[{idx}/{len(clusters)}] {cl.sample_id} nat={len(cl.symbols)} "
            f"free={len(free_idx)} frozen={len(frozen_idx)} r_core={core['core_radius_a']:.2f}A "
            f"chrg={cl.charge} spin={cl.spin} bs_singlet={cl.is_bs_singlet} "
            f"metals={[cl.symbols[i] for i in cl.metal_indices]}",
            flush=True,
        )
        for arm_name, mode, cf_flag in arms:
            if (cl.sample_id, arm_name) in done:
                continue
            enable_cf = bool(cf_flag or (cl.is_bs_singlet and arm_name == "arm_g_ext_diis"))
            row = run_mme55_arm(
                cluster=cl,
                coords_init=coords_init,
                free_indices=free_idx,
                frozen_indices=frozen_idx,
                init_free_rmsd=init_rmsd,
                arm_name=arm_name,
                mode=mode,
                basis=args.basis,
                xc=args.xc,
                df_auxbasis=args.df_auxbasis,
                grid_level=args.grid_level,
                conv_tol=args.conv_tol,
                conv_tol_grad=args.conv_tol_grad,
                max_cycle=args.max_cycle,
                steps=args.steps,
                fmax=args.fmax,
                max_evals=args.max_evals,
                max_arm_wall_s=args.max_arm_wall_s,
                enable_cf_guard=enable_cf,
                force_uks=args.force_uks,
                init_hessian_ev_a2=xtb_h0,
            )
            append_jsonl_row(out_path, row)
            rows.append(row)
            done.add((cl.sample_id, arm_name))
            print(
                f"  {arm_name:<17s} opt={int(bool(row.get('opt_converged')))} "
                f"(raw={int(bool(row.get('sella_raw_converged')))} rej={int(bool(row.get('false_convergence_rejected')))}) "
                f"steps={row.get('n_opt_steps')} fmax_free={row.get('fmax_free_eV_A')} "
                f"rmsd_ref={row.get('free_core_rmsd_to_ref_a')} "
                f"fock={row.get('total_fock_evals')} scf_w={row.get('scf_wall_s', 0):.1f}s "
                f"wall={row.get('wall_s', 0):.1f}s s2={row.get('last_s2')} err={row.get('error')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
