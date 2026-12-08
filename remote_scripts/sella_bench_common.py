#!/usr/bin/env python
"""Shared Zero-Oracle V2/V2.5 Step-0 reconstruction, Sella optimization, and resume
utilities for Stage B (T1x 50-TS E2E), Stage A (TRIP50-50 + TZVP-6), and Stage D
(0.20 A coarse & Zero-GT R+P midpoint).
"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

try:
    import cupy as cp
except ImportError:  # pragma: no cover - CPU unit-test environments
    cp = None  # type: ignore[assignment]
import numpy as np
import torch

try:
    from ase import Atoms
    from pyscf import dft, gto
    from sella import Sella
except ImportError:  # pragma: no cover - CPU unit-test environments
    Atoms = None  # type: ignore[misc,assignment]
    dft = gto = Sella = None  # type: ignore[assignment]

WORKSPACE = Path(__file__).resolve().parents[1]
if (WORKSPACE / "src").exists():
    sys.path.insert(0, str(WORKSPACE / "src"))
if (WORKSPACE / "remote_ref").exists():
    sys.path.insert(0, str(WORKSPACE / "remote_ref"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from dft_scf_flow.aux_projector import build_auxmol
    from dft_scf_flow.equivariant_jfit_net import JFitEquivariantNet, load_jfit_schema
    from dft_scf_flow.gpu_fast_recon import build_gpu_coarse_grids, gpu_reconstruct_rsh_dm0
    from dft_scf_flow.local_frame_wigner import kabsch_global_rotation, kabsch_rmsd
    from dft_scf_flow.sad_cache import ElementSADCache
    from dft_scf_flow.sella_bridge import (
        BridgedPySCFCalculator,
        _cleanup_gpu,
        run_bidirectional_irc,
    )
except ImportError:  # pragma: no cover - local CPU test fallback without pyscf/cupy
    build_auxmol = build_gpu_coarse_grids = gpu_reconstruct_rsh_dm0 = None  # type: ignore[assignment]
    kabsch_global_rotation = kabsch_rmsd = ElementSADCache = None  # type: ignore[assignment]
    JFitEquivariantNet = load_jfit_schema = None  # type: ignore[assignment]
    BridgedPySCFCalculator = _cleanup_gpu = run_bidirectional_irc = None  # type: ignore[assignment]

try:
    from eval_neural_scf_gate import _dedup_spin_branches
except ImportError:  # pragma: no cover
    _dedup_spin_branches = None  # type: ignore[assignment]

XC = "hyb_gga_xc_wb97x_d"
BASIS = "def2-SVP"
DF_AUXBASIS = "def2-universal-jkfit"
AUXBASIS = "def2-universal-jfit"


def make_perturbed_coords(
    coords_ts: np.ndarray,
    seed: int,
    target_rmsd: float = 0.08,
    min_dist_ang: float = 0.65,
) -> tuple[np.ndarray, float]:
    """Deterministic zero-translation zero-infinitesimal-rotation TS perturbation."""
    rng = np.random.default_rng(seed)
    pos0 = coords_ts - coords_ts.mean(axis=0, keepdims=True)
    disp = rng.normal(0.0, 1.0, size=coords_ts.shape)
    disp -= disp.mean(axis=0, keepdims=True)
    basis_rot = []
    for axis in np.eye(3):
        b = np.cross(axis, pos0)
        nrm = np.linalg.norm(b)
        if nrm > 1e-12:
            basis_rot.append(b.ravel() / nrm)
    if basis_rot:
        q_rot, _ = np.linalg.qr(np.column_stack(basis_rot))
        d_flat = disp.ravel()
        d_flat = d_flat - q_rot @ (q_rot.T @ d_flat)
        disp = d_flat.reshape(coords_ts.shape)
        disp -= disp.mean(axis=0, keepdims=True)

    cur_rmsd = float(np.sqrt(np.mean(np.sum(disp**2, axis=1))))
    trials = (target_rmsd, min(0.12, 0.6 * target_rmsd), 0.05)
    for rmsd_try in trials:
        cand = coords_ts + (rmsd_try / max(1e-12, cur_rmsd)) * disp
        diff = cand[:, None, :] - cand[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dists, np.inf)
        if float(np.min(dists)) >= min_dist_ang:
            _, _, actual_rmsd = kabsch_rmsd(coords_ts, cand)
            return cand, float(actual_rmsd)
    cand = coords_ts + (0.05 / max(1e-12, cur_rmsd)) * disp
    _, _, actual_rmsd = kabsch_rmsd(coords_ts, cand)
    return cand, float(actual_rmsd)


def make_kabsch_midpoint(coords_r: np.ndarray, coords_p: np.ndarray) -> tuple[np.ndarray, float]:
    """Pure Zero-GT linear interpolation midpoint after Kabsch aligning R onto P."""
    q_rp, _ = kabsch_global_rotation(coords_r, coords_p)
    r_c = coords_r - coords_r.mean(axis=0, keepdims=True)
    p_c = coords_p - coords_p.mean(axis=0, keepdims=True)
    r_al = r_c @ q_rp.T + coords_p.mean(axis=0, keepdims=True)
    mid = 0.5 * (r_al + (p_c + coords_p.mean(axis=0, keepdims=True)))
    diff = mid[:, None, :] - mid[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dists, np.inf)
    return mid, float(np.min(dists))


def load_t1x_triples_by_sid(npz_path: str, target_sids: list[int] | set[int]) -> dict[int, dict[str, Any]]:
    tset = {int(s) for s in target_sids}
    out: dict[int, dict[str, Any]] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        sids = z["sid"]
        roles = z["frame_role"]
        offs = z["atom_offset"]
        syms = z["symbols"]
        coords = z["coords"]
        charges = z["charge"]
        spins = z["spin"]
        for i in range(len(sids)):
            sv = int(sids[i])
            if sv not in tset:
                continue
            role = str(roles[i])
            i0, i1 = int(offs[i]), int(offs[i + 1])
            ent = out.setdefault(sv, {"sid": sv, "sample_id": f"T1x_sid{sv}_TS"})
            if role == "TS":
                ent["symbols"] = [str(s) for s in syms[i0:i1]]
                ent["coords_ts"] = np.asarray(coords[i0:i1], dtype=np.float64)
                ent["charge"] = int(charges[i])
                ent["spin"] = int(spins[i])
            elif role == "R":
                ent["coords_r"] = np.asarray(coords[i0:i1], dtype=np.float64)
            elif role == "P":
                ent["coords_p"] = np.asarray(coords[i0:i1], dtype=np.float64)
    return out


def load_resume_jsonl(path: Path) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
    rows: list[dict[str, Any]] = []
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return rows, done
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if not r.get("error"):
            rows.append(r)
            done.add((str(r["sample_id"]), str(r["arm"])))
    return rows, done


def append_jsonl_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_v25_model(
    ckpt_path: str | Path,
    device: torch.device | None = None,
    schema_path: str | Path | None = None,
) -> tuple[JFitEquivariantNet, dict[str, int], dict[str, Any]]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    margs = ckpt.get("args", {})
    eff_schema = schema_path
    if eff_schema is None and margs.get("schema") and Path(str(margs["schema"])).exists():
        eff_schema = str(margs["schema"])
    net = JFitEquivariantNet(
        schema_path=eff_schema,
        hidden_s=int(margs.get("hidden_s", 128)),
        n_layers=int(margs.get("n_layers", 4)),
        use_spin_flow=bool(margs.get("use_spin_flow", True)),
    ).to(dev)
    net.load_state_dict(ckpt["model"], strict=False)
    net.eval()
    sym_to_z = {sym: int(meta["Z"]) for sym, meta in load_jfit_schema(eff_schema)["elements"].items()}
    return net, sym_to_z, margs


@torch.no_grad()
def prepare_v25_step0_gpu(
    symbols: list[str],
    coords_init: np.ndarray,
    sad: ElementSADCache,
    net: JFitEquivariantNet,
    sym_to_z: dict[str, int],
    coords_r: np.ndarray | None = None,
    coords_p: np.ndarray | None = None,
    charge: int = 0,
    spin: int = 0,
    xc: str = XC,
    closed_recon: str = "rsh_kpbe",
    uks_prob_thresh: float = 0.30,
    max_branches: int = 3,
    flow_branches: int = 4,
    flow_steps: int = 6,
    noise_std: float = 0.06,
    seed: int = 2026,
    source_level: float | None = None,
) -> dict[str, Any]:
    """Zero-Oracle V2.5 inference directly on coords_init (plus optional R/P) followed by
    all-GPU pseudo-Fock reconstruction and variational closed-vs-BS branch selection."""
    t0 = time.perf_counter()
    mol_init = gto.M(
        atom=list(zip(symbols, coords_init.tolist())),
        basis=BASIS,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        verbose=0,
    )
    aux_init = build_auxmol(mol_init, auxbasis=AUXBASIS)
    dm_sad_np = sad.get_dm_sad(mol_init)
    dm_sad_cp = cp.asarray(dm_sad_np, dtype=cp.float64)
    s_ao_np = mol_init.intor("int1e_ovlp")
    s_ao_cp = cp.asarray(s_ao_np, dtype=cp.float64)
    q_tot_tgt = float(mol_init.nelectron - np.einsum("ij,ij->", dm_sad_np, s_ao_np))
    q_spin_tgt = float(spin)

    dev = next(net.parameters()).device
    z_t = torch.tensor([sym_to_z[s] for s in symbols], dtype=torch.long, device=dev)
    pos_t = torch.tensor(coords_init, dtype=torch.float32, device=dev)
    bidx = torch.zeros(len(symbols), dtype=torch.long, device=dev)
    chg_t = torch.tensor([float(charge)], dtype=torch.float32, device=dev)
    spn_t = torch.tensor([float(spin)], dtype=torch.float32, device=dev)
    qt_t = torch.tensor([q_tot_tgt], dtype=torch.float32, device=dev)
    qs_t = torch.tensor([q_spin_tgt], dtype=torch.float32, device=dev)

    has_rp = (coords_r is not None) and (coords_p is not None) and (coords_r.shape == coords_init.shape)
    pos_r_t = torch.tensor(coords_r if has_rp else coords_init, dtype=torch.float32, device=dev)
    pos_p_t = torch.tensor(coords_p if has_rp else coords_init, dtype=torch.float32, device=dev)
    has_rp_t = torch.tensor([1.0 if has_rp else 0.0], dtype=torch.float32, device=dev)
    sl_t = (
        torch.tensor([float(source_level)], dtype=torch.float32, device=dev)
        if source_level is not None
        else None
    )

    if net.use_spin_flow:
        preds = net.sample_spin_branches(
            z_t, pos_t, bidx, chg_t, spn_t,
            q_tot_target=qt_t, q_spin_target=qs_t,
            pos_r=pos_r_t, pos_p=pos_p_t, has_rp=has_rp_t,
            source_level=sl_t,
            n_branches=flow_branches, n_steps=flow_steps, noise_std=noise_std, seed=seed,
        )
    else:
        preds = net(
            z_t, pos_t, bidx, chg_t, spn_t,
            q_tot_target=qt_t, q_spin_target=qs_t,
            pos_r=pos_r_t, pos_p=pos_p_t, has_rp=has_rp_t,
            source_level=sl_t,
        )

    dirad_prob = float(torch.sigmoid(preds["dirad_logits"][0]).item())
    c_tot_np = preds["c_tot"][0].detach().cpu().numpy().astype(np.float64)
    branches_np = (
        preds["c_spin_branches"][0].detach().cpu().numpy().astype(np.float64)
        if "c_spin_branches" in preds
        else preds["c_spin"][0].detach().cpu().numpy().astype(np.float64)[None, :]
    )
    want_uks_funnel = bool((dirad_prob >= uks_prob_thresh) or (spin != 0))

    from gpu4pyscf.df import int3c2e_bdiv
    from gpu4pyscf.dft import numint as gpuni

    opt3c = int3c2e_bdiv.Int3c2eOpt(mol_init, aux_init).build()
    opt_mol = gpuni._GDFTOpt.from_mol(mol_init)
    opt_aux = gpuni._GDFTOpt.from_mol(aux_init)
    coarse_grids = build_gpu_coarse_grids(mol_init, grid_level=1)
    c_tot_cp = cp.asarray(c_tot_np, dtype=cp.float64)

    mf_r = mf_u = None
    try:
        mf_r = dft.RKS(mol_init, xc=xc).density_fit(auxbasis=DF_AUXBASIS).to_gpu()
        mf_r.grids.level = 3
        mf_r.verbose = 0
        mf_r.with_df.build()

        if not want_uks_funnel:
            k_flag = (closed_recon == "rsh_kpbe")
            rec = gpu_reconstruct_rsh_dm0(
                mol_init, aux_init, c_tot_cp, c_spin=None, dm_proj=None,
                mf_gpu=mf_r, xc=xc, sl_xc="PBE", k_from_sl=k_flag,
                dm_sad=dm_sad_cp, s_ao=s_ao_cp, opt3c=opt3c,
                opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                grid_level=1, is_uks=False,
            )
            dm0_np = cp.asnumpy(rec["dm0_cp"]).astype(np.float64)
            selected_mode = "closed_direct"
            pred_is_uks = False
            step0_extra_fock = 2 if k_flag else 1
        else:
            rec_c = gpu_reconstruct_rsh_dm0(
                mol_init, aux_init, c_tot_cp, c_spin=None, dm_proj=None,
                mf_gpu=mf_r, xc=xc, sl_xc="PBE", k_from_sl=True,
                dm_sad=dm_sad_cp, s_ao=s_ao_cp, opt3c=opt3c,
                opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                grid_level=1, is_uks=False,
            )
            best_dm_cp = rec_c["dm0_cp"]
            best_e_ha = float(mf_r.energy_tot(dm=best_dm_cp))
            pred_is_uks = False
            selected_mode = "closed_funnel"

            mf_u = dft.UKS(mol_init, xc=xc).density_fit(auxbasis=DF_AUXBASIS).to_gpu()
            mf_u.grids.level = 3
            mf_u.verbose = 0
            mf_u.with_df = mf_r.with_df

            uniq = _dedup_spin_branches(branches_np, cos_thresh=0.90, max_branches=max_branches)
            for bi, br in enumerate(uniq):
                rec_b = gpu_reconstruct_rsh_dm0(
                    mol_init, aux_init, c_tot_cp, c_spin=cp.asarray(br, dtype=cp.float64),
                    dm_proj=None, mf_gpu=mf_u, xc=xc, sl_xc="PBE", k_from_sl=True,
                    dm_sad=dm_sad_cp, s_ao=s_ao_cp, opt3c=opt3c,
                    opt_mol=opt_mol, opt_aux=opt_aux, coarse_grids=coarse_grids,
                    grid_level=1, is_uks=True,
                )
                eb = float(mf_u.energy_tot(dm=rec_b["dm0_cp"]))
                if eb < best_e_ha:
                    best_e_ha = eb
                    best_dm_cp = rec_b["dm0_cp"]
                    pred_is_uks = True
                    selected_mode = f"uks_bs_branch_{bi}"

            dm0_np = cp.asnumpy(best_dm_cp).astype(np.float64)
            funnel_cands = 1 + len(uniq)
            step0_extra_fock = 2 + 2 * len(uniq) + funnel_cands
    finally:
        try:
            if mf_r is not None and getattr(mf_r, "with_df", None) is not None:
                mf_r.with_df.reset()
        except Exception:
            pass
        mf_r = mf_u = None
        _cleanup_gpu()

    return {
        "mol_init": mol_init,
        "dm0_step0": dm0_np,
        "dirad_prob": dirad_prob,
        "selected_mode": selected_mode,
        "pred_is_uks": pred_is_uks,
        "step0_extra_fock": int(step0_extra_fock),
        "step0_wall_s": float(time.perf_counter() - t0),
    }


def zero_oracle_route_from_step0(
    step0: dict[str, Any],
    spin: int = 0,
    dirad_prob_thresh: float = 0.15,
) -> tuple[bool, bool, bool]:
    """Strict Zero-Oracle spin-manifold & CF-guard router from neural Step-0 outputs only."""
    if int(spin) != 0:
        return True, False, False
    uks_flag = bool(
        step0.get("pred_is_uks", False)
        or float(step0.get("dirad_prob", 0.0)) >= float(dirad_prob_thresh)
    )
    cf_guard = bool(uks_flag)
    rks_gap_trigger = bool(not uks_flag)
    return uks_flag, cf_guard, rks_gap_trigger


def run_sella_arm(
    sample_id: str,
    symbols: list[str],
    coords_init: np.ndarray,
    coords_ts: np.ndarray | None,
    init_rmsd: float,
    arm_name: str,
    mode: str,
    is_uks: bool,
    basis: str = BASIS,
    xc: str = XC,
    df_auxbasis: str = DF_AUXBASIS,
    charge: int = 0,
    spin: int = 0,
    enable_cf_guard: bool = False,
    cf_probe_every: int = 2,
    enable_rks_gap_cf_trigger: bool = False,
    cf_gap_thresh_ev: float = 5.5,
    allow_cpu_cf_fallback: bool = True,
    polish_soft_imag: bool = False,
    step0_dm: np.ndarray | None = None,
    step0_mol: Any = None,
    step0_extra_fock: int = 0,
    steps: int = 40,
    fmax: float = 0.03,
    max_evals: int | None = 150,
    hessian_natoms_cutoff: int = 30,
    run_irc: bool = False,
    irc_max_steps: int = 60,
    coords_r: np.ndarray | None = None,
    coords_p: np.ndarray | None = None,
    max_arm_wall_s: int | None = 900,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Sella TS optimization + Hessian certification (+ optional IRC) with clean
    max_evals budget handling and Cartesian fallback on internal-coord errors."""
    t0 = time.perf_counter()
    used_cart_fb = False
    budget_capped = False
    calc_holder: list[BridgedPySCFCalculator | None] = [None]
    atoms_holder: list[Atoms | None] = [None]
    opt_holder: list[Sella | None] = [None]

    def _run_opt(internal_flag: bool) -> bool:
        c = BridgedPySCFCalculator(
            basis=basis,
            xc=xc,
            df_auxbasis=df_auxbasis,
            charge=charge,
            spin=spin,
            is_uks=is_uks,
            mode=mode,
            conv_tol=1e-10,
            conv_tol_grad=3e-6,
            grid_level=3,
            max_cycle=100,
            step0_dm=step0_dm,
            step0_coords=coords_init if step0_dm is not None else None,
            step0_mol=step0_mol,
            step0_extra_fock=step0_extra_fock,
            enable_cf_guard=enable_cf_guard,
            cf_probe_every=cf_probe_every,
            enable_rks_gap_cf_trigger=enable_rks_gap_cf_trigger,
            cf_gap_thresh_ev=cf_gap_thresh_ev,
            allow_cpu_cf_fallback=allow_cpu_cf_fallback,
            hessian_natoms_cutoff=hessian_natoms_cutoff,
            max_evals=max_evals,
        )
        at = Atoms(symbols=symbols, positions=coords_init.copy())
        at.calc = c
        opt = Sella(at, order=1, internal=internal_flag, eta=1e-3, delta0=0.08, logfile=None, trajectory=None)
        c.attach_to_sella(opt)
        calc_holder[0] = c
        atoms_holder[0] = at
        opt_holder[0] = opt
        return bool(opt.run(fmax=fmax, steps=steps))

    has_sigalrm = bool(
        max_arm_wall_s
        and int(max_arm_wall_s) > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    old_alarm_handler = None
    prev_alarm_rem = 0
    if has_sigalrm:
        def _arm_timeout_handler(_signum, _frame):
            raise TimeoutError(f"arm_wall_timeout:{int(max_arm_wall_s)}s")
        old_alarm_handler = signal.signal(signal.SIGALRM, _arm_timeout_handler)
        prev_alarm_rem = signal.alarm(int(max_arm_wall_s))

    try:
        try:
            opt_conv = _run_opt(True)
        except TimeoutError:
            raise
        except RuntimeError as exc:
            if "max_evals_exceeded" in str(exc):
                opt_conv = False
                budget_capped = True
            else:
                used_cart_fb = True
                _cleanup_gpu()
                try:
                    opt_conv = _run_opt(False)
                except TimeoutError:
                    raise
                except RuntimeError as exc2:
                    if "max_evals_exceeded" in str(exc2):
                        opt_conv = False
                        budget_capped = True
                    else:
                        raise
        except Exception:
            used_cart_fb = True
            _cleanup_gpu()
            try:
                opt_conv = _run_opt(False)
            except TimeoutError:
                raise
            except RuntimeError as exc2:
                if "max_evals_exceeded" in str(exc2):
                    opt_conv = False
                    budget_capped = True
                else:
                    raise

        calc = calc_holder[0]
        atoms_fin = atoms_holder[0]
        opt_obj = opt_holder[0]
        assert calc is not None and atoms_fin is not None and opt_obj is not None
        nsteps = int(getattr(opt_obj, "nsteps", 0))
        stats = calc.summary_stats()

        fin_rmsd = None
        if coords_ts is not None:
            _, _, rm = kabsch_rmsd(atoms_fin.get_positions(), coords_ts)
            fin_rmsd = float(rm)

        hess: dict[str, Any] = {}
        hess_oom = False
        hess_err = None
        certified: bool | None = False
        soft_mode_polished = False
        if not budget_capped and opt_conv and len(symbols) <= hessian_natoms_cutoff:
            try:
                # Raise max_evals before final IRC/hessian so IRC isn't capped prematurely
                calc.max_evals = None
                hess = calc.certify_saddle_hessian(atoms_fin)
                if polish_soft_imag and int(hess.get("n_imag", 0)) >= 2:
                    soft_mode_polished = True
                    calc.grid_level = max(int(calc.grid_level), 4)
                    try:
                        opt_pol = Sella(
                            atoms_fin,
                            order=1,
                            internal=(not used_cart_fb),
                            eta=1e-3,
                            delta0=0.04,
                            logfile=None,
                            trajectory=None,
                        )
                        calc.attach_to_sella(opt_pol)
                        opt_pol.run(fmax=0.01, steps=10)
                        nsteps += int(getattr(opt_pol, "nsteps", 0))
                    except Exception:
                        try:
                            opt_pol = Sella(
                                atoms_fin,
                                order=1,
                                internal=False,
                                eta=1e-3,
                                delta0=0.04,
                                logfile=None,
                                trajectory=None,
                            )
                            calc.attach_to_sella(opt_pol)
                            opt_pol.run(fmax=0.01, steps=10)
                            nsteps += int(getattr(opt_pol, "nsteps", 0))
                        except Exception:
                            pass
                    hess = calc.certify_saddle_hessian(atoms_fin)
                    stats = calc.summary_stats()
                    if coords_ts is not None:
                        _, _, rm = kabsch_rmsd(atoms_fin.get_positions(), coords_ts)
                        fin_rmsd = float(rm)
                certified = bool(opt_conv and hess["n_imag"] == 1)
            except Exception as hexc:
                hess_err = f"{type(hexc).__name__}: {str(hexc)[:180]}"
                hess_oom = "Memory" in type(hexc).__name__ or "out of memory" in str(hexc).lower()
                certified = None
        elif len(symbols) > hessian_natoms_cutoff:
            certified = None

        last_hist = calc.eval_history[-1] if calc.eval_history else {}
        final_e_ha = float(hess["e_ha"]) if "e_ha" in hess else float(last_hist.get("e_ha", float("nan")))
        final_s2 = float(hess["s2"]) if "s2" in hess else float(last_hist.get("s2", 0.0))

        irc_res = None
        if run_irc and certified is True:
            calc.max_evals = None
            try:
                irc_res = run_bidirectional_irc(
                    atoms_fin,
                    calc,
                    dx=0.10,
                    fmax=0.05,
                    max_steps=int(irc_max_steps),
                    ref_r_coords=coords_r,
                    ref_p_coords=coords_p,
                )
            except Exception as iexc:
                irc_res = {"error": f"{type(iexc).__name__}: {str(iexc)[:180]}"}

        hess_s = float(hess.get("hess_s", 0.0))
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "natoms": len(symbols),
            "basis": basis,
            "xc": xc,
            "charge": int(charge),
            "spin": int(spin),
            "arm": arm_name,
            "mode": mode,
            "is_uks": bool(is_uks),
            "final_is_uks": bool(stats["final_is_uks"]),
            "enable_cf_guard": bool(enable_cf_guard),
            "enable_rks_gap_cf_trigger": bool(enable_rks_gap_cf_trigger),
            "init_rmsd_ang": float(init_rmsd),
            "opt_converged": bool(opt_conv),
            "budget_capped": bool(budget_capped),
            "opt_steps": nsteps,
            "used_cartesian_fallback": used_cart_fb,
            "soft_mode_polished": bool(soft_mode_polished),
            "final_rmsd_to_gt_ts": fin_rmsd,
            "final_e_ha": final_e_ha,
            "final_s2": final_s2,
            "n_imag": hess.get("n_imag"),
            "imag_freqs_cm1": hess.get("imag_freqs_cm1"),
            "saddle_certified": certified,
            "hess_oom": hess_oom,
            "hess_error": hess_err,
            "cf_rescue_count": int(stats["cf_rescue_count"]),
            "cf_stage2_cpu_count": int(stats["cf_stage2_cpu_count"]),
            "rks_to_uks_promotions": int(stats["rks_to_uks_promotions"]),
            "g_ext_fallbacks": int(stats["g_ext_fallbacks"]),
            "cf_rescued_at_cert": bool(hess.get("cf_rescued_at_cert", False)),
            "total_evals": int(stats["total_evals"]),
            "total_scf_cycles": int(stats["total_scf_cycles"]),
            "total_fock_evals": int(stats["total_fock_evals"]),
            "lane_counts": stats["lane_counts"],
            "step_stratified_fock": stats.get("step_stratified_fock"),
            "scf_wall_s": float(stats["total_wall_s"]),
            "hess_s": hess_s,
            "opt_plus_hess_wall_s": float(stats["total_wall_s"] + hess_s),
            "total_wall_s": float(time.perf_counter() - t0),
            "irc": irc_res,
            "error": None,
        }
        if extra_meta:
            row.update(extra_meta)
        return row
    except Exception as exc:
        err_row: dict[str, Any] = {
            "sample_id": sample_id,
            "natoms": len(symbols),
            "basis": basis,
            "xc": xc,
            "arm": arm_name,
            "saddle_certified": False,
            "total_wall_s": float(time.perf_counter() - t0),
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }
        if extra_meta:
            err_row.update(extra_meta)
        return err_row
    finally:
        if has_sigalrm:
            signal.alarm(0)
            if old_alarm_handler is not None:
                signal.signal(signal.SIGALRM, old_alarm_handler)
            if prev_alarm_rem > 0:
                signal.alarm(prev_alarm_rem)
        calc_holder[0] = None
        atoms_holder[0] = None
        opt_holder[0] = None
        _cleanup_gpu()
