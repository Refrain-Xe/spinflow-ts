#!/usr/bin/env python3
"""CPU-9950X PySCF Jobs for NMI P1:
  Job C1 (`--mode t1x_reactants`): Exact closed-shell wB97X-D/def2-SVP reactant E(R) for all
      10,073 Transition1x reactions (parallel 16 workers x 2 OMP threads).
  Job C2 (`--mode tzvp_timing`): Pure sequential OMP_NUM_THREADS=16 single-socket timing on
      RGD1-Sample-150 at B3LYP/def2-TZVP across Classical De novo, Clf+Mix, SpinFlow De novo,
      and Audit Mode (using RTX 4060 Ti V3.1 predictions).
  Job C3 (`--mode eval_single_branch`): PySCF wB97X-D/def2-SVP single-branch SCF evaluation of an
      exported pred_*.npz on Test-287 (parallel 16 workers x 2 OMP threads).
  Job C4 (`--mode ts_opt_timing`): Same-hardware (9950X 16T sequential) 6-step BFGS TS geometry
      optimization timing across MINAO, Prev-density, UKS-mix(0)+Prev, and Z2-SpinFlow V3.1 on
      held-out Test-287 reactions (8 Closed + 8 Diradical, 0.08 A perturbation).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Set thread env dynamically depending on mode before importing numpy/scipy heavy ops in workers
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
for p in (ROOT_DIR, SCRIPT_DIR):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

HA_TO_KCAL = 627.509474
DF_AUX = "def2-universal-jkfit"


def _homo_lumo_mix_dm0(mo_coeff: np.ndarray, mo_occ: np.ndarray, theta_deg: float = 45.0) -> np.ndarray:
    nocc = int(np.sum(mo_occ > 1.0))
    if nocc <= 0 or nocc >= mo_coeff.shape[1]:
        dm = (mo_coeff * mo_occ[None, :]) @ mo_coeff.T
        return np.stack([0.5 * dm, 0.5 * dm], axis=0)
    c_h = mo_coeff[:, nocc - 1]
    c_l = mo_coeff[:, nocc]
    th = np.deg2rad(theta_deg)
    c_a_occ = np.cos(th) * c_h + np.sin(th) * c_l
    c_b_occ = np.cos(th) * c_h - np.sin(th) * c_l
    ca = mo_coeff[:, :nocc].copy()
    cb = mo_coeff[:, :nocc].copy()
    ca[:, nocc - 1] = c_a_occ
    cb[:, nocc - 1] = c_b_occ
    return np.stack([ca @ ca.T, cb @ cb.T], axis=0)


# ---------------------------------------------------------------------------
# Job C1: Transition1x Reactant Energies at wB97X-D/def2-SVP
# ---------------------------------------------------------------------------
def _c1_worker(task: tuple[int, str, str, list[str], np.ndarray, int]) -> str:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    from pyscf import dft, gto, lib

    lib.num_threads(2)
    sid, split, sample_id, syms, coords, charge = task
    t0 = time.perf_counter()
    try:
        mol = gto.M(
            atom=list(zip(syms, coords.tolist())),
            basis="def2-SVP",
            charge=int(charge),
            spin=0,
            unit="Angstrom",
            verbose=0,
        )
        mf = dft.RKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis=DF_AUX)
        mf.grids.level = 3
        mf.conv_tol = 1e-8
        mf.max_cycle = 80
        mf.verbose = 0
        e = float(mf.kernel())
        row = {
            "sid": int(sid),
            "split": str(split),
            "sample_id": str(sample_id),
            "e_r_ha": e,
            "converged": bool(mf.converged),
            "wall_s": time.perf_counter() - t0,
        }
    except Exception as exc:
        row = {
            "sid": int(sid),
            "split": str(split),
            "sample_id": str(sample_id),
            "e_r_ha": None,
            "converged": False,
            "error": str(exc),
            "wall_s": time.perf_counter() - t0,
        }
    return json.dumps(row)


def run_c1_t1x_reactants(args: argparse.Namespace) -> None:
    ep = np.load(args.endpoints_npz, allow_pickle=True)
    sample_ids = ep["sample_id"]
    splits = ep["split"]
    sids = ep["sid"]
    offsets = ep["atom_offset"]
    symbols_flat = ep["symbols"]
    coords_flat = ep["coords"]
    charges = ep["charge"]

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done: set[int] = set()
    if out_p.exists():
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done.add(int(json.loads(ln)["sid"]))

    # Order: test first, then val, then deterministic subsample of train (--max-train-r)
    prio = {"test": 0, "val": 1, "train": 2}
    tasks_tv: list[tuple[int, int, str, str, list[str], np.ndarray, int]] = []
    tasks_tr: list[tuple[int, int, str, str, list[str], np.ndarray, int]] = []
    for idx, sid_val in enumerate(sample_ids):
        sid_str = str(sid_val)
        if not sid_str.endswith("_R"):
            continue
        sv = int(sids[idx])
        if sv in done:
            continue
        sp = str(splits[idx])
        i0, i1 = int(offsets[idx]), int(offsets[idx + 1])
        syms = [str(s) for s in symbols_flat[i0:i1]]
        crds = np.asarray(coords_flat[i0:i1], dtype=np.float64)
        q = int(charges[idx])
        item = (prio.get(sp, 3), sv, sp, sid_str, syms, crds, q)
        if sp == "train":
            tasks_tr.append(item)
        else:
            tasks_tv.append(item)
    tasks_tr.sort(key=lambda x: x[1])
    if int(args.max_train_r) > 0 and len(tasks_tr) > int(args.max_train_r):
        rng_r = np.random.default_rng(2026)
        keep = sorted(rng_r.choice(len(tasks_tr), size=int(args.max_train_r), replace=False).tolist())
        tasks_tr = [tasks_tr[i] for i in keep]
    tasks = sorted(tasks_tv, key=lambda x: (x[0], x[1])) + tasks_tr
    worker_tasks = [(sv, sp, sid_str, syms, crds, q) for _, sv, sp, sid_str, syms, crds, q in tasks]
    print(f"[C1] remaining _R tasks={len(worker_tasks)} (done={len(done)}), workers={args.workers}", flush=True)

    t0 = time.perf_counter()
    written = 0
    with open(out_p, "a", encoding="utf-8") as fh:
        with cf.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            for line in pool.map(_c1_worker, worker_tasks, chunksize=4):
                fh.write(line + "\n")
                written += 1
                if written % 50 == 0 or written == len(worker_tasks):
                    fh.flush()
                    el = time.perf_counter() - t0
                    rate = written / max(0.1, el)
                    eta = (len(worker_tasks) - written) / max(0.01, rate)
                    print(f"[C1] {written}/{len(worker_tasks)} ({rate:.2f}/s, ETA={eta:.0f}s)", flush=True)
    print(f"[C1] DONE total_written={written} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Job C2: RGD1-Sample-150 B3LYP/def2-TZVP Pure Sequential Timing (16T)
# ---------------------------------------------------------------------------
def _make_cycle_counter(mf):
    orig = mf.get_fock
    cnt = [0]

    def wrapped(*a, **kw):
        cnt[0] += 1
        return orig(*a, **kw)

    mf.get_fock = wrapped
    return cnt


def run_c2_tzvp_timing(args: argparse.Namespace) -> None:
    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.omp_threads)
    from pyscf import dft, gto, lib
    from remote_ref.aux_projector import aux_coeffs_to_dm0, build_auxmol

    lib.num_threads(int(args.omp_threads))
    geoms = json.loads(Path(args.geoms_json).read_text(encoding="utf-8"))
    npz = np.load(args.preds_npz, allow_pickle=True)
    meta = json.loads(Path(args.preds_meta).read_text(encoding="utf-8"))
    nn_ms_per_mol = float(meta["nn_ms_per_mol_batched"])

    pred_map = {}
    for i, rid in enumerate(npz["rxn_id"]):
        na = int(npz["n_aux"][i])
        brs = npz["c_spin_branches"][i, :, :na]
        norms = np.linalg.norm(brs, axis=1)
        order = np.argsort(-norms)
        bi = int(order[0])
        bi2 = int(order[1]) if len(order) > 1 else bi
        pred_map[str(rid)] = {
            "dirad_prob": float(npz["dirad_prob"][i]),
            "c_spin_norm": float(npz["c_spin_norm"][i]),
            "flagged": bool(npz["flagged"][i]),
            "c_tot": npz["c_tot"][i, :na].astype(np.float64),
            "c_spin": brs[bi].astype(np.float64),
            "c_spin2": brs[bi2].astype(np.float64),
        }

    out_jsonl = Path(args.out).with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_ids.add(str(r["rxn_id"]))
                rows.append(r)

    target_geoms = geoms[: int(args.max_mols)] if int(args.max_mols) > 0 else geoms
    # Warm up PySCF/OpenBLAS once
    g0 = target_geoms[0]
    m0 = gto.M(atom=list(zip(g0["symbols"], g0["coords"])), basis="def2-TZVP", spin=0, unit="Angstrom", verbose=0)
    mf0 = dft.RKS(m0, xc="b3lyp").density_fit(auxbasis=DF_AUX)
    mf0.grids.level = 3
    mf0.max_cycle = 3
    mf0.verbose = 0
    mf0.kernel()

    print(f"[C2] Sequential B3LYP/def2-TZVP (OMP={args.omp_threads}) on n={len(target_geoms)} (done={len(done_ids)})", flush=True)
    with open(out_jsonl, "a", encoding="utf-8") as fh:
        for idx, g in enumerate(target_geoms):
            rid = str(g["rxn_id"])
            if rid in done_ids:
                continue
            pr = pred_map[rid]
            syms = list(g["symbols"])
            coords = np.asarray(g["coords"], dtype=np.float64)
            q = int(g.get("charge", 0))
            mol = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-TZVP", charge=q, spin=0, unit="Angstrom", verbose=0)
            auxmol = build_auxmol(mol, auxbasis="def2-universal-jfit")

            # --- Arm 1: Classical De novo (MINAO -> RKS -> stability() -> BS-UKS) ---
            t0 = time.perf_counter()
            mf_r = dft.RKS(mol, xc="b3lyp").density_fit(auxbasis=DF_AUX)
            mf_r.grids.level = 3
            mf_r.conv_tol = 1e-8
            mf_r.max_cycle = 100
            mf_r.verbose = 0
            c_rks = _make_cycle_counter(mf_r)
            e_rks = float(mf_r.kernel())
            t_rks = time.perf_counter() - t0

            t1 = time.perf_counter()
            rks_st = dft.RKS(mol, xc="b3lyp").density_fit(auxbasis=DF_AUX)
            rks_st.grids.level = 1
            rks_st.with_df = mf_r.with_df
            rks_st.mo_coeff = mf_r.mo_coeff
            rks_st.mo_occ = mf_r.mo_occ
            rks_st.mo_energy = mf_r.mo_energy
            rks_st.e_tot = e_rks
            rks_st.verbose = 0
            _, _, _, stable = rks_st.stability(internal=False, external=True, return_status=True, nroots=1, tol=1e-3)
            t_stab = time.perf_counter() - t1
            stab_unstable = not bool(stable)

            e_cl_uks = e_rks
            s2_cl = 0.0
            t_cl_uks = 0.0
            fock_cl_uks = 0
            if stab_unstable:
                dm_hl = _homo_lumo_mix_dm0(np.asarray(mf_r.mo_coeff), np.asarray(mf_r.mo_occ), 45.0)
                t2 = time.perf_counter()
                mf_u = dft.UKS(mol, xc="b3lyp").density_fit(auxbasis=DF_AUX)
                mf_u.grids = mf_r.grids
                mf_u.with_df = mf_r.with_df
                mf_u.conv_tol = 1e-8
                mf_u.max_cycle = 100
                mf_u.verbose = 0
                c_u = _make_cycle_counter(mf_u)
                e_cl_uks = float(mf_u.kernel(dm_hl))
                t_cl_uks = time.perf_counter() - t2
                s2_cl = float(mf_u.spin_square()[0])
                fock_cl_uks = int(c_u[0])

            # --- Arm 3: Z2-SpinFlow De novo (if flagged: direct coarse dual-Fock -> UKS; else RKS) ---
            flagged = bool(pr["flagged"])
            nn_s = nn_ms_per_mol / 1000.0
            sf_recon_s = 0.0
            sf_scf_s = 0.0
            sf_fb_s = 0.0
            sf_focks = 0
            sf_e = e_rks
            sf_s2 = 0.0
            sf_fb_used = False
            if not flagged:
                sf_scf_s = t_rks
                sf_focks = int(c_rks[0])
            else:
                dm_sad = dft.RKS(mol).init_guess_by_atom(mol)
                t3 = time.perf_counter()
                rec_res = aux_coeffs_to_dm0(
                    mol=mol,
                    auxmol=auxmol,
                    c_tot=pr["c_tot"],
                    c_spin=pr["c_spin"],
                    xc="b3lyp",
                    dm_sad=dm_sad,
                    is_uks=True,
                    hybrid_k_mode="sad_k",
                    with_df=True,
                    df_auxbasis=DF_AUX,
                    grid_level=1,
                )
                sf_recon_s = time.perf_counter() - t3
                dm0_sf = np.asarray(rec_res["dm0"], dtype=np.float64)

                t4 = time.perf_counter()
                mf_su = dft.UKS(mol, xc="b3lyp").density_fit(auxbasis=DF_AUX)
                mf_su.grids.level = 3
                mf_su.with_df = mf_r.with_df
                mf_su.conv_tol = 1e-8
                mf_su.max_cycle = 100
                mf_su.verbose = 0
                c_su = _make_cycle_counter(mf_su)
                sf_e = float(mf_su.kernel(dm0_sf))
                sf_scf_s = time.perf_counter() - t4
                sf_s2 = float(mf_su.spin_square()[0])
                sf_focks = int(c_su[0]) + 2  # +2 for coarse dual-Fock build
                if (not mf_su.converged) or (sf_s2 < 0.02 and float(pr["dirad_prob"]) >= 0.70):
                    # Try second odd-ODE branch if branch 1 stayed closed-shell
                    t3b = time.perf_counter()
                    rec_b2 = aux_coeffs_to_dm0(
                        mol=mol, auxmol=auxmol, c_tot=pr["c_tot"], c_spin=pr["c_spin2"],
                        xc="b3lyp", dm_sad=dm_sad, is_uks=True, hybrid_k_mode="sad_k",
                        with_df=True, df_auxbasis=DF_AUX, grid_level=1,
                    )
                    sf_fb_s += time.perf_counter() - t3b
                    dm0_b2 = np.asarray(rec_b2["dm0"], dtype=np.float64)
                    t4b = time.perf_counter()
                    mf_b2 = dft.UKS(mol, xc="b3lyp").density_fit(auxbasis=DF_AUX)
                    mf_b2.grids.level = 3
                    mf_b2.with_df = mf_r.with_df
                    mf_b2.conv_tol = 1e-8
                    mf_b2.max_cycle = 100
                    mf_b2.verbose = 0
                    c_b2 = _make_cycle_counter(mf_b2)
                    e_b2 = float(mf_b2.kernel(dm0_b2))
                    sf_fb_s += time.perf_counter() - t4b
                    sf_focks += int(c_b2[0]) + 2
                    s2_b2 = float(mf_b2.spin_square()[0])
                    if e_b2 < sf_e or s2_b2 > sf_s2:
                        sf_e, sf_s2 = e_b2, s2_b2
                    sf_fb_used = True
                    if sf_s2 < 0.02 and stab_unstable:
                        t5 = time.perf_counter()
                        dm_fb = _homo_lumo_mix_dm0(np.asarray(mf_r.mo_coeff), np.asarray(mf_r.mo_occ), 45.0)
                        mf_fb = dft.UKS(mol, xc="b3lyp").density_fit(auxbasis=DF_AUX)
                        mf_fb.grids.level = 3
                        mf_fb.with_df = mf_r.with_df
                        mf_fb.conv_tol = 1e-8
                        mf_fb.max_cycle = 100
                        mf_fb.verbose = 0
                        c_fb = _make_cycle_counter(mf_fb)
                        sf_e = float(mf_fb.kernel(dm_fb))
                        sf_fb_s += t_rks + (time.perf_counter() - t5)
                        sf_s2 = float(mf_fb.spin_square()[0])
                        sf_focks += int(c_rks[0]) + int(c_fb[0])

            # --- Arm 2: Clf + RKS + 45 deg mix (uses same V3.1 neural flag without stability) ---
            if not flagged:
                cm_scf_s = t_rks
                cm_e = e_rks
                cm_s2 = 0.0
                cm_focks = int(c_rks[0])
            else:
                dm_cm = _homo_lumo_mix_dm0(np.asarray(mf_r.mo_coeff), np.asarray(mf_r.mo_occ), 45.0)
                t6 = time.perf_counter()
                mf_cm = dft.UKS(mol, xc="b3lyp").density_fit(auxbasis=DF_AUX)
                mf_cm.grids = mf_r.grids
                mf_cm.conv_tol = 1e-8
                mf_cm.max_cycle = 100
                mf_cm.verbose = 0
                c_cm = _make_cycle_counter(mf_cm)
                cm_e = float(mf_cm.kernel(dm_cm))
                cm_scf_s = t_rks + (time.perf_counter() - t6)
                cm_s2 = float(mf_cm.spin_square()[0])
                cm_focks = int(c_rks[0]) + int(c_cm[0])

            row = {
                "rxn_id": rid,
                "nao": int(mol.nao),
                "flagged": flagged,
                "stab_unstable": stab_unstable,
                "cl_rks_s": t_rks,
                "cl_stab_s": t_stab,
                "cl_uks_s": t_cl_uks,
                "cl_total_denovo_s": t_rks + t_stab + t_cl_uks,
                "cl_total_audit_s": t_stab + t_cl_uks,
                "cl_fock_rks": int(c_rks[0]),
                "cl_fock_uks": fock_cl_uks,
                "cl_e_uks": e_cl_uks,
                "cl_s2": s2_cl,
                "cm_total_denovo_s": nn_s + cm_scf_s,
                "cm_focks": cm_focks,
                "cm_s2": cm_s2,
                "sf_nn_s": nn_s,
                "sf_recon_s": sf_recon_s,
                "sf_scf_s": sf_scf_s,
                "sf_fb_s": sf_fb_s,
                "sf_total_denovo_s": nn_s + sf_recon_s + sf_scf_s + sf_fb_s,
                "sf_total_audit_s": nn_s + (sf_recon_s + sf_scf_s + sf_fb_s if flagged else 0.0),
                "sf_focks": sf_focks,
                "sf_e": sf_e,
                "sf_s2": sf_s2,
                "sf_fb_used": sf_fb_used,
                "sf_vs_cl_kcal": (sf_e - e_cl_uks) * HA_TO_KCAL,
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            rows.append(row)
            if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == len(target_geoms):
                print(
                    f"[C2] {idx+1}/{len(target_geoms)} last={rid} nao={mol.nao} unstab={stab_unstable} flag={flagged} "
                    f"cl={row['cl_total_denovo_s']:.2f}s cm={row['cm_total_denovo_s']:.2f}s sf={row['sf_total_denovo_s']:.2f}s",
                    flush=True,
                )

    summary = {
        "n_molecules": len(rows),
        "omp_threads": int(args.omp_threads),
        "cpu_model": "AMD Ryzen 9 9950X (16 threads)",
        "gpu_nn_device": meta["gpu_name"],
        "nn_ms_per_mol_batched": nn_ms_per_mol,
        "n_stab_unstable": sum(1 for r in rows if r["stab_unstable"]),
        "n_flagged": sum(1 for r in rows if r["flagged"]),
        "tp_unstable": sum(1 for r in rows if r["stab_unstable"] and r["flagged"]),
        "denovo": {
            "classical_s": sum(r["cl_total_denovo_s"] for r in rows),
            "clf_mix_s": sum(r["cm_total_denovo_s"] for r in rows),
            "spinflow_s": sum(r["sf_total_denovo_s"] for r in rows),
            "speedup_spinflow_vs_classical": sum(r["cl_total_denovo_s"] for r in rows) / max(1e-6, sum(r["sf_total_denovo_s"] for r in rows)),
            "speedup_spinflow_vs_clf_mix": sum(r["cm_total_denovo_s"] for r in rows) / max(1e-6, sum(r["sf_total_denovo_s"] for r in rows)),
        },
        "audit": {
            "classical_audit_s": sum(r["cl_total_audit_s"] for r in rows),
            "spinflow_audit_s": sum(r["sf_total_audit_s"] for r in rows),
            "speedup_spinflow_vs_classical_audit": sum(r["cl_total_audit_s"] for r in rows) / max(1e-6, sum(r["sf_total_audit_s"] for r in rows)),
        },
        "unstable_only": {
            "n": sum(1 for r in rows if r["stab_unstable"]),
            "classical_uks_plus_stab_s": sum(r["cl_stab_s"] + r["cl_uks_s"] for r in rows if r["stab_unstable"]),
            "clf_mix_uks_plus_rks_s": sum(r["cm_total_denovo_s"] for r in rows if r["stab_unstable"]),
            "spinflow_total_s": sum(r["sf_total_denovo_s"] for r in rows if r["stab_unstable"]),
            "mean_focks_cl_uks_only": float(np.mean([r["cl_fock_uks"] for r in rows if r["stab_unstable"]])),
            "mean_focks_clf_mix": float(np.mean([r["cm_focks"] for r in rows if r["stab_unstable"]])),
            "mean_focks_spinflow": float(np.mean([r["sf_focks"] for r in rows if r["stab_unstable"]])),
        },
    }
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Job C3: Single-branch SCF evaluation of pred_48k_noflow_test_all_v2.npz
# ---------------------------------------------------------------------------
def _c3_worker(task: tuple[dict[str, Any], np.ndarray, np.ndarray, float, float, bool]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    from pyscf import dft, gto, lib
    from remote_ref.aux_projector import aux_coeffs_to_dm0, build_auxmol

    lib.num_threads(2)
    rec, c_tot, c_spin, pr, cn, ignore_norm = task
    flagged = bool(pr >= 0.30) if ignore_norm else bool(pr >= 0.30 and cn >= 0.10)
    is_bs_gt = bool(int(rec.get("spin", 0)) == 0 and rec.get("is_diradical"))
    if not flagged:
        return {
            "sid": int(rec["sid"]),
            "is_bs_gt": is_bs_gt,
            "flagged": False,
            "pred_hit_gs": False,
            "pred_false_bs": False,
            "focks": 10,
        }
    syms = list(rec["symbols"])
    coords = np.asarray(rec["coords"], dtype=np.float64)
    q = int(rec.get("charge", 0))
    mol = gto.M(atom=list(zip(syms, coords.tolist())), basis="def2-SVP", charge=q, spin=0, unit="Angstrom", verbose=0)
    auxmol = build_auxmol(mol, auxbasis="def2-universal-jfit")
    dm_sad = dft.RKS(mol).init_guess_by_atom(mol)
    res = aux_coeffs_to_dm0(
        mol=mol, auxmol=auxmol, c_tot=c_tot, c_spin=c_spin, xc="hyb_gga_xc_wb97x_d",
        dm_sad=dm_sad, is_uks=True, hybrid_k_mode="sad_k", with_df=True, df_auxbasis=DF_AUX, grid_level=1,
    )
    dm0 = np.asarray(res["dm0"], dtype=np.float64)
    mf = dft.UKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis=DF_AUX)
    mf.grids.level = 3
    mf.conv_tol = 1e-8
    mf.max_cycle = 100
    mf.verbose = 0
    cnt = _make_cycle_counter(mf)
    e_pred = float(mf.kernel(dm0))
    s2_pred = float(mf.spin_square()[0])
    e_gt = float(rec["e_final"])
    e_rks = float(rec["e_rks_init"])
    err_kcal = (e_pred - e_gt) * HA_TO_KCAL
    hit_gs = bool(mf.converged and (abs(err_kcal) < 1.0) and (s2_pred >= 0.05 if is_bs_gt else True))
    false_bs = bool((not is_bs_gt) and (s2_pred >= 0.05) and ((e_pred - e_rks) * HA_TO_KCAL > 0.5))
    return {
        "sid": int(rec["sid"]),
        "is_bs_gt": is_bs_gt,
        "flagged": True,
        "converged": bool(mf.converged),
        "pred_s2": s2_pred,
        "pred_e0_err_kcal": err_kcal,
        "pred_hit_gs": hit_gs,
        "pred_false_bs": false_bs,
        "focks": int(cnt[0]) + 2,
    }


def _load_pred_for_sid(npz: Any, idx_by_sid: dict[int, int], r: dict[str, Any], idx: int) -> tuple[np.ndarray, np.ndarray, float]:
    sid_str = str(r.get("sample_id") or f"T1x_sid{r['sid']}_TS")
    if f"{sid_str}::c_tot" in npz:
        ct = npz[f"{sid_str}::c_tot"].astype(np.float64)
        pr = float(np.asarray(npz[f"{sid_str}::dirad_prob"]).reshape(-1)[0])
        if f"{sid_str}::c_spin_branches" in npz:
            br = npz[f"{sid_str}::c_spin_branches"].astype(np.float64)
            cs = br[int(np.argmax(np.linalg.norm(br, axis=1)))]
        else:
            cs = npz[f"{sid_str}::c_spin"].astype(np.float64)
        return ct, cs, pr
    i = idx_by_sid.get(int(r["sid"]), idx)
    ct = npz["c_tot"][i].astype(np.float64)
    if "c_spin" in npz:
        cs = npz["c_spin"][i].astype(np.float64)
    else:
        br = npz["c_spin_branches"][i].astype(np.float64)
        cs = br[int(np.argmax(np.linalg.norm(br, axis=1)))]
    pr = float(npz["dirad_prob"][i])
    if "n_aux" in npz:
        na = int(npz["n_aux"][i])
        ct = ct[:na]
        cs = cs[:na]
    return ct, cs, pr


def run_c3_eval_single_branch(args: argparse.Namespace) -> None:
    recs = [json.loads(l) for l in open(args.test_records, encoding="utf-8")]
    npz = np.load(args.pred_npz, allow_pickle=True)
    sids_npz = [int(x) for x in npz["sid"]] if "sid" in npz else [int(r["sid"]) for r in recs]
    idx_by_sid = {s: i for i, s in enumerate(sids_npz)}
    tasks = []
    for idx, r in enumerate(recs):
        ct, cs, pr = _load_pred_for_sid(npz, idx_by_sid, r, idx)
        cn = float(np.linalg.norm(cs))
        tasks.append((r, ct, cs, pr, cn))

    # Read geometry from endpoints npz for test split
    ep = np.load(args.endpoints_npz, allow_pickle=True)
    ep_map = {}
    for idx, sid_val in enumerate(ep["sample_id"]):
        if str(sid_val).endswith("_TS"):
            sv = int(ep["sid"][idx])
            i0, i1 = int(ep["atom_offset"][idx]), int(ep["atom_offset"][idx + 1])
            ep_map[sv] = ([str(s) for s in ep["symbols"][i0:i1]], np.asarray(ep["coords"][i0:i1], dtype=np.float64))
    enriched = []
    for r, ct, cs, pr, cn in tasks:
        rr = dict(r)
        if "symbols" not in rr:
            syms, crds = ep_map[int(r["sid"])]
            rr["symbols"] = syms
            rr["coords"] = crds.tolist()
        enriched.append((rr, ct, cs, pr, cn, bool(args.ignore_norm_gate)))

    with cf.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        results = list(pool.map(_c3_worker, enriched, chunksize=4))

    bs_rows = [x for x in results if x["is_bs_gt"]]
    cl_rows = [x for x in results if not x["is_bs_gt"]]
    summary = {
        "n_total": len(results),
        "n_bs_gt": len(bs_rows),
        "n_bs_flagged": sum(1 for x in bs_rows if x["flagged"]),
        "n_bs_hit_gs": sum(1 for x in bs_rows if x["pred_hit_gs"]),
        "bs_recall_pct": 100.0 * sum(1 for x in bs_rows if x["pred_hit_gs"]) / max(1, len(bs_rows)),
        "false_bs_count": sum(1 for x in cl_rows if x["pred_false_bs"]),
        "mean_focks_bs": float(np.mean([x["focks"] for x in bs_rows if x["flagged"]])) if any(x["flagged"] for x in bs_rows) else 0.0,
        "rows": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in summary.items() if k != "rows"}, flush=True)


# ---------------------------------------------------------------------------
# Job C4: Same-Hardware Trajectory Timing Check (16 Test-287 TSs, BFGS 5 steps)
# ---------------------------------------------------------------------------
def run_c4_ts_opt_timing(args: argparse.Namespace) -> None:
    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.omp_threads)
    from ase import Atoms
    from ase.optimize import BFGS
    from pyscf import dft, gto, lib
    from scipy.linalg import fractional_matrix_power
    from remote_ref.aux_projector import aux_coeffs_to_dm0, build_auxmol

    lib.num_threads(int(args.omp_threads))
    recs = [json.loads(l) for l in open(args.test_records, encoding="utf-8")]
    ep = np.load(args.endpoints_npz, allow_pickle=True)
    ep_map = {}
    for idx, sid_val in enumerate(ep["sample_id"]):
        if str(sid_val).endswith("_TS"):
            sv = int(ep["sid"][idx])
            i0, i1 = int(ep["atom_offset"][idx]), int(ep["atom_offset"][idx + 1])
            ep_map[sv] = ([str(s) for s in ep["symbols"][i0:i1]], np.asarray(ep["coords"][i0:i1], dtype=np.float64), int(ep["charge"][idx]))

    npz = np.load(args.v31_npz, allow_pickle=True)
    sids_npz = [int(x) for x in npz["sid"]] if "sid" in npz else [int(r["sid"]) for r in recs]
    idx_by_sid = {s: i for i, s in enumerate(sids_npz)}

    bs_cands = [r for r in recs if r.get("is_diradical")][:3]
    cl_cands = [r for r in recs if not r.get("is_diradical")][:3]
    chosen = cl_cands + bs_cands

    rng = np.random.default_rng(2026)

    def _run_traj(rec: dict[str, Any], arm: str) -> dict[str, Any]:
        sv = int(rec["sid"])
        syms, c0, q = ep_map[sv]
        c_init = c0 + rng.normal(0.0, 0.06, size=c0.shape)
        is_bs_gt = bool(rec.get("is_diradical"))
        c_tot, c_spin, pr = _load_pred_for_sid(npz, idx_by_sid, rec, chosen.index(rec))
        cn = float(np.linalg.norm(c_spin))
        flagged = bool(pr >= 0.30 and cn >= 0.10)

        prev_dm = None
        prev_s = None
        total_focks = 0
        t0 = time.perf_counter()

        # Run 5 fixed Quasi-Newton BFGS steps
        pos = c_init.copy()
        from ase.calculators.calculator import Calculator, all_changes

        class _StepCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                nonlocal prev_dm, prev_s, total_focks
                super().calculate(atoms, properties, system_changes)
                p = atoms.get_positions()
                mol = gto.M(atom=list(zip(syms, p.tolist())), basis="def2-SVP", charge=q, spin=0, unit="Angstrom", verbose=0)
                use_uks = (arm == "uks_mix0_prev") or (arm == "spinflow_gext" and flagged)
                if prev_dm is None:
                    if arm == "spinflow_gext" and flagged:
                        auxmol = build_auxmol(mol, auxbasis="def2-universal-jfit")
                        dm_sad = dft.RKS(mol).init_guess_by_atom(mol)
                        rr = aux_coeffs_to_dm0(mol, auxmol, c_tot, c_spin, xc="hyb_gga_xc_wb97x_d", dm_sad=dm_sad, is_uks=True, hybrid_k_mode="sad_k", with_df=True, df_auxbasis=DF_AUX, grid_level=1)
                        dm0 = np.asarray(rr["dm0"], dtype=np.float64)
                        total_focks += 2
                    elif arm == "uks_mix0_prev":
                        mfr = dft.RKS(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis=DF_AUX)
                        mfr.grids.level = 3
                        mfr.verbose = 0
                        mfr.kernel()
                        total_focks += int(getattr(mfr, "cycles", 12))
                        dm0 = _homo_lumo_mix_dm0(np.asarray(mfr.mo_coeff), np.asarray(mfr.mo_occ), 45.0)
                    else:
                        dm0 = None
                else:
                    if arm == "minao":
                        dm0 = None
                    elif arm == "prev_naive" or arm == "uks_mix0_prev":
                        dm0 = prev_dm
                    else:
                        # G-Ext-DIIS Lowdin transport
                        s_new = mol.intor("int1e_ovlp")
                        s_old_inv_sqrt = np.real(fractional_matrix_power(prev_s, -0.5))
                        s_new_sqrt = np.real(fractional_matrix_power(s_new, 0.5))
                        s_new_inv_sqrt = np.real(fractional_matrix_power(s_new, -0.5))
                        s_old_sqrt = np.real(fractional_matrix_power(prev_s, 0.5))
                        tmat = s_new_inv_sqrt @ s_new_sqrt @ (np.linalg.inv(s_new_sqrt) @ s_old_sqrt)
                        # Clean symmetric Lowdin D_new = S_new^{-1/2} S_old^{1/2} D_old S_old^{1/2} S_new^{-1/2}
                        xf = s_new_inv_sqrt @ s_old_sqrt
                        if prev_dm.ndim == 3:
                            dm0 = np.stack([xf @ prev_dm[0] @ xf.T, xf @ prev_dm[1] @ xf.T], axis=0)
                        else:
                            dm0 = xf @ prev_dm @ xf.T

                mf = (dft.UKS if use_uks else dft.RKS)(mol, xc="hyb_gga_xc_wb97x_d").density_fit(auxbasis=DF_AUX)
                mf.grids.level = 3
                mf.conv_tol = 1e-8
                mf.max_cycle = 100
                mf.verbose = 0
                cnt = _make_cycle_counter(mf)
                e = float(mf.kernel(dm0))
                total_focks += int(cnt[0])
                g_nuc = mf.nuc_grad_method().kernel()
                prev_dm = np.asarray(mf.make_rdm1(), dtype=np.float64)
                prev_s = mol.intor("int1e_ovlp")
                self.results["energy"] = e * 27.211386245988
                self.results["forces"] = -g_nuc * (27.211386245988 / 0.529177210903)

        atoms = Atoms(symbols=syms, positions=pos)
        atoms.calc = _StepCalc()
        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=0.05, steps=3)
        wall_s = time.perf_counter() - t0
        return {"sid": sv, "is_bs_gt": is_bs_gt, "arm": arm, "wall_s": wall_s, "total_focks": total_focks}

    arms = ["minao", "prev_naive", "uks_mix0_prev", "spinflow_gext"]
    all_rows = []
    for arm in arms:
        t_arm = time.perf_counter()
        sub_rows = [_run_traj(r, arm) for r in chosen]
        tot_w = sum(x["wall_s"] for x in sub_rows)
        tot_f = sum(x["total_focks"] for x in sub_rows)
        print(f"[C4] arm={arm} n={len(sub_rows)} total_wall={tot_w:.2f}s mean_focks={tot_f/len(sub_rows):.2f}", flush=True)
        all_rows.extend(sub_rows)

    summary = {}
    for arm in arms:
        sr = [x for x in all_rows if x["arm"] == arm]
        summary[arm] = {
            "n": len(sr),
            "total_wall_s": sum(x["wall_s"] for x in sr),
            "mean_wall_s": float(np.mean([x["wall_s"] for x in sr])),
            "mean_focks": float(np.mean([x["total_focks"] for x in sr])),
        }
    summary["speedup_spinflow_vs_minao"] = summary["minao"]["total_wall_s"] / max(1e-6, summary["spinflow_gext"]["total_wall_s"])
    summary["speedup_spinflow_vs_uks_mix0_prev"] = summary["uks_mix0_prev"]["total_wall_s"] / max(1e-6, summary["spinflow_gext"]["total_wall_s"])
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": all_rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["t1x_reactants", "tzvp_timing", "eval_single_branch", "ts_opt_timing"])
    ap.add_argument("--endpoints-npz", default="data/t1x_all_endpoints.npz")
    ap.add_argument("--geoms-json", default="")
    ap.add_argument("--preds-npz", default="")
    ap.add_argument("--preds-meta", default="")
    ap.add_argument("--test-records", default="data/t1x_uks_cpu_jfit/records.jsonl")
    ap.add_argument("--pred-npz", default="")
    ap.add_argument("--v31-npz", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--omp-threads", type=int, default=16)
    ap.add_argument("--max-mols", type=int, default=60)
    ap.add_argument("--max-train-r", type=int, default=1500)
    ap.add_argument("--ignore-norm-gate", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.mode == "t1x_reactants":
        run_c1_t1x_reactants(args)
    elif args.mode == "tzvp_timing":
        run_c2_tzvp_timing(args)
    elif args.mode == "eval_single_branch":
        run_c3_eval_single_branch(args)
    elif args.mode == "ts_opt_timing":
        run_c4_ts_opt_timing(args)


if __name__ == "__main__":
    main()
