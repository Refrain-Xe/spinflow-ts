"""Phase 0 Dual-Regime Oracle Gate Benchmark (32-thread parallel on cpu9950x)."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

HA_TO_KCAL = 627.509474

_METHOD_ORDER = [
    "baseline_minao",
    "oracle_raw_coulomb_gga",
    "oracle_aosad_coulomb_gga",
    "oracle_aosad_overlap_gga",
    "oracle_aosad_virtual_gga",
    "oracle_aosad_coulomb_sadk",
    "oracle_aosad_etb15_gga",
    "oracle_aosad_etb15_atomick",
]


def _set_worker_threads(omp_threads: int, openblas_threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(openblas_threads)
    os.environ["MKL_NUM_THREADS"] = str(openblas_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYSCF_MAX_MEMORY"] = "3000"


_WORKER_CFG: dict[str, Any] = {}


def _init_worker(cfg: dict[str, Any]) -> None:
    _set_worker_threads(cfg["omp_threads"], cfg["openblas_threads"])
    global _WORKER_CFG
    _WORKER_CFG = cfg


def _build_df_scf(mol, xc: str, is_uks: bool, df_auxbasis: str, grid_level: int, max_cycle: int, conv_tol: float):
    from pyscf import dft

    mf = dft.UKS(mol, xc=xc) if is_uks else dft.RKS(mol, xc=xc)
    try:
        mf = mf.density_fit(auxbasis=df_auxbasis)
    except Exception:
        mf = mf.density_fit(auxbasis="def2-universal-jfit")
    mf.grids.level = grid_level
    mf.max_cycle = max_cycle
    mf.conv_tol = conv_tol
    mf.verbose = 0
    return mf


def _run_one_sample(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, spec = task
    import numpy as np
    from pyscf import gto
    from dft_scf_flow import (
        ElementSADCache,
        aux_coeffs_to_dm0,
        build_auxmol,
        dm_to_aux_coeffs,
        midpoint_coords,
        reaction_union_active_pairs,
        run_stabilized_scf,
    )
    from dft_scf_flow.virtual_nodes import single_geom_stretched_bond_pairs

    cfg = _WORKER_CFG
    xc = cfg["xc"]
    basis = cfg["basis"]
    df_aux = cfg["df_auxbasis"]
    grid_level = cfg["grid_level"]
    max_cycle = cfg["max_cycle"]
    max_stab_cycles = cfg["max_stab_cycles"]
    stab_nroots = cfg["stab_nroots"]
    stab_tol = cfg["stab_tol"]
    stab_grid_level = cfg["stab_grid_level"]

    t_sample0 = time.perf_counter()
    symbols = spec["symbols"]
    coords_ts = np.asarray(spec["coords_ts"], dtype=np.float64)
    coords_r = None if spec["coords_r"] is None else np.asarray(spec["coords_r"], dtype=np.float64)
    coords_p = None if spec["coords_p"] is None else np.asarray(spec["coords_p"], dtype=np.float64)
    charge = int(spec["charge"])
    spin = int(spec["spin"])

    mol = gto.M(
        atom=list(zip(symbols, coords_ts.tolist())),
        basis=basis,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        verbose=0,
    )

    is_t1x = spec["source"] == "Transition1x"
    init_is_uks = spin != 0

    # 1. Baseline minao + ground-truth stabilized SCF
    base = run_stabilized_scf(
        mol,
        xc=xc,
        is_uks=init_is_uks,
        dm0=None,
        check_rks_to_uks=is_t1x,
        max_stab_cycles=max_stab_cycles,
        with_df=True,
        df_auxbasis=df_aux,
        grid_level=grid_level,
        max_cycle=max_cycle,
        conv_tol=1e-8,
        stab_nroots=stab_nroots,
        stab_tol=stab_tol,
        stab_grid_level=stab_grid_level,
    )

    # Fallback Newton/SOSCF if minao failed to converge on a hard 3d system
    if not base["final_converged"]:
        fb_is_uks = True if spin != 0 else base["is_uks_final"]
        mf_fb = _build_df_scf(mol, xc=xc, is_uks=fb_is_uks, df_auxbasis=df_aux, grid_level=grid_level, max_cycle=max_cycle, conv_tol=1e-8)
        mf_fb = mf_fb.newton()
        mf_fb.kernel(base["dm_final"])
        if not mf_fb.converged:
            mf_fb.kernel()
        if mf_fb.converged:
            dm_fb = mf_fb.make_rdm1()
            base_fb = run_stabilized_scf(
                mol,
                xc=xc,
                is_uks=fb_is_uks,
                dm0=dm_fb,
                check_rks_to_uks=False,
                max_stab_cycles=max_stab_cycles,
                with_df=True,
                df_auxbasis=df_aux,
                grid_level=grid_level,
                max_cycle=max_cycle,
                conv_tol=1e-8,
                stab_nroots=stab_nroots,
                stab_tol=stab_tol,
                stab_grid_level=stab_grid_level,
            )
            e_gt = base_fb["e_final"]
            s2_gt = base_fb["s2_final"]
            dm_gt = base_fb["dm_final"]
            is_uks_gt = base_fb["is_uks_final"]
            gt_converged = base_fb["final_converged"]
            gt_stable = base_fb["stable_final"]
        else:
            e_gt = base["e_final"]
            s2_gt = base["s2_final"]
            dm_gt = base["dm_final"]
            is_uks_gt = base["is_uks_final"]
            gt_converged = False
            gt_stable = False
    else:
        e_gt = base["e_final"]
        s2_gt = base["s2_final"]
        dm_gt = base["dm_final"]
        is_uks_gt = base["is_uks_final"]
        gt_converged = True
        gt_stable = bool(base["stable_final"])

    base_hit_gs = bool(
        base["init_converged"]
        and gt_converged
        and abs(base["e_init"] - e_gt) < 1e-5
        and (not base["switched_to_uks"])
        and (not is_uks_gt or abs(base["init_s2"] - s2_gt) < 0.05)
    )

    sad_cache = ElementSADCache(method="atom")
    dm_sad = sad_cache.get_dm_sad(mol)

    aux_jfit = build_auxmol(mol, auxbasis="def2-universal-jfit")
    aux_etb = build_auxmol(mol, auxbasis="etb:1.5")

    v_coords = None
    aux_virt = None
    if xc in ("PBE", "hyb_gga_xc_wb97x_d"):
        if coords_r is not None and coords_p is not None:
            v_pairs = reaction_union_active_pairs(symbols, coords_r, coords_p, scale=1.25, mode="reactive_only")
        else:
            v_pairs = single_geom_stretched_bond_pairs(symbols, coords_ts)
        v_coords = midpoint_coords(coords_ts, v_pairs)
        aux_virt = build_auxmol(mol, auxbasis="def2-universal-jfit", virtual_coords=v_coords)

    if xc == "PBE":
        method_specs = [
            ("oracle_raw_coulomb_gga", aux_jfit, False, "coulomb", "none"),
            ("oracle_aosad_coulomb_gga", aux_jfit, True, "coulomb", "none"),
            ("oracle_aosad_overlap_gga", aux_jfit, True, "overlap", "none"),
            ("oracle_aosad_virtual_gga", aux_virt, True, "coulomb", "none"),
            ("oracle_aosad_etb15_gga", aux_etb, True, "coulomb", "none"),
        ]
    elif xc == "B3LYP":
        method_specs = [
            ("oracle_aosad_coulomb_gga", aux_jfit, True, "coulomb", "pure_gga"),
            ("oracle_aosad_etb15_gga", aux_etb, True, "coulomb", "pure_gga"),
            ("oracle_aosad_etb15_atomick", aux_etb, True, "coulomb", "atomic_k_corr"),
        ]
    else:
        method_specs = [
            ("oracle_raw_coulomb_gga", aux_jfit, False, "coulomb", "pure_gga"),
            ("oracle_aosad_coulomb_gga", aux_jfit, True, "coulomb", "pure_gga"),
            ("oracle_aosad_overlap_gga", aux_jfit, True, "overlap", "pure_gga"),
            ("oracle_aosad_virtual_gga", aux_virt, True, "coulomb", "pure_gga"),
            ("oracle_aosad_coulomb_sadk", aux_jfit, True, "coulomb", "sad_k"),
            ("oracle_aosad_etb15_gga", aux_etb, True, "coulomb", "pure_gga"),
            ("oracle_aosad_etb15_atomick", aux_etb, True, "coulomb", "atomic_k_corr"),
        ]

    proj_cache: dict[tuple[int, bool, str], tuple[dict, float]] = {}
    methods_out: dict[str, Any] = {
        "baseline_minao": {
            "cycles": int(base["init_cycles"]),
            "total_cycles": int(base.get("total_cycles", base["init_cycles"])),
            "converged": bool(base["init_converged"]),
            "e_init": float(base["e_init"]),
            "e_init_err_kcal": float((base["e_init"] - e_gt) * HA_TO_KCAL) if gt_converged else None,
            "init_s2": float(base["init_s2"]),
            "hit_true_gs": base_hit_gs,
            "switched_to_uks": bool(base["switched_to_uks"]),
            "stab_rotations": int(base["stab_rotations"]),
            "wall_s": float(base["wall_s"]),
        }
    }

    for mname, auxmol, use_sad, metric, kmode in method_specs:
        if not gt_converged:
            methods_out[mname] = {"cycles": -1, "converged": False, "hit_true_gs": False, "skipped": True}
            continue
        pkey = (id(auxmol), use_sad, metric)
        if pkey not in proj_cache:
            tp0 = time.perf_counter()
            proj = dm_to_aux_coeffs(
                mol,
                auxmol,
                dm_gt,
                dm_sad=dm_sad if use_sad else None,
                metric=metric,
                enforce_conservation=True,
            )
            proj_cache[pkey] = (proj, time.perf_counter() - tp0)
        proj, proj_s = proj_cache[pkey]

        rec = aux_coeffs_to_dm0(
            mol,
            auxmol,
            proj["c_tot"],
            proj["c_spin"],
            xc=xc,
            dm_sad=dm_sad if use_sad else None,
            is_uks=is_uks_gt,
            hybrid_k_mode=kmode,
            with_df=True,
            df_auxbasis=df_aux,
            grid_level=grid_level,
        )
        # Measure pure dm0 quality without downstream stability rotations
        ora = run_stabilized_scf(
            mol,
            xc=xc,
            is_uks=is_uks_gt,
            dm0=rec["dm0"],
            check_rks_to_uks=False,
            max_stab_cycles=0,
            with_df=True,
            df_auxbasis=df_aux,
            grid_level=grid_level,
            max_cycle=max_cycle,
            conv_tol=1e-8,
        )
        hit_gs = bool(
            ora["init_converged"]
            and abs(ora["e_init"] - e_gt) < 1e-5
            and (not is_uks_gt or abs(ora["init_s2"] - s2_gt) < 0.05)
        )
        ric = (
            float(ora["init_cycles"]) / float(base["init_cycles"])
            if (ora["init_converged"] and base["init_converged"] and base["init_cycles"] > 0)
            else None
        )
        methods_out[mname] = {
            "cycles": int(ora["init_cycles"]),
            "converged": bool(ora["init_converged"]),
            "e_init": float(ora["e_init"]),
            "de_ha": float(ora["e_init"] - e_gt),
            "e_init_err_kcal": float((ora["e_init"] - e_gt) * HA_TO_KCAL),
            "init_s2": float(ora["init_s2"]),
            "hit_true_gs": hit_gs,
            "ric": ric,
            "proj_s": float(proj_s),
            "recon_s": float(rec["timings"]["total_s"]),
            "scf_s": float(ora["wall_s"]),
        }

    return {
        "index": idx,
        "sample_id": spec["sample_id"],
        "source": spec["source"],
        "natoms": len(symbols),
        "nao": int(mol.nao),
        "naux_jfit": int(aux_jfit.nao),
        "naux_virt": None if aux_virt is None else int(aux_virt.nao),
        "naux_etb15": int(aux_etb.nao),
        "n_virtual_nodes": 0 if v_coords is None else int(len(v_coords)),
        "charge": charge,
        "spin": spin,
        "xc": xc,
        "basis": basis,
        "gt_converged": bool(gt_converged),
        "gt_stable": bool(gt_stable),
        "e_gt": float(e_gt),
        "s2_gt": float(s2_gt),
        "is_uks_gt": bool(is_uks_gt),
        "total_sample_wall_s": time.perf_counter() - t_sample0,
        "methods": methods_out,
    }


def _aggregate_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    sources = sorted(set(r["source"] for r in records)) + ["ALL"]
    discovered: set[str] = set()
    for r in records:
        discovered.update(r["methods"].keys())
    method_names = [m for m in _METHOD_ORDER if m in discovered] + sorted(discovered - set(_METHOD_ORDER))

    summary: dict[str, Any] = {}
    for src in sources:
        sub = records if src == "ALL" else [r for r in records if r["source"] == src]
        gt_ok = [r for r in sub if r["gt_converged"]]
        src_dict: dict[str, Any] = {
            "n_total": len(sub),
            "n_gt_converged": len(gt_ok),
            "n_diradical_switched": sum(1 for r in sub if r["methods"]["baseline_minao"]["switched_to_uks"]),
            "n_baseline_missed_gs": sum(1 for r in gt_ok if not r["methods"]["baseline_minao"]["hit_true_gs"]),
            "methods": {},
        }
        for m in method_names:
            sub_m = [r for r in gt_ok if m in r["methods"]]
            if not sub_m:
                continue
            entries = [r["methods"][m] for r in sub_m]
            conv_entries = [e for e in entries if e["converged"]]
            gs_entries = [e for e in entries if e["hit_true_gs"]]
            if m == "baseline_minao":
                cyc_vals = [e["cycles"] for e in conv_entries]
                src_dict["methods"][m] = {
                    "n_eval": len(sub_m),
                    "conv_rate": len(conv_entries) / max(1, len(sub_m)),
                    "gs_recovery_rate": len(gs_entries) / max(1, len(sub_m)),
                    "mean_cycles": float(np.mean(cyc_vals)) if cyc_vals else None,
                    "median_cycles": float(np.median(cyc_vals)) if cyc_vals else None,
                    "mean_scf_s": float(np.mean([e["wall_s"] for e in conv_entries])) if conv_entries else None,
                }
            else:
                paired_rics = []
                paired_base_cycs = []
                paired_ora_cycs = []
                gs_only_rics = []
                gs_only_base_cycs = []
                gs_only_ora_cycs = []
                rescued = 0
                for r in sub_m:
                    eb = r["methods"]["baseline_minao"]
                    eo = r["methods"][m]
                    if (not eb["hit_true_gs"]) and eo["hit_true_gs"]:
                        rescued += 1
                    if eb["converged"] and eo["converged"] and eb["cycles"] > 0:
                        ric_pct = 100.0 * eo["cycles"] / eb["cycles"]
                        paired_rics.append(ric_pct)
                        paired_base_cycs.append(eb["cycles"])
                        paired_ora_cycs.append(eo["cycles"])
                        if eb["hit_true_gs"] and eo["hit_true_gs"]:
                            gs_only_rics.append(ric_pct)
                            gs_only_base_cycs.append(eb["cycles"])
                            gs_only_ora_cycs.append(eo["cycles"])
                sum_ric = 100.0 * sum(paired_ora_cycs) / sum(paired_base_cycs) if paired_base_cycs else None
                gs_only_sum_ric = 100.0 * sum(gs_only_ora_cycs) / sum(gs_only_base_cycs) if gs_only_base_cycs else None
                src_dict["methods"][m] = {
                    "n_eval": len(sub_m),
                    "n_paired": len(paired_rics),
                    "n_gs_paired": len(gs_only_rics),
                    "conv_rate": len(conv_entries) / max(1, len(sub_m)),
                    "gs_recovery_rate": len(gs_entries) / max(1, len(sub_m)),
                    "non_aufbau_or_fail_rescued": rescued,
                    "mean_cycles": float(np.mean([e["cycles"] for e in conv_entries])) if conv_entries else None,
                    "mean_ric_pct": float(np.mean(paired_rics)) if paired_rics else None,
                    "gs_only_mean_ric_pct": float(np.mean(gs_only_rics)) if gs_only_rics else None,
                    "median_ric_pct": float(np.median(paired_rics)) if paired_rics else None,
                    "sum_ric_pct": float(sum_ric) if sum_ric is not None else None,
                    "gs_only_sum_ric_pct": float(gs_only_sum_ric) if gs_only_sum_ric is not None else None,
                    "mean_recon_s": float(np.mean([e["recon_s"] for e in conv_entries])) if conv_entries else None,
                    "mean_scf_s": float(np.mean([e["scf_s"] for e in conv_entries])) if conv_entries else None,
                }
        summary[src] = src_dict
    return summary


def _run_suite(
    samples,
    xc: str,
    basis: str,
    df_auxbasis: str,
    grid_level: int,
    max_cycle: int,
    max_stab_cycles: int,
    stab_nroots: int,
    stab_tol: float,
    stab_grid_level: int | None,
    workers: int,
    omp_threads: int,
    openblas_threads: int,
    jsonl_path: Path,
    resume: bool,
) -> list[dict[str, Any]]:
    specs = []
    for s in samples:
        specs.append({
            "sample_id": s.sample_id,
            "source": s.source,
            "symbols": s.symbols,
            "coords_ts": s.coords_ts.tolist(),
            "coords_r": None if s.coords_r is None else s.coords_r.tolist(),
            "coords_p": None if s.coords_p is None else s.coords_p.tolist(),
            "charge": s.charge,
            "spin": s.spin,
        })

    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume and jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as rf:
            for line in rf:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    existing_by_id[rec["sample_id"]] = rec

    pending_tasks = [
        (idx, spec)
        for idx, spec in enumerate(specs)
        if spec["sample_id"] not in existing_by_id
    ]
    # Longest Processing Time (LPT) first so large ROST61 complexes start at t=0
    pending_tasks.sort(key=lambda item: (-len(item[1]["symbols"]), item[0]))

    records: list[dict[str, Any]] = list(existing_by_id.values())
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and jsonl_path.exists()) else "w"

    print(
        f"\n=== Suite xc={xc}: total={len(specs)}, existing={len(existing_by_id)}, pending={len(pending_tasks)} "
        f"({workers}w x {omp_threads}t, LPT) ===",
        flush=True,
    )

    if pending_tasks:
        cfg = {
            "xc": xc,
            "basis": basis,
            "df_auxbasis": df_auxbasis,
            "grid_level": grid_level,
            "max_cycle": max_cycle,
            "max_stab_cycles": max_stab_cycles,
            "stab_nroots": stab_nroots,
            "stab_tol": stab_tol,
            "stab_grid_level": stab_grid_level,
            "omp_threads": omp_threads,
            "openblas_threads": openblas_threads,
        }
        t0 = time.perf_counter()
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            with open(jsonl_path, mode, encoding="utf-8") as jf:
                for rec in pool.imap_unordered(_run_one_sample, pending_tasks):
                    records.append(rec)
                    jf.write(json.dumps(rec) + "\n")
                    jf.flush()
                    b = rec["methods"]["baseline_minao"]
                    e15 = rec["methods"]["oracle_aosad_etb15_gga"]
                    e15_ric = f"{e15['ric']*100:.1f}%" if e15.get("ric") is not None else "N/A"
                    extra = ""
                    if "oracle_aosad_etb15_atomick" in rec["methods"]:
                        ak = rec["methods"]["oracle_aosad_etb15_atomick"]
                        ak_ric = f"{ak['ric']*100:.1f}%" if ak.get("ric") is not None else "N/A"
                        extra = f" atomick={ak['cycles']:2d}({ak_ric},gs={int(ak['hit_true_gs'])})"
                    elif "oracle_aosad_coulomb_gga" in rec["methods"]:
                        cg = rec["methods"]["oracle_aosad_coulomb_gga"]
                        cg_ric = f"{cg['ric']*100:.1f}%" if cg.get("ric") is not None else "N/A"
                        extra = f" jfit={cg['cycles']:2d}({cg_ric},gs={int(cg['hit_true_gs'])})"
                    print(
                        f"[{len(records):2d}/{len(specs)}] {rec['sample_id']:14s} nat={rec['natoms']:2d} "
                        f"uks={str(rec['is_uks_gt']):5s} base={b['cycles']:3d}(conv={int(b['converged'])},gs={int(b['hit_true_gs'])}) "
                        f"etb15={e15['cycles']:2d}({e15_ric},gs={int(e15['hit_true_gs'])}){extra} "
                        f"wall={rec['total_sample_wall_s']:.1f}s",
                        flush=True,
                    )
        print(f"=== Pending batch for xc={xc} completed in {time.perf_counter() - t0:.1f}s ===", flush=True)
    else:
        print(f"=== Suite xc={xc} already 100% completed ({len(records)}/{len(specs)}) ===", flush=True)

    # Deduplicate by sample_id cleanly while preserving index order
    dedup = {r["sample_id"]: r for r in records}
    ordered = [dedup[s["sample_id"]] for s in specs if s["sample_id"] in dedup]
    return ordered


def _print_suite_summary(suite_key: str, blk_map: dict[str, Any]) -> None:
    print(f"\n================ {suite_key.upper()} ================")
    for src, blk in blk_map.items():
        print(
            f"\n--- {src} (n={blk['n_total']}, gt_conv={blk['n_gt_converged']}, "
            f"dirad={blk['n_diradical_switched']}, base_miss_gs={blk['n_baseline_missed_gs']}) ---"
        )
        for m, stats in blk["methods"].items():
            if m == "baseline_minao":
                cyc_s = f"{stats['mean_cycles']:.2f}" if stats["mean_cycles"] is not None else "N/A"
                print(
                    f"  {m:28s} (n={stats['n_eval']:2d}) | cyc={cyc_s} | "
                    f"conv={stats['conv_rate']*100:5.1f}% | gs={stats['gs_recovery_rate']*100:5.1f}%"
                )
            else:
                def _fmt(v):
                    return f"{v:5.1f}%" if v is not None else "  N/A "
                cyc_s = f"{stats['mean_cycles']:.2f}" if stats["mean_cycles"] is not None else " N/A "
                print(
                    f"  {m:28s} (n={stats['n_eval']:2d}) | cyc={cyc_s} | "
                    f"meanRIC={_fmt(stats['mean_ric_pct'])} gsOnly={_fmt(stats['gs_only_mean_ric_pct'])} "
                    f"medRIC={_fmt(stats['median_ric_pct'])} sumRIC={_fmt(stats['sum_ric_pct'])} | "
                    f"gs={stats['gs_recovery_rate']*100:5.1f}% | rescued={stats['non_aufbau_or_fail_rescued']}"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suites", type=str, default="pbe50,b3lyp15,wb97xd50")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--omp-threads", type=int, default=2)
    parser.add_argument("--openblas-threads", type=int, default=1)
    parser.add_argument("--basis", type=str, default="def2-SVP")
    parser.add_argument("--df-auxbasis", type=str, default="def2-universal-jkfit")
    parser.add_argument("--grid-level", type=int, default=3)
    parser.add_argument("--max-cycle", type=int, default=100)
    parser.add_argument("--max-stab-cycles", type=int, default=3)
    parser.add_argument("--stab-nroots", type=int, default=1)
    parser.add_argument("--stab-tol", type=float, default=1e-3)
    parser.add_argument("--stab-grid-level", type=int, default=1)
    parser.add_argument("--t1x-limit", type=int, default=20)
    parser.add_argument("--trip-limit", type=int, default=15)
    parser.add_argument("--rost-limit", type=int, default=15)
    parser.add_argument("--b3lyp-per-source", type=int, default=5)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="logs")
    args = parser.parse_args()

    valid_suites = {"pbe50", "b3lyp15", "wb97xd50"}
    requested_suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in requested_suites:
        if s not in valid_suites:
            raise ValueError(f"Unknown suite '{s}', expected subset of {sorted(valid_suites)}")

    _set_worker_threads(args.omp_threads, args.openblas_threads)
    from dft_scf_flow.io_datasets import load_rost61_3d, load_transition1x_test, load_trip50_ts

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t1x = load_transition1x_test(str(data_dir / "Transition1x_test.parquet"), limit=args.t1x_limit)
    trip = load_trip50_ts(str(data_dir / "TRIP50/data/trip50.extxyz"), limit=args.trip_limit)
    rost = load_rost61_3d(str(data_dir / "ROST61/rost61"), limit=args.rost_limit)
    all_samples = t1x + trip + rost

    summary_path = out_dir / "oracle_gate_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    else:
        summary = {}
    summary.setdefault("configs", {})

    suite_defs = {
        "pbe50": ("pbe_50", "PBE", all_samples, out_dir / "oracle_gate_pbe.jsonl"),
        "b3lyp15": (
            "b3lyp_15",
            "B3LYP",
            t1x[:args.b3lyp_per_source] + trip[:args.b3lyp_per_source] + rost[:args.b3lyp_per_source],
            out_dir / "oracle_gate_b3lyp.jsonl",
        ),
        "wb97xd50": ("wb97xd_50", "hyb_gga_xc_wb97x_d", all_samples, out_dir / "oracle_gate_wb97xd.jsonl"),
    }

    ran_keys: list[str] = []
    for cli_suite in requested_suites:
        summary_key, xc, suite_samples, jpath = suite_defs[cli_suite]
        recs = _run_suite(
            suite_samples,
            xc=xc,
            basis=args.basis,
            df_auxbasis=args.df_auxbasis,
            grid_level=args.grid_level,
            max_cycle=args.max_cycle,
            max_stab_cycles=args.max_stab_cycles,
            stab_nroots=args.stab_nroots,
            stab_tol=args.stab_tol,
            stab_grid_level=args.stab_grid_level if args.stab_grid_level >= 0 else None,
            workers=args.workers,
            omp_threads=args.omp_threads,
            openblas_threads=args.openblas_threads,
            jsonl_path=jpath,
            resume=args.resume,
        )
        summary[summary_key] = _aggregate_results(recs)
        summary["configs"][summary_key] = vars(args)
        summary["config"] = vars(args)
        ran_keys.append(summary_key)

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {summary_path}", flush=True)

    for k in ran_keys:
        _print_suite_summary(k, summary[k])


if __name__ == "__main__":
    main()
