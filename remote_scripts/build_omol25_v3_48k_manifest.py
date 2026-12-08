#!/usr/bin/env python
"""Sprint 2.1-2.3: Deterministic Zero-Leakage OMol25 4-Tier Sampler & Chunked Globus Batch Builder.

Partitions `4m_paths.txt` (3.99M Eagle paths) into strictly disjoint sets:
  1. Excluded Phase-0 Gate paths (optional --exclude-manifest)
  2. Sprint 2.2 OOD Large-Molecule Benchmark (`OMol25-Large-OOD`: 120 candidates -> 80 locked 45-120a)
  3. Sprint 2.3 OOD Reactivity Symmetry-Locking Audit (600 candidates -> 500 locked M_S=0 reactive TSs)
  4. Sprint 2.1 V3 4-Tier Training Pool chunked into rolling Globus batches (~2,500 mols / chunk
     so each chunk stays <= 12 GB on A100 local SSD, projects to ~100 MB compact jfit shards,
     and deletes raw density_mat.npz immediately after projection!).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

PAT_CM = re.compile(r"_(-?\d+)_(\d+)$")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build disjoint OMol25 V3 4-tier training & OOD Globus batches")
    ap.add_argument("--paths-file", required=True, help="Path to OMol25 4m_paths.txt")
    ap.add_argument("--out-dir", required=True, help="Output directory for manifests & Globus batch files")
    ap.add_argument("--remote-stage-root", default="/content/work1/omol25/chunks", help="Dest root on A100 GCP endpoint")
    ap.add_argument("--exclude-manifest", default="", help="Optional TSV/JSONL of already-used relative paths")
    ap.add_argument("--n-reactive-ms0", type=int, default=32000, help="Tier 1+2 pool (rmechdb+rgd_uks+ani1xbb M_S=0)")
    ap.add_argument("--n-radicals", type=int, default=14000, help="Tier 3 pool (S>=1/2 radicals/triplets)")
    ap.add_argument("--n-large-neutral", type=int, default=16000, help="Tier 4 pool (geom/spice/orbnet/pdb_300K)")
    ap.add_argument("--chunk-size", type=int, default=2500, help="Structures per rolling Globus batch")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded: set[str] = set()
    if args.exclude_manifest and Path(args.exclude_manifest).exists():
        for ln in Path(args.exclude_manifest).read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("{"):
                obj = json.loads(s)
                if "rel_path" in obj:
                    excluded.add(str(obj["rel_path"]))
            else:
                parts = s.split("\t")
                if len(parts) >= 3:
                    excluded.add(parts[2].strip())

    pools: dict[str, list[str]] = {
        "rmech_ms0": [],
        "rgd_ms0": [],
        "ani_ms0": [],
        "pmech_ms0": [],
        "rad_spos": [],
        "geom_0_1": [],
        "spice_0_1": [],
        "orbnet_0_1": [],
        "pdb_0_1": [],
        "ions_pm1": [],
    }

    with open(args.paths_file, "r", encoding="utf-8") as f:
        for ln in f:
            p = ln.strip()
            if not p or p in excluded:
                continue
            top = p.split("/")[0]
            m = PAT_CM.search(p)
            if not m:
                continue
            q, mult = int(m.group(1)), int(m.group(2))
            if abs(q) > 1:
                continue
            if top == "rmechdb" and q == 0 and mult == 1:
                pools["rmech_ms0"].append(p)
            elif top == "rgd_uks" and q == 0 and mult == 1:
                pools["rgd_ms0"].append(p)
            elif top == "ani1xbb" and q == 0 and mult == 1:
                pools["ani_ms0"].append(p)
            elif top == "pmechdb" and q == 0 and mult == 1:
                pools["pmech_ms0"].append(p)
            elif top in ("rmechdb", "rgd_uks", "pmechdb", "ani1xbb") and mult in (2, 3):
                pools["rad_spos"].append(p)
            elif top == "geom_orca6" and q == 0 and mult == 1:
                pools["geom_0_1"].append(p)
            elif top == "spice" and q == 0 and mult == 1:
                pools["spice_0_1"].append(p)
            elif top == "orbnet_denali" and q == 0 and mult == 1:
                pools["orbnet_0_1"].append(p)
            elif top == "pdb_fragments_300K" and q == 0 and mult == 1:
                pools["pdb_0_1"].append(p)
            elif top in ("spice", "pmechdb", "orbnet_denali") and abs(q) == 1 and mult == 1:
                pools["ions_pm1"].append(p)

    rng = random.Random(int(args.seed))
    for k in pools:
        rng.shuffle(pools[k])
        print(f"  pool {k:<14s}: {len(pools[k]):>8d}")

    def _pop(pool_name: str, n: int) -> list[str]:
        lst = pools[pool_name]
        take = lst[:n]
        pools[pool_name] = lst[n:]
        return take

    # 1. Strictly disjoint Sprint 2.2 OOD Large-OOD candidates (140 -> filter to locked 80: 40 closed + 20 rad + 20 MS=0)
    ood_large = (
        [("large_closed", p) for p in _pop("pdb_0_1", 30) + _pop("geom_0_1", 30) + _pop("spice_0_1", 15)]
        + [("large_rad", p) for p in _pop("rad_spos", 35)]
        + [("large_ms0_stretch", p) for p in _pop("rgd_ms0", 20) + _pop("rmech_ms0", 10)]
    )

    # 2. Strictly disjoint Sprint 2.3 500 OMol25-Reactivity OOD audit candidates (650 -> filter to 500 clean M_S=0)
    ood_audit = (
        [("audit_rgd", p) for p in _pop("rgd_ms0", 300)]
        + [("audit_pmech", p) for p in _pop("pmech_ms0", 150)]
        + [("audit_rmech", p) for p in _pop("rmech_ms0", 100)]
        + [("audit_ani", p) for p in _pop("ani_ms0", 100)]
    )

    # 3. Strictly disjoint Sprint 2.1 V3 4-tier training pool
    n_rmech = len(pools["rmech_ms0"])
    n_rem_ms0 = max(0, int(args.n_reactive_ms0) - n_rmech)
    n_rgd = int(0.80 * n_rem_ms0)
    n_ani = n_rem_ms0 - n_rgd
    train_tier12 = (
        [("t12_rmech", p) for p in _pop("rmech_ms0", n_rmech)]
        + [("t12_rgd", p) for p in _pop("rgd_ms0", n_rgd)]
        + [("t12_ani", p) for p in _pop("ani_ms0", n_ani)]
    )
    train_tier3 = [("t3_rad", p) for p in _pop("rad_spos", int(args.n_radicals))]
    n_l = int(args.n_large_neutral)
    train_tier4 = (
        [("t4_geom", p) for p in _pop("geom_0_1", int(0.35 * n_l))]
        + [("t4_spice", p) for p in _pop("spice_0_1", int(0.20 * n_l))]
        + [("t4_orbnet", p) for p in _pop("orbnet_0_1", int(0.15 * n_l))]
        + [("t4_pdb", p) for p in _pop("pdb_0_1", int(0.20 * n_l))]
        + [("t4_ions", p) for p in _pop("ions_pm1", int(0.10 * n_l))]
    )

    train_all = train_tier12 + train_tier3 + train_tier4
    rng.shuffle(train_all)

    # Sanity zero-overlap assertion
    s_large = {p for _, p in ood_large}
    s_audit = {p for _, p in ood_audit}
    s_train = {p for _, p in train_all}
    assert len(s_large & s_audit) == 0
    assert len(s_large & s_train) == 0
    assert len(s_audit & s_train) == 0

    def _write_batch(name: str, items: list[tuple[str, str]], dest_subdir: str) -> None:
        man_p = out_dir / f"{name}_manifest.tsv"
        bat_p = out_dir / f"{name}_globus_batch.txt"
        with man_p.open("w", encoding="utf-8") as fm, bat_p.open("w", encoding="utf-8") as fb:
            for idx, (tag, rel) in enumerate(items, 1):
                slug = rel.replace("/", "__")
                sid = f"{idx:05d}_{tag}__{slug}"
                fm.write(f"{sid}\t{tag}\t{rel}\n")
                fb.write(f"/{rel}/density_mat.npz {dest_subdir}/{sid}/density_mat.npz\n")
                fb.write(f"/{rel}/orca.tar.zst {dest_subdir}/{sid}/orca.tar.zst\n")

    root = str(args.remote_stage_root).rstrip("/")
    _write_batch("ood_large140", ood_large, f"{root}/ood_large140")
    _write_batch("ood_audit650", ood_audit, f"{root}/ood_audit650")

    csz = int(args.chunk_size)
    n_chunks = 0
    for c_i, i0 in enumerate(range(0, len(train_all), csz)):
        sub = train_all[i0 : i0 + csz]
        _write_batch(f"train_chunk_{c_i:02d}", sub, f"{root}/train_chunk_{c_i:02d}")
        n_chunks += 1

    summary = {
        "excluded": len(excluded),
        "ood_large140": len(ood_large),
        "ood_audit650": len(ood_audit),
        "train_total": len(train_all),
        "train_tier12": len(train_tier12),
        "train_tier3": len(train_tier3),
        "train_tier4": len(train_tier4),
        "n_train_chunks": n_chunks,
        "chunk_size": csz,
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ZERO_LEAKAGE_SPLIT_READY:", json.dumps(summary))


if __name__ == "__main__":
    main()
