"""Phase 0 addendum: wB97X-D / def2-SVP large-system fallback batch.

7 systems that OOM'd at def2-TZVP hybrid on A100-40G (nao >= 1226), re-run at
gate caliber def2-SVP (nao roughly 40% of TZVP -> fits 40G with margin).
Uses run_gpu_large_gate's validated kernels via module import (no code change
to the original script); SAD cache is rebuilt on-the-fly from
init_guess_by_atom (cheap CPU) and persisted to sad_cache_svp.npz.
"""
import sys

sys.path.insert(0, "/content/work")
sys.path.insert(0, "/content/work/src")

import argparse
from pathlib import Path

import run_gpu_large_gate as G
from dft_scf_flow import ElementSADCache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/work/gpu_large_wb97xd_svp.jsonl")
    ap.add_argument("--basis", default="def2-SVP")
    ap.add_argument("--max-cycle", type=int, default=100)
    ap.add_argument("--warm-cache-only", action="store_true")
    args = ap.parse_args()

    sad = ElementSADCache(method="atom")
    rost = {s.sample_id: s for s in G.load_rost61_3d("/content/work/data/ROST61/rost61", limit=200)}
    specs = []
    for k in G.LARGE_ROST_IDS:
        s = rost[k]
        specs.append({
            "sample_id": s.sample_id,
            "source": s.source,
            "symbols": s.symbols,
            "coords": s.coords_ts,
            "charge": s.charge,
            "spin": s.spin,
        })
    specs += list(G.load_selected_mme55("/content/work").values())

    print("specs:", len(specs), [sp["sample_id"] for sp in specs], flush=True)
    for sp in specs:
        mol = G.to_mol(sp, args.basis)
        sad.get_dm_sad(mol)
        print("sad warm:", sp["sample_id"], "nat=", len(sp["symbols"]), flush=True)
    sad.save_npz("/content/work/sad_cache_svp.npz")
    print("sad cache saved:", "/content/work/sad_cache_svp.npz", flush=True)
    if args.warm_cache_only:
        return

    methods = [
        ("jfit_gga", "def2-universal-jfit", "pure_gga"),
        ("etb15_gga", "etb:1.5", "pure_gga"),
        ("atomick", "etb:1.5", "atomic_k_corr"),
    ]
    G.run_benchmark_list(
        specs,
        basis=args.basis,
        xc="hyb_gga_xc_wb97x_d",
        methods=methods,
        sad_cache=sad,
        out_path=Path(args.out),
        resume=True,
        max_cycle=args.max_cycle,
    )


main()
