#!/usr/bin/env python
"""Generate `remote_ref/jfit_element_schema_v3.json` preserving all V2.5 element indices and adding B, Si, I.

Run on any machine with PySCF installed (Colab A100 or 4060Ti CPU).
Preserves exact key order of `jfit_element_schema.json` (0..18) and appends `B (Z=5)`, `Si (Z=14)`, `I (Z=53)`
so V3 supports all 11 main-group organic/bio elements + 3d metals without breaking legacy V2.5 checkpoints.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parents[1]
for _p in (WORKSPACE / "src", WORKSPACE / "remote_ref"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _build_elem_entry(sym: str, auxbasis: str = "def2-universal-jfit") -> dict[str, Any]:
    from pyscf import gto
    from pyscf.df import addons
    from dft_scf_flow.aux_projector import aux_int1e1c

    z_val = int(gto.charge(sym))
    kw: dict[str, Any] = {
        "atom": [(sym, (0.0, 0.0, 0.0))],
        "basis": "def2-SVP",
        "charge": 0,
        "spin": z_val % 2,
        "unit": "Angstrom",
        "verbose": 0,
    }
    if z_val > 36:
        kw["ecp"] = "def2-SVP"
    mol = gto.M(**kw)
    aux = addons.make_auxmol(mol, auxbasis=auxbasis)
    q_int = aux_int1e1c(aux)
    shells = []
    ao_ptr = 0
    for ib in range(aux.nbas):
        l = int(aux.bas_angular(ib))
        nctr = int(aux.bas_nctr(ib))
        dim = 2 * l + 1
        ao_end = ao_ptr + nctr * dim
        shells.append({"l": l, "nctr": nctr, "dim": dim, "ao_start": ao_ptr, "ao_end": ao_end})
        ao_ptr = ao_end
    assert ao_ptr == int(aux.nao)
    return {
        "Z": z_val,
        "naux": int(aux.nao),
        "shells": shells,
        "q_int": [float(x) for x in q_int.tolist()],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build V3 expanded jfit element schema (adds B, Si, I)")
    ap.add_argument("--base-schema", default=str(WORKSPACE / "remote_ref" / "jfit_element_schema.json"))
    ap.add_argument("--out-schema", default=str(WORKSPACE / "remote_ref" / "jfit_element_schema_v3.json"))
    ap.add_argument("--add-elements", default="B,Si,I")
    args = ap.parse_args()

    base = json.loads(Path(args.base_schema).read_text(encoding="utf-8"))
    auxbasis = str(base.get("auxbasis", "def2-universal-jfit"))
    elems = dict(base["elements"])
    for sym in [s.strip() for s in args.add_elements.split(",") if s.strip()]:
        if sym in elems:
            print(f"[schema_v3] {sym} already present (naux={elems[sym]['naux']})")
            continue
        entry = _build_elem_entry(sym, auxbasis=auxbasis)
        elems[sym] = entry
        print(f"[schema_v3] added {sym} (Z={entry['Z']}, naux={entry['naux']}, n_shells={len(entry['shells'])})")

    out_obj = dict(base)
    out_obj["elements"] = elems
    out_path = Path(args.out_schema)
    out_path.write_text(json.dumps(out_obj), encoding="utf-8")
    print(f"[schema_v3] wrote {out_path} ({len(elems)} elements total)")


if __name__ == "__main__":
    main()
