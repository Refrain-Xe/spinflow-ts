#!/usr/bin/env python3
"""Unit tests for NCS Route A rebuttal preparation scripts (zero-leakage filter, xTB parser, baselines)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
for p in (WORKSPACE / "scripts", WORKSPACE / "remote_scripts", WORKSPACE / "remote_ref"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from audit_zero_leakage_v2 import compute_auroc, compute_pr_auc, extract_rxn_keys  # noqa: E402
from bench_xtb_fod_baselines import parse_xtb_fod_output  # noqa: E402
from eval_cheap_baselines_and_stats import featurize_geom, mcnemar_exact  # noqa: E402
from train_jfit_equivariant import filter_samples_by_rxn_ids  # noqa: E402


def test_extract_rxn_keys_and_filter_samples(tmp_path: Path) -> None:
    k_rgd = extract_rxn_keys("OMol25_00002_t12_rgd__rgd_uks__MR_16292_0_9_0_1")
    assert k_rgd == {"subset": "rgd_uks", "exact": "MR_16292_0", "parent": "MR_16292"}

    k_om = extract_rxn_keys("00011_audit_pmech__pmechdb__rxn55_step12_0_1")
    assert k_om["subset"] == "pmechdb"
    assert k_om["exact"] == "pmechdb::rxn55_step12"
    assert k_om["parent"] == "pmechdb::rxn55"

    excl_path = tmp_path / "excl.json"
    excl_path.write_text(
        json.dumps(
            {
                "rgd1_500_exact_rxns": ["MR_100_0"],
                "rgd1_500_parent_mrs": ["MR_200"],
                "omol25_627_exact_rxns": ["pmechdb::rxn55_step12"],
                "omol25_large_exact_rxns": [],
            }
        ),
        encoding="utf-8",
    )
    samples = [
        {"sample_id": "OMol25_1__rgd_uks__MR_100_0_4_0_1"},
        {"sample_id": "OMol25_2__rgd_uks__MR_200_2_8_0_1"},
        {"sample_id": "OMol25_3__pmechdb__rxn55_step12_0_1"},
        {"sample_id": "OMol25_4__rgd_uks__MR_999_0_3_0_1"},
        {"sample_id": "T1x_sid98_TS"},
    ]
    kept, removed = filter_samples_by_rxn_ids(samples, excl_path)
    assert removed == 3
    assert [s["sample_id"] for s in kept] == [
        "OMol25_4__rgd_uks__MR_999_0_3_0_1",
        "T1x_sid98_TS",
    ]


def test_parse_xtb_fod_output() -> None:
    sample_stdout = """
          :: HOMO-LUMO gap              2.145000000000 eV    ::
NFOD :     0.4218
          | TOTAL ENERGY              -18.123456789012 Eh   |
          | HOMO-LUMO GAP              2.145000000000 eV   |
normal termination of xtb
"""
    fod_txt = "1 C 0.120\n2 C 0.251\n3 H 0.050\n"
    parsed = parse_xtb_fod_output(sample_stdout, fod_txt)
    assert parsed["converged"] is True
    assert abs(parsed["nfod"] - 0.4218) < 1e-6
    assert abs(parsed["hl_gap_ev"] - 2.145) < 1e-6
    assert abs(parsed["max_atom_fod"] - 0.251) < 1e-6


def test_featurize_and_stats_helpers() -> None:
    f = featurize_geom(["C", "H", "H"], np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-0.5, 1.0, 0.0]]))
    assert f.shape == (41,)
    assert np.all(np.isfinite(f))
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert compute_pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    mc = mcnemar_exact([True, True, False, True], [False, False, False, True])
    assert mc["a_only"] == 2 and mc["b_only"] == 0
