"""SCF runner and wavefunction stability cleaner following RKS/UKS semantics."""

from __future__ import annotations

import time
import numpy as np
from pyscf import dft, gto


def _run_stability_check(
    mf,
    internal: bool,
    external: bool,
    nroots: int,
    tol: float,
    coarse_grids=None,
):
    """Run mf.stability on optional coarse grids while always restoring exact SCF grids."""
    orig_grids = mf.grids
    try:
        if coarse_grids is not None:
            mf.grids = coarse_grids
        return mf.stability(
            internal=internal,
            external=external,
            return_status=True,
            nroots=nroots,
            tol=tol,
        )
    finally:
        mf.grids = orig_grids


def run_stabilized_scf(
    mol: gto.Mole,
    xc: str = "hyb_gga_xc_wb97x_d",
    is_uks: bool | None = None,
    dm0: np.ndarray | None = None,
    check_rks_to_uks: bool = False,
    max_stab_cycles: int = 5,
    with_df: bool = True,
    df_auxbasis: str = "def2-universal-jfit",
    grid_level: int = 3,
    max_cycle: int = 150,
    conv_tol: float = 1e-8,
    scf_level_shift: float = 0.0,
    stab_nroots: int = 1,
    stab_tol: float = 1e-3,
    stab_grid_level: int | None = 1,
) -> dict:
    """Run converged DFT SCF and optionally stabilize internal/external instabilities.

    Semantics enforced:
      - RKS diradical check: rks.stability(internal=True, external=True, return_status=True)
      - UKS cleanup loop: uks.stability(internal=True, external=False, return_status=True)
        (external=True on UKS probes complex/GKS spinors and is NEVER used here.)
    """
    if is_uks is None:
        is_uks = mol.spin != 0

    t0 = time.perf_counter()
    mf = dft.UKS(mol, xc=xc) if is_uks else dft.RKS(mol, xc=xc)
    if with_df:
        mf = mf.density_fit(auxbasis=df_auxbasis)
    mf.grids.level = grid_level
    mf.max_cycle = max_cycle
    mf.conv_tol = conv_tol
    mf.level_shift = scf_level_shift
    mf.verbose = 0

    e_init = float(mf.kernel(dm0))
    init_cycles = int(mf.cycles)
    init_converged = bool(mf.converged)
    init_s2 = float(mf.spin_square()[0]) if is_uks else 0.0

    switched_to_uks = False
    stab_rotations = 0
    total_cycles = init_cycles
    stable_final = None

    needs_stab = mf.converged and (
        ((not is_uks) and check_rks_to_uks) or (is_uks and max_stab_cycles > 0)
    )
    coarse_grids = None
    if needs_stab and stab_grid_level is not None and stab_grid_level < grid_level:
        coarse_grids = dft.gen_grid.Grids(mol)
        coarse_grids.level = stab_grid_level
        coarse_grids.build()

    if not is_uks and check_rks_to_uks and init_converged:
        mo_i, mo_e, stable_i, stable_e = _run_stability_check(
            mf, internal=True, external=True, nroots=stab_nroots, tol=stab_tol, coarse_grids=coarse_grids
        )
        if not stable_e:
            uks = mf.to_uks()
            uks.grids.level = grid_level
            uks.max_cycle = max_cycle
            uks.conv_tol = conv_tol
            uks.level_shift = scf_level_shift
            uks.verbose = 0
            dm_rot = uks.make_rdm1(mo_e, (mf.mo_occ * 0.5, mf.mo_occ * 0.5))
            uks.kernel(dm_rot)
            total_cycles += int(uks.cycles)
            mf = uks
            is_uks = True
            switched_to_uks = True
            stab_rotations += 1
        elif not stable_i:
            mf.kernel(mf.make_rdm1(mo_i, mf.mo_occ))
            total_cycles += int(mf.cycles)
            stab_rotations += 1
            _, _, stable_i2, stable_e2 = _run_stability_check(
                mf, internal=True, external=True, nroots=stab_nroots, tol=stab_tol, coarse_grids=coarse_grids
            )
            stable_final = bool(stable_i2 and stable_e2)
        else:
            stable_final = True

    if is_uks and mf.converged and max_stab_cycles > 0:
        for _ in range(max_stab_cycles):
            mo_u, _, stable_u, _ = _run_stability_check(
                mf, internal=True, external=False, nroots=stab_nroots, tol=stab_tol, coarse_grids=coarse_grids
            )
            if stable_u:
                stable_final = True
                break
            mf.kernel(mf.make_rdm1(mo_u, mf.mo_occ))
            total_cycles += int(mf.cycles)
            stab_rotations += 1
            if not mf.converged:
                stable_final = False
                break
        if stable_final is None:
            _, _, stable_u, _ = _run_stability_check(
                mf, internal=True, external=False, nroots=stab_nroots, tol=stab_tol, coarse_grids=coarse_grids
            )
            stable_final = bool(stable_u)

    total_time = time.perf_counter() - t0
    dm_final = np.asarray(mf.make_rdm1(), dtype=np.float64)
    s2_final = float(mf.spin_square()[0]) if is_uks else 0.0

    return {
        "e_init": e_init,
        "init_cycles": init_cycles,
        "total_cycles": int(total_cycles),
        "init_converged": init_converged,
        "init_s2": init_s2,
        "e_final": float(mf.e_tot),
        "final_converged": bool(mf.converged),
        "s2_final": s2_final,
        "is_uks_final": bool(is_uks),
        "switched_to_uks": switched_to_uks,
        "stab_rotations": stab_rotations,
        "stable_final": stable_final,
        "dm_final": dm_final,
        "wall_s": total_time,
    }
