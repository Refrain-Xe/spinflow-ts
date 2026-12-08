"""Phase 0 core primitives for spin-resolved auxiliary-basis DFT SCF acceleration."""

from .aux_projector import (
    aux_coeffs_to_dm0,
    aux_int1e1c,
    build_auxmol,
    dm_to_aux_coeffs,
    enforce_linear_conservation,
)
from .local_frame_wigner import (
    build_ao_rotation_matrix,
    build_hop_neighbors,
    compute_local_rotations,
    kabsch_global_rotation,
    kabsch_rmsd,
    lowdin_purify_dm,
    project_dual_endpoint_dm,
    reconstruct_rsh_dm0,
    rotate_dm,
    wigner_d_block,
)
from .sad_cache import ElementSADCache, get_dm_sad
from .stability import run_stabilized_scf
from .virtual_nodes import (
    DEFAULT_VIRTUAL_BASIS_STR,
    find_bond_pairs,
    midpoint_coords,
    reaction_union_active_pairs,
    single_geom_stretched_bond_pairs,
)

__all__ = [
    "ElementSADCache",
    "get_dm_sad",
    "DEFAULT_VIRTUAL_BASIS_STR",
    "find_bond_pairs",
    "reaction_union_active_pairs",
    "single_geom_stretched_bond_pairs",
    "midpoint_coords",
    "build_auxmol",
    "aux_int1e1c",
    "enforce_linear_conservation",
    "dm_to_aux_coeffs",
    "aux_coeffs_to_dm0",
    "run_stabilized_scf",
    "kabsch_global_rotation",
    "kabsch_rmsd",
    "build_hop_neighbors",
    "compute_local_rotations",
    "wigner_d_block",
    "build_ao_rotation_matrix",
    "rotate_dm",
    "lowdin_purify_dm",
    "project_dual_endpoint_dm",
    "reconstruct_rsh_dm0",
]
