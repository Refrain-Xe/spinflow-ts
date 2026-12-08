"""Exact ORCA 6.0 <-> PySCF libcint AO density-matrix converter & OMol25 archive parser.

Handles:
  1. Upper-triangular density inflation (`orca.scfp` total density, optional `orca.scfr` spin density).
  2. Exact spherical-harmonic ordering and sign conventions between ORCA 6.0 and PySCF libcint:
     - ORCA (Manual Sec. 7.58.4.2): m = 0, +1, -1, +2, -2, +3, -3, +4, -4, ...
       with extra -1 sign factor on f(±3) and g(±3, ±4).
     - PySCF libcint: l=1 is [+1, -1, 0] = [px, py, pz]; l>=2 is [-l, ..., 0, ..., +l].
  3. Pure-Python streaming extraction of `orca.tar.zst` metadata (`orca.xyz`, `orca.inp`, `orca.out`)
     for OMol25 Phase-0 Oracle Gate and V3 4-tier quality filtering.
"""
from __future__ import annotations

import io
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

# V3 main-group + biological/organic reaction elements (11 elements: H, B, C, N, O, F, Si, P, S, Cl, Br)
V3_MAIN_GROUP_ELEMENTS = frozenset({"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br"})


def orca_to_pyscf_shell_perm_and_signs(l: int) -> tuple[list[int], list[float]]:
    """Return (perm, signs) mapping one ORCA 6.0 spherical shell of angular momentum l to PySCF libcint.

    Such that: v_pyscf[k] = signs[k] * v_orca[perm[k]].

    ORCA ordering for angular momentum l:
      idx 0 -> m = 0
      idx 2*m - 1 -> +m   (m = 1..l)
      idx 2*m     -> -m   (m = 1..l)
    ORCA extra sign flips relative to Condon-Shortley / PySCF real spherical harmonics:
      l = 3 (f): m = ±3 get -1
      l = 4 (g): m = ±3, ±4 get -1
      l = 5 (h): m = ±3, ±4 get -1 (m = ±5 are +1 in ORCA 6)
    PySCF libcint ordering:
      l = 0: [0]
      l = 1: [+1, -1, 0] = [px, py, pz]
      l >= 2: [-l, -(l-1), ..., -1, 0, +1, ..., +(l-1), +l]
    """
    l = int(l)
    if l < 0:
        raise ValueError(f"Angular momentum l must be >= 0, got {l}")
    if l == 0:
        return [0], [1.0]

    # Map magnetic quantum number m -> ORCA index within shell
    orca_idx_by_m: dict[int, int] = {0: 0}
    for m_abs in range(1, l + 1):
        orca_idx_by_m[+m_abs] = 2 * m_abs - 1
        orca_idx_by_m[-m_abs] = 2 * m_abs

    if l == 1:
        pyscf_ms = [1, -1, 0]
    else:
        pyscf_ms = list(range(-l, l + 1))

    perm: list[int] = []
    signs: list[float] = []
    for m in pyscf_ms:
        perm.append(orca_idx_by_m[m])
        sign = 1.0
        if l == 3 and abs(m) == 3:
            sign = -1.0
        elif l >= 4 and abs(m) in (3, 4):
            sign = -1.0
        signs.append(sign)
    return perm, signs


def build_orca_to_pyscf_ao_map_from_shells(shells: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Build global (ao_perm, ao_signs) from a sequence of (l, nctr) shells in atom order."""
    ao_perm: list[int] = []
    ao_signs: list[float] = []
    offset = 0
    for l, nctr in shells:
        dim = 2 * int(l) + 1
        sub_perm, sub_signs = orca_to_pyscf_shell_perm_and_signs(int(l))
        for _ in range(int(nctr)):
            ao_perm.extend(offset + p for p in sub_perm)
            ao_signs.extend(sub_signs)
            offset += dim
    return np.asarray(ao_perm, dtype=np.int64), np.asarray(ao_signs, dtype=np.float64)


def build_orca_to_pyscf_ao_map(mol: Any, orca_diffuse_tail: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build global (ao_perm, ao_signs) directly from a spherical PySCF gto.Mole.

    When `mol.basis` is a Rappoport-Furche diffuse-augmented def2 basis (e.g. `def2-TZVPD`,
    as used by ORCA 6.0 in OMol25), ORCA stores all base `def2-TZVP` shells first (ascending l)
    followed by the diffuse augmentation shells appended at the end of each atom (ascending l),
    whereas PySCF sorts all shells by ascending l. Setting `orca_diffuse_tail=True` (default
    auto-detected for `def2-*d` basis strings) reproduces ORCA's exact shell order.
    """
    if getattr(mol, "cart", False):
        raise ValueError("ORCA-to-PySCF spherical AO map requires cart=False")

    basis_str = str(getattr(mol, "basis", "") or "").strip()
    is_def2_diffuse = basis_str.lower() in ("def2-svpd", "def2-tzvpd", "def2-tzvppd", "def2-qzvpd", "def2-qzvppd")
    use_diff_tail = is_def2_diffuse if orca_diffuse_tail is None else bool(orca_diffuse_tail)

    if use_diff_tail and hasattr(mol, "bas_atom") and hasattr(mol, "bas_exp") and hasattr(mol, "atom_symbol"):
        from pyscf import gto

        base_basis = basis_str[:-1]  # e.g. def2-TZVPD -> def2-TZVP
        base_sig_cache: dict[str, list[tuple[int, int, float]]] = {}

        def _get_base_sigs(sym: str) -> list[tuple[int, int, float]]:
            if sym not in base_sig_cache:
                b = gto.basis.load(base_basis, sym)
                sigs: list[tuple[int, int, float]] = []
                for sh in b:
                    l_val = int(sh[0])
                    exps = [float(row[0]) for row in sh[1:]]
                    sigs.append((l_val, len(exps), round(exps[0], 6)))
                base_sig_cache[sym] = sigs
            return base_sig_cache[sym]

        sh_info: list[tuple[int, int, int, int, int]] = []
        off = 0
        for ib in range(int(mol.nbas)):
            l_val = int(mol.bas_angular(ib))
            nctr = int(mol.bas_nctr(ib))
            sh_info.append((ib, int(mol.bas_atom(ib)), l_val, nctr, off))
            off += nctr * (2 * l_val + 1)

        nao = int(mol.nao)
        perm = np.full(nao, -1, dtype=np.int64)
        signs = np.ones(nao, dtype=np.float64)
        orca_cursor = 0
        for a in range(int(mol.natm)):
            sym = str(mol.atom_symbol(a))
            rem_sigs = list(_get_base_sigs(sym))
            atom_shs = [x for x in sh_info if x[1] == a]
            core_shs = []
            diff_shs = []
            for entry in atom_shs:
                ib, _, l_val, _, _ = entry
                exps = mol.bas_exp(ib)
                sig = (l_val, len(exps), round(float(exps[0]), 6))
                match_idx = None
                for i_s, ts in enumerate(rem_sigs):
                    if ts[0] == sig[0] and ts[1] == sig[1] and abs(ts[2] - sig[2]) <= 1e-4 * max(1.0, abs(ts[2])):
                        match_idx = i_s
                        break
                if match_idx is not None:
                    rem_sigs.pop(match_idx)
                    core_shs.append(entry)
                else:
                    diff_shs.append(entry)
            for _, _, l_val, nctr, py_off in (core_shs + diff_shs):
                sub_perm, sub_signs = orca_to_pyscf_shell_perm_and_signs(l_val)
                m_len = 2 * l_val + 1
                for ic in range(nctr):
                    for m_py in range(m_len):
                        py_idx = py_off + ic * m_len + m_py
                        orca_idx = orca_cursor + ic * m_len + int(sub_perm[m_py])
                        perm[py_idx] = orca_idx
                        signs[py_idx] = float(sub_signs[m_py])
                    orca_cursor += m_len
        if orca_cursor != nao or bool(np.any(perm < 0)):
            raise ValueError(f"Diffuse-tail AO map incomplete: cursor={orca_cursor}, nao={nao}")
        return perm, signs

    shells = [(int(mol.bas_angular(ib)), int(mol.bas_nctr(ib))) for ib in range(int(mol.nbas))]
    perm, signs = build_orca_to_pyscf_ao_map_from_shells(shells)
    if len(perm) != int(mol.nao):
        raise ValueError(f"AO map length {len(perm)} != mol.nao {mol.nao}")
    return perm, signs


def inflate_upper_tri(vec: np.ndarray) -> np.ndarray:
    """Re-inflate OMol25 vectorized upper triangle (`orca.scfp`/`orca.scfr`) to symmetric (N, N) matrix."""
    v = np.asarray(vec, dtype=np.float64).ravel()
    disc = 8 * v.size + 1
    n_f = (np.sqrt(float(disc)) - 1.0) / 2.0
    n = int(round(n_f))
    if n * (n + 1) // 2 != v.size:
        raise ValueError(f"Vector length {v.size} is not a valid triangular number n*(n+1)/2")
    mat = np.zeros((n, n), dtype=np.float64)
    iu = np.triu_indices(n)
    mat[iu] = v
    mat = mat + mat.T - np.diag(np.diag(mat))
    return mat


def convert_orca_dm_to_pyscf(
    dm_orca: np.ndarray,
    ao_perm: np.ndarray,
    ao_signs: np.ndarray,
) -> np.ndarray:
    """Transform an ORCA AO density matrix into PySCF libcint AO convention: D_py = S_sign * D_orca[P, P]."""
    d = np.asarray(dm_orca, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError(f"Expected square 2D density matrix, got shape {d.shape}")
    if d.shape[0] != len(ao_perm):
        raise ValueError(f"Density matrix dim {d.shape[0]} != AO map length {len(ao_perm)}")
    d_perm = d[np.ix_(ao_perm, ao_perm)]
    d_py = (ao_signs[:, None] * ao_signs[None, :]) * d_perm
    return 0.5 * (d_py + d_py.T)


def load_omol25_density_npz(npz_path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load `density_mat.npz` from OMol25 and return (dm_tot_orca, dm_spin_orca_or_None)."""
    with np.load(npz_path, allow_pickle=False) as z:
        if "orca.scfp" not in z:
            raise KeyError(f"'orca.scfp' not found in {npz_path} (keys={list(z.files)})")
        dm_tot = inflate_upper_tri(z["orca.scfp"])
        dm_spin = inflate_upper_tri(z["orca.scfr"]) if "orca.scfr" in z else None
    return dm_tot, dm_spin


def _parse_xyz_text(text: str) -> tuple[list[str], np.ndarray]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError("Malformed XYZ text (< 3 lines)")
    nat = int(lines[0].split()[0])
    # Skip comment line (lines[1] may be empty in raw text; re-parse from raw lines safely)
    raw_lines = text.splitlines()
    nat = int(raw_lines[0].strip().split()[0])
    atom_lines = [ln.strip() for ln in raw_lines[2 : 2 + nat] if ln.strip()]
    if len(atom_lines) != nat:
        raise ValueError(f"Expected {nat} atoms in xyz, got {len(atom_lines)}")
    syms: list[str] = []
    coords = np.zeros((nat, 3), dtype=np.float64)
    for i, ln in enumerate(atom_lines):
        parts = ln.split()
        syms.append(parts[0])
        coords[i, 0] = float(parts[1])
        coords[i, 1] = float(parts[2])
        coords[i, 2] = float(parts[3])
    return syms, coords


def parse_orca_out_metadata(out_text: str, inp_text: str = "") -> dict[str, Any]:
    """Extract charge, multiplicity, UKS flag, final energy (Ha), SCF cycles, <S^2>, and HOMO-LUMO gap."""
    charge = 0
    mult = 1
    m_ch = re.search(r"\*\s*(?:xyzfile|xyz)\s+(-?\d+)\s+(\d+)", inp_text, flags=re.IGNORECASE)
    if m_ch:
        charge = int(m_ch.group(1))
        mult = int(m_ch.group(2))
    else:
        m_c2 = re.search(r"Total Charge\s+Charge\s+\.\.\.\.\s+(-?\d+)", out_text)
        m_m2 = re.search(r"Multiplicity\s+Mult\s+\.\.\.\.\s+(\d+)", out_text)
        if m_c2:
            charge = int(m_c2.group(1))
        if m_m2:
            mult = int(m_m2.group(1))

    is_uks = bool(
        re.search(r"Hartree-Fock type\s+HFTyp\s+\.\.\.\.\s+UHF", out_text)
        or re.search(r"\bUKS\b|\bUHF\b", inp_text, flags=re.IGNORECASE)
        or mult > 1
    )

    e_matches = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", out_text)
    energy_ha = float(e_matches[-1]) if e_matches else None

    cyc_matches = re.findall(r"SCF CONVERGED AFTER\s+(\d+)\s+CYCLES", out_text)
    scf_cycles = int(cyc_matches[-1]) if cyc_matches else None

    s2_ideal_m = re.findall(r"Ideal value\s+:\s+(-?\d+\.\d+)", out_text)
    s2_act_m = re.findall(r"Expectation value of <S\*\*2>\s+:\s+(-?\d+\.\d+)", out_text)
    spin = mult - 1
    s2_ideal = float(s2_ideal_m[-1]) if s2_ideal_m else float(0.25 * spin * (spin + 2))
    s2_actual = float(s2_act_m[-1]) if s2_act_m else (s2_ideal if not is_uks else 0.0)

    # Optional HOMO-LUMO gap from ORCA orbital table (in eV)
    gap_ev = None
    occ_es: list[float] = []
    virt_es: list[float] = []
    in_orb = False
    for ln in out_text.splitlines():
        if "ORBITAL ENERGIES" in ln:
            in_orb = True
            occ_es.clear()
            virt_es.clear()
            continue
        if in_orb:
            if ln.strip().startswith("---") or ln.strip() == "" or "NO   OCC" in ln or "SPIN UP" in ln or "SPIN DOWN" in ln:
                continue
            m_orb = re.match(r"^\s*\d+\s+([0-2]\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", ln)
            if m_orb:
                occ = float(m_orb.group(1))
                e_ev = float(m_orb.group(3))
                if occ > 0.5:
                    occ_es.append(e_ev)
                else:
                    virt_es.append(e_ev)
            elif occ_es or virt_es:
                in_orb = False
    if occ_es and virt_es:
        gap_ev = float(min(virt_es) - max(occ_es))

    return {
        "charge": charge,
        "multiplicity": mult,
        "spin": spin,
        "is_unrestricted": is_uks,
        "orca_energy_ha": energy_ha,
        "scf_cycles": scf_cycles,
        "s2_ideal": s2_ideal,
        "s2_actual": s2_actual,
        "s2_dev": float(s2_actual - s2_ideal),
        "homo_lumo_gap_ev": gap_ev,
    }


def _parse_orca_inp_xyz(inp_text: str) -> tuple[list[str], np.ndarray]:
    """Parse inline `*xyz <charge> <mult> ... *` coordinate block from ORCA input."""
    m = re.search(
        r"\*\s*xyz\s+(-?\d+)\s+(\d+)\s*\r?\n(.*?)\r?\n\s*\*",
        inp_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not m:
        raise ValueError("Inline *xyz block not found in orca.inp")
    syms: list[str] = []
    coords_list: list[list[float]] = []
    for ln in m.group(3).splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 4:
            continue
        syms.append(parts[0])
        coords_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not syms:
        raise ValueError("Empty *xyz block in orca.inp")
    return syms, np.asarray(coords_list, dtype=np.float64)


def parse_orca_tar_zst(tar_zst_path: str | Path) -> dict[str, Any]:
    """Read geometry and metadata from OMol25 `orca.tar.zst` in memory.

    Supports both separate `orca.xyz` and inline `*xyz <charge> <mult> ... *` inside `orca.inp`
    (the standard OMol25 Eagle format).
    """
    import zstandard as zstd

    raw = Path(tar_zst_path).read_bytes()
    dctx = zstd.ZstdDecompressor()
    with dctx.stream_reader(io.BytesIO(raw)) as reader:
        tar_bytes = reader.read()

    xyz_txt = inp_txt = out_txt = ""
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            bn = Path(member.name).name
            if bn == "orca.xyz":
                f = tf.extractfile(member)
                if f is not None:
                    xyz_txt = f.read().decode("utf-8", errors="replace")
            elif bn == "orca.inp":
                f = tf.extractfile(member)
                if f is not None:
                    inp_txt = f.read().decode("utf-8", errors="replace")
            elif bn == "orca.out":
                f = tf.extractfile(member)
                if f is not None:
                    out_txt = f.read().decode("utf-8", errors="replace")

    if xyz_txt:
        symbols, coords = _parse_xyz_text(xyz_txt)
    elif inp_txt:
        symbols, coords = _parse_orca_inp_xyz(inp_txt)
    else:
        raise FileNotFoundError(f"Neither orca.xyz nor orca.inp found inside {tar_zst_path}")

    meta = parse_orca_out_metadata(out_txt, inp_txt)
    meta["symbols"] = symbols
    meta["coords"] = coords
    meta["natoms"] = len(symbols)
    return meta


def filter_omol25_sample(
    meta: dict[str, Any],
    allowed_elements: frozenset[str] = V3_MAIN_GROUP_ELEMENTS,
    max_natoms: int = 120,
    max_scf_cycles: int = 120,
    max_s2_dev: float = 1.05,
    source_path: str = "",
) -> tuple[bool, str]:
    """Apply Carbon's V3 hard physical filters to an OMol25 sample.

    Rejects:
      - unsupported elements (outside V3 main-group schema)
      - Q <= -2 or |Q| > 1 (multivalent bare anions hit jfit RI diffuse floor)
      - pure water clusters / droplets / heavy solvated electrolytes
      - slow-converging metastable noise (scf_cycles > 120) or severe spin contamination (s2_dev > 1.05)
      - > max_natoms
    """
    src_l = source_path.lower()
    for banned in ("water_clusters/", "droplet/", "5a_elytes/", "ml_elytes/", "electrolytes_"):
        if banned in src_l:
            return False, f"banned_subset:{banned}"

    syms = list(meta.get("symbols", []))
    if not syms:
        return False, "empty_symbols"
    if len(syms) > int(max_natoms):
        return False, f"too_large:{len(syms)}"
    bad_els = sorted(set(syms) - set(allowed_elements))
    if bad_els:
        return False, f"unsupported_elements:{','.join(bad_els)}"
    if set(syms) <= {"H", "O"} and len(syms) >= 9:
        return False, "pure_water_cluster"

    chg = int(meta.get("charge", 0))
    if chg < -1 or chg > 1:
        return False, f"charge_out_of_range:{chg}"

    cyc = meta.get("scf_cycles")
    if cyc is not None and int(cyc) > int(max_scf_cycles):
        return False, f"slow_scf_metastable_risk:{cyc}"

    s2_dev = float(meta.get("s2_dev", 0.0))
    if s2_dev > float(max_s2_dev):
        return False, f"spin_contamination:{s2_dev:.3f}"

    return True, "ok"
