"""Per-element free-atom SAD density block cache in AO space."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import scipy.linalg
from pyscf import gto, scf
from pyscf.data.elements import NUC


class ElementSADCache:
    """Caches single-atom occupancy-averaged spherical HF (SAD) blocks keyed by (symbol, basis)."""

    def __init__(self, method: str = "atom") -> None:
        if method not in ("atom", "minao"):
            raise ValueError(f"Unsupported SAD cache method: {method}")
        self.method = method
        self._blocks: dict[tuple[str, str], np.ndarray] = {}
        self._jfit_atom_coeffs: dict[tuple[str, str, str], np.ndarray] = {}

    def get_atom_jfit_coeffs(
        self,
        symbol: str,
        basis: str,
        auxbasis: str = "def2-universal-jfit",
    ) -> np.ndarray:
        """Exact single-atom spherical SAD density projected onto auxbasis (cached once per element/basis)."""
        key = (symbol, str(basis), str(auxbasis))
        if key not in self._jfit_atom_coeffs:
            from pyscf.df import addons, incore

            z = int(NUC[symbol])
            spin = z % 2
            kw = dict(
                atom=[[symbol, [0.0, 0.0, 0.0]]],
                basis=basis,
                spin=spin,
                unit="Angstrom",
                verbose=0,
            )
            if isinstance(basis, str) and basis.lower().startswith("def2") and z > 36:
                kw["ecp"] = basis
            atom_mol = gto.M(**kw)
            atom_aux = addons.make_auxmol(atom_mol, auxbasis=auxbasis)
            dm_atom = self.get_atom_block(symbol, basis)
            eri3c = incore.aux_e2(atom_mol, atom_aux, intor="int3c2e")
            rhs = np.einsum("ij,ijp->p", dm_atom, eri3c)
            j2c = atom_aux.intor("int2c2e")
            j2c[np.diag_indices(j2c.shape[0])] += 1e-10
            c_atom = scipy.linalg.solve(j2c, rhs, assume_a="pos")
            self._jfit_atom_coeffs[key] = np.asarray(c_atom, dtype=np.float64)
        return self._jfit_atom_coeffs[key]

    def get_sad_basis_shift(
        self,
        mol: gto.Mole,
        src_basis: str,
        tgt_basis: str,
        auxbasis: str = "def2-universal-jfit",
    ) -> np.ndarray:
        """Zero-cost per-atom shift delta_c = c_SAD(src_basis) - c_SAD(tgt_basis) for cross-basis reconstruction.

        When c_tot was trained/projected relative to SAD(src_basis) (e.g. OMol25 def2-TZVPD)
        and reconstructed in tgt_basis (e.g. def2-SVP) with +dm_sad(tgt_basis), adding this
        exact per-atom radial vector eliminates cross-basis atomic core/valence SAD mismatch.
        """
        if str(src_basis).lower() == str(tgt_basis).lower():
            return np.zeros(0, dtype=np.float64)
        parts = []
        for idx in range(mol.natm):
            sym = mol.atom_pure_symbol(idx)
            c_src = self.get_atom_jfit_coeffs(sym, src_basis, auxbasis=auxbasis)
            c_tgt = self.get_atom_jfit_coeffs(sym, tgt_basis, auxbasis=auxbasis)
            parts.append(c_src - c_tgt)
        return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float64)

    def get_atom_block(self, symbol: str, basis: str | dict | list) -> np.ndarray:
        """Compute or retrieve the spherical atomic density block."""
        key = (symbol, str(basis))
        if key not in self._blocks:
            z = int(NUC[symbol])
            spin = z % 2
            kw = dict(
                atom=[[symbol, [0.0, 0.0, 0.0]]],
                basis=basis,
                spin=spin,
                unit="Angstrom",
                verbose=0,
            )
            if isinstance(basis, str) and basis.lower().startswith("def2") and z > 36:
                kw["ecp"] = basis
            atom_mol = gto.M(**kw)
            if self.method == "atom":
                dm = scf.hf.init_guess_by_atom(atom_mol)
            else:
                dm = scf.hf.init_guess_by_minao(atom_mol)
            self._blocks[key] = np.asarray(dm, dtype=np.float64)
        return self._blocks[key]

    def get_dm_sad(self, mol: gto.Mole) -> np.ndarray:
        """Assemble block-diagonal spin-summed SAD density matrix for mol."""
        blocks = []
        for idx in range(mol.natm):
            sym = mol.atom_pure_symbol(idx)
            if isinstance(mol.basis, dict):
                raw_sym = mol.atom_symbol(idx)
                atom_basis = mol.basis.get(raw_sym, mol.basis.get(sym, mol.basis))
                if isinstance(atom_basis, list):
                    atom_basis = {sym: atom_basis}
            else:
                atom_basis = mol.basis
            blocks.append(self.get_atom_block(sym, atom_basis))
        if not blocks:
            return np.zeros((0, 0), dtype=np.float64)
        return scipy.linalg.block_diag(*blocks)

    def save_npz(self, path: str | Path) -> None:
        """Persist cached element blocks for zero-CPU reuse (e.g. on Colab)."""
        payload = {f"{sym}||{bkey}": arr for (sym, bkey), arr in self._blocks.items()}
        np.savez(Path(path), **payload)

    def load_npz(self, path: str | Path) -> None:
        """Load cached element blocks from disk."""
        with np.load(Path(path), allow_pickle=False) as data:
            for k in data.files:
                sym, bkey = k.split("||", 1)
                self._blocks[(sym, bkey)] = np.asarray(data[k], dtype=np.float64)


_DEFAULT_CACHE = ElementSADCache(method="atom")


def get_dm_sad(mol: gto.Mole, cache: ElementSADCache | None = None) -> np.ndarray:
    """Return spin-summed AO-space SAD density matrix using an element cache."""
    active_cache = _DEFAULT_CACHE if cache is None else cache
    return active_cache.get_dm_sad(mol)
