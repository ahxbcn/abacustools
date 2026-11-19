"""Read the NPZ real-space matrices written by ABACUS develop builds.

ABACUS can write the Hamiltonian ``H(R)``, the overlap ``S(R)`` and the
density matrix ``DM(R)`` as ``.npz`` archives (``out_hr_npz``,
``out_hsr 3``/``out_hsr_npz`` and ``out_dm_npz``).  The archive stores the
lattice, the atom and orbital metadata and one dense block per stored atom
pair and Bravais lattice vector::

    mat_<iat1>_<iat2>_<Rx>_<Ry>_<Rz>

Only atom pairs with ``iat1 <= iat2`` are written.  This module assembles the
half-stored blocks back into the square ``nlocal x nlocal`` matrix of every
lattice vector, using the ABACUS symmetry
``M(R)[mu, nu] = conj(M(-R)[nu, mu])`` to fill the ``iat1 > iat2`` half of a
lattice vector from the ``-R`` block of the same pair.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np

_MATRIX_KEY = re.compile(r"^mat_(-?\d+)_(-?\d+)_(-?\d+)_(-?\d+)_(-?\d+)$")


def read_npz_matrix_blocks(
    matrix_file: str | Path,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Read every ``R`` block of an ABACUS NPZ matrix archive.

    The ``mat_<iat1>_<iat2>_<Rx>_<Ry>_<Rz>`` arrays store only the
    ``iat1 <= iat2`` half of each atom pair, but every ``R`` of that pair is
    written.  The ``iat1 > iat2`` half of a lattice vector therefore comes from
    the ``-R`` block of the same pair through
    ``M(R)[mu, nu] = conj(M(-R)[nu, mu])``, which reproduces the layout of the
    text CSR files read by :func:`abacustools.data.mayer.read_csr_matrix_blocks`.

    Args:
        matrix_file: Path to the ``.npz`` archive.

    Returns:
        Mapping from ``(Rx, Ry, Rz)`` to the dense matrix of that block.  The
        matrices are complex; the NPZ values are stored in Ry for ``H(R)`` and
        are dimensionless for ``S(R)`` and ``DM(R)``.

    Raises:
        FileNotFoundError: If the archive does not exist.
        ValueError: If the archive cannot be decoded, omits the atom/orbital
            metadata, or holds a block with an inconsistent shape or a
            non-finite value.
    """

    path = Path(matrix_file)
    if not path.is_file():
        raise FileNotFoundError(f"NPZ matrix file not found: {path}")

    try:
        data = np.load(path, allow_pickle=False)
    except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{path}: cannot read an ABACUS NPZ matrix archive") from exc

    with data:
        atom_info = _array(data, "atom_info", path)
        if atom_info.ndim != 2 or atom_info.shape[0] == 0 or atom_info.shape[1] < 5:
            raise ValueError(
                f"{path}: expected atom_info with shape (nat, 5), found {atom_info.shape}"
            )

        sizes: list[int] = []
        offsets: list[int] = []
        for iat in range(atom_info.shape[0]):
            atom_type = int(round(float(atom_info[iat, 0])))
            orbital = _array(data, f"orbital_info_{atom_type}", path)
            if orbital.ndim != 2 or orbital.shape[1] < 3 or orbital.shape[0] == 0:
                raise ValueError(
                    f"{path}: expected orbital_info_{atom_type} with shape "
                    f"(nw, 3), found {orbital.shape}"
                )
            offsets.append(sum(sizes))
            sizes.append(orbital.shape[0])

        nlocal = sum(sizes)
        entries: list[tuple[int, int, int, int, int, np.ndarray]] = []
        for key in data.files:
            match = _MATRIX_KEY.match(key)
            if match is None:
                continue
            iat1, iat2, rx, ry, rz = (int(group) for group in match.groups())
            if not 0 <= iat1 < len(sizes) or not 0 <= iat2 < len(sizes):
                raise ValueError(f"{path}: {key} refers to an atom outside 0..{len(sizes) - 1}")
            block = np.asarray(data[key])
            if block.ndim != 2:
                raise ValueError(
                    f"{path}: {key} must be a two-dimensional matrix, found shape {block.shape}"
                )
            if not np.issubdtype(block.dtype, np.number):
                raise ValueError(f"{path}: {key} is not a numeric matrix")
            expected = (sizes[iat1], sizes[iat2])
            if block.shape != expected:
                raise ValueError(f"{path}: {key} has shape {block.shape}, expected {expected}")
            block = block.astype(np.complex128)
            if not np.all(np.isfinite(block)):
                raise ValueError(f"{path}: {key} contains non-finite values")
            entries.append((iat1, iat2, rx, ry, rz, block))

        if not entries:
            raise ValueError(
                f"{path}: no NPZ arrays named 'mat_<iat1>_<iat2>_<Rx>_<Ry>_<Rz>' found"
            )

        blocks: dict[tuple[int, int, int], np.ndarray] = {}
        stored: set[tuple[int, int, int, int, int]] = set()
        for iat1, iat2, rx, ry, rz, block in entries:
            matrix = blocks.setdefault(
                (rx, ry, rz), np.zeros((nlocal, nlocal), dtype=np.complex128)
            )
            rows = slice(offsets[iat1], offsets[iat1] + sizes[iat1])
            columns = slice(offsets[iat2], offsets[iat2] + sizes[iat2])
            matrix[rows, columns] = block
            stored.add((rx, ry, rz, iat1, iat2))

        for iat1, iat2, rx, ry, rz, block in entries:
            if iat1 == iat2 and (-rx, -ry, -rz, iat1, iat2) in stored:
                # A diagonal pair usually stores both R and -R itself; do not
                # overwrite that block with a reconstructed conjugate.
                continue
            opposite = blocks.setdefault(
                (-rx, -ry, -rz), np.zeros((nlocal, nlocal), dtype=np.complex128)
            )
            rows = slice(offsets[iat1], offsets[iat1] + sizes[iat1])
            columns = slice(offsets[iat2], offsets[iat2] + sizes[iat2])
            opposite[columns, rows] = block.conj().T

        return blocks


def _array(data: "np.lib.npyio.NpzFile", name: str, path: Path) -> np.ndarray:
    """Return one named array of an open NPZ archive."""

    if name not in data:
        raise ValueError(
            f"{path}: missing NPZ array {name}; expected ABACUS metadata "
            "atom_info and orbital_info_<type>"
        )
    return np.asarray(data[name])
