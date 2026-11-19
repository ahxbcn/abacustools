"""Tests for the ABACUS NPZ real-space matrix reader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from abacustools.data.matrix_npz import read_npz_matrix_blocks


def _write_archive(
    path: Path,
    blocks: dict[tuple[int, int, int, int, int], np.ndarray],
    *,
    atom_types: tuple[int, ...] = (0, 0),
    orbital_counts: tuple[int, ...] = (1,),
) -> None:
    """Write a synthetic ABACUS-style NPZ matrix archive."""

    payload: dict[str, np.ndarray] = {
        "lattice_vectors": np.asarray([10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]),
        "atom_info": np.asarray(
            [[atom_type, 1.0, 0.0, 0.0, 0.0] for atom_type in atom_types],
            dtype=float,
        ),
    }
    for atom_type, count in enumerate(orbital_counts):
        payload[f"orbital_info_{atom_type}"] = np.asarray([[1.0, 0.0, 0.0]] * count)
    for (iat1, iat2, rx, ry, rz), block in blocks.items():
        payload[f"mat_{iat1}_{iat2}_{rx}_{ry}_{rz}"] = np.asarray(block)
    np.savez(path, **payload)


def test_reads_gamma_block_and_expands_atom_pair_symmetry(tmp_path):
    path = tmp_path / "sr_nao.npz"
    _write_archive(
        path,
        {
            (0, 0, 0, 0, 0): [[1.0]],
            (0, 1, 0, 0, 0): [[0.5]],
            (1, 1, 0, 0, 0): [[2.0]],
        },
    )

    blocks = read_npz_matrix_blocks(path)

    assert sorted(blocks) == [(0, 0, 0)]
    np.testing.assert_allclose(blocks[(0, 0, 0)], [[1.0, 0.5], [0.5, 2.0]])


def test_expands_half_stored_lattice_vector_blocks(tmp_path):
    path = tmp_path / "hrs1_nao.npz"
    _write_archive(
        path,
        {
            (0, 0, 0, 0, 0): [[1.0]],
            (0, 1, 1, 0, 0): [[0.25 + 0.5j]],
        },
    )

    blocks = read_npz_matrix_blocks(path)

    assert sorted(blocks) == [(-1, 0, 0), (0, 0, 0), (1, 0, 0)]
    np.testing.assert_allclose(blocks[(1, 0, 0)], [[0.0, 0.25 + 0.5j], [0.0, 0.0]])
    np.testing.assert_allclose(blocks[(-1, 0, 0)], [[0.0, 0.0], [0.25 - 0.5j, 0.0]])


def test_handles_rectangular_blocks_between_different_orbital_counts(tmp_path):
    path = tmp_path / "hrs1_nao.npz"
    _write_archive(
        path,
        {
            (0, 0, 0, 0, 0): [[1.0]],
            (0, 1, 0, 0, 0): [[0.1, 0.2]],
            (1, 1, 0, 0, 0): [[2.0, 0.3], [0.3, 3.0]],
        },
        atom_types=(0, 1),
        orbital_counts=(1, 2),
    )

    blocks = read_npz_matrix_blocks(path)

    matrix = blocks[(0, 0, 0)]
    assert matrix.shape == (3, 3)
    np.testing.assert_allclose(matrix[0], [1.0, 0.1, 0.2])
    np.testing.assert_allclose(matrix[1:, 0], [0.1, 0.2])
    np.testing.assert_allclose(matrix[1:, 1:], [[2.0, 0.3], [0.3, 3.0]])


def test_keeps_the_stored_negative_lattice_block_of_a_diagonal_pair(tmp_path):
    """A diagonal atom pair stores both ``R`` and ``-R`` itself."""

    path = tmp_path / "hrs1_nao.npz"
    _write_archive(
        path,
        {
            (0, 0, 0, 0, 0): [[1.0]],
            (1, 1, 0, 0, 0): [[2.0]],
            (1, 1, 1, 0, 0): [[0.3 + 0.1j]],
            (1, 1, -1, 0, 0): [[0.3 - 0.1j]],
        },
    )

    blocks = read_npz_matrix_blocks(path)

    np.testing.assert_allclose(blocks[(1, 0, 0)], [[0.0, 0.0], [0.0, 0.3 + 0.1j]])
    np.testing.assert_allclose(blocks[(-1, 0, 0)], [[0.0, 0.0], [0.0, 0.3 - 0.1j]])


def test_fills_both_halves_of_an_atom_pair_from_its_two_lattice_blocks(tmp_path):
    """``R`` and ``-R`` blocks of one pair are Hermitian conjugates."""

    path = tmp_path / "hrs1_nao.npz"
    _write_archive(
        path,
        {
            (0, 0, 0, 0, 0): [[1.0]],
            (1, 1, 0, 0, 0): [[1.0]],
            (0, 1, 0, 0, 0): [[0.5]],
            (0, 1, 1, 0, 0): [[0.2 + 0.3j]],
            (0, 1, -1, 0, 0): [[0.4 - 0.1j]],
        },
    )

    blocks = read_npz_matrix_blocks(path)

    np.testing.assert_allclose(blocks[(0, 0, 0)], [[1.0, 0.5], [0.5, 1.0]])
    np.testing.assert_allclose(blocks[(1, 0, 0)], [[0.0, 0.2 + 0.3j], [0.4 + 0.1j, 0.0]])
    np.testing.assert_allclose(blocks[(-1, 0, 0)], blocks[(1, 0, 0)].conj().T)


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="NPZ matrix file not found"):
        read_npz_matrix_blocks(tmp_path / "sr_nao.npz")


def test_archive_without_matrix_arrays_raises_value_error(tmp_path):
    path = tmp_path / "sr_nao.npz"
    _write_archive(path, {})

    with pytest.raises(ValueError, match="mat_<iat1>_<iat2>"):
        read_npz_matrix_blocks(path)


def test_missing_orbital_metadata_raises_value_error(tmp_path):
    path = tmp_path / "sr_nao.npz"
    np.savez(
        path,
        atom_info=np.asarray([[0.0, 1.0, 0.0, 0.0, 0.0]]),
        **{"mat_0_0_0_0_0": np.asarray([[1.0]])},
    )

    with pytest.raises(ValueError, match="orbital_info_0"):
        read_npz_matrix_blocks(path)


def test_inconsistent_block_shape_raises_value_error(tmp_path):
    path = tmp_path / "sr_nao.npz"
    _write_archive(path, {(0, 1, 0, 0, 0): np.eye(2)})

    with pytest.raises(ValueError, match="has shape"):
        read_npz_matrix_blocks(path)


def test_non_finite_block_raises_value_error(tmp_path):
    path = tmp_path / "sr_nao.npz"
    _write_archive(path, {(0, 0, 0, 0, 0): [[np.nan]]})

    with pytest.raises(ValueError, match="non-finite"):
        read_npz_matrix_blocks(path)


def test_non_numeric_block_raises_value_error(tmp_path):
    path = tmp_path / "sr_nao.npz"
    _write_archive(path, {(0, 0, 0, 0, 0): [["not-a-number"]]})

    with pytest.raises(ValueError, match="numeric"):
        read_npz_matrix_blocks(path)


def test_broken_archive_raises_value_error(tmp_path):
    path = tmp_path / "sr_nao.npz"
    path.write_text("not a numpy archive", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot read"):
        read_npz_matrix_blocks(path)
