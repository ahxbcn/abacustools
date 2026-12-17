"""Tests for the hiphive force-constant symmetrization of the phonon workflow."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from abacustools.commands.workflow.phonon import postprocess
from abacustools.data.phonon import initialize_phonopy, symmetrize_force_constants
from abacustools.io.stru import AbacusATOM, AbacusSTRU


def _require_hiphive() -> None:
    """Skip only the tests that need the optional hiphive package."""
    if importlib.util.find_spec("hiphive") is None:
        pytest.skip("the optional hiphive package is not installed")


def _graphene_structure() -> AbacusSTRU:
    """Return a primitive graphene cell in Angstrom."""
    a = 2.46
    c = 20.0
    cell = np.array(
        [
            [a, 0.0, 0.0],
            [a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0],
            [0.0, 0.0, c],
        ]
    )
    positions = np.array(
        [
            [0.0, 0.0, c / 2.0],
            [a / 2.0, a / (2.0 * np.sqrt(3.0)), c / 2.0],
        ]
    )
    return AbacusSTRU(
        cell=cell.tolist(),
        atoms=[
            AbacusATOM(label="C", element="C", coord=tuple(position))
            for position in positions
        ],
        metadata={"atom_type": "cartesian"},
    )


def _graphene_pair_force_constants(phonon) -> np.ndarray:
    """Build a symmetry-preserving graphene force-constant test model."""
    from ase.geometry import find_mic

    supercell = phonon.supercell
    positions = np.asarray(supercell.positions, dtype=float)
    cell = np.asarray(supercell.cell, dtype=float)
    count = len(supercell)
    distances = np.zeros((count, count), dtype=float)
    vectors = np.zeros((count, count, 3), dtype=float)
    for atom_i in range(count):
        for atom_j in range(count):
            if atom_i == atom_j:
                continue
            vector, _ = find_mic(
                positions[atom_j] - positions[atom_i], cell, pbc=True
            )
            distances[atom_i, atom_j] = np.linalg.norm(vector)
            vectors[atom_i, atom_j] = vector

    force_constants = np.zeros((count, count, 3, 3), dtype=float)
    out_of_plane = np.outer([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
    for shell, spring in ((1.42, 12.0), (2.46, 3.0), (2.84, 1.0)):
        for atom_i in range(count):
            for atom_j in range(atom_i + 1, count):
                if abs(distances[atom_i, atom_j] - shell) > 0.08:
                    continue
                direction = vectors[atom_i, atom_j] / distances[atom_i, atom_j]
                block = (
                    -spring * np.outer(direction, direction)
                    - 0.3 * spring * out_of_plane
                )
                force_constants[atom_i, atom_j] += block
                force_constants[atom_j, atom_i] += block.T
                force_constants[atom_i, atom_i] -= block
                force_constants[atom_j, atom_j] -= block.T
    return force_constants


def test_hiphive_symmetrization_restores_graphene_symmetry() -> None:
    """hiphive should project noisy graphene force constants onto P6/mmm."""
    _require_hiphive()
    structure = _graphene_structure()
    phonon = initialize_phonopy(structure, [3, 3, 1])
    reference = _graphene_pair_force_constants(phonon)
    rng = np.random.default_rng(11)
    noisy = reference + rng.normal(scale=0.15, size=reference.shape)

    phonopy_symmetrized = initialize_phonopy(structure, [3, 3, 1])
    phonopy_symmetrized.force_constants = noisy.copy()
    symmetrize_force_constants(phonopy_symmetrized, backend="phonopy")

    hiphive_symmetrized = initialize_phonopy(structure, [3, 3, 1])
    hiphive_symmetrized.force_constants = noisy.copy()
    report = symmetrize_force_constants(hiphive_symmetrized, backend="hiphive")

    phonopy_fc = np.asarray(phonopy_symmetrized.force_constants, dtype=float)
    hiphive_fc = np.asarray(hiphive_symmetrized.force_constants, dtype=float)

    assert report["backend"] == "hiphive"
    assert report["symprec"] == pytest.approx(1e-5)
    assert report["cutoff_angstrom"] == pytest.approx(2.876, abs=0.01)
    assert report["spacegroup"] == "P6/mmm (191)"
    assert report["n_parameters"] == 10
    assert report["acoustic_sum_rules"] is True
    assert np.max(np.abs(hiphive_fc.sum(axis=1))) < 1e-8
    assert np.max(np.abs(hiphive_fc - hiphive_fc.transpose(1, 0, 3, 2))) < 1e-8
    assert np.linalg.norm(hiphive_fc - reference) < np.linalg.norm(
        phonopy_fc - reference
    )

    gamma = hiphive_symmetrized.run_qpoints([[0.0, 0.0, 0.0]]).frequencies[0]
    assert np.max(np.abs(gamma[:3])) < 1e-4
    assert gamma[4] == pytest.approx(gamma[5], abs=1e-4)


def test_hiphive_symmetrizer_reports_missing_package(monkeypatch) -> None:
    """The optional dependency should fail with an actionable message."""
    structure = AbacusSTRU(
        cell=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        atoms=[AbacusATOM(label="H", element="H", coord=(0.0, 0.0, 0.0))],
        metadata={"atom_type": "cartesian"},
    )
    phonon = initialize_phonopy(structure, [1, 1, 1])
    phonon.force_constants = np.zeros((1, 1, 3, 3), dtype=float)
    monkeypatch.setitem(sys.modules, "hiphive", None)

    with pytest.raises(ImportError, match=r"abacustools\[hiphive\]"):
        symmetrize_force_constants(phonon, backend="hiphive")


def test_phonon_postprocess_uses_the_hiphive_backend(
    tmp_path: Path, monkeypatch
) -> None:
    """The CLI plumbing must pass the selected backend to the symmetrizer."""
    from test_workflow_phonon_postprocess import (
        _build_synthetic_phonon_job,
        _postprocess_args,
    )

    job = tmp_path / "job"
    _build_synthetic_phonon_job(job, cell=3.0, supercell=[2, 2, 2])
    calls = []

    def fake_symmetrize(phonon, *, backend, symprec, hiphive_cutoff):
        calls.append((backend, symprec, hiphive_cutoff))
        phonon.symmetrize_force_constants()
        return {
            "backend": backend,
            "symprec": symprec,
            "cutoff_angstrom": hiphive_cutoff,
            "spacegroup": "P6/mmm (191)",
            "n_parameters": 10,
            "acoustic_sum_rules": True,
        }

    monkeypatch.setattr(
        "abacustools.commands.workflow.phonon.symmetrize_force_constants",
        fake_symmetrize,
    )
    args = _postprocess_args(
        job,
        mesh=[2, 2, 2],
        symmetrize_backend="hiphive",
        hiphive_cutoff=1.25,
    )

    assert postprocess(args) == 0
    assert calls == [("hiphive", 1e-5, 1.25)]
    report = json.loads((job / "phonon_results.json").read_text(encoding="utf-8"))
    assert report["symmetrization"]["backend"] == "hiphive"
    assert report["symmetrization"]["spacegroup"] == "P6/mmm (191)"
