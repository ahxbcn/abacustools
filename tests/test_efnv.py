"""Tests for the anisotropic eFNV finite-size correction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from abacustools.data.efnv import (
    EWALD_TO_EV,
    _AnisotropicEwald,
    efnv_correction_energy,
    read_abacus_efnv_potential,
    site_potential_averages,
    wigner_seitz_radius,
)
from abacustools.data.grid import Potential


def test_anisotropic_ewald_matches_pydefect_reference() -> None:
    cell = np.array(
        [
            [5.0, 0.0, 0.0],
            [0.3, 4.7, 0.0],
            [0.1, 0.2, 6.2],
        ]
    )
    dielectric = np.diag([2.0, 3.0, 4.0])

    ewald = _AnisotropicEwald(cell, dielectric, accuracy=8.0)

    assert ewald.root_dielectric == pytest.approx(4.898979485566356)
    assert ewald.ewald_parameter == pytest.approx(0.3617987369022149)
    assert ewald.modified_ewald_parameter == pytest.approx(0.33683676155194003)
    assert ewald.difference_potential == pytest.approx(-0.015123123208053856)
    assert ewald.self_potential == pytest.approx(-0.00617389242099272)
    assert ewald.real_vector_numbers == (5, 6, 4)
    assert ewald.reciprocal_vector_numbers == (5, 5, 6)
    assert ewald.lattice_energy == pytest.approx(-0.00731069390723299)


def test_wigner_seitz_radius_of_a_cube() -> None:
    assert wigner_seitz_radius(np.eye(3) * 10.0) == pytest.approx(5.0)


def _convex_potential(
    cell: np.ndarray,
    positions: np.ndarray,
    data: np.ndarray,
    *,
    atomic_numbers: np.ndarray | None = None,
) -> Potential:
    count = len(positions)
    return Potential(
        data,
        cell,
        positions,
        np.full(count, 14, dtype=int) if atomic_numbers is None else atomic_numbers,
        np.zeros(count),
        np.zeros(3),
    )


def _write_cubes(
    tmp_path: Path, *, explicit_empty: bool = False
) -> tuple[Potential, Potential, np.ndarray]:
    cell = np.eye(3) * 5.4
    fractions = np.array(
        [
            [0.1, 0.1, 0.1],
            [0.6, 0.1, 0.1],
            [0.1, 0.6, 0.1],
            [0.1, 0.1, 0.6],
            [0.6, 0.6, 0.1],
            [0.6, 0.1, 0.6],
            [0.1, 0.6, 0.6],
            [0.6, 0.6, 0.6],
        ]
    )
    positions = fractions @ cell
    shape = (11, 11, 11)
    bulk = _convex_potential(cell, positions, np.zeros(shape))
    defect_types = np.full(8, 14, dtype=int)
    if explicit_empty:
        defect_types[-1] = 0
    defect = _convex_potential(
        cell,
        positions,
        np.full(shape, 0.2),
        atomic_numbers=defect_types,
    )
    bulk_path = tmp_path / "bulk.cube"
    defect_path = tmp_path / "defect.cube"
    bulk.save_cube(str(bulk_path))
    defect.save_cube(str(defect_path))
    return (
        Potential.from_cube(str(defect_path)),
        Potential.from_cube(str(bulk_path)),
        fractions[0],
    )


def test_site_potential_average_reads_physical_ev(tmp_path: Path) -> None:
    defect, _bulk, _vacancy = _write_cubes(tmp_path)

    averages, radius = site_potential_averages(defect, radius=0.5)

    assert radius == 0.5
    np.testing.assert_allclose(averages, 0.2, atol=1e-10)


def test_efnv_recognizes_the_abacus_empty_species_z_zero(tmp_path: Path) -> None:
    defect, bulk, vacancy = _write_cubes(tmp_path, explicit_empty=True)

    correction = efnv_correction_energy(
        defect,
        bulk,
        charge=1,
        dielectric=10.0,
        vacancy_fractional=vacancy,
        vacancy_atomic_number=14,
        defect_region_radius=2.6,
        site_radius=0.5,
    )

    assert correction.correction_energy_ev == pytest.approx(
        correction.point_charge_energy_ev + correction.alignment_energy_ev
    )
    assert all(site.atomic_number != 0 for site in correction.sites)


def test_abacus_efnv_reader_keeps_electron_potential_sign(tmp_path: Path) -> None:
    defect, _bulk, _vacancy = _write_cubes(tmp_path)
    cube = tmp_path / "signed.cube"
    defect.save_cube(str(cube))

    read = read_abacus_efnv_potential(cube)

    np.testing.assert_allclose(read.data, -0.2, atol=1e-10)
    np.testing.assert_allclose(Potential.from_cube(str(cube)).data, 0.2, atol=1e-10)


def test_efnv_correction_uses_pc_and_alignment_terms(tmp_path: Path) -> None:
    defect, bulk, vacancy = _write_cubes(tmp_path)
    dielectric = np.diag([10.0, 11.0, 12.0])

    correction = efnv_correction_energy(
        defect,
        bulk,
        charge=1,
        dielectric=dielectric,
        vacancy_fractional=vacancy,
        vacancy_atomic_number=14,
        defect_region_radius=2.6,
        site_radius=0.5,
    )

    ewald = _AnisotropicEwald(defect.cell, dielectric, accuracy=15.0)
    expected_pc = -ewald.lattice_energy * EWALD_TO_EV
    assert correction.point_charge_energy_ev == pytest.approx(expected_pc)
    assert correction.correction_energy_ev == pytest.approx(
        correction.point_charge_energy_ev + correction.alignment_energy_ev
    )
    assert len(correction.sampled_sites) > 1
    assert correction.standard_error_ev >= 0.0


def test_efnv_excluded_indices_and_impossible_radius(tmp_path: Path) -> None:
    defect, bulk, vacancy = _write_cubes(tmp_path)

    correction = efnv_correction_energy(
        defect,
        bulk,
        charge=1,
        dielectric=10.0,
        vacancy_fractional=vacancy,
        vacancy_atomic_number=14,
        defect_region_radius=2.6,
        excluded_indices=[1, 2, 3],
        site_radius=0.5,
    )

    assert not ({1, 2, 3} & {site.defect_index for site in correction.sites})
    with pytest.raises(ValueError, match="no atomic sites lie outside"):
        efnv_correction_energy(
            defect,
            bulk,
            charge=1,
            dielectric=10.0,
            vacancy_fractional=vacancy,
            vacancy_atomic_number=14,
            defect_region_radius=20.0,
            site_radius=0.5,
        )
