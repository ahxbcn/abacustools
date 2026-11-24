"""Extended FNV (Kumagai-Oba) finite-size charge corrections.

The implementation follows the anisotropic Ewald formulation used by
``pydefect`` and ``doped``. Lattice vectors and Cartesian coordinates are in
Angstrom, energies are in eV, charges are in units of the elementary charge,
and the dielectric tensor is dimensionless.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from abacustools.data.grid import Potential


#: Convert the Ewald potential of an ``e / Angstrom`` point charge to eV.
EWALD_TO_EV = 180.95128169876497

#: Default accuracy parameter of the real- and reciprocal-space Ewald sums.
EWALD_ACCURACY = 15.0

_ERFC = np.vectorize(math.erfc, otypes=[float])


def _cell_array(cell: Any) -> np.ndarray:
    """Return a finite, nonsingular ``(3, 3)`` cell array."""
    value = np.asarray(cell, dtype=float)
    if value.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3), got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError("cell holds non-finite values")
    if abs(float(np.linalg.det(value))) < 1e-12:
        raise ValueError("cell must be nonsingular")
    return value


def _dielectric_array(value: Any) -> np.ndarray:
    """Return a finite symmetric positive-definite dielectric tensor."""
    tensor = np.asarray(value, dtype=float)
    if tensor.ndim == 0 or tensor.shape == (1,):
        tensor = np.eye(3) * float(tensor.reshape(()))
    elif tensor.shape == (3,):
        tensor = np.diag(tensor)
    elif tensor.shape == (9,):
        tensor = tensor.reshape(3, 3)
    elif tensor.shape == (3, 3):
        tensor = tensor.copy()
    else:
        raise ValueError(
            "the dielectric tensor must be a scalar, three diagonal values, "
            f"a flat nine-value matrix or a 3x3 matrix, got shape {tensor.shape}"
        )
    if not np.all(np.isfinite(tensor)):
        raise ValueError("the dielectric tensor holds non-finite values")
    if not np.allclose(tensor, tensor.T, rtol=1e-8, atol=1e-10):
        raise ValueError("the dielectric tensor must be symmetric")
    if np.any(np.linalg.eigvalsh(tensor) <= 0.0):
        raise ValueError("the dielectric tensor must be positive definite")
    return tensor


def read_abacus_efnv_potential(path: str | Path) -> Potential:
    """Read an ABACUS electrostatic-potential cube in the eFNV convention.

    ``Potential.from_cube`` deliberately changes the sign to expose the
    positive electrostatic potential used by surface workflows. The eFNV
    energy expression uses electron potential energy, matching the convention
    of VASP ``LOCPOT`` and the core potentials consumed by ``doped``. ABACUS's
    ``out_pot 2`` field is therefore converted from Ry to eV without the extra
    sign change.
    """
    from abacustools.core.constant import BOHR_TO_ANG, RY_TO_EV
    from abacustools.data.grid import Grid

    cube = Grid.from_cube(str(path), RY_TO_EV, BOHR_TO_ANG)
    return Potential(
        cube.data,
        cube.cell,
        cube.atom_positions,
        cube.atom_types,
        cube.atom_charges,
        cube.origin,
    )


def dielectric_tensor(value: Any) -> np.ndarray:
    """Normalize a scalar, diagonal or matrix dielectric value to 3x3."""
    return _dielectric_array(value)


def dielectric_tensor_from_results(path: str | Path) -> np.ndarray:
    """Read the dielectric tensor written by ``workflow dielectric``."""
    result_path = Path(path)
    if not result_path.is_file():
        raise FileNotFoundError(f"could not find the dielectric results: {result_path}")
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid dielectric results file: {result_path}") from error
    tensor = payload.get("tensor") if isinstance(payload, dict) else None
    if tensor is None:
        raise ValueError(f"the dielectric results hold no dielectric tensor: {result_path}")
    try:
        return _dielectric_array(tensor)
    except ValueError as error:
        raise ValueError(f"invalid dielectric tensor in {result_path}: {error}") from error


def wigner_seitz_radius(cell: Any) -> float:
    """Return the radius of the largest sphere fitting inside a cell."""
    lattice = _cell_array(cell)
    distances = np.empty(3, dtype=float)
    for index in range(3):
        normal = np.cross(lattice[index - 2], lattice[index - 1])
        distances[index] = abs(float(np.dot(normal, lattice[index]))) / np.linalg.norm(normal)
    return float(np.max(distances) / 2.0)


def _fractional_positions(potential: Potential) -> np.ndarray:
    """Return the cube atom positions in fractional coordinates."""
    if potential.atom_positions is None:
        raise ValueError("the potential cube does not contain atomic positions")
    positions = np.asarray(potential.atom_positions, dtype=float)
    origin = np.asarray(potential.origin, dtype=float)
    inverse_cell = np.linalg.inv(np.asarray(potential.cell, dtype=float))
    return (positions - origin) @ inverse_cell


def _periodic_distance_matrix(
    cell: Any,
    fractions_a: np.ndarray,
    fractions_b: np.ndarray,
) -> np.ndarray:
    """Return minimum-image Cartesian distances between two sets of sites."""
    lattice = _cell_array(cell)
    a = np.asarray(fractions_a, dtype=float)
    b = np.asarray(fractions_b, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or b.ndim != 2 or b.shape[1] != 3:
        raise ValueError("fractional coordinates must have shape (n, 3)")
    delta = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    delta -= np.rint(delta)
    return np.linalg.norm(delta @ lattice, axis=2)


def _minimum_interatomic_distance(potential: Potential) -> float:
    """Return the shortest periodic atom-atom distance in a cube."""
    fractions = _fractional_positions(potential)
    if len(fractions) < 2:
        return 2.0 * wigner_seitz_radius(potential.cell)
    distances = _periodic_distance_matrix(potential.cell, fractions, fractions)
    nonzero = distances[distances > 1e-8]
    if nonzero.size == 0:
        return 2.0 * wigner_seitz_radius(potential.cell)
    return float(np.min(nonzero))


def suggested_site_radius(potential: Potential) -> float:
    """Suggest a spherical averaging radius for cube site potentials."""
    lattice = _cell_array(potential.cell)
    data = np.asarray(potential.data)
    if data.ndim != 3:
        raise ValueError("potential data must be a three-dimensional array")
    grid_steps = np.array([np.linalg.norm(lattice[axis]) / data.shape[axis] for axis in range(3)])
    nearest = _minimum_interatomic_distance(potential)
    return float(min(max(0.49 * nearest, 1.5 * np.linalg.norm(grid_steps)), 0.49 * nearest))


def _grid_indices_near(
    fraction: np.ndarray,
    shape: Sequence[int],
    radius: float,
    cell: np.ndarray,
) -> np.ndarray:
    """Return grid indices whose periodic image may lie within ``radius``."""
    if radius <= 0.0:
        raise ValueError("site averaging radius must be positive")
    shape_array = np.asarray(shape, dtype=int)
    center = np.rint(np.asarray(fraction, dtype=float) * shape_array).astype(int)
    spans = [
        int(np.ceil(radius / np.linalg.norm(cell[axis]) * shape_array[axis])) + 1
        for axis in range(3)
    ]
    offsets = np.stack(
        np.meshgrid(
            *[np.arange(-span, span + 1) for span in spans],
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    indices = np.mod(center[np.newaxis, :] + offsets, shape_array)
    return np.unique(indices, axis=0)


def site_potential_averages(
    potential: Potential,
    *,
    radius: float | None = None,
    inner_radius: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Average a periodic potential in a spherical shell around every atom."""
    if inner_radius < 0.0:
        raise ValueError("site inner radius must be non-negative")
    used_radius = suggested_site_radius(potential) if radius is None else float(radius)
    if used_radius <= 0.0:
        raise ValueError("site averaging radius must be positive")
    if inner_radius >= used_radius:
        raise ValueError("site inner radius must be smaller than the outer radius")

    data = np.asarray(potential.data, dtype=float)
    if data.ndim != 3:
        raise ValueError("potential data must be a three-dimensional array")
    cell = _cell_array(potential.cell)
    fractions = _fractional_positions(potential)
    averages = np.empty(len(fractions), dtype=float)

    for atom_index, fraction in enumerate(fractions):
        indices = _grid_indices_near(fraction, data.shape, used_radius, cell)
        grid_fractions = indices / np.asarray(data.shape, dtype=float)
        delta = grid_fractions - fraction[np.newaxis, :]
        delta -= np.rint(delta)
        distances = np.linalg.norm(delta @ cell, axis=1)
        selected = (distances >= inner_radius) & (distances <= used_radius)
        if not np.any(selected):
            raise ValueError(
                f"no cube grid point lies in the shell [{inner_radius:g}, "
                f"{used_radius:g}] Angstrom around atom {atom_index + 1}; "
                "increase --site-radius or use a finer potential cube"
            )
        chosen = indices[selected]
        values = data[chosen[:, 0], chosen[:, 1], chosen[:, 2]]
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"the potential cube holds non-finite values around atom {atom_index + 1}"
            )
        averages[atom_index] = float(np.mean(values))
    return averages, used_radius


class _AnisotropicEwald:
    """Anisotropic Ewald sums for a periodic point charge."""

    def __init__(
        self,
        cell: Any,
        dielectric: Any,
        *,
        accuracy: float = EWALD_ACCURACY,
    ) -> None:
        self.cell = _cell_array(cell)
        self.dielectric = _dielectric_array(dielectric)
        if accuracy <= 0.0:
            raise ValueError("Ewald accuracy must be positive")
        self.accuracy = float(accuracy)
        self.reciprocal_cell = np.linalg.inv(self.cell).T * 2.0 * np.pi
        self.volume = abs(float(np.linalg.det(self.cell)))
        self.cube_root_volume = self.volume ** (1.0 / 3.0)
        self.det_dielectric = float(np.linalg.det(self.dielectric))
        self.root_dielectric = math.sqrt(self.det_dielectric)
        self.inverse_dielectric = np.linalg.inv(self.dielectric)

        reciprocal_lengths = np.linalg.norm(self.reciprocal_cell, axis=1)
        lattice_lengths = np.linalg.norm(self.cell, axis=1)
        real_geometric_mean = float(np.exp(np.mean(np.log(lattice_lengths))))
        reciprocal_geometric_mean = float(np.exp(np.mean(np.log(reciprocal_lengths))))
        self.ewald_parameter = (
            math.sqrt(reciprocal_geometric_mean / real_geometric_mean / 2.0)
            * self.cube_root_volume
            / self.root_dielectric
        )
        self.modified_ewald_parameter = (
            self.ewald_parameter / self.cube_root_volume * self.root_dielectric
        )
        self.difference_potential = -0.25 / self.volume / self.modified_ewald_parameter**2

    @property
    def real_vector_numbers(self) -> tuple[int, int, int]:
        """Number of real-space cells in each direction."""
        maximum = self.accuracy / self.modified_ewald_parameter
        return tuple(int(math.ceil(maximum / np.linalg.norm(self.cell[axis]))) for axis in range(3))

    @property
    def reciprocal_vector_numbers(self) -> tuple[int, int, int]:
        """Number of reciprocal-space cells in each direction."""
        maximum = 2.0 * self.modified_ewald_parameter * self.accuracy
        return tuple(
            int(math.ceil(maximum / np.linalg.norm(self.reciprocal_cell[axis])))
            for axis in range(3)
        )

    @staticmethod
    def _lattice_points(
        numbers: Sequence[int],
        shift: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Enumerate a finite lattice grid, optionally shifted."""
        offsets = np.asarray(shift if shift is not None else [0.0, 0.0, 0.0])
        axes = [
            np.arange(-numbers[axis], numbers[axis] + 1, dtype=float) - offsets[axis]
            for axis in range(3)
        ]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def _real_lattice_set(
        self,
        *,
        include_self: bool,
        shift: Sequence[float] | None = None,
    ) -> np.ndarray:
        points = self._lattice_points(self.real_vector_numbers, shift) @ self.cell
        if include_self:
            return points
        return points[np.linalg.norm(points, axis=1) > 1e-12]

    def _reciprocal_lattice_set(self) -> np.ndarray:
        points = self._lattice_points(self.reciprocal_vector_numbers)
        points = points @ self.reciprocal_cell
        return points[np.linalg.norm(points, axis=1) > 1e-12]

    def _real_potential(
        self,
        *,
        include_self: bool,
        shift: Sequence[float] | None = None,
    ) -> float:
        vectors = self._real_lattice_set(include_self=include_self, shift=shift)
        squared = np.einsum(
            "ij,jk,ik->i",
            vectors,
            self.inverse_dielectric,
            vectors,
        )
        root = np.sqrt(squared)
        return float(
            np.sum(_ERFC(self.modified_ewald_parameter * root) / root)
            / (4.0 * np.pi * self.root_dielectric)
        )

    def _reciprocal_potential(self, relative_fraction: Sequence[float]) -> float:
        vectors = self._reciprocal_lattice_set()
        squared = np.einsum("ij,jk,ik->i", vectors, self.dielectric, vectors)
        cartesian = np.asarray(relative_fraction, dtype=float) @ self.cell
        phase = np.cos(vectors @ cartesian)
        return float(
            np.sum(np.exp(-squared / (4.0 * self.modified_ewald_parameter**2)) / squared * phase)
            / self.volume
        )

    def atomic_site_potential(self, relative_fraction: Sequence[float]) -> float:
        """Return the point-charge potential at a fractional displacement."""
        relative = np.asarray(relative_fraction, dtype=float)
        if relative.shape != (3,):
            raise ValueError("relative_fraction must hold three values")
        if np.linalg.norm(relative) < 1e-12:
            raise ValueError("the point-charge site potential is singular at the defect site")
        return (
            self._real_potential(include_self=True, shift=relative)
            + self._reciprocal_potential(relative)
            + self.difference_potential
        )

    @property
    def self_potential(self) -> float:
        """Self-interaction potential of the Gaussian charge."""
        return -self.modified_ewald_parameter / (
            2.0 * np.pi * math.sqrt(np.pi * self.det_dielectric)
        )

    @property
    def lattice_energy(self) -> float:
        """Periodic point-charge lattice energy."""
        real = self._real_potential(include_self=False)
        reciprocal = self._reciprocal_potential([0.0, 0.0, 0.0])
        return (real + reciprocal + self.difference_potential + self.self_potential) / 2.0


@dataclass(frozen=True)
class EfnvSite:
    """One defect/bulk atomic-site pair used by the eFNV correction."""

    defect_index: int
    bulk_index: int
    atomic_number: int
    distance_angstrom: float
    defect_potential_ev: float
    bulk_potential_ev: float
    point_charge_potential_ev: float
    potential_difference_ev: float
    sampled: bool

    @property
    def actual_potential_difference_ev(self) -> float:
        """Difference of the two cube site potentials."""
        return self.defect_potential_ev - self.bulk_potential_ev


@dataclass(frozen=True)
class EfnvCorrection:
    """Result of an extended FNV (Kumagai-Oba) correction."""

    charge: float
    point_charge_energy_ev: float
    alignment_energy_ev: float
    correction_energy_ev: float
    average_potential_difference_ev: float
    standard_error_ev: float
    defect_region_radius_angstrom: float
    site_radius_angstrom: float
    site_inner_radius_angstrom: float
    ewald_accuracy: float
    sites: tuple[EfnvSite, ...]

    @property
    def sampled_sites(self) -> tuple[EfnvSite, ...]:
        """The sites outside the defect region used in the correction."""
        return tuple(site for site in self.sites if site.sampled)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation with explicit units."""
        return {
            "method": "extended FNV (Kumagai-Oba)",
            "charge": self.charge,
            "units": {
                "energy": "eV",
                "length": "Angstrom",
                "potential": "eV",
                "charge": "elementary charge",
            },
            "point_charge_energy_ev": self.point_charge_energy_ev,
            "alignment_energy_ev": self.alignment_energy_ev,
            "correction_energy_ev": self.correction_energy_ev,
            "average_potential_difference_ev": self.average_potential_difference_ev,
            "standard_error_ev": self.standard_error_ev,
            "defect_region_radius_angstrom": self.defect_region_radius_angstrom,
            "site_radius_angstrom": self.site_radius_angstrom,
            "site_inner_radius_angstrom": self.site_inner_radius_angstrom,
            "ewald_accuracy": self.ewald_accuracy,
            "sampled_site_count": len(self.sampled_sites),
            "sites": [
                {
                    "defect_index": site.defect_index,
                    "bulk_index": site.bulk_index,
                    "atomic_number": site.atomic_number,
                    "distance_angstrom": site.distance_angstrom,
                    "defect_potential_ev": site.defect_potential_ev,
                    "bulk_potential_ev": site.bulk_potential_ev,
                    "actual_potential_difference_ev": (site.actual_potential_difference_ev),
                    "point_charge_potential_ev": site.point_charge_potential_ev,
                    "corrected_potential_difference_ev": (site.potential_difference_ev),
                    "sampled": site.sampled,
                }
                for site in self.sites
            ],
        }


def _match_atoms_by_species(
    cell: Any,
    defect_types: np.ndarray,
    defect_fractions: np.ndarray,
    bulk_types: np.ndarray,
    bulk_fractions: np.ndarray,
) -> list[tuple[int, int, int]]:
    """Match defect atoms to bulk atoms by species and periodic distance."""
    lattice = _cell_array(cell)
    matched: list[tuple[int, int, int]] = []
    for atomic_number in sorted(set(int(value) for value in defect_types)):
        defect_indices = np.flatnonzero(defect_types == atomic_number)
        bulk_indices = np.flatnonzero(bulk_types == atomic_number)
        if not len(bulk_indices):
            raise ValueError(f"the pristine potential contains no atoms with Z={atomic_number}")
        distances = _periodic_distance_matrix(
            lattice,
            defect_fractions[defect_indices],
            bulk_fractions[bulk_indices],
        )
        pairs = sorted(
            (
                float(distances[local_defect, local_bulk]),
                int(defect_indices[local_defect]),
                int(bulk_indices[local_bulk]),
            )
            for local_defect in range(len(defect_indices))
            for local_bulk in range(len(bulk_indices))
        )
        used_defect: set[int] = set()
        used_bulk: set[int] = set()
        for _distance, defect_index, bulk_index in pairs:
            if defect_index in used_defect or bulk_index in used_bulk:
                continue
            used_defect.add(defect_index)
            used_bulk.add(bulk_index)
            matched.append((atomic_number, defect_index, bulk_index))
        unmatched = set(int(index) for index in defect_indices) - used_defect
        if unmatched:
            raise ValueError(
                "could not match every defect atom to the pristine potential: "
                + ", ".join(str(index + 1) for index in sorted(unmatched))
            )
    matched.sort(key=lambda item: item[1])
    return matched


def efnv_correction_energy(
    defect_potential: Potential,
    bulk_potential: Potential,
    *,
    charge: float,
    dielectric: Any,
    vacancy_fractional: Sequence[float],
    vacancy_atomic_number: int,
    defect_region_radius: float | None = None,
    excluded_indices: Sequence[int] = (),
    site_radius: float | None = None,
    site_inner_radius: float | None = None,
    ewald_accuracy: float = EWALD_ACCURACY,
) -> EfnvCorrection:
    """Evaluate the anisotropic extended FNV correction.

    Args:
        defect_potential: Charged-defect electrostatic-potential cube in eV.
        bulk_potential: Pristine electrostatic-potential cube in eV.
        charge: Defect charge in elementary charges; positive means electrons
            were removed.
        dielectric: Scalar, diagonal or 3x3 dielectric tensor.
        vacancy_fractional: Vacancy position in fractional coordinates of the
            common supercell.
        vacancy_atomic_number: Atomic number of the removed atom.
        defect_region_radius: Radius in Angstrom outside which sites are
            sampled. The Wigner-Seitz radius is used by default.
        excluded_indices: Zero-based defect-cube atom indices excluded from
            potential sampling.
        site_radius: Outer radius of the spherical site-potential average.
        site_inner_radius: Inner radius of the spherical site-potential average.
            By default it is 55 percent of the adaptive outer radius, which
            excludes the pseudopotential core and gives a stable interstitial
            shell average.
        ewald_accuracy: Accuracy parameter of the Ewald sums.

    Returns:
        The point-charge, alignment and total correction energies.

    Raises:
        ValueError: If the two cubes are incompatible, have no usable sampling
            region, or a tensor or radius is invalid.
    """
    defect_cell = _cell_array(defect_potential.cell)
    bulk_cell = _cell_array(bulk_potential.cell)
    if not np.allclose(defect_cell, bulk_cell, rtol=1e-6, atol=1e-4):
        raise ValueError(
            "the defect and pristine potential cubes have different cells; "
            "prepare both final SCF calculations at the same fixed cell"
        )
    tensor = _dielectric_array(dielectric)
    defect_types = np.asarray(defect_potential.atom_types, dtype=int)
    bulk_types = np.asarray(bulk_potential.atom_types, dtype=int)
    if defect_types.ndim != 1 or bulk_types.ndim != 1:
        raise ValueError("potential cube atom types must be one-dimensional")
    all_defect_fractions = _fractional_positions(defect_potential)
    defect_fractions = all_defect_fractions.copy()
    bulk_fractions = _fractional_positions(bulk_potential)
    vacancy_fraction = np.asarray(vacancy_fractional, dtype=float)
    if vacancy_fraction.shape != (3,):
        raise ValueError("vacancy_fractional must hold three values")

    original_atom_count = len(defect_types)
    zero_type_indices = np.flatnonzero(defect_types == 0)
    vacancy_candidates = np.flatnonzero(defect_types == int(vacancy_atomic_number))
    if zero_type_indices.size:
        if zero_type_indices.size != 1:
            raise ValueError("the defect potential contains more than one empty-species atom (Z=0)")
        keep = defect_types != 0
        defect_types = defect_types[keep]
        defect_fractions = defect_fractions[keep]
        original_indices = np.flatnonzero(keep)
    elif len(defect_types) == len(bulk_types) - 1:
        original_indices = np.arange(len(defect_types))
    elif len(defect_types) == len(bulk_types):
        if not len(vacancy_candidates):
            raise ValueError(
                f"the defect potential contains no atom with Z={vacancy_atomic_number}"
            )
        vacancy_distances = _periodic_distance_matrix(
            defect_cell,
            vacancy_fraction[np.newaxis, :],
            defect_fractions[vacancy_candidates],
        )[0]
        empty_index = int(vacancy_candidates[int(np.argmin(vacancy_distances))])
        keep = np.arange(len(defect_types)) != empty_index
        defect_types = defect_types[keep]
        defect_fractions = defect_fractions[keep]
        original_indices = np.flatnonzero(keep)
    else:
        raise ValueError(
            "the potential cubes must describe one vacancy: expected the defect "
            f"to have one fewer atom than the pristine cube, got "
            f"{len(defect_types)} and {len(bulk_types)} atoms"
        )
    if len(defect_types) != len(bulk_types) - 1:
        raise ValueError(
            "the potential cubes must describe one vacancy after removing the "
            f"empty species: got {len(defect_types)} and {len(bulk_types)} atoms"
        )

    excluded = {int(index) for index in excluded_indices}
    if any(index < 0 or index >= original_atom_count for index in excluded):
        raise ValueError("excluded_indices contains an index outside the defect cube")

    matches = _match_atoms_by_species(
        defect_cell,
        defect_types,
        defect_fractions,
        bulk_types,
        bulk_fractions,
    )
    if site_radius is None:
        used_site_radius = suggested_site_radius(bulk_potential)
    else:
        used_site_radius = float(site_radius)
    used_inner_radius = (
        0.55 * used_site_radius if site_inner_radius is None else float(site_inner_radius)
    )
    defect_averages, _ = site_potential_averages(
        defect_potential,
        radius=used_site_radius,
        inner_radius=used_inner_radius,
    )
    bulk_averages, _ = site_potential_averages(
        bulk_potential,
        radius=used_site_radius,
        inner_radius=used_inner_radius,
    )

    distances = _periodic_distance_matrix(
        defect_cell,
        vacancy_fraction[np.newaxis, :],
        defect_fractions,
    )[0]
    candidate_sites = []
    for atomic_number, matched_index, bulk_index in matches:
        original_index = int(original_indices[matched_index])
        if original_index in excluded:
            continue
        candidate_sites.append(
            (
                atomic_number,
                original_index,
                int(bulk_index),
                float(distances[matched_index]),
                float(defect_averages[original_index]),
                float(bulk_averages[int(bulk_index)]),
            )
        )
    if not candidate_sites:
        raise ValueError("no matched atomic sites are available for eFNV sampling")

    used_region_radius = (
        wigner_seitz_radius(defect_cell)
        if defect_region_radius is None
        else float(defect_region_radius)
    )
    if used_region_radius <= 0.0:
        raise ValueError("defect region radius must be positive")
    site_distances = np.array([site[3] for site in candidate_sites])
    outside = site_distances > used_region_radius
    if not np.any(outside):
        if defect_region_radius is not None:
            raise ValueError(
                "no atomic sites lie outside the supplied defect region radius "
                f"({used_region_radius:.3f} Angstrom); use a smaller radius"
            )
        target_count = min(10, len(site_distances))
        used_region_radius = float(np.nextafter(np.sort(site_distances)[-target_count], -np.inf))
        warnings.warn(
            "the default Wigner-Seitz defect region contains every matched atom; "
            f"reducing it to include {target_count} sampling sites",
            stacklevel=2,
        )

    ewald = _AnisotropicEwald(defect_cell, tensor, accuracy=ewald_accuracy)
    point_charge_energy = 0.0
    if charge != 0.0:
        point_charge_energy = -ewald.lattice_energy * float(charge) ** 2 * EWALD_TO_EV

    relative = all_defect_fractions - vacancy_fraction[np.newaxis, :]
    relative -= np.rint(relative)
    sites: list[EfnvSite] = []
    sampled_differences: list[float] = []
    for (
        atomic_number,
        defect_index,
        bulk_index,
        distance,
        defect_value,
        bulk_value,
    ) in candidate_sites:
        sampled = distance > used_region_radius
        point_charge_potential = 0.0
        if sampled and charge != 0.0:
            point_charge_potential = (
                ewald.atomic_site_potential(relative[defect_index]) * float(charge) * EWALD_TO_EV
            )
        corrected_difference = defect_value - bulk_value - point_charge_potential
        if sampled:
            sampled_differences.append(corrected_difference)
        sites.append(
            EfnvSite(
                defect_index=defect_index,
                bulk_index=bulk_index,
                atomic_number=atomic_number,
                distance_angstrom=distance,
                defect_potential_ev=defect_value,
                bulk_potential_ev=bulk_value,
                point_charge_potential_ev=point_charge_potential,
                potential_difference_ev=corrected_difference,
                sampled=sampled,
            )
        )

    if not sampled_differences:
        raise ValueError("no atomic sites were sampled outside the defect region")
    sampled_array = np.asarray(sampled_differences, dtype=float)
    average_difference = float(np.mean(sampled_array))
    if len(sampled_array) > 1:
        standard_error = float(
            np.std(sampled_array, ddof=1) / math.sqrt(len(sampled_array)) * abs(float(charge))
        )
    else:
        standard_error = 0.0
    alignment_energy = -average_difference * float(charge)
    return EfnvCorrection(
        charge=float(charge),
        point_charge_energy_ev=float(point_charge_energy),
        alignment_energy_ev=float(alignment_energy),
        correction_energy_ev=float(point_charge_energy + alignment_energy),
        average_potential_difference_ev=average_difference,
        standard_error_ev=standard_error,
        defect_region_radius_angstrom=float(used_region_radius),
        site_radius_angstrom=float(used_site_radius),
        site_inner_radius_angstrom=float(used_inner_radius),
        ewald_accuracy=float(ewald_accuracy),
        sites=tuple(sites),
    )
