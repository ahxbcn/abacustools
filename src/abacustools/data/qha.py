"""Quasi-harmonic thermal expansion from a volume grid of phonon calculations.

The workflow supplies one phonon calculation and one static total energy per
volume.  Phonopy fits the free-energy isotherms with an equation of state and
derives the equilibrium volume, bulk modulus, heat capacity and thermal
expansion at every temperature.  This module contains the validation and the
version adapter around Phonopy's QHA APIs; the thermodynamics command module only prepares
the task directories and renders the result.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from abacustools.data.phonon import jsonable, validate_mesh


#: Number of volume points Phonopy's QHA needs for a stable equation-of-state fit.
MINIMUM_VOLUME_POINTS = 5

#: Default relative-volume grid around the input structure.
DEFAULT_VOLUME_START = 0.94
DEFAULT_VOLUME_END = 1.06
DEFAULT_VOLUME_STEP = 0.02

#: Default reciprocal-space sampling and reported temperature range.
DEFAULT_MESH = (20, 20, 20)
DEFAULT_TMIN = 0.0
DEFAULT_TMAX = 1000.0
DEFAULT_TSTEP = 10.0
DEFAULT_EOS = "vinet"


def volume_scale_grid(start: float, end: float, step: float) -> List[float]:
    """Return the relative volumes used by the thermodynamics workflow.

    Args:
        start: Smallest relative volume.
        end: Largest relative volume.
        step: Positive spacing of the volume grid.

    Returns:
        The relative volumes from ``start`` to ``end``, inclusive when the
        interval is an exact multiple of ``step``.

    Raises:
        ValueError: When the bounds are invalid, the step is not positive, or
            fewer than five volume points would be generated.
    """
    values = {"start": start, "end": end, "step": step}
    for name, value in values.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if start <= 0.0 or end <= 0.0:
        raise ValueError("volume scales must be positive")
    if start > end:
        raise ValueError("start must not be larger than end")
    if step <= 0.0:
        raise ValueError("step must be positive")

    count = int(np.floor((end - start) / step + 1.0e-9))
    scales = [float(round(start + index * step, 12)) for index in range(count + 1)]
    if len(scales) < MINIMUM_VOLUME_POINTS:
        raise ValueError("at least five volume points are required for a phonopy QHA fit")
    return scales


def temperature_grid(tmin: float, tmax: float, tstep: float) -> List[float]:
    """Return the temperatures reported by the thermodynamics workflow.

    Args:
        tmin: Lowest reported temperature in K.
        tmax: Highest reported temperature in K.
        tstep: Positive temperature spacing in K.

    Returns:
        The reported temperature grid.

    Raises:
        ValueError: When a bound is invalid or fewer than three points are
            produced.
    """
    for name, value in (("tmin", tmin), ("tmax", tmax), ("tstep", tstep)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if tstep <= 0.0:
        raise ValueError("tstep must be positive")
    if tmax <= tmin:
        raise ValueError("tmax must be larger than tmin")

    count = int(np.floor((tmax - tmin) / tstep + 1.0e-9))
    temperatures = [float(round(tmin + index * tstep, 12)) for index in range(count + 1)]
    if len(temperatures) < 3:
        raise ValueError("at least three temperatures are required")
    return temperatures


def qha_temperature_inputs(temperatures: Sequence[float]) -> List[float]:
    """Return temperatures with the extra point consumed by finite differences.

    Phonopy derives thermal expansion and heat capacity from temperature
    derivatives.  It consumes one temperature point for that difference, so the
    workflow supplies one additional point beyond the reported grid.

    Args:
        temperatures: Reported temperature grid in strictly ascending order.

    Returns:
        The reported grid followed by one additional temperature.
    """
    values = [float(value) for value in temperatures]
    if len(values) < 3 or any(not np.isfinite(value) for value in values):
        raise ValueError("temperatures must contain at least three finite values")
    if any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError("temperatures must be strictly ascending")
    step = values[-1] - values[-2]
    return values + [values[-1] + step]


def read_qha_energy(job: Path, version: str) -> float:
    """Read the converged static energy of one volume point.

    Args:
        job: Volume directory holding ``INPUT``/``STRU`` and the SCF output.
        version: ABACUS version hint for the running-log reader.

    Returns:
        The total energy in eV.

    Raises:
        RuntimeError: When the SCF did not converge or wrote no finite energy.
    """
    from abacustools.data.task_result import get_result_from_task

    result = get_result_from_task(
        job,
        param_names=["energy", "converged"],
        version=version,
    )
    if not result["converged"]:
        raise RuntimeError(f"SCF calculation did not converge: {job}")
    energy = result["energy"]
    if energy is None or not np.isfinite(float(energy)):
        raise RuntimeError(f"energy was not found in the output: {job}")
    return float(energy)


def _validate_qha_inputs(
    phonons: Sequence[Any],
    volumes: Sequence[float],
    energies: Sequence[float],
    temperatures: Sequence[float],
    mesh: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Validate and normalize the arrays handed to Phonopy's QHA."""
    volume_array = np.asarray(volumes, dtype=float)
    energy_array = np.asarray(energies, dtype=float)
    temperature_array = np.asarray(temperatures, dtype=float)
    if len(phonons) != volume_array.size or volume_array.size != energy_array.size:
        raise ValueError("phonons, volumes and energies must describe the same number of points")
    if volume_array.size < MINIMUM_VOLUME_POINTS:
        raise ValueError("at least five volume points are required for QHA")
    if (
        not np.all(np.isfinite(volume_array))
        or not np.all(np.isfinite(energy_array))
        or not np.all(np.isfinite(temperature_array))
    ):
        raise ValueError("phonons, volumes, energies and temperatures must be finite")
    if np.any(volume_array <= 0.0):
        raise ValueError("volumes must be positive")
    if np.any(np.diff(volume_array) <= 0.0):
        raise ValueError("volumes must be strictly ascending")
    if temperature_array.size < 3 or np.any(np.diff(temperature_array) <= 0.0):
        raise ValueError("temperatures must contain at least three ascending values")
    mesh_values = validate_mesh(mesh)
    return volume_array, energy_array, temperature_array, mesh_values


def _legacy_qha(
    phonons: Sequence[Any],
    volumes: np.ndarray,
    energies: np.ndarray,
    temperatures: np.ndarray,
    mesh: Sequence[int],
    eos: str,
    pressure: Optional[float],
) -> Dict[str, Any]:
    """Run QHA through Phonopy's pre-4 constructor."""
    try:
        from phonopy import PhonopyQHA
    except ImportError:
        from phonopy.api_qha import PhonopyQHA

    free_energy = []
    heat_capacity = []
    entropy = []
    for phonon in phonons:
        phonon.run_mesh(mesh)
        phonon.run_thermal_properties(temperatures=temperatures)
        properties = getattr(phonon, "thermal_properties", None)
        if properties is None:
            raw = phonon.get_thermal_properties_dict()
        else:
            raw = {
                "free_energy": properties.free_energy,
                "heat_capacity": properties.heat_capacity,
                "entropy": properties.entropy,
            }
        free_energy.append(np.asarray(raw["free_energy"], dtype=float))
        heat_capacity.append(np.asarray(raw["heat_capacity"], dtype=float))
        entropy.append(np.asarray(raw["entropy"], dtype=float))

    with warnings.catch_warnings():
        # Phonopy 4 carries the pre-4 adapter as a deprecated compatibility
        # class.  This branch is entered only when run_qha is unavailable, so
        # the constructor's deprecation warning is not actionable for users.
        warnings.simplefilter("ignore", DeprecationWarning)
        qha = PhonopyQHA(
            volumes,
            energies,
            temperatures=temperatures,
            free_energy=np.asarray(free_energy, dtype=float).T,
            cv=np.asarray(heat_capacity, dtype=float).T,
            entropy=np.asarray(entropy, dtype=float).T,
            pressure=pressure,
            eos=eos,
        )
    thermal_expansion = np.asarray(qha.thermal_expansion, dtype=float)
    result_temperatures = temperatures[: thermal_expansion.size]
    heat_capacity_p = getattr(qha, "heat_capacity_P_polyfit", None)
    if heat_capacity_p is None:
        heat_capacity_p = qha.heat_capacity_P_numerical
    return {
        "temperatures": result_temperatures,
        "input_volumes_angstrom3": volumes,
        "electronic_energies_ev": energies,
        "helmholtz_free_energy_ev": np.asarray(qha.helmholtz_volume, dtype=float),
        "equilibrium_volumes_angstrom3": np.asarray(qha.volume_temperature, dtype=float)[
            : result_temperatures.size
        ],
        "gibbs_free_energy_ev": np.asarray(qha.gibbs_temperature, dtype=float)[
            : result_temperatures.size
        ],
        "bulk_modulus_gpa": np.asarray(qha.bulk_modulus_temperature, dtype=float)[
            : result_temperatures.size
        ],
        "volumetric_thermal_expansion_1_per_k": thermal_expansion,
        "linear_thermal_expansion_1_per_k": thermal_expansion / 3.0,
        "gruneisen_parameter": np.asarray(qha.gruneisen_temperature, dtype=float)[
            : result_temperatures.size
        ],
        "heat_capacity_p_j_per_k_mol": np.asarray(heat_capacity_p, dtype=float)[
            : result_temperatures.size
        ],
        "eos_parameters": None,
        "lattice": None,
    }


def calculate_qha(
    phonons: Sequence[Any],
    volumes: Sequence[float],
    energies: Sequence[float],
    temperatures: Sequence[float],
    *,
    mesh: Sequence[int] = DEFAULT_MESH,
    eos: str = DEFAULT_EOS,
    pressure: Optional[float] = None,
    lattice_fit_degree: int = 2,
) -> Dict[str, Any]:
    """Run a quasi-harmonic calculation and normalize Phonopy's result.

    Phonopy 4 exposes :func:`phonopy.run_qha` and immutable result objects.
    Older releases are handled through :class:`phonopy.PhonopyQHA`, so the
    workflow's result shape does not depend on the installed Phonopy version.

    Args:
        phonons: One force-constant-complete Phonopy object per volume.
        volumes: Primitive-cell volumes in Angstrom^3.
        energies: Static total energies in eV per primitive cell.
        temperatures: Strictly ascending temperatures in K.  One extra point
            beyond the reported grid is needed by the finite differences.
        mesh: Reciprocal-space mesh used for the phonon thermal properties.
        eos: Equation of state: ``vinet``, ``murnaghan`` or
            ``birch_murnaghan``.
        pressure: Optional pressure in GPa.
        lattice_fit_degree: Degree of the axial-ratio fit used by Phonopy 4.

    Returns:
        A normalized QHA result.  Thermal expansion is volumetric in 1/K and
        the isotropic linear coefficient is ``beta / 3``.  Phonopy 4 also
        reports axial coefficients when they can be fitted.

    Raises:
        ValueError: When the inputs are inconsistent or the EOS name is
            unknown.
        RuntimeError: When Phonopy cannot fit the free-energy isotherms.
    """
    volume_array, energy_array, temperature_array, mesh_values = _validate_qha_inputs(
        phonons, volumes, energies, temperatures, mesh
    )
    eos_name = str(eos).strip().lower()
    if eos_name not in {"vinet", "murnaghan", "birch_murnaghan"}:
        raise ValueError("eos must be one of 'vinet', 'murnaghan' or 'birch_murnaghan'")
    if pressure is not None and not np.isfinite(float(pressure)):
        raise ValueError("pressure must be a finite number")
    if isinstance(lattice_fit_degree, bool):
        raise ValueError("lattice_fit_degree must be a non-negative integer")
    try:
        lattice_degree = int(lattice_fit_degree)
    except (TypeError, ValueError) as error:
        raise ValueError("lattice_fit_degree must be a non-negative integer") from error
    if lattice_degree < 0 or lattice_degree != lattice_fit_degree:
        raise ValueError("lattice_fit_degree must be a non-negative integer")

    try:
        from phonopy import run_qha
    except ImportError:
        run_qha = None

    if run_qha is None:
        return _legacy_qha(
            phonons,
            volume_array,
            energy_array,
            temperature_array,
            mesh_values,
            eos_name,
            None if pressure is None else float(pressure),
        )

    result = run_qha(
        list(phonons),
        temperature_array,
        internal_energies=energy_array,
        mesh=mesh_values,
        pressure=None if pressure is None else float(pressure),
        eos=eos_name,
        lattice_fit_degree=lattice_degree,
    )
    temperatures_out = np.asarray(result.temperatures, dtype=float)
    thermal_expansion = np.asarray(result.thermal_expansion, dtype=float)
    cp_data = result.heat_capacity_P
    lattice = result.lattice
    lattice_payload = None
    if lattice is not None:
        lattice_payload = {
            "lattice_parameters_angstrom": np.asarray(lattice.lattice_parameters, dtype=float),
            "axial_thermal_expansion_1_per_k": np.asarray(
                lattice.axial_thermal_expansions, dtype=float
            ),
            "geometric_constant": float(lattice.k),
            "ratio_coefficients": np.asarray(lattice.ratio_coefficients, dtype=float),
        }
    return {
        "temperatures": temperatures_out,
        "input_volumes_angstrom3": volume_array,
        "electronic_energies_ev": energy_array,
        "helmholtz_free_energy_ev": np.asarray(result.helmholtz_volume, dtype=float),
        "equilibrium_volumes_angstrom3": np.asarray(result.equilibrium_volumes, dtype=float),
        "gibbs_free_energy_ev": np.asarray(result.gibbs_free_energies, dtype=float),
        "bulk_modulus_gpa": np.asarray(result.bulk_moduli, dtype=float),
        "volumetric_thermal_expansion_1_per_k": thermal_expansion,
        "linear_thermal_expansion_1_per_k": thermal_expansion / 3.0,
        "gruneisen_parameter": np.asarray(result.gruneisen_parameters, dtype=float),
        "heat_capacity_p_j_per_k_mol": np.asarray(cp_data.heat_capacities, dtype=float),
        "eos_parameters": {
            "equilibrium_energy_ev": np.asarray(result.eos_parameters[:, 0], dtype=float),
            "bulk_modulus_ev_per_angstrom3": np.asarray(result.eos_parameters[:, 1], dtype=float),
            "bulk_modulus_derivative": np.asarray(result.eos_parameters[:, 2], dtype=float),
            "equilibrium_volume_angstrom3": np.asarray(result.eos_parameters[:, 3], dtype=float),
        },
        "eos_name": str(result.eos_name),
        "lattice": lattice_payload,
    }


def json_qha_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return a QHA result with all NumPy values converted to JSON types."""
    return jsonable(result)


__all__ = [
    "DEFAULT_EOS",
    "DEFAULT_MESH",
    "DEFAULT_TMAX",
    "DEFAULT_TMIN",
    "DEFAULT_TSTEP",
    "DEFAULT_VOLUME_END",
    "DEFAULT_VOLUME_START",
    "DEFAULT_VOLUME_STEP",
    "MINIMUM_VOLUME_POINTS",
    "calculate_qha",
    "json_qha_result",
    "qha_temperature_inputs",
    "read_qha_energy",
    "temperature_grid",
    "volume_scale_grid",
]
