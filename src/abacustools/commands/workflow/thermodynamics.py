"""The ``abacustools workflow thermodynamics`` workflow.

The workflow prepares one static SCF calculation and one ordinary phonon
workflow for every point of an isotropic volume grid.  Postprocessing reads the
static energies and force constants, then hands the volume grid to Phonopy's
quasi-harmonic approximation.  Besides thermal expansion, the report contains
the equilibrium volume, Gibbs free energy, bulk modulus, constant-pressure heat
capacity and thermodynamic Grueneisen parameter.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from abacustools.core.job import read_job_structure
from abacustools.core.render import cli_output
from abacustools.data.gruneisen import cell_volume, scaled_cell
from abacustools.data.phonon import automatic_supercell, load_workflow_phonon, validate_supercell
from abacustools.data.qha import (
    DEFAULT_EOS,
    DEFAULT_MESH,
    DEFAULT_TMAX,
    DEFAULT_TMIN,
    DEFAULT_TSTEP,
    DEFAULT_VOLUME_END,
    DEFAULT_VOLUME_START,
    DEFAULT_VOLUME_STEP,
    MINIMUM_VOLUME_POINTS,
    calculate_qha,
    json_qha_result,
    qha_temperature_inputs,
    read_qha_energy,
    temperature_grid,
    volume_scale_grid,
)
from abacustools.data.versions import default_version

from .common import (
    clear_generated_jobs,
    kpoint_filename,
    read_manifest,
    register_stages,
    resolve_output,
    write_abacus_job,
    write_manifest,
)
from .phonon import prepare_phonon_jobs


def _task_name(scale: float) -> str:
    """Return the directory name of one relative-volume point."""
    return f"thermo_v{scale:.3f}"


def _register_prepare_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the QHA preparation stage."""
    parser.add_argument(
        "-j",
        "--job",
        type=Path,
        required=True,
        help="ABACUS input directory holding the reference cell.",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=DEFAULT_VOLUME_START,
        help=f"Smallest relative volume, default: {DEFAULT_VOLUME_START:g}.",
    )
    parser.add_argument(
        "--end",
        type=float,
        default=DEFAULT_VOLUME_END,
        help=f"Largest relative volume, default: {DEFAULT_VOLUME_END:g}.",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=DEFAULT_VOLUME_STEP,
        help=f"Relative-volume spacing, default: {DEFAULT_VOLUME_STEP:g}.",
    )
    parser.add_argument(
        "--supercell",
        type=int,
        nargs=3,
        metavar=("A", "B", "C"),
        help="Supercell repetitions shared by every volume. Defaults to a "
        "supercell that keeps every lattice vector at least "
        "--min-supercell-length long.",
    )
    parser.add_argument(
        "--min-supercell-length",
        type=float,
        default=10.0,
        help="Minimum lattice-vector length of an automatic supercell, default: 10.0 Angstrom.",
    )
    parser.add_argument(
        "--displacement-stepsize",
        type=float,
        default=0.01,
        help="Finite-difference displacement in Angstrom, default: 0.01.",
    )
    parser.add_argument(
        "--override",
        action="store_true",
        help="Replace existing generated volume directories.",
    )


def _register_postprocess_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the QHA postprocessing stage."""
    parser.add_argument(
        "-j",
        "--job",
        type=Path,
        required=True,
        help="Directory holding the prepared thermodynamics volume calculations.",
    )
    parser.add_argument(
        "-v",
        "--version",
        default=default_version(),
        help="ABACUS version used for the calculations.",
    )
    parser.add_argument(
        "--mesh",
        type=int,
        nargs=3,
        default=list(DEFAULT_MESH),
        metavar=("NX", "NY", "NZ"),
        help="q mesh for the thermal properties, default: "
        f"{' '.join(str(value) for value in DEFAULT_MESH)}.",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=298.15,
        help="Temperature of the reported thermodynamic properties in K, default: 298.15.",
    )
    parser.add_argument(
        "--tmin",
        type=float,
        default=DEFAULT_TMIN,
        help=f"Lowest reported temperature in K, default: {DEFAULT_TMIN:g}.",
    )
    parser.add_argument(
        "--tmax",
        type=float,
        default=DEFAULT_TMAX,
        help=f"Highest reported temperature in K, default: {DEFAULT_TMAX:g}.",
    )
    parser.add_argument(
        "--tstep",
        type=float,
        default=DEFAULT_TSTEP,
        help=f"Temperature step in K, default: {DEFAULT_TSTEP:g}.",
    )
    parser.add_argument(
        "--eos",
        choices=("vinet", "murnaghan", "birch_murnaghan"),
        default=DEFAULT_EOS,
        help=f"Equation of state used at every temperature, default: {DEFAULT_EOS}.",
    )
    parser.add_argument(
        "--pressure",
        type=float,
        default=None,
        help="Optional external pressure in GPa.",
    )
    parser.add_argument(
        "--lattice-fit-degree",
        type=int,
        default=2,
        help="Degree of Phonopy 4's lattice-ratio fit, default: 2.",
    )
    parser.add_argument(
        "--symmetrize",
        dest="symmetrize",
        action="store_true",
        help="Symmetrize the force constants of every volume, the default.",
    )
    parser.add_argument(
        "--no-symmetrize",
        dest="symmetrize",
        action="store_false",
        help="Keep the force constants as fitted.",
    )
    parser.set_defaults(symmetrize=True)
    parser.add_argument(
        "-o",
        "--output",
        default="thermodynamics_results.json",
        help="Output JSON filename, relative to JOB by default.",
    )
    parser.add_argument(
        "--plot",
        default="thermodynamic_properties.png",
        help="Equilibrium-volume and expansion plot, relative to JOB by default.",
    )
    parser.add_argument(
        "--data",
        default="thermodynamic_properties.dat",
        help="Numeric temperature/expansion table, relative to JOB by default.",
    )


def prepare(args: argparse.Namespace) -> int:
    """Prepare static energies and phonon displacements on a volume grid."""
    job = Path(args.job).absolute()
    if not job.is_dir():
        raise RuntimeError(f"job directory does not exist: {job}")

    scales = volume_scale_grid(args.start, args.end, args.step)
    inputs, stru_filename, structure = read_job_structure(job)
    if args.supercell is not None:
        supercell = validate_supercell(args.supercell)
    else:
        if not np.isfinite(args.min_supercell_length) or args.min_supercell_length <= 0:
            raise ValueError("min_supercell_length must be a positive finite number")
        supercell = automatic_supercell(structure, args.min_supercell_length)
    if not np.isfinite(args.displacement_stepsize) or args.displacement_stepsize <= 0.0:
        raise ValueError("displacement_stepsize must be a positive finite number")

    kpoint = kpoint_filename(job, inputs)
    reference_volume = cell_volume(structure.cell)
    names = [_task_name(scale) for scale in scales]
    clear_generated_jobs(job, names, override=args.override)

    qha_inputs = deepcopy(inputs)
    qha_inputs["calculation"] = "scf"
    qha_inputs["cal_stress"] = 0

    cli_output(f"  job: {job}")
    cli_output(f"  reference volume: {reference_volume:.6f} Angstrom^3")
    cli_output(f"  relative volumes: {', '.join(f'{scale:.3f}' for scale in scales)}")
    cli_output(f"  supercell: {' '.join(str(value) for value in supercell)}")

    points: List[Dict[str, Any]] = []
    for scale, name in zip(scales, names):
        volume_job = job / name
        structure_at_volume = scaled_cell(structure, scale - 1.0)
        volume = cell_volume(structure_at_volume.cell)
        write_abacus_job(
            qha_inputs,
            structure_at_volume,
            job,
            volume_job,
            stru_filename=stru_filename,
            kpoint=kpoint,
        )
        phonon_tasks = prepare_phonon_jobs(
            volume_job,
            supercell=supercell,
            displacement_stepsize=args.displacement_stepsize,
            min_supercell_length=args.min_supercell_length,
            override=True,
        )
        points.append(
            {
                "name": name,
                "scale": scale,
                "volume": volume,
                "phonon_tasks": phonon_tasks,
            }
        )
        cli_output(f"  prepared {name} (V = {volume:.6f} Angstrom^3)")

    write_manifest(
        job,
        "thermodynamics",
        tasks=names,
        points=points,
        volume_scales=scales,
        reference_volume=reference_volume,
        supercell=supercell,
        displacement_stepsize=float(args.displacement_stepsize),
        min_supercell_length=float(args.min_supercell_length),
        stru_filename=stru_filename,
    )
    cli_output(
        "  run the static and displaced calculations, then use "
        f"'abacustools workflow thermodynamics postprocess -j {job}'"
    )
    return 0


def _manifest_points(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return and validate the volume points recorded during preparation."""
    points = manifest.get("points")
    if not isinstance(points, list) or len(points) < MINIMUM_VOLUME_POINTS:
        raise RuntimeError(
            "the thermodynamics manifest does not contain at least five volume points"
        )
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != len(points):
        raise RuntimeError("the thermodynamics manifest does not match its task list")
    validated = []
    for name, point in zip(tasks, points):
        if not isinstance(point, dict) or str(point.get("name")) != str(name):
            raise RuntimeError("invalid volume point in the thermodynamics manifest")
        try:
            scale = float(point["scale"])
            volume = float(point["volume"])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("invalid volume point in the thermodynamics manifest") from error
        if not np.isfinite(scale) or not np.isfinite(volume) or volume <= 0.0:
            raise RuntimeError("invalid volume point in the thermodynamics manifest")
        validated.append(
            {
                "name": str(name),
                "scale": scale,
                "volume": volume,
                "phonon_tasks": point.get("phonon_tasks", []),
            }
        )
    return validated


def _interpolate(
    temperature: float,
    temperatures: np.ndarray,
    values: np.ndarray,
    name: str,
) -> float:
    """Interpolate one temperature-indexed quantity at the requested T."""
    values = np.asarray(values, dtype=float)
    temperatures = np.asarray(temperatures, dtype=float)
    if values.shape != temperatures.shape:
        raise RuntimeError(f"the QHA {name} array does not match its temperatures")
    if temperature < temperatures[0] or temperature > temperatures[-1]:
        raise ValueError(
            f"temperature must lie between {temperatures[0]:g} and "
            f"{temperatures[-1]:g} K; use --tmin/--tmax to broaden the range"
        )
    return float(np.interp(temperature, temperatures, values))


def _plot_qha(
    path: Path,
    temperatures: np.ndarray,
    volumes: np.ndarray,
    volumetric: np.ndarray,
    linear: np.ndarray,
    axial: Optional[np.ndarray],
) -> None:
    """Plot equilibrium volume and thermal expansion against temperature."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    axes[0].plot(temperatures, volumes, color="tab:blue")
    axes[0].set_ylabel("Equilibrium volume (Ang^3)")
    axes[0].grid(alpha=0.3)
    axes[1].plot(temperatures, volumetric, label="volumetric beta", color="tab:red")
    axes[1].plot(
        temperatures,
        linear,
        label="isotropic linear beta/3",
        color="tab:orange",
        linestyle="--",
    )
    if axial is not None and axial.shape == (temperatures.size, 3):
        for index, label in enumerate(("a axis", "b axis", "c axis")):
            axes[1].plot(
                temperatures,
                axial[:, index],
                label=label,
                linewidth=0.8,
            )
    axes[1].set_xlabel("Temperature (K)")
    axes[1].set_ylabel("Thermal expansion (1/K)")
    axes[1].set_yscale("symlog", linthresh=1.0e-8)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=250)
    plt.close(figure)


def postprocess(args: argparse.Namespace) -> int:
    """Run Phonopy QHA and write thermodynamic results and plots."""
    job = Path(args.job).absolute()
    if not job.is_dir():
        raise RuntimeError(f"job directory does not exist: {job}")
    manifest = read_manifest(job, "thermodynamics", [])
    points = _manifest_points(manifest)
    temperatures = temperature_grid(args.tmin, args.tmax, args.tstep)
    temperature_inputs = qha_temperature_inputs(temperatures)
    if not np.isfinite(args.temperature) or args.temperature < 0.0:
        raise ValueError("temperature must be a non-negative finite number")

    phonons = []
    volumes = []
    energies = []
    for point in points:
        volume_job = job / point["name"]
        phonon = load_workflow_phonon(
            volume_job,
            version=args.version,
            symmetrize=args.symmetrize,
        )
        phonon_volume = float(phonon.primitive.volume)
        if not np.isclose(phonon_volume, point["volume"], rtol=1.0e-7, atol=1.0e-8):
            raise RuntimeError(
                f"volume of {point['name']} is {phonon_volume:.8f} Angstrom^3 "
                f"but the manifest records {point['volume']:.8f}"
            )
        phonons.append(phonon)
        volumes.append(point["volume"])
        energies.append(read_qha_energy(volume_job, args.version))

    result = calculate_qha(
        phonons,
        volumes,
        energies,
        temperature_inputs,
        mesh=args.mesh,
        eos=args.eos,
        pressure=args.pressure,
        lattice_fit_degree=args.lattice_fit_degree,
    )
    result_temperatures = np.asarray(result["temperatures"], dtype=float)
    volumetric = np.asarray(result["volumetric_thermal_expansion_1_per_k"], dtype=float)
    linear = np.asarray(result["linear_thermal_expansion_1_per_k"], dtype=float)
    equilibrium_volumes = np.asarray(result["equilibrium_volumes_angstrom3"], dtype=float)
    bulk_moduli = np.asarray(result["bulk_modulus_gpa"], dtype=float)
    gibbs = np.asarray(result["gibbs_free_energy_ev"], dtype=float)
    heat_capacity = np.asarray(result["heat_capacity_p_j_per_k_mol"], dtype=float)
    gruneisen = np.asarray(result["gruneisen_parameter"], dtype=float)
    if result_temperatures.size < 2:
        raise RuntimeError("Phonopy QHA returned no usable temperature range")

    lattice = result.get("lattice")
    axial = None
    if isinstance(lattice, dict):
        axial = lattice.get("axial_thermal_expansion_1_per_k")

    values_at_temperature = {
        "temperature_k": float(args.temperature),
        "volumetric_thermal_expansion_1_per_k": _interpolate(
            args.temperature,
            result_temperatures,
            volumetric,
            "volumetric thermal expansion",
        ),
        "linear_thermal_expansion_1_per_k": _interpolate(
            args.temperature,
            result_temperatures,
            linear,
            "linear thermal expansion",
        ),
        "equilibrium_volume_angstrom3": _interpolate(
            args.temperature,
            result_temperatures,
            equilibrium_volumes,
            "equilibrium volume",
        ),
        "bulk_modulus_gpa": _interpolate(
            args.temperature,
            result_temperatures,
            bulk_moduli,
            "bulk modulus",
        ),
        "gibbs_free_energy_ev": _interpolate(
            args.temperature,
            result_temperatures,
            gibbs,
            "Gibbs free energy",
        ),
        "heat_capacity_p_j_per_k_mol": _interpolate(
            args.temperature,
            result_temperatures,
            heat_capacity,
            "constant-pressure heat capacity",
        ),
        "gruneisen_parameter": _interpolate(
            args.temperature,
            result_temperatures,
            gruneisen,
            "Gruneisen parameter",
        ),
    }

    output = resolve_output(job, args.output)
    plot = resolve_output(job, args.plot)
    data = resolve_output(job, args.data)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.parent.mkdir(parents=True, exist_ok=True)
    _plot_qha(
        plot,
        result_temperatures,
        equilibrium_volumes,
        volumetric,
        linear,
        None if axial is None else np.asarray(axial, dtype=float),
    )
    np.savetxt(
        data,
        np.column_stack(
            (
                result_temperatures,
                equilibrium_volumes,
                gibbs,
                bulk_moduli,
                heat_capacity,
                gruneisen,
                volumetric,
                linear,
            )
        ),
        header=(
            "temperature_K equilibrium_volume_Angstrom3 gibbs_free_energy_eV "
            "bulk_modulus_GPa heat_capacity_P_J_per_K_mol grueneisen "
            "volumetric_thermal_expansion_1_per_K "
            "linear_thermal_expansion_1_per_K"
        ),
    )

    report = {
        "workflow": "thermodynamics",
        "method": (
            "phonopy quasi-harmonic approximation: free-energy isotherm EOS "
            "fit over a finite-difference phonon volume grid"
        ),
        "units": {
            "temperature": "K",
            "volume": "Angstrom^3",
            "energy": "eV per primitive cell",
            "volumetric_thermal_expansion": "1/K",
            "linear_thermal_expansion": "1/K",
            "bulk_modulus": "GPa",
            "heat_capacity": "J/K/mol",
            "gruneisen_parameter": "dimensionless",
        },
        "volume_scales": [point["scale"] for point in points],
        "input_volumes_angstrom3": result["input_volumes_angstrom3"],
        "electronic_energies_ev": result["electronic_energies_ev"],
        "supercell": manifest.get("supercell"),
        "displacement_stepsize": manifest.get("displacement_stepsize"),
        "mesh": list(args.mesh),
        "eos": result.get("eos_name", args.eos),
        "pressure_gpa": args.pressure,
        "temperatures_k": result_temperatures,
        "equilibrium_volumes_angstrom3": equilibrium_volumes,
        "gibbs_free_energy_ev": gibbs,
        "bulk_modulus_gpa": bulk_moduli,
        "volumetric_thermal_expansion_1_per_k": volumetric,
        "linear_thermal_expansion_1_per_k": linear,
        "gruneisen_parameter": gruneisen,
        "heat_capacity_p_j_per_k_mol": heat_capacity,
        "helmholtz_free_energy_ev": result["helmholtz_free_energy_ev"],
        "eos_parameters": result.get("eos_parameters"),
        "lattice": lattice,
        "at_temperature": values_at_temperature,
        "tasks": [point["name"] for point in points],
        "results": str(output),
        "plot": str(plot),
        "data": str(data),
    }
    output.write_text(
        json.dumps(json_qha_result(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    cli_output(f"  job: {job}")
    cli_output(f"  volume points: {len(points)}")
    cli_output(f"  q mesh: {' '.join(str(value) for value in args.mesh)}")
    cli_output(f"  temperature: {args.temperature:g} K")
    cli_output(
        "  equilibrium volume: "
        f"{values_at_temperature['equilibrium_volume_angstrom3']:.8f} Angstrom^3"
    )
    cli_output(f"  bulk modulus: {values_at_temperature['bulk_modulus_gpa']:.4f} GPa")
    cli_output(
        "  heat capacity at constant pressure: "
        f"{values_at_temperature['heat_capacity_p_j_per_k_mol']:.4f} J/K/mol"
    )
    cli_output(
        f"  thermodynamic Grueneisen parameter: {values_at_temperature['gruneisen_parameter']:.4f}"
    )
    cli_output(
        "  volumetric thermal expansion: "
        f"{values_at_temperature['volumetric_thermal_expansion_1_per_k']:.6e} 1/K"
    )
    cli_output(
        "  isotropic linear thermal expansion: "
        f"{values_at_temperature['linear_thermal_expansion_1_per_k']:.6e} 1/K"
    )
    cli_output(f"  results: {output}")
    cli_output(f"  data: {data}")
    cli_output(f"  plot: {plot}")
    return 0


def register_parser(subparsers) -> None:
    """Register the QHA preparation and postprocessing stages."""
    register_stages(
        subparsers,
        "thermodynamics",
        "Calculate thermodynamic properties with Phonopy's quasi-harmonic approximation.",
        prepare,
        postprocess,
        _register_prepare_arguments,
        _register_postprocess_arguments,
        aliases=["qha", "quasi-harmonic"],
    )
