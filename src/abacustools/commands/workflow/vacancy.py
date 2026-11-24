"""The ``abacustools workflow vacancy`` workflow."""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import numpy as np
from ase.data import atomic_numbers

from abacustools.core.job import read_job_structure
from abacustools.core.render import cli_output
from abacustools.data.efnv import (
    EfnvCorrection,
    dielectric_tensor,
    dielectric_tensor_from_results,
    efnv_correction_energy,
    read_abacus_efnv_potential,
)
from abacustools.data.grid import Potential
from abacustools.data.grid_files import GridFileError, grid_files, output_directory
from abacustools.data.vacancy import (
    build_elemental_crystal,
    read_band_edges,
    read_sigma0_energy,
    set_atom_empty,
    vacancy_formation_energy,
)
from abacustools.data.versions import default_version
from abacustools.io.abacus import ReadInput, WriteInput
from abacustools.io.stru import AbacusATOM, AbacusSTRU

from .common import (
    clear_generated_jobs,
    copy_referenced_files,
    kpoint_filename,
    read_manifest,
    register_stages,
    write_abacus_job,
    write_manifest,
)


_ORIGINAL_TASK = "vacancy_original_stru"


def _json_argument(value: str) -> Any:
    """Parse a JSON command-line argument."""
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"invalid JSON: {error.msg}") from error


def _vacancy_indices(index, index_file) -> list[int]:
    """Return the deduplicated 1-based vacancy indices."""
    if index_file is not None:
        lines = [
            line.split()
            for line in Path(index_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            raise ValueError(f"vacancy index file is empty: {index_file}")
        values = [int(value) for value in lines[0]]
    elif index:
        values = [int(value) for value in index]
    else:
        raise ValueError("no vacancy index specified; use --index or --index-file")

    result: list[int] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def _charge_states(value) -> tuple[list[int], bool]:
    """Return charge states and whether their task names need a ``_q`` suffix."""
    if value is None:
        return [0], False
    result: list[int] = []
    for charge in value:
        if int(charge) != charge:
            raise ValueError("charge states must be integers")
        if int(charge) not in result:
            result.append(int(charge))
    if not result:
        raise ValueError("at least one charge state is required")
    return result, True


def _validate_supercell(supercell) -> tuple[int, int, int]:
    if len(supercell) != 3 or any(int(size) < 1 for size in supercell):
        raise ValueError("supercell must be three positive integers")
    return (int(supercell[0]), int(supercell[1]), int(supercell[2]))


def _resolve(job: Path, value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else job / path


def _set_charge(inputs: dict[str, Any], charge: int) -> None:
    """Apply the ABACUS electron-count convention for a defect charge."""
    inputs.pop("nelec_delta", None)
    if charge:
        inputs["nelec_delta"] = -charge


def _register_prepare_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the vacancy preparation stage."""
    parser.add_argument(
        "-j",
        "--job",
        type=Path,
        required=True,
        help="ABACUS input directory used to prepare the vacancy calculations.",
    )
    parser.add_argument(
        "-s",
        "--supercell",
        type=int,
        nargs=3,
        default=[1, 1, 1],
        help="Supercell size, default: 1 1 1.",
    )
    parser.add_argument(
        "-i",
        "--index",
        type=int,
        nargs="+",
        default=None,
        help="1-based indices of the atoms to remove.",
    )
    parser.add_argument(
        "--index-file",
        default=None,
        help="File whose first line lists the atom indices to remove (overrides --index).",
    )
    parser.add_argument(
        "-q",
        "--charge",
        type=int,
        nargs="+",
        default=None,
        help="Charge states generated for every vacancy. Positive values remove "
        "electrons. Without this option only the neutral state is generated.",
    )
    parser.add_argument(
        "--out-pot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write out_pot 2 electrostatic-potential cubes for final SCF jobs (default: enabled).",
    )
    parser.add_argument(
        "--relax-cell",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Relax the host and defect cells. The default fixes the cell of the "
        "input supercell so pristine and defect calculations share a lattice.",
    )
    parser.add_argument(
        "--cal-reference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Calculate reference elemental crystal energies (default: enabled).",
    )
    parser.add_argument(
        "--ref-dir",
        default="ref_element",
        help="Directory for the reference elemental crystal jobs, relative to JOB.",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=100,
        help="Maximum number of relaxation steps, default: 100.",
    )
    parser.add_argument(
        "--force-thr-ev",
        type=float,
        default=0.01,
        help="Force convergence threshold in eV/Angstrom, default: 0.01.",
    )
    parser.add_argument(
        "--stress-thr-kbar",
        type=float,
        default=0.5,
        help="Stress convergence threshold in kBar, default: 0.5.",
    )
    parser.add_argument(
        "--relax-kspacing",
        type=float,
        default=None,
        help="Override kspacing for the relaxation jobs.",
    )
    parser.add_argument(
        "--scf-kspacing",
        type=float,
        default=None,
        help="Override kspacing for the final SCF jobs.",
    )
    parser.add_argument(
        "--override",
        action="store_true",
        help="Replace existing generated vacancy directories.",
    )


def _register_postprocess_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the vacancy postprocessing stage."""
    parser.add_argument(
        "-j",
        "--job",
        type=Path,
        required=True,
        help="Directory containing the prepared vacancy calculations.",
    )
    parser.add_argument(
        "-v",
        "--version",
        default=default_version(),
        help="ABACUS version used for the calculations.",
    )
    parser.add_argument(
        "--ref-dir",
        default=None,
        help="Directory with reference elemental crystal jobs; defaults to the manifest value.",
    )
    parser.add_argument(
        "--ref-file",
        default="ref_energy.txt",
        help="Reference atom energy file (element energy per atom), relative to JOB.",
    )
    parser.add_argument(
        "--correction",
        choices=("efnv", "none"),
        default="efnv",
        help="Finite-size charge correction for charged states, default: efnv.",
    )
    parser.add_argument(
        "--dielectric",
        type=_json_argument,
        default=None,
        metavar="JSON",
        help="Dielectric tensor as JSON: a scalar, three diagonal values or a "
        "flat/3x3 matrix. Required for charged eFNV corrections unless "
        "--dielectric-results is used.",
    )
    parser.add_argument(
        "--dielectric-results",
        type=Path,
        default=None,
        help="dielectric_results.json written by 'workflow dielectric'.",
    )
    parser.add_argument(
        "--vbm",
        type=float,
        default=None,
        help="Absolute VBM energy in eV. When omitted, charged states read the "
        "pristine final_scf eigenvalue table automatically.",
    )
    parser.add_argument(
        "--fermi-level",
        type=float,
        default=0.0,
        help="Fermi level relative to the VBM in eV, default: 0.",
    )
    parser.add_argument(
        "--defect-region-radius",
        type=float,
        default=None,
        help="Radius in Angstrom outside which atomic-site potentials are sampled. "
        "Defaults to the supercell Wigner-Seitz radius.",
    )
    parser.add_argument(
        "--excluded-indices",
        type=int,
        nargs="+",
        default=None,
        metavar="INDEX",
        help="One-based defect-cube atom indices excluded from potential sampling.",
    )
    parser.add_argument(
        "--site-radius",
        type=float,
        default=None,
        help="Outer radius in Angstrom for each atomic-site potential average. "
        "Defaults to an adaptive grid/nearest-neighbour radius.",
    )
    parser.add_argument(
        "--site-inner-radius",
        type=float,
        default=None,
        help="Inner radius in Angstrom for each site-potential shell. The default "
        "is 55 percent of the adaptive outer radius.",
    )
    parser.add_argument(
        "--ewald-accuracy",
        type=float,
        default=15.0,
        help="Accuracy parameter of the anisotropic Ewald sums, default: 15.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="vacancy_results.json",
        help="Output JSON filename, relative to JOB by default.",
    )


def _write_final_scf(job: Path, destination: Path, scf_inputs, structure, kpoint_file) -> None:
    """Write a final-SCF job whose STRU is produced from the relaxed structure."""
    destination.mkdir(parents=True, exist_ok=True)
    WriteInput(scf_inputs, str(destination / "INPUT"))
    copy_referenced_files(structure, job, destination, kpoint=kpoint_file)


def prepare(args: argparse.Namespace) -> int:
    """Prepare pristine, charged/neutral defect, and reference calculations."""
    job = Path(args.job).absolute()
    if not job.is_dir():
        raise RuntimeError(f"job directory does not exist: {job}")
    supercell = _validate_supercell(args.supercell)
    indices = _vacancy_indices(args.index, args.index_file)
    charges, charge_suffix = _charge_states(getattr(args, "charge", None))

    inputs, stru_filename, structure = read_job_structure(job)
    for index in indices:
        if index < 1 or index > structure.natoms:
            raise ValueError(f"vacancy index {index} is out of range for {structure.natoms} atoms")

    relax_inputs = deepcopy(inputs)
    relax_inputs["calculation"] = "cell-relax" if getattr(args, "relax_cell", False) else "relax"
    relax_inputs["relax_method"] = "cg"
    relax_inputs["symmetry"] = 0
    relax_inputs["relax_nmax"] = args.max_step
    relax_inputs["force_thr_ev"] = args.force_thr_ev
    relax_inputs["stress_thr"] = args.stress_thr_kbar
    relax_inputs["cal_force"] = 1
    if relax_inputs["calculation"] == "cell-relax":
        relax_inputs["cal_stress"] = 1
    if args.relax_kspacing is not None:
        relax_inputs["kspacing"] = args.relax_kspacing

    scf_inputs = deepcopy(inputs)
    scf_inputs["calculation"] = "scf"
    scf_inputs["out_app_flag"] = 0
    if getattr(args, "out_pot", True):
        scf_inputs["out_pot"] = 2
    else:
        scf_inputs.pop("out_pot", None)
    if args.scf_kspacing is not None:
        scf_inputs["kspacing"] = args.scf_kspacing

    reference_inputs = deepcopy(relax_inputs)
    reference_inputs["calculation"] = "cell-relax"
    reference_inputs["cal_stress"] = 1
    _set_charge(reference_inputs, 0)

    kpoint_file = kpoint_filename(job, inputs)

    element_pp: dict[str, str] = {}
    element_orb: dict[str, str] = {}
    for element, pp, orb in zip(structure.elements, structure.pps, structure.orbs):
        if element is None:
            continue
        if pp is not None:
            element_pp.setdefault(element, pp)
        if orb is not None:
            element_orb.setdefault(element, orb)

    supercell_structure = structure.supercell(list(supercell))
    points: list[dict[str, Any]] = []
    defects: list[dict[str, Any]] = []
    for index in indices:
        element = cast(AbacusATOM, structure[index - 1]).element
        base_name = f"vacancy_defect_{index}_{element}_{supercell[0]}_{supercell[1]}_{supercell[2]}"
        fractional = [float(value) for value in structure.coords_direct[index - 1]]
        point_id = len(points)
        point_tasks = []
        for charge in charges:
            name = f"{base_name}_q{charge}" if charge_suffix else base_name
            task = {
                "name": name,
                "index": index,
                "element": element,
                "charge": charge,
                "point": point_id,
            }
            defects.append(task)
            point_tasks.append(name)
        points.append(
            {
                "name": point_tasks[0],
                "index": index,
                "element": element,
                "fractional": fractional,
                "charges": list(charges),
                "task_names": point_tasks,
            }
        )

    ref_dir = _resolve(job, args.ref_dir)
    names = [_ORIGINAL_TASK] + [defect["name"] for defect in defects]
    if args.cal_reference:
        names += [
            f"{args.ref_dir}/{element}"
            for element in sorted({point["element"] for point in points})
        ]
    clear_generated_jobs(job, names, override=args.override)

    cli_output(f"  job: {job}")
    cli_output(f"  supercell: {supercell[0]} {supercell[1]} {supercell[2]}")
    cli_output(f"  vacancy indices: {', '.join(str(index) for index in indices)}")
    cli_output(f"  charge states: {', '.join(str(charge) for charge in charges)}")

    original_relax_inputs = deepcopy(relax_inputs)
    _set_charge(original_relax_inputs, 0)
    original_scf_inputs = deepcopy(scf_inputs)
    _set_charge(original_scf_inputs, 0)
    write_abacus_job(
        original_relax_inputs,
        supercell_structure,
        job,
        job / _ORIGINAL_TASK,
        stru_filename=stru_filename,
        kpoint=kpoint_file,
    )
    _write_final_scf(
        job,
        job / _ORIGINAL_TASK / "final_scf",
        original_scf_inputs,
        supercell_structure,
        kpoint_file,
    )
    cli_output(f"  prepared {_ORIGINAL_TASK}")

    for defect in defects:
        task_name = defect["name"]
        state_relax_inputs = deepcopy(relax_inputs)
        state_scf_inputs = deepcopy(scf_inputs)
        _set_charge(state_relax_inputs, int(defect["charge"]))
        _set_charge(state_scf_inputs, int(defect["charge"]))
        defect_structure = set_atom_empty(supercell_structure, defect["index"] - 1)
        write_abacus_job(
            state_relax_inputs,
            defect_structure,
            job,
            job / task_name,
            stru_filename=stru_filename,
            kpoint=kpoint_file,
        )
        _write_final_scf(
            job,
            job / task_name / "final_scf",
            state_scf_inputs,
            defect_structure,
            kpoint_file,
        )
        cli_output(f"  prepared {task_name}")

    if args.cal_reference:
        for element in sorted({point["element"] for point in points}):
            crystal = build_elemental_crystal(
                element, element_pp.get(element), element_orb.get(element)
            )
            write_abacus_job(
                reference_inputs,
                crystal,
                job,
                ref_dir / element,
                stru_filename=stru_filename,
                kpoint=kpoint_file,
            )
            cli_output(f"  prepared reference {element}")

    write_manifest(
        job,
        "vacancy",
        tasks=names,
        points=points,
        defects=defects,
        supercell=list(supercell),
        charges=charges,
        stru_filename=stru_filename,
        ref_dir=args.ref_dir,
        cal_reference=bool(args.cal_reference),
        out_pot=bool(getattr(args, "out_pot", True)),
        relax_cell=bool(getattr(args, "relax_cell", False)),
    )
    return 0


def _read_energy(job: Path, version: str) -> float:
    """Read one zero-width Kohn-Sham energy in eV from an ABACUS job."""
    sigma0 = read_sigma0_energy(job)
    if sigma0 is not None:
        return sigma0
    from abacustools.data.abacus_result import get_result_from_job

    result = get_result_from_job(str(job), param_names=["energy"], version=version)
    energy = result.get("energy")
    if energy is None or not math.isfinite(energy):
        raise RuntimeError(f"energy was not found in the output: {job}")
    return float(energy)


def _read_reference_energies(
    job: Path, ref_dir: Path, ref_file: Path, stru_filename: str, version: str
) -> dict[str, float]:
    """Read reference atom energies from a file and reference crystal jobs."""
    energies: dict[str, float] = {}
    if ref_file.is_file():
        for line in ref_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            label, value = line.split()
            energies[label] = float(value)

    if ref_dir.is_dir():
        for element_dir in sorted(path for path in ref_dir.iterdir() if path.is_dir()):
            crystal = AbacusSTRU.read(str(element_dir / stru_filename))
            if crystal is None:
                raise RuntimeError(f"failed to read reference structure: {element_dir}")
            element = crystal.elements[0]
            if element is None:
                raise RuntimeError(f"could not determine the element of {element_dir}")
            energies[element] = _read_energy(element_dir, version) / crystal.natoms
    return energies


def _potential_file(task: Path) -> Path:
    """Find the electrostatic-potential cube of a final SCF task."""
    inputs = ReadInput(str(task / "INPUT"))
    if not inputs:
        raise FileNotFoundError(f"could not read ABACUS INPUT: {task / 'INPUT'}")
    outdir = output_directory(task, inputs)
    try:
        found = grid_files(outdir, "potential_es")
    except GridFileError as error:
        raise FileNotFoundError(
            "could not find an electrostatic-potential cube in "
            f"{outdir}; expected ElecStaticPot.cube, potes.cube or pot_es.cube "
            "and out_pot 2 in the final SCF INPUT"
        ) from error
    return found[0].path


def _read_potential(task: Path) -> tuple[Potential, Path]:
    """Read an ABACUS electrostatic-potential cube."""
    path = _potential_file(task)
    try:
        return read_abacus_efnv_potential(path), path
    except (OSError, ValueError, IndexError) as error:
        raise ValueError(
            f"could not read the electrostatic-potential cube {path}: {error}. "
            "Use out_app_flag 0 so the cube contains one frame."
        ) from error


def _vacancy_fractional(job: Path, point: dict[str, Any], stru_filename: str) -> np.ndarray:
    """Return the vacancy position in the common supercell."""
    stored = point.get("fractional")
    if stored is not None:
        fractional = np.asarray(stored, dtype=float)
    else:
        structure = AbacusSTRU.read(str(job / _ORIGINAL_TASK / stru_filename))
        if structure is None:
            raise FileNotFoundError(
                f"could not read the prepared pristine structure: "
                f"{job / _ORIGINAL_TASK / stru_filename}"
            )
        index = int(point["index"]) - 1
        if index < 0 or index >= structure.natoms:
            raise ValueError(f"vacancy index {index + 1} is outside the pristine supercell")
        fractional = np.asarray(structure.coords_direct[index], dtype=float)
    if fractional.shape != (3,) or not np.all(np.isfinite(fractional)):
        raise ValueError("the vacancy fractional coordinate is invalid")
    return fractional


def _efnv_for_task(
    job: Path,
    task_name: str,
    point: dict[str, Any],
    charge: int,
    *,
    stru_filename: str,
    dielectric: np.ndarray,
    defect_region_radius: float | None,
    excluded_indices: list[int],
    site_radius: float | None,
    site_inner_radius: float | None,
    ewald_accuracy: float,
) -> tuple[EfnvCorrection, Path, Path]:
    """Compute the eFNV correction from a defect and pristine final SCF."""
    defect_potential, defect_file = _read_potential(job / task_name / "final_scf")
    bulk_potential, bulk_file = _read_potential(job / _ORIGINAL_TASK / "final_scf")
    element = str(point["element"])
    if element not in atomic_numbers:
        raise ValueError(f"unknown vacancy element: {element}")
    try:
        correction = efnv_correction_energy(
            defect_potential,
            bulk_potential,
            charge=charge,
            dielectric=dielectric,
            vacancy_fractional=_vacancy_fractional(job, point, stru_filename),
            vacancy_atomic_number=int(atomic_numbers[element]),
            defect_region_radius=defect_region_radius,
            excluded_indices=excluded_indices,
            site_radius=site_radius,
            site_inner_radius=site_inner_radius,
            ewald_accuracy=ewald_accuracy,
        )
    except ValueError as error:
        raise ValueError(f"{task_name}: eFNV correction failed: {error}") from error
    return correction, defect_file, bulk_file


def _defect_states(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return defect tasks from new and legacy vacancy manifests."""
    defects = manifest.get("defects")
    if isinstance(defects, list) and defects:
        return [dict(item) for item in defects]
    states = []
    for point_index, point in enumerate(manifest.get("points", [])):
        if "name" not in point:
            raise RuntimeError("legacy vacancy manifest point has no task name; re-run prepare")
        states.append(
            {
                "name": point["name"],
                "index": point["index"],
                "element": point["element"],
                "charge": 0,
                "point": point_index,
            }
        )
    return states


def _dielectric_from_args(
    args: argparse.Namespace,
    job: Path,
    *,
    needed: bool,
) -> np.ndarray | None:
    """Resolve and validate the dielectric tensor of an eFNV correction."""
    direct = getattr(args, "dielectric", None)
    results = getattr(args, "dielectric_results", None)
    if direct is not None and results is not None:
        raise ValueError(
            "give the dielectric tensor either with --dielectric or with "
            "--dielectric-results, not both"
        )
    if not needed:
        return None
    if direct is None and results is None:
        raise ValueError(
            "charged eFNV corrections need a dielectric tensor, given with "
            "--dielectric or --dielectric-results"
        )
    if results is not None:
        return dielectric_tensor_from_results(_resolve(job, results))
    return dielectric_tensor(direct)


def postprocess(args: argparse.Namespace) -> int:
    """Compute neutral and charged vacancy formation energies and write JSON."""
    job = Path(args.job).absolute()
    if not job.is_dir():
        raise RuntimeError(f"job directory does not exist: {job}")

    manifest = read_manifest(job, "vacancy", required_tasks=[])
    points = manifest.get("points", [])
    states = _defect_states(manifest)
    if not points or not states:
        raise RuntimeError("the vacancy manifest does not contain any defect tasks")

    supercell = manifest.get("supercell", [1, 1, 1])
    supercell_factor = int(supercell[0]) * int(supercell[1]) * int(supercell[2])
    stru_filename = manifest.get("stru_filename", "STRU")
    correction_mode = getattr(args, "correction", "efnv")
    fermi_level = float(getattr(args, "fermi_level", 0.0))
    if not math.isfinite(fermi_level):
        raise ValueError("--fermi-level must be finite")

    ref_dir_value = (
        args.ref_dir if args.ref_dir is not None else manifest.get("ref_dir", "ref_element")
    )
    ref_dir = _resolve(job, ref_dir_value)
    ref_file = _resolve(job, args.ref_file)
    reference_energies = _read_reference_energies(
        job, ref_dir, ref_file, stru_filename, args.version
    )

    charged = any(int(state.get("charge", 0)) != 0 for state in states)
    vbm = getattr(args, "vbm", None)
    band_edges = None
    if charged and vbm is None:
        band_edges = read_band_edges(job / _ORIGINAL_TASK / "final_scf")
        vbm = band_edges.vbm_ev
    dielectric = _dielectric_from_args(
        args,
        job,
        needed=bool(charged and correction_mode == "efnv"),
    )
    excluded = [int(index) - 1 for index in (getattr(args, "excluded_indices", None) or [])]
    if any(index < 0 for index in excluded):
        raise ValueError("--excluded-indices uses one-based positive atom indices")
    ewald_accuracy = float(getattr(args, "ewald_accuracy", 15.0))
    site_inner_radius = getattr(args, "site_inner_radius", None)

    original_energy = _read_energy(job / _ORIGINAL_TASK / "final_scf", args.version)
    cli_output(f"  original supercell energy: {original_energy:.8f} eV")
    if vbm is not None:
        cli_output(f"  VBM: {float(vbm):.8f} eV (absolute ABACUS energy)")
        cli_output(f"  Fermi level: {fermi_level:.8f} eV above the VBM")

    results: dict[str, Any] = {}
    for state in states:
        name = str(state["name"])
        charge = int(state.get("charge", 0))
        point = points[int(state.get("point", 0))]
        element = str(point["element"])
        if element not in reference_energies:
            raise RuntimeError(f"no reference atom energy for element {element}")
        defect_energy = _read_energy(job / name / "final_scf", args.version)
        raw_energy = vacancy_formation_energy(
            defect_energy,
            original_energy,
            supercell_factor,
            reference_energies[element],
        )
        correction = None
        correction_energy = 0.0
        defect_potential_file = None
        bulk_potential_file = None
        if charge != 0 and correction_mode == "efnv":
            assert dielectric is not None
            correction, defect_potential_file, bulk_potential_file = _efnv_for_task(
                job,
                name,
                point,
                charge,
                stru_filename=stru_filename,
                dielectric=dielectric,
                defect_region_radius=getattr(args, "defect_region_radius", None),
                excluded_indices=excluded,
                site_radius=getattr(args, "site_radius", None),
                site_inner_radius=site_inner_radius,
                ewald_accuracy=ewald_accuracy,
            )
            correction_energy = correction.correction_energy_ev
        formation_energy = vacancy_formation_energy(
            defect_energy,
            original_energy,
            supercell_factor,
            reference_energies[element],
            charge=charge,
            vbm_ev=vbm,
            fermi_level_ev=fermi_level,
            finite_size_correction_ev=correction_energy,
        )
        fermi_term = (
            float(charge) * (float(vbm) + fermi_level) if charge != 0 and vbm is not None else 0.0
        )
        result: dict[str, Any] = {
            "element": element,
            "index": point["index"],
            "charge": charge,
            "defect_energy_ev": defect_energy,
            "reference_atom_energy_ev": reference_energies[element],
            "raw_formation_energy_ev": raw_energy,
            "fermi_level_term_ev": fermi_term,
            "finite_size_correction_ev": correction_energy,
            "formation_energy_ev": formation_energy,
            "vacancy_formation_energy": formation_energy,
            "correction_mode": correction_mode,
        }
        if correction is not None:
            result["charge_correction"] = correction.as_dict()
            result["charge_correction"]["defect_potential_file"] = str(defect_potential_file)
            result["charge_correction"]["bulk_potential_file"] = str(bulk_potential_file)
        results[name] = result
        if charge:
            cli_output(
                f"  {name} (q={charge:+d}): E_f = {formation_energy:.6f} eV "
                f"(raw {raw_energy:.6f}, Fermi {fermi_term:+.6f}, "
                f"correction {correction_energy:+.6f})"
            )
        else:
            cli_output(f"  {name}: E_f = {formation_energy:.6f} eV")

    output = Path(args.output)
    if not output.is_absolute():
        output = job / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "workflow": "vacancy",
        "units": {"energy": "eV", "length": "Angstrom"},
        "energy_convention": "E_KS(sigma->0) when available; final total energy fallback",
        "charge_convention": "positive q removes electrons; ABACUS nelec_delta=-q",
        "formation_energy_equation": (
            "E_f(q)=E_defect(q)+mu_removed-E_pristine+q*(E_VBM+E_F)+E_correction"
        ),
        "supercell": list(supercell),
        "supercell_factor": supercell_factor,
        "energy_scope": "total energies of the common supercell",
        "original_energy": original_energy,
        "reference_atom_energies": reference_energies,
        "correction": correction_mode,
        "fermi_level": {
            "vbm_ev": None if vbm is None else float(vbm),
            "fermi_level_relative_to_vbm_ev": fermi_level,
            "vbm_source": (None if band_edges is None else str(band_edges.source)),
            "vbm_explicit": getattr(args, "vbm", None) is not None,
        },
        "dielectric_tensor": None if dielectric is None else dielectric.tolist(),
        "results": results,
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    ref_file.parent.mkdir(parents=True, exist_ok=True)
    ref_file.write_text(
        "".join(f"{element} {energy}\n" for element, energy in sorted(reference_energies.items())),
        encoding="utf-8",
    )

    cli_output(f"  results: {output}")
    cli_output(f"  reference atom energies: {ref_file}")
    return 0


def register_parser(subparsers) -> None:
    """Register the vacancy preparation and postprocessing stages."""
    register_stages(
        subparsers,
        "vacancy",
        "Calculate neutral and charged vacancy formation energies.",
        prepare,
        postprocess,
        _register_prepare_arguments,
        _register_postprocess_arguments,
    )
