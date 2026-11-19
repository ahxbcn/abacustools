"""The ``abacustools workflow maghessian`` workflow."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from abacustools.core.job import read_job_structure
from abacustools.core.render import cli_output
from abacustools.core.submission import generate_workflow_submission
from abacustools.data.magnetic_hessian import (
    MagneticHessian,
    magnetic_axes,
    magnetic_components,
    magnetic_perturbation_tasks,
    max_abs,
    moment_vector,
    read_deltaspin_state,
    set_magnetic_constraint,
    set_magnetic_target,
    validate_selected_atoms,
    validate_stepsize,
)
from abacustools.data.versions import default_version
from abacustools.io.abacus import IsEnabled

from .common import (
    clear_generated_jobs,
    kpoint_filename,
    read_manifest,
    register_stages,
    resolve_output,
    write_abacus_job,
    write_manifest,
)


_ROOT = "maghess"
_SCF_DIRECTORY = f"{_ROOT}/SCF"
_EQUILIBRIUM_TASK = f"{_SCF_DIRECTORY}/eq"
_DEFAULT_SCF_THRESHOLD = 1.0e-7
_DEFAULT_SC_THRESHOLD = 1.0e-6


def _register_prepare_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments for magnetic Hessian preparation."""
    parser.add_argument(
        "-j", "--job",
        type=Path,
        required=True,
        help="ABACUS DeltaSpin job directory used as the reference.",
    )
    parser.add_argument(
        "-s", "--stepsize",
        type=float,
        default=0.02,
        help="Magnetic-moment perturbation in uB, default: 0.02.",
    )
    parser.add_argument(
        "-i", "--index",
        dest="selected_atoms",
        type=int,
        nargs="+",
        help="One-based atom indices to perturb; by default all atoms are used.",
    )
    parser.add_argument(
        "--scf-thr",
        type=float,
        default=None,
        help="Override the SCF threshold of generated jobs.",
    )
    parser.add_argument(
        "--sc-thr",
        type=float,
        default=None,
        help="Override the DeltaSpin magnetic-moment convergence threshold.",
    )
    parser.add_argument(
        "--hessian-sign",
        type=float,
        choices=(-1.0, 1.0),
        default=-1.0,
        help=(
            "Sign s in H = s d(q)/dM, where q is the printed magnetic force. "
            "The default -1 follows the current DeltaSpin convention; calibrate "
            "it for the ABACUS version being used."
        ),
    )
    parser.add_argument(
        "--override",
        action="store_true",
        help="Replace the existing generated maghess directory.",
    )
    submission = parser.add_mutually_exclusive_group()
    submission.add_argument(
        "--submit-script",
        dest="generate_scripts",
        action="store_true",
        help="Generate configured task and workflow submission scripts.",
    )
    submission.add_argument(
        "--no-submit-script",
        dest="generate_scripts",
        action="store_false",
        help="Do not generate submission scripts, overriding the config default.",
    )
    parser.set_defaults(generate_scripts=None)
    parser.add_argument(
        "--submission-type",
        "--submit-type",
        dest="submission_type",
        help="Submission template type from the config, such as local, slurm, pbs, or lsf.",
    )
    parser.add_argument(
        "--abacus-command",
        help="ABACUS command used in generated scripts; otherwise use the config default.",
    )


def _register_postprocess_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments for magnetic Hessian postprocessing."""
    parser.add_argument(
        "-j", "--job",
        type=Path,
        required=True,
        help="Directory containing the prepared magnetic Hessian calculations.",
    )
    parser.add_argument(
        "-v", "--version",
        default=default_version(),
        help="ABACUS version used for the calculations.",
    )
    parser.add_argument(
        "--stationarity-tol",
        type=float,
        default=1.0e-3,
        help="Maximum equilibrium magnetic force for a stationary state, in eV/uB.",
    )
    parser.add_argument(
        "--eigen-tol",
        type=float,
        default=1.0e-6,
        help="Absolute eigenvalue tolerance for zero modes, in eV/uB^2.",
    )
    parser.add_argument(
        "--target-tol",
        type=float,
        default=1.0e-4,
        help="Maximum allowed target-moment residual in uB.",
    )
    parser.add_argument(
        "--allow-unconverged",
        action="store_true",
        help="Build the Hessian even when a task did not report full convergence.",
    )
    parser.add_argument(
        "--allow-nonstationary",
        action="store_true",
        help="Build the Hessian even when the equilibrium magnetic force is not zero.",
    )
    parser.add_argument(
        "-o", "--output",
        default="maghessian_results.json",
        help="Output JSON filename, relative to JOB by default.",
    )


def _read_nspin(inputs: dict[str, Any]) -> int:
    """Read and validate the spin mode of a DeltaSpin reference job."""
    value = inputs.get("nspin", 1)
    try:
        nspin = int(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"cannot read nspin from INPUT: {value!r}") from error
    if nspin not in (2, 4):
        raise RuntimeError(
            "the magnetic Hessian workflow requires nspin 2 or 4, "
            f"found nspin {nspin}"
        )
    return nspin


def _validate_deltaspin_inputs(inputs: dict[str, Any], nspin: int) -> None:
    """Reject input combinations that do not define a full constrained Hessian."""
    if not IsEnabled(inputs.get("sc_mag_switch")):
        raise RuntimeError("INPUT must enable sc_mag_switch for a magnetic Hessian")
    if IsEnabled(inputs.get("sc_direction_only")):
        raise RuntimeError(
            "sc_direction_only=1 gives only a transverse projected response; "
            "use the full component constraint for this workflow"
        )
    strategy = str(inputs.get("sc_lambda_strategy", "bfgs")).strip().lower()
    if strategy not in {"bfgs", "bfgs2"}:
        raise RuntimeError(
            "the magnetic Hessian workflow needs a lambda-solving strategy; "
            f"unsupported sc_lambda_strategy={strategy!r} (use bfgs or bfgs2)"
        )
    if nspin == 4 and not (
        IsEnabled(inputs.get("noncolin")) or IsEnabled(inputs.get("lspinorb"))
    ):
        raise RuntimeError(
            "nspin=4 magnetic Hessians need noncolin=1 or lspinorb=1 for "
            "three-component target moments"
        )


def _prepared_inputs(
    inputs: dict[str, Any],
    *,
    scf_thr: Any,
    sc_thr: Any,
) -> dict[str, Any]:
    """Return the single-point INPUT used by every generated task."""
    prepared = deepcopy(inputs)
    prepared["calculation"] = "scf"
    prepared["cal_force"] = 0
    prepared["cal_stress"] = 0
    prepared["sc_mag_switch"] = 1
    prepared["sc_direction_only"] = 0
    prepared["sc_lambda_strategy"] = str(inputs.get("sc_lambda_strategy", "bfgs"))

    if scf_thr is None:
        try:
            current = float(prepared.get("scf_thr", _DEFAULT_SCF_THRESHOLD))
        except (TypeError, ValueError):
            current = _DEFAULT_SCF_THRESHOLD
        prepared["scf_thr"] = min(current, _DEFAULT_SCF_THRESHOLD)
    else:
        prepared["scf_thr"] = float(scf_thr)

    if sc_thr is None:
        try:
            current = float(prepared.get("sc_thr", _DEFAULT_SC_THRESHOLD))
        except (TypeError, ValueError):
            current = _DEFAULT_SC_THRESHOLD
        prepared["sc_thr"] = min(current, _DEFAULT_SC_THRESHOLD)
    else:
        prepared["sc_thr"] = float(sc_thr)
    return prepared


def _lambda_vector(atom, nspin: int) -> list[float]:
    """Return the initial lambda of an atom as a three-component vector."""
    value = atom.lambda_
    if value is None:
        return [0.0, 0.0, 0.0]
    values = np.asarray(value, dtype=float).reshape(-1)
    if nspin == 2:
        if values.size == 1:
            return [0.0, 0.0, float(values[0])]
        if values.size == 3:
            return [0.0, 0.0, float(values[2])]
    if values.size == 1:
        return [0.0, 0.0, float(values[0])]
    if values.size == 3:
        return [float(item) for item in values]
    raise ValueError("lambda must be a scalar or three components")


def _prepared_structure(structure, selected_atoms: list[int], nspin: int):
    """Return a structure with selected atoms constrained to explicit vectors."""
    prepared = deepcopy(structure)
    for atom_index in selected_atoms:
        atom = prepared.atoms[atom_index]
        moment = moment_vector(atom.atommag, nspin)
        set_magnetic_target(atom, moment, nspin)
        set_magnetic_constraint(atom, nspin)
    return prepared


def prepare(args: argparse.Namespace) -> int:
    """Prepare equilibrium and magnetic-moment perturbation calculations."""
    job = Path(args.job).absolute()
    if not job.is_dir():
        raise RuntimeError(f"job directory does not exist: {job}")
    stepsize = validate_stepsize(args.stepsize)

    inputs, stru_filename, structure = read_job_structure(job)
    nspin = _read_nspin(inputs)
    _validate_deltaspin_inputs(inputs, nspin)
    selected_atoms = validate_selected_atoms(args.selected_atoms, structure.natoms)
    if not selected_atoms:
        raise ValueError("no atom is selected for the magnetic Hessian")

    baseline_moments = np.asarray(
        [moment_vector(atom.atommag, nspin) for atom in structure.atoms],
        dtype=float,
    )
    baseline_lambda = [_lambda_vector(atom, nspin) for atom in structure.atoms]
    components = magnetic_components(selected_atoms, nspin)
    tasks = magnetic_perturbation_tasks(
        selected_atoms,
        nspin,
        prefix=_SCF_DIRECTORY,
    )
    task_names = [_EQUILIBRIUM_TASK] + [item["task"] for item in tasks]

    prepared_inputs = _prepared_inputs(
        inputs,
        scf_thr=getattr(args, "scf_thr", None),
        sc_thr=getattr(args, "sc_thr", None),
    )
    kpoint_file = kpoint_filename(job, inputs)
    clear_generated_jobs(job, [_ROOT], override=args.override)

    equilibrium = _prepared_structure(structure, selected_atoms, nspin)
    write_abacus_job(
        prepared_inputs,
        equilibrium,
        job,
        job / _EQUILIBRIUM_TASK,
        stru_filename=stru_filename,
        kpoint=kpoint_file,
    )
    cli_output(f"  prepared {_EQUILIBRIUM_TASK}")

    perturbations: list[dict[str, Any]] = []
    for item in tasks:
        target = baseline_moments.copy()
        atom_index = int(item["atom"]) - 1
        axis_index = int(item["axis_index"])
        target[atom_index, axis_index] += (
            float(item["sign_value"]) * stepsize
        )
        displaced = _prepared_structure(structure, selected_atoms, nspin)
        set_magnetic_target(displaced.atoms[atom_index], target[atom_index], nspin)
        write_abacus_job(
            prepared_inputs,
            displaced,
            job,
            job / str(item["task"]),
            stru_filename=stru_filename,
            kpoint=kpoint_file,
        )
        record = dict(item)
        record["target_moment"] = [float(value) for value in target[atom_index]]
        perturbations.append(record)
        cli_output(f"  prepared {item['task']}")

    submission = generate_workflow_submission(
        job,
        _ROOT,
        task_names,
        submission_type=getattr(args, "submission_type", None),
        generate=getattr(args, "generate_scripts", None),
        abacus_command=getattr(args, "abacus_command", None),
    )
    if submission is not None:
        cli_output(f"  submission type: {submission['type']}")
        cli_output(f"  workflow script: {submission['workflow_script']}")

    manifest = {
        "tasks": task_names,
        "equilibrium_task": _EQUILIBRIUM_TASK,
        "stepsize": stepsize,
        "step_unit": "mu_B",
        "nspin": nspin,
        "selected_atoms": [index + 1 for index in selected_atoms],
        "components": components,
        "baseline_moments": baseline_moments.tolist(),
        "baseline_lambda": baseline_lambda,
        "perturbations": perturbations,
        "hessian_sign": float(args.hessian_sign),
        "hessian_sign_convention": "H = sign * d(printed magnetic force)/dM",
    }
    if submission is not None:
        manifest["submission"] = submission
    write_manifest(job, "maghessian", **manifest)

    cli_output(f"  job: {job}")
    cli_output(f"  nspin: {nspin}")
    cli_output(f"  selected atoms: {', '.join(str(index + 1) for index in selected_atoms)}")
    cli_output(f"  magnetic-moment step: {stepsize} uB")
    cli_output(f"  generated calculations: {len(task_names)}")
    return 0


def _manifest_components(manifest: dict[str, Any], nspin: int, natoms: int) -> list[dict[str, Any]]:
    """Validate and return the component records of a manifest."""
    components = manifest.get("components")
    if not isinstance(components, list) or not components:
        raise RuntimeError("maghessian workflow manifest has no magnetic components")
    expected = magnetic_components(
        [int(index) - 1 for index in manifest.get("selected_atoms", [])],
        nspin,
    )
    try:
        normalized = [
            {
                "atom": int(item["atom"]),
                "axis": str(item["axis"]),
                "axis_index": int(item["axis_index"]),
            }
            for item in components
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("maghessian workflow manifest has invalid components") from error
    if normalized != expected:
        raise RuntimeError(
            "maghessian workflow manifest components do not match selected atoms"
        )
    if any(item["atom"] < 1 or item["atom"] > natoms for item in normalized):
        raise RuntimeError("maghessian workflow manifest has an out-of-range atom")
    return normalized


def _manifest_perturbations(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate and index the perturbation records of a manifest."""
    entries = manifest.get("perturbations")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("maghessian workflow manifest has no perturbations")
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise RuntimeError("maghessian workflow manifest has an invalid perturbation")
        task = entry.get("task")
        if not isinstance(task, str) or not task:
            raise RuntimeError("maghessian workflow manifest has an invalid perturbation task")
        result[task] = entry
    return result


def _target_for(
    baseline: np.ndarray,
    entry: dict[str, Any],
    stepsize: float,
) -> np.ndarray:
    """Return the full target-moment array of one perturbation task."""
    target = baseline.copy()
    atom = int(entry["atom"]) - 1
    axis = int(entry["axis_index"])
    target[atom, axis] += float(entry["sign_value"]) * stepsize
    return target


def _target_residual(
    moment: np.ndarray | None,
    target: np.ndarray,
    components: Sequence[dict[str, Any]],
    axes: tuple[str, ...],
) -> float | None:
    """Return the maximum target residual for constrained components only."""
    if moment is None:
        return None
    moment_values = np.asarray(moment, dtype=float)
    target_values = np.asarray(target, dtype=float)
    moment_columns = {axis: index for index, axis in enumerate(axes)}
    residuals = [
        abs(
            float(moment_values[int(item["atom"]) - 1, moment_columns[str(item["axis"])]])
            - float(target_values[int(item["atom"]) - 1, int(item["axis_index"])])
        )
        for item in components
    ]
    if not residuals:
        return None
    return max(residuals)


def postprocess(args: argparse.Namespace) -> int:
    """Build and analyse the magnetic Hessian from prepared DeltaSpin jobs."""
    job = Path(args.job).absolute()
    if not job.is_dir():
        raise RuntimeError(f"job directory does not exist: {job}")
    stationarity_tol = float(args.stationarity_tol)
    eigen_tol = float(args.eigen_tol)
    target_tol = float(args.target_tol)
    if stationarity_tol < 0.0 or not np.isfinite(stationarity_tol):
        raise ValueError("stationarity_tol must be a non-negative finite number")
    if eigen_tol < 0.0 or not np.isfinite(eigen_tol):
        raise ValueError("eigen_tol must be a non-negative finite number")
    if target_tol < 0.0 or not np.isfinite(target_tol):
        raise ValueError("target_tol must be a non-negative finite number")

    _, _, structure = read_job_structure(job)
    manifest = read_manifest(job, "maghessian", [_EQUILIBRIUM_TASK])
    try:
        nspin = int(manifest["nspin"])
        stepsize = validate_stepsize(float(manifest["stepsize"]))
        hessian_sign = float(manifest["hessian_sign"])
        baseline = np.asarray(manifest["baseline_moments"], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("maghessian workflow manifest has invalid metadata") from error
    if nspin not in (2, 4):
        raise RuntimeError("maghessian workflow manifest has an invalid nspin")
    if baseline.shape != (structure.natoms, 3):
        raise RuntimeError("maghessian workflow manifest has invalid baseline moments")

    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(task, str) for task in tasks):
        raise RuntimeError("maghessian workflow manifest has invalid tasks")
    read_manifest(job, "maghessian", tasks)
    components = _manifest_components(manifest, nspin, structure.natoms)
    perturbations = _manifest_perturbations(manifest)
    if set(perturbations) != set(tasks) - {_EQUILIBRIUM_TASK}:
        raise RuntimeError(
            "maghessian workflow manifest perturbations do not match its tasks"
        )

    states = {
        task: read_deltaspin_state(
            job / task,
            nspin=nspin,
            natoms=structure.natoms,
        )
        for task in tasks
    }
    axes = magnetic_axes(nspin)
    warnings: list[str] = []
    convergence: dict[str, dict[str, Any]] = {}
    residuals: dict[str, float | None] = {}
    for task, state in states.items():
        convergence[task] = {
            "scf_converged": state.scf_converged,
            "lambda_converged": state.lambda_converged,
            "lambda_steps": state.lambda_steps,
            "final_rms": state.final_rms,
        }
        if not state.scf_converged or not state.lambda_converged:
            message = f"{task} did not report both SCF and DeltaSpin lambda convergence"
            if not args.allow_unconverged:
                raise RuntimeError(message)
            warnings.append(message)
        target = (
            baseline
            if task == _EQUILIBRIUM_TASK
            else _target_for(baseline, perturbations[task], stepsize)
        )
        residual = _target_residual(
            state.magnetic_moment,
            target,
            components,
            axes,
        )
        residuals[task] = residual
        if residual is not None and residual > target_tol:
            message = (
                f"{task} final magnetic moment differs from its target by "
                f"{residual:.6g} uB"
            )
            if not args.allow_unconverged:
                raise RuntimeError(message)
            warnings.append(message)

    equilibrium_force = states[_EQUILIBRIUM_TASK].magnetic_force
    equilibrium_max = max_abs(equilibrium_force.reshape(-1))
    stationary = equilibrium_max <= stationarity_tol
    if not stationary:
        message = (
            "the equilibrium magnetic force is not zero within "
            f"{stationarity_tol:g} eV/uB"
        )
        if not args.allow_nonstationary:
            raise RuntimeError(message)
        warnings.append(message)

    force_sets = {task: state.magnetic_force for task, state in states.items()}
    hessian = MagneticHessian.from_force_sets(
        force_sets,
        tasks=[perturbations[task] for task in tasks[1:]],
        components=components,
        stepsize=stepsize,
        force_sign=hessian_sign,
        natoms=structure.natoms,
    )
    eigenvalues = hessian.eigenvalues
    negative = [index + 1 for index in hessian.negative_modes(eigen_tol)]
    zero = [index + 1 for index in hessian.zero_modes(eigen_tol)]
    result = {
        "workflow": "maghessian",
        "nspin": nspin,
        "selected_atoms": [int(item) for item in manifest.get("selected_atoms", [])],
        "stepsize": stepsize,
        "step_unit": "mu_B",
        "hessian_sign": hessian_sign,
        "hessian_sign_convention": "H = sign * d(printed magnetic force)/dM",
        "components": components,
        "hessian": hessian.hessian.tolist(),
        "hessian_unit": "eV/uB^2",
        "asymmetry_max": hessian.asymmetry_max,
        "eigenvalues": eigenvalues.tolist(),
        "eigenvectors": hessian.eigenvectors.tolist(),
        "modes": hessian.summary(eigen_tol),
        "stable": hessian.is_stable(eigen_tol),
        "negative_modes": negative,
        "zero_modes": zero,
        "stationarity": {
            "max_abs_magnetic_force": equilibrium_max,
            "unit": "eV/uB",
            "stationary": stationary,
        },
        "convergence": convergence,
        "target_residuals": residuals,
        "warnings": warnings,
    }
    output = resolve_output(job, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    cli_output(f"  job: {job}")
    cli_output(f"  magnetic Hessian: {hessian.hessian.shape[0]} x {hessian.hessian.shape[1]}")
    cli_output(f"  stable: {result['stable']}")
    cli_output(f"  negative modes: {', '.join(str(index) for index in negative) or 'none'}")
    cli_output(f"  zero modes: {', '.join(str(index) for index in zero) or 'none'}")
    cli_output(f"  results: {output}")
    return 0


def register_parser(subparsers) -> None:
    """Register the magnetic Hessian preparation and postprocessing stages."""
    register_stages(
        subparsers,
        "maghessian",
        "Calculate a constrained magnetic Hessian with finite differences.",
        prepare,
        postprocess,
        _register_prepare_arguments,
        _register_postprocess_arguments,
    )
