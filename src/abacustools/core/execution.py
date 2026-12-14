"""Execute prepared workflow tasks with local ASE or ABACUS backends.

The prepare stages of the workflows in :mod:`abacustools.commands.workflow`
write one self-contained ABACUS directory per task and record the task names in
a manifest.  Historically the calculations were submitted outside ABACUSTools.
This module adds an optional local executor:

* ``native`` runs the configured ABACUS command in every task directory;
* ``fileio`` runs one ``abacuslite.Abacus`` process per task;
* ``socket`` keeps one ``abacuslite.AbacusSocketIO`` process alive for a group
  of tasks that share the cell, the composition, the initial magnetic moments
  and the electronic-structure settings.

The socket backend is intended for families of force calculations that differ
only in the atomic positions, such as finite displacements, phonon supercells
and vibration tasks.  A new session is started whenever one of those invariants
changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from abacustools.core.job import read_job_structure
from abacustools.data.task_result import (
    read_task_result,
    result_path,
    structure_sha256,
)

#: Workflows whose tasks are force calculations that can share a socket session.
FORCE_SOCKET_WORKFLOWS = frozenset(
    {
        "vibration",
        "fdforce",
        "phonon",
        "thermal_conductivity",
        "gruneisen",
        "thermodynamics",
    }
)

#: INPUT keys that the socket session decides for the whole group.
_GROUP_KEYS = frozenset({"cal_force", "cal_stress"})

#: INPUT keys that do not affect the electronic-structure context of a task.
_SIGNATURE_IGNORED = frozenset(
    {
        "suffix",
        "stru_file",
        "kpoint_file",
        "pseudo_dir",
        "orbital_dir",
        "cal_force",
        "cal_stress",
    }
)


@dataclass(frozen=True)
class TaskSpec:
    """One prepared task and the part of its context a socket session needs."""

    name: str
    directory: Path
    inputs: Mapping[str, Any]
    structure: Any
    signature: tuple[Any, ...]
    needs_forces: bool
    needs_stress: bool
    socket_eligible: bool
    reason: str = ""


@dataclass(frozen=True)
class TaskGroup:
    """Tasks that may share one calculator process."""

    tasks: tuple[TaskSpec, ...]
    eligible: bool
    reason: str = ""

    @property
    def needs_forces(self) -> bool:
        return any(task.needs_forces for task in self.tasks)

    @property
    def needs_stress(self) -> bool:
        return any(task.needs_stress for task in self.tasks)


def _truthy(value: Any) -> bool:
    """Return whether an INPUT value enables a boolean option."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _positive(value: Any) -> bool:
    """Return whether a scalar or vector INPUT value contains a positive number."""
    values = value if isinstance(value, (list, tuple)) else (value,)
    try:
        return any(float(item) > 0 for item in values)
    except (TypeError, ValueError):
        return False


def _freeze(value: Any) -> Any:
    """Return a hashable, comparable representation of an INPUT value."""
    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, np.ndarray):
        return tuple(_freeze(item) for item in value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float, str)) or value is None:
        return value
    return str(value)


def _grouped_species(elements: Sequence[str]) -> tuple[str, ...]:
    """Return the species sequence in the first-occurrence grouping of STRU."""
    order = list(dict.fromkeys(elements))
    return tuple(
        element
        for species in order
        for element in elements
        if element == species
    )


def _has_explicit_kpt(inputs: Mapping[str, Any], directory: Path) -> bool:
    """Return whether the task relies on an explicit KPT file."""
    if _positive(inputs.get("kspacing")):
        return False
    if _truthy(inputs.get("gamma_only")):
        return False
    filename = str(inputs.get("kpoint_file", "KPT"))
    return (directory / filename).is_file()


def _kpt_hash(inputs: Mapping[str, Any], directory: Path) -> Optional[str]:
    """Return the hash of an explicit KPT file, or ``None`` for generated meshes."""
    if not _has_explicit_kpt(inputs, directory):
        return None
    path = directory / str(inputs.get("kpoint_file", "KPT"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalised_settings(
    inputs: Mapping[str, Any],
    directory: Path,
) -> tuple[tuple[str, Any], ...]:
    """Return the INPUT settings that define the socket context of a task."""
    normalised: dict[str, Any] = {}
    for raw_key, raw_value in inputs.items():
        key = str(raw_key).lower()
        if key in _SIGNATURE_IGNORED:
            continue
        if key.startswith("relax_") or key.startswith("md_"):
            continue
        normalised[key] = raw_value

    # The executor forces symmetry off for a position scan that uses a
    # generated k-point mesh.  Normalise the signature in the same way so a
    # task prepared with symmetry 1 can share the session.
    if not _has_explicit_kpt(inputs, directory):
        normalised["symmetry"] = 0

    return tuple(sorted((key, _freeze(value)) for key, value in normalised.items()))


def _task_signature(
    inputs: Mapping[str, Any],
    structure: Any,
    directory: Path,
) -> tuple[Any, ...]:
    """Return the tuple that decides whether two tasks can share a session."""
    cell = np.asarray(structure.cell, dtype=float)
    cell_key = tuple(cell.ravel().tolist())
    elements = tuple(str(element) for element in structure.elements)
    magmoms = tuple(
        round(float(value), 6) for value in (getattr(structure, "atom_mags", None) or ())
    )
    resources = tuple(
        (element, pp, orb)
        for element, pp, orb in zip(
            elements,
            getattr(structure, "pps", ()) or (),
            getattr(structure, "orbs", ()) or (),
        )
    )
    return (
        cell_key,
        _grouped_species(elements),
        magmoms,
        resources,
        _normalised_settings(inputs, directory),
        _kpt_hash(inputs, directory),
    )


def _socket_ineligibility_reason(
    inputs: Mapping[str, Any],
    directory: Path,
) -> str:
    """Return why a task cannot join a socket session, or an empty string."""
    calculation = str(inputs.get("calculation", "scf")).strip().lower()
    if calculation != "scf":
        return f"socket backend requires calculation=scf, got {calculation!r}"

    esolver_type = str(inputs.get("esolver_type", "ksdft")).strip().lower()
    if esolver_type != "ksdft":
        return f"socket backend requires esolver_type=ksdft, got {esolver_type!r}"

    for key in ("berry_phase", "gdir", "out_chg", "out_bandgap"):
        if _truthy(inputs.get(key)):
            return f"socket backend does not support {key}"

    if str(inputs.get("init_chg", "atomic")).strip().lower() == "file":
        return "socket backend does not support init_chg=file"

    if _truthy(inputs.get("symmetry", 1)) and _has_explicit_kpt(inputs, directory):
        return (
            "socket backend forces symmetry=0, but this task uses an explicit "
            "KPT file; prepare it with symmetry 0 or with kspacing/gamma_only"
        )

    return ""


def load_task_specs(
    job: str | Path,
    task_names: Iterable[str],
    *,
    workflow: Optional[str] = None,
) -> list[TaskSpec]:
    """Read the prepared task directories of a workflow manifest."""
    job_path = Path(job).absolute()
    force_workflow = workflow in FORCE_SOCKET_WORKFLOWS
    tasks: list[TaskSpec] = []
    for name in task_names:
        directory = job_path / str(name)
        if not directory.is_dir():
            raise RuntimeError(f"workflow task directory does not exist: {directory}")
        inputs, _, structure = read_job_structure(directory)
        needs_forces = _truthy(inputs.get("cal_force")) or force_workflow
        needs_stress = _truthy(inputs.get("cal_stress")) and not force_workflow
        reason = _socket_ineligibility_reason(inputs, directory)
        if needs_stress and not reason:
            reason = "socket backend does not return stress yet; use fileio or native"
        tasks.append(
            TaskSpec(
                name=str(name),
                directory=directory,
                inputs=inputs,
                structure=structure,
                signature=_task_signature(inputs, structure, directory),
                needs_forces=needs_forces,
                needs_stress=needs_stress,
                socket_eligible=not reason,
                reason=reason,
            )
        )
    return tasks


def _task_order_key(task: TaskSpec) -> tuple[int, str]:
    """Sort equilibrium-like tasks before their displacements."""
    lowered = task.name.lower()
    equilibrium = any(
        marker in lowered
        for marker in ("equilibrium", "/eq", "original", "reference", "/org")
    )
    return (0 if equilibrium else 1, task.name)


def plan_task_groups(tasks: Sequence[TaskSpec]) -> list[TaskGroup]:
    """Group tasks that share every invariant of an ``AbacusSocketIO`` session."""
    buckets: dict[tuple[Any, ...], list[TaskSpec]] = {}
    fallback: list[TaskGroup] = []
    for task in tasks:
        if not task.socket_eligible:
            fallback.append(TaskGroup((task,), False, task.reason))
            continue
        key = (task.signature, task.needs_forces, task.needs_stress)
        buckets.setdefault(key, []).append(task)

    groups = [
        TaskGroup(tuple(sorted(bucket, key=_task_order_key)), True)
        for bucket in buckets.values()
    ]
    groups.extend(fallback)
    return sorted(groups, key=lambda group: group.tasks[0].name)


def _choose_backend(group: TaskGroup, backend: str) -> str:
    """Resolve the requested backend for one group."""
    if backend == "socket":
        if not group.eligible:
            raise RuntimeError(
                f"cannot use the socket backend for {group.tasks[0].name}: {group.reason}"
            )
        return "socket"
    if backend == "fileio":
        return "fileio"
    if backend == "native":
        return "native"
    if backend != "auto":
        raise ValueError(f"unknown workflow backend: {backend!r}")
    return "socket" if group.eligible and len(group.tasks) > 1 else "fileio"


def _session_inputs(group: TaskGroup, task: TaskSpec) -> dict[str, Any]:
    """Return the INPUT used by one socket session."""
    inputs = dict(task.inputs)
    for key in list(inputs):
        lowered = str(key).lower()
        if lowered in _GROUP_KEYS or lowered.startswith("relax_") or lowered.startswith("md_"):
            inputs.pop(key, None)
    inputs["calculation"] = "scf"
    inputs["cal_force"] = 1 if group.needs_forces else 0
    inputs["cal_stress"] = 0
    if not _has_explicit_kpt(inputs, task.directory):
        inputs["symmetry"] = 0
    return inputs


def _state_path(job: Path, workflow: str) -> Path:
    return job / f"run_{workflow}.json"


def _load_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = None
        if isinstance(state, dict):
            state.setdefault("tasks", {})
            return state
    return {"format": 1, "tasks": {}}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    state["updated"] = datetime.now(timezone.utc).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _record(
    state: dict[str, Any],
    task: TaskSpec,
    status: str,
    group_index: int,
    message: Optional[str] = None,
) -> None:
    entry = {
        "status": status,
        "group": int(group_index),
        "directory": str(task.directory),
    }
    if message:
        entry["message"] = str(message)
    state["tasks"][task.name] = entry


def task_complete(task: TaskSpec) -> bool:
    """Return whether a task already holds a converged per-task result."""
    try:
        data = read_task_result(task.directory, inputs=dict(task.inputs))
    except (OSError, ValueError):
        return False
    return data is not None and data.get("converged") is True


def _write_task(
    task: TaskSpec,
    calculator,
    *,
    backend: str,
    converged: Optional[bool],
    normal_end: Optional[bool],
    trajectory: Optional[str | Path] = None,
) -> dict[str, Any]:
    from abacustools.integrations.abacuslite import write_task_result

    return write_task_result(
        result_path(task.directory),
        calculator,
        task=task.name,
        structure_sha256=structure_sha256(task.directory, dict(task.inputs)),
        backend=backend,
        converged=converged,
        normal_end=normal_end,
        trajectory=trajectory,
    )


def _run_socket_group(
    job: Path,
    workflow: str,
    group: TaskGroup,
    profile,
    *,
    index: int,
    timeout: Optional[float],
    state: dict[str, Any],
    state_path: Path,
    progress: Optional[Callable[[str], None]],
) -> None:
    """Run one group in a single ``AbacusSocketIO`` session."""
    from abacustools.integrations.abacuslite import (
        socket_calculator_from_job,
        structure_to_atoms,
    )

    first = group.tasks[0]
    session_dir = job / "_socket" / f"{workflow}-{os.getpid()}-{index:03d}"
    shutil.rmtree(session_dir, ignore_errors=True)
    unixsocket = f"abacustools_{os.getpid()}_{index}"
    session_inputs = _session_inputs(group, first)

    calculator = socket_calculator_from_job(
        first.directory,
        profile,
        directory=session_dir,
        unixsocket=unixsocket,
        timeout=timeout,
        inp=session_inputs,
    )
    with calculator as calculator:
        for task in group.tasks:
            atoms = structure_to_atoms(task.structure)
            atoms.calc = calculator
            if group.needs_forces:
                atoms.get_forces()
            else:
                atoms.get_potential_energy()

            converged = getattr(calculator, "last_scf_converged", None)
            normal_end = converged is True
            _write_task(
                task,
                calculator,
                backend="socket",
                converged=converged,
                normal_end=normal_end,
            )
            success = converged is True
            _record(
                state,
                task,
                "completed" if success else "failed",
                index,
                None if success else "SCF did not converge",
            )
            _write_state(state_path, state)
            if progress is not None:
                progress(f"  {task.name}: {'converged' if success else 'failed'}")
            if not success:
                raise RuntimeError(f"SCF calculation did not converge: {task.name}")


def _run_fileio_group(
    job: Path,
    workflow: str,
    group: TaskGroup,
    profile,
    *,
    index: int,
    version: Optional[str],
    state: dict[str, Any],
    state_path: Path,
    progress: Optional[Callable[[str], None]],
) -> None:
    """Run each task in its own ``abacuslite.Abacus`` process."""
    from abacustools.data.abacus_result import get_result_from_job
    from abacustools.integrations.abacuslite import (
        calculator_from_job,
        structure_to_atoms,
    )

    for task in group.tasks:
        run_directory = task.directory / "abacuslite_run"
        shutil.rmtree(run_directory, ignore_errors=True)
        inputs = dict(task.inputs)
        inputs["cal_force"] = 1 if group.needs_forces else 0
        inputs["cal_stress"] = 0
        calculator = calculator_from_job(
            task.directory,
            profile,
            directory=run_directory,
            inp=inputs,
        )
        atoms = structure_to_atoms(task.structure)
        atoms.calc = calculator
        if group.needs_forces:
            atoms.get_forces()
        else:
            atoms.get_potential_energy()

        try:
            info = get_result_from_job(
                run_directory,
                ["converged", "normal_end"],
                version,
            )
        except (FileNotFoundError, ValueError):
            info = {}
        converged = info.get("converged")
        normal_end = info.get("normal_end")
        _write_task(
            task,
            calculator,
            backend="fileio",
            converged=converged,
            normal_end=normal_end,
        )
        success = converged is True
        _record(
            state,
            task,
            "completed" if success else "failed",
            index,
            None if success else "SCF did not converge",
        )
        _write_state(state_path, state)
        if progress is not None:
            progress(f"  {task.name}: {'converged' if success else 'failed'}")
        if not success:
            raise RuntimeError(f"SCF calculation did not converge: {task.name}")


def _run_native_group(
    group: TaskGroup,
    command: Optional[str],
    *,
    index: int,
    state: dict[str, Any],
    state_path: Path,
    progress: Optional[Callable[[str], None]],
) -> None:
    """Run the configured ABACUS command directly in every task directory."""
    if not command:
        raise ValueError("the native backend requires an ABACUS command")
    parts = shlex.split(command)
    if not parts:
        raise ValueError("the native backend requires a non-empty ABACUS command")
    for task in group.tasks:
        # A stale JSON result would otherwise hide the log produced by this run.
        result_path(task.directory).unlink(missing_ok=True)
        subprocess.run(parts, cwd=task.directory, check=True)
        _record(state, task, "completed", index)
        _write_state(state_path, state)
        if progress is not None:
            progress(f"  {task.name}: finished")


def run_workflow_tasks(
    job: str | Path,
    workflow: str,
    task_names: Iterable[str],
    *,
    profile=None,
    command: Optional[str] = None,
    backend: str = "auto",
    resume: bool = False,
    dry_run: bool = False,
    chunk_size: Optional[int] = None,
    timeout: Optional[float] = None,
    version: Optional[str] = None,
    keep_going: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Execute the prepared tasks of one workflow.

    Args:
        job: Directory holding the workflow manifest and task directories.
        workflow: Workflow name, such as ``"vibration"``.
        task_names: Task paths relative to ``job``.
        profile: ``abacuslite.AbacusProfile`` for the fileio/socket backends.
        command: ABACUS command for the native backend.
        backend: ``auto``, ``socket``, ``fileio`` or ``native``.
        resume: Skip tasks that already hold a converged ``result.json``.
        dry_run: Return the execution plan without starting a calculation.
        chunk_size: Split large socket groups into sessions of this size.
        timeout: Socket connection/read timeout in seconds.
        version: ABACUS version hint used by the fileio result reader.
        keep_going: Continue with the remaining groups after a failure.
        progress: Optional callback receiving one status line per task.

    Returns:
        A JSON-compatible report describing the groups and their status.
    """
    job_path = Path(job).absolute()
    if not job_path.is_dir():
        raise RuntimeError(f"workflow job directory does not exist: {job_path}")

    if workflow not in FORCE_SOCKET_WORKFLOWS:
        raise RuntimeError(
            "workflow run currently supports "
            f"{', '.join(sorted(FORCE_SOCKET_WORKFLOWS))}; "
            f"use the prepare/postprocess stages and the existing submission "
            f"scripts for the {workflow!r} workflow"
        )

    if not dry_run and backend != "native" and profile is None:
        raise ValueError(
            "the FileIO and socket backends require an abacuslite profile"
        )

    tasks = load_task_specs(job_path, task_names, workflow=workflow)
    skipped: list[str] = []
    if resume:
        pending = []
        for task in tasks:
            if task_complete(task):
                skipped.append(task.name)
            else:
                pending.append(task)
        tasks = pending

    groups = plan_task_groups(tasks)
    if chunk_size is not None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        chunked: list[TaskGroup] = []
        for group in groups:
            if group.eligible and len(group.tasks) > chunk_size:
                for start in range(0, len(group.tasks), chunk_size):
                    chunked.append(
                        TaskGroup(
                            group.tasks[start : start + chunk_size],
                            group.eligible,
                            group.reason,
                        )
                    )
            else:
                chunked.append(group)
        groups = chunked

    state_file = _state_path(job_path, workflow)
    state = _load_state(state_file)
    state["workflow"] = workflow

    report: dict[str, Any] = {
        "workflow": workflow,
        "job": str(job_path),
        "backend": backend,
        "state_file": str(state_file),
        "task_count": len(tasks) + len(skipped),
        "skipped": skipped,
        "groups": [],
    }

    for index, group in enumerate(groups):
        selected = _choose_backend(group, backend)
        group_report: dict[str, Any] = {
            "index": index,
            "backend": selected,
            "eligible": group.eligible,
            "reason": group.reason,
            "tasks": [task.name for task in group.tasks],
            "completed": [],
            "failed": [],
        }
        report["groups"].append(group_report)

        if dry_run:
            group_report["planned"] = [task.name for task in group.tasks]
            continue

        try:
            if selected == "socket":
                _run_socket_group(
                    job_path,
                    workflow,
                    group,
                    profile,
                    index=index,
                    timeout=timeout,
                    state=state,
                    state_path=state_file,
                    progress=progress,
                )
            elif selected == "fileio":
                _run_fileio_group(
                    job_path,
                    workflow,
                    group,
                    profile,
                    index=index,
                    version=version,
                    state=state,
                    state_path=state_file,
                    progress=progress,
                )
            else:
                _run_native_group(
                    group,
                    command,
                    index=index,
                    state=state,
                    state_path=state_file,
                    progress=progress,
                )
        except Exception as error:
            group_report["error"] = str(error)
            for task in group.tasks:
                entry = state.get("tasks", {}).get(task.name, {})
                if entry.get("status") == "completed":
                    group_report["completed"].append(task.name)
                else:
                    group_report["failed"].append(task.name)
            _write_state(state_file, state)
            if not keep_going:
                raise
            continue

        group_report["completed"] = [
            task.name
            for task in group.tasks
            if state.get("tasks", {}).get(task.name, {}).get("status") == "completed"
        ]
        group_report["failed"] = [
            task.name
            for task in group.tasks
            if state.get("tasks", {}).get(task.name, {}).get("status") != "completed"
        ]

    _write_state(state_file, state)
    return report


__all__ = [
    "FORCE_SOCKET_WORKFLOWS",
    "TaskGroup",
    "TaskSpec",
    "load_task_specs",
    "plan_task_groups",
    "run_workflow_tasks",
    "task_complete",
]
