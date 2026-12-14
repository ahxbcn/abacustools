"""The ``abacustools workflow run`` local execution command."""

from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path
from typing import Optional

from abacustools.commands.workflow.common import read_manifest, workflow_manifest_path
from abacustools.core.config import CONFIG
from abacustools.core.execution import FORCE_SOCKET_WORKFLOWS, run_workflow_tasks
from abacustools.core.render import cli_output


def _register_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-j", "--job",
        type=Path,
        required=True,
        help="Job directory holding a workflow_<name>.json manifest.",
    )
    parser.add_argument(
        "--workflow",
        help="Workflow name; inferred when the job has exactly one manifest.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "socket", "fileio", "native"),
        default="auto",
        help="Calculation backend, default: auto (socket for eligible groups).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        metavar="PATTERN",
        help="Only run task names matching these shell-style patterns.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip tasks that already hold a converged result.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the grouping and selected backend without running.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the execution report as JSON.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Split a large socket group into sessions of this many tasks.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Socket connection and read timeout in seconds, default: 600.",
    )
    parser.add_argument(
        "--abacus-command",
        help="ABACUS command line; defaults to submission.abacus_command in the config.",
    )
    parser.add_argument(
        "--pseudo-dir",
        type=Path,
        help="Directory holding the pseudopotentials; inferred from the job by default.",
    )
    parser.add_argument(
        "--orbital-dir",
        type=Path,
        help="Directory holding the numerical orbitals; inferred from the job by default.",
    )
    parser.add_argument(
        "--omp-num-threads",
        type=int,
        default=1,
        help="OMP_NUM_THREADS for the abacuslite backends, default: 1.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="ABACUS version hint for reading FileIO results; auto-detected by default.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue with the remaining groups after a failed group.",
    )
    parser.set_defaults(handler=run)


def _normalise_workflow_name(name: str) -> str:
    """Map a command alias to the canonical workflow manifest name."""
    key = name.strip().lower().replace("-", "_")
    return {
        "grueneisen": "gruneisen",
        "qha": "thermodynamics",
        "quasi_harmonic": "thermodynamics",
        "kappa": "thermal_conductivity",
        "magj": "exchange",
    }.get(key, key)


def _resolve_workflow(job: Path, requested: Optional[str]) -> str:
    """Return the workflow name of the manifest to execute."""
    if requested:
        workflow = _normalise_workflow_name(requested)
        path = workflow_manifest_path(job, workflow)
        if not path.is_file():
            raise FileNotFoundError(f"could not find workflow manifest: {path}")
        return workflow

    manifests = sorted(job.glob("workflow_*.json"))
    if not manifests:
        raise FileNotFoundError(
            f"no workflow_*.json manifest found in the job directory: {job}"
        )
    if len(manifests) > 1:
        names = ", ".join(path.name for path in manifests)
        raise RuntimeError(
            "the job has more than one workflow manifest; select one with "
            f"--workflow: {names}"
        )
    try:
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read workflow manifest: {manifests[0]}") from error
    workflow = manifest.get("workflow")
    if not isinstance(workflow, str) or not workflow:
        raise RuntimeError(f"workflow manifest has no workflow name: {manifests[0]}")
    return workflow


def _expand_task_names(job: Path, workflow: str) -> list[str]:
    """Return the concrete task directories of a workflow manifest."""
    manifest = read_manifest(job, workflow, required_tasks=[])
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise RuntimeError(f"workflow manifest has no tasks: {job}")

    if workflow not in {"gruneisen", "thermodynamics"}:
        return [str(task) for task in tasks]

    expanded: list[str] = []
    for volume in tasks:
        volume_name = str(volume)
        volume_job = job / volume_name
        nested = read_manifest(volume_job, "phonon", required_tasks=[])
        nested_tasks = nested.get("tasks")
        if not isinstance(nested_tasks, list) or not nested_tasks:
            raise RuntimeError(
                f"{workflow} volume has no phonon tasks: {volume_job}"
            )
        if workflow == "thermodynamics":
            expanded.append(volume_name)
        expanded.extend(f"{volume_name}/{task}" for task in nested_tasks)
    return expanded


def _filter_tasks(tasks: list[str], patterns: Optional[list[str]]) -> list[str]:
    if not patterns:
        return tasks
    selected = [
        task
        for task in tasks
        if any(fnmatch.fnmatchcase(task, pattern) for pattern in patterns)
    ]
    if not selected:
        raise RuntimeError("no workflow task matched the requested patterns")
    return selected


def run(args: argparse.Namespace) -> int:
    """Execute prepared workflow tasks with a local backend."""
    job = Path(args.job).absolute()
    if not job.is_dir():
        raise RuntimeError(f"workflow job directory does not exist: {job}")

    workflow = _resolve_workflow(job, args.workflow)
    task_names = _filter_tasks(
        _expand_task_names(job, workflow),
        getattr(args, "tasks", None),
    )

    if workflow not in FORCE_SOCKET_WORKFLOWS:
        raise RuntimeError(
            "workflow run currently supports "
            f"{', '.join(sorted(FORCE_SOCKET_WORKFLOWS))}; "
            f"use the prepare/postprocess stages and the existing submission "
            f"scripts for the {workflow!r} workflow"
        )

    command = args.abacus_command
    if command is None:
        command = CONFIG.get("submission", {}).get("abacus_command", "abacus")
    if not isinstance(command, str) or not command.strip():
        command = "abacus"

    profile = None
    needs_abacuslite = args.backend != "native" and not args.dry_run
    if needs_abacuslite:
        from abacustools.integrations.abacuslite import (
            AbacusLiteUnavailableError,
            profile_from_job,
        )

        try:
            profile = profile_from_job(
                job,
                command,
                pseudo_dir=args.pseudo_dir,
                orbital_dir=args.orbital_dir,
                fallback_dir=job / task_names[0],
                omp_num_threads=args.omp_num_threads,
            )
        except AbacusLiteUnavailableError as error:
            raise RuntimeError(str(error)) from error

    report = run_workflow_tasks(
        job,
        workflow,
        task_names,
        profile=profile,
        command=command,
        backend=args.backend,
        resume=args.resume,
        dry_run=args.dry_run,
        chunk_size=args.chunk_size,
        timeout=args.timeout,
        version=args.version,
        keep_going=args.keep_going,
        progress=None if args.as_json else cli_output,
    )

    if args.as_json:
        cli_output(json.dumps(report, indent=2, sort_keys=True))
        return 0

    cli_output(f"  workflow: {workflow}")
    cli_output(f"  job: {job}")
    cli_output(f"  backend: {report['backend']}")
    cli_output(f"  tasks: {report['task_count']}")
    if report["skipped"]:
        cli_output(f"  skipped (converged result.json): {len(report['skipped'])}")
    for group in report["groups"]:
        cli_output(
            f"  group {group['index']}: {len(group['tasks'])} task(s), "
            f"backend={group['backend']}"
            + (f", reason={group['reason']}" if group.get("reason") else "")
        )
        if args.dry_run:
            for task in group.get("planned", []):
                cli_output(f"    {task}")
        for task in group.get("completed", []):
            cli_output(f"    completed: {task}")
        for task in group.get("failed", []):
            cli_output(f"    failed: {task}")
    cli_output(f"  state: {report['state_file']}")
    return 0


def register_parser(subparsers) -> None:
    """Register the ``workflow run`` command."""
    parser = subparsers.add_parser(
        "run",
        help="Execute prepared workflow tasks with a local ASE or ABACUS backend.",
    )
    _register_arguments(parser)


__all__ = ["register_parser", "run"]
