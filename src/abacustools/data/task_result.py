"""Read the per-task JSON results written by the optional ASE backends.

The socket and FileIO workflow backends write one ``result.json`` next to the
prepared ABACUS task directory.  The file keeps the result in the units that
the rest of ABACUSTools already uses for forces and energies, so a postprocess
stage can consume it without starting ABACUS again.

Only a few keys are shared with the running-log reader: ``energy``, ``force``,
``converged`` and ``normal_end``.  Stress is stored in eV/Angstrom^3 by the ASE
backends, while :func:`abacustools.data.abacus_result.get_result_from_job`
returns the ABACUS-printed tensor in kBar, so the stress conversion stays
inside this module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

RESULT_FILENAME = "result.json"

#: 1 eV/Angstrom^3 in kBar.
EV_PER_ANGSTROM3_TO_KBAR = 1602.1757722389546


def result_path(job: str | Path) -> Path:
    """Return the ``result.json`` path of one task directory."""
    return Path(job) / RESULT_FILENAME


def structure_path(job: str | Path, inputs: Optional[dict[str, Any]] = None) -> Path:
    """Return the structure file referenced by a task's INPUT."""
    directory = Path(job)
    if inputs is None:
        try:
            from abacustools.core.job import read_job_input

            inputs = read_job_input(directory)
        except (FileNotFoundError, OSError, ValueError):
            inputs = {}
    filename = str(inputs.get("stru_file", "STRU"))
    path = Path(filename).expanduser()
    return path if path.is_absolute() else directory / path


def structure_sha256(
    job: str | Path,
    inputs: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Return the SHA-256 of the task structure, or ``None`` when absent."""
    path = structure_path(job, inputs)
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalise_stress(value: Any, unit: Optional[str]) -> Any:
    """Convert a stored stress to the 3x3 kBar convention of ABACUSTools.

    ``result.json`` stores the ASE physical stress: a Voigt-6 or 3x3 tensor in
    eV/Angstrom^3.  ABACUS prints the opposite sign in kBar, and the running-log
    reader keeps that convention.  A file that already declares ``kBar`` is
    assumed to follow the ABACUS convention and is returned unchanged.
    """
    if value is None:
        return None
    tensor = np.asarray(value, dtype=float)
    if tensor.shape == (6,):
        xx, yy, zz, yz, xz, xy = tensor
        tensor = np.array(
            [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]],
            dtype=float,
        )
    elif tensor.shape != (3, 3):
        raise ValueError(
            "stress in result.json must be a Voigt-6 vector or a 3x3 matrix"
        )
    if not np.all(np.isfinite(tensor)):
        raise ValueError("stress in result.json contains non-finite values")
    if str(unit or "").strip().lower() in {"kbar", "k_bar"}:
        return tensor.tolist()
    return (-tensor * EV_PER_ANGSTROM3_TO_KBAR).tolist()


def read_task_result(
    job: str | Path,
    *,
    inputs: Optional[dict[str, Any]] = None,
    verify_structure: bool = True,
) -> Optional[dict[str, Any]]:
    """Read one task's ``result.json``.

    Args:
        job: Task directory holding the file.
        inputs: Parsed INPUT of the task, used to locate its structure file.
        verify_structure: Reject a result whose recorded structure hash does
            not match the structure currently in the task directory.

    Returns:
        The decoded mapping, or ``None`` when the file is absent or stale.

    Raises:
        ValueError: When the file exists but is not a JSON object.
    """
    path = result_path(job)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read task result: {path}") from error
    if not isinstance(data, dict):
        raise ValueError(f"task result is not a JSON object: {path}")

    if verify_structure:
        expected = data.get("structure_sha256")
        if expected is not None:
            actual = structure_sha256(job, inputs)
            if actual is not None and str(expected) != actual:
                # A prepared task directory was regenerated after this result
                # was written.  Treat it as absent so the caller falls back to
                # the ABACUS output files (or reports the task as unfinished).
                return None
    return data


def get_result_from_task(
    job: str | Path,
    param_names: Optional[Sequence[str]],
    version: Optional[str] = None,
    *,
    inputs: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Collect results from ``result.json``, falling back to ABACUS output.

    The signature mirrors :func:`abacustools.data.abacus_result.get_result_from_job`
    so the existing workflow readers can switch to this function without
    changing their call sites.
    """
    data = read_task_result(job, inputs=inputs)
    if data is None:
        from abacustools.data.abacus_result import get_result_from_job

        return get_result_from_job(job, param_names, version)

    names: Iterable[str]
    if param_names is None:
        names = tuple(data)
    else:
        names = tuple(param_names)

    result: dict[str, Any] = {}
    for name in names:
        if name == "stress":
            result[name] = _normalise_stress(
                data.get("stress"),
                data.get("stress_unit"),
            )
        else:
            result[name] = data.get(name)
    return result


__all__ = [
    "EV_PER_ANGSTROM3_TO_KBAR",
    "RESULT_FILENAME",
    "get_result_from_task",
    "read_task_result",
    "result_path",
    "structure_path",
    "structure_sha256",
]
