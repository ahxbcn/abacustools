"""Finite-difference magnetic Hessians from ABACUS DeltaSpin output.

DeltaSpin constrains atomic magnetic moments through Lagrange multipliers.
The magnetic force table written by ABACUS is the quantity differentiated here;
it is not the atomic ``TOTAL-FORCE`` table. The Hessian therefore has units of
eV/uB^2 and is analysed without the atomic-mass weighting used for phonons.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from abacustools.data.abacus_result import find_job_log


_AXES = ("x", "y", "z")
_SIGNS = (("+", 1.0), ("-", -1.0))
_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?")


def magnetic_axes(nspin: int) -> tuple[str, ...]:
    """Return the magnetic components that ABACUS can constrain."""
    if int(nspin) == 2:
        return ("z",)
    if int(nspin) == 4:
        return _AXES
    raise ValueError("DeltaSpin magnetic Hessians require nspin 2 or 4")


def validate_selected_atoms(
    selected_atoms: Optional[Sequence[int]],
    natoms: int,
) -> list[int]:
    """Validate one-based atom selections and return zero-based indices."""
    if selected_atoms is None:
        return list(range(natoms))
    if not selected_atoms:
        raise ValueError("selected atom indices must not be empty")
    if any(isinstance(index, bool) for index in selected_atoms):
        raise ValueError("atom indices must be positive integers")
    indices = [int(index) for index in selected_atoms]
    if any(index < 1 or index > natoms for index in indices):
        raise ValueError(f"atom indices must be between 1 and {natoms}")
    if len(set(indices)) != len(indices):
        raise ValueError("atom indices must not contain duplicates")
    return sorted(index - 1 for index in indices)


def validate_stepsize(stepsize: float) -> float:
    """Validate a positive magnetic-moment perturbation in uB."""
    value = float(stepsize)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("stepsize must be a positive finite number")
    return value


def moment_vector(moment: Any, nspin: int) -> np.ndarray:
    """Return a magnetic moment as a Cartesian vector in Bohr magnetons."""
    if nspin == 2:
        if isinstance(moment, (list, tuple, np.ndarray)):
            values = np.asarray(moment, dtype=float).reshape(-1)
            if values.size != 1:
                raise ValueError("a collinear moment must be a scalar")
            z = float(values[0])
        else:
            z = float(moment)
        return np.array([0.0, 0.0, z], dtype=float)

    values = np.asarray(moment, dtype=float).reshape(-1)
    if values.size == 1:
        values = np.array([0.0, 0.0, float(values[0])], dtype=float)
    if values.size != 3 or not np.all(np.isfinite(values)):
        raise ValueError("a non-collinear moment must be a scalar or three finite numbers")
    return values


def set_magnetic_target(atom, moment: Sequence[float], nspin: int) -> None:
    """Write a Cartesian target moment into an ``AbacusATOM`` object."""
    values = np.asarray(moment, dtype=float).reshape(-1)
    if values.size != 3 or not np.all(np.isfinite(values)):
        raise ValueError("target moment must contain three finite components")
    if nspin == 2:
        atom.set_atommag(float(values[2]))
    else:
        atom.set_atommag(tuple(float(value) for value in values))


def set_magnetic_constraint(atom, nspin: int) -> None:
    """Constrain the active magnetic components of one atom."""
    if nspin == 2:
        atom.constrain = (False, False, True)
    else:
        atom.constrain = (True, True, True)


def magnetic_components(
    selected_atoms: Sequence[int],
    nspin: int,
) -> list[dict[str, Any]]:
    """Return the ordered component records used by a magnetic Hessian."""
    axes = magnetic_axes(nspin)
    components: list[dict[str, Any]] = []
    for atom_index in selected_atoms:
        for axis in axes:
            components.append(
                {
                    "atom": int(atom_index) + 1,
                    "axis": axis,
                    "axis_index": _AXES.index(axis),
                }
            )
    return components


def magnetic_perturbation_tasks(
    selected_atoms: Sequence[int],
    nspin: int,
    *,
    prefix: str,
) -> list[dict[str, Any]]:
    """Return the central-difference tasks of a magnetic Hessian workflow."""
    tasks: list[dict[str, Any]] = []
    for component in magnetic_components(selected_atoms, nspin):
        for sign, sign_value in _SIGNS:
            atom = int(component["atom"])
            axis = str(component["axis"])
            tasks.append(
                {
                    "task": f"{prefix}/mag_{atom}_{axis}{sign}",
                    "atom": atom,
                    "axis": axis,
                    "axis_index": int(component["axis_index"]),
                    "sign": sign,
                    "sign_value": sign_value,
                }
            )
    return tasks


@dataclass(frozen=True)
class DeltaspinState:
    """Parsed final state of one DeltaSpin calculation.

    Attributes:
        magnetic_force: Printed ``Magnetic force`` values in eV/uB, shape
            ``(natoms, ncomponents)``.
        magnetic_moment: Final ``after-optimization spin`` values in uB, shape
            ``(natoms, ncomponents)``, or ``None`` when that block is absent.
        scf_converged: Whether the ordinary SCF reached its convergence marker.
        lambda_converged: Whether the final DeltaSpin lambda loop converged.
        lambda_steps: Number of inner lambda steps, when reported.
        final_rms: Final DeltaSpin RMS residual in uB, when reported.
    """

    magnetic_force: np.ndarray
    magnetic_moment: Optional[np.ndarray]
    scf_converged: bool
    lambda_converged: bool
    lambda_steps: Optional[int]
    final_rms: Optional[float]


def _to_float(value: str) -> float:
    """Parse an ABACUS floating-point field, including Fortran exponents."""
    return float(value.replace("D", "E").replace("d", "e"))


def _numbers(line: str) -> list[float]:
    """Return all floating-point fields in one log line."""
    return [_to_float(value) for value in _FLOAT_RE.findall(line)]


def _is_separator(line: str) -> bool:
    """Return whether a line is a table separator."""
    stripped = line.strip()
    return bool(stripped) and not stripped.strip("-=+")


def _parse_force_table(
    lines: Sequence[str],
    start: int,
    ncomponents: int,
    natoms: int,
) -> Optional[np.ndarray]:
    """Parse one ``Magnetic force (eV/uB)`` table."""
    rows: list[list[float]] = []
    for line in lines[start + 1 :]:
        if _is_separator(line):
            if rows:
                break
            continue
        fields = line.split()
        if not fields:
            continue
        try:
            values = [_to_float(value) for value in fields[1:]]
        except ValueError:
            if rows:
                break
            continue
        if len(values) < ncomponents:
            if rows:
                break
            continue
        rows.append(values[-ncomponents:])
        if len(rows) == natoms:
            break
    if len(rows) != natoms:
        return None
    return np.asarray(rows, dtype=float)


def _parse_atom_table(
    lines: Sequence[str],
    start: int,
    ncomponents: int,
    natoms: int,
) -> Optional[np.ndarray]:
    """Parse a ``print_2d`` block whose rows begin with ``ATOM``."""
    rows: list[list[float]] = []
    for line in lines[start + 1 :]:
        fields = line.split()
        if not fields:
            continue
        if fields[0].upper() != "ATOM":
            if rows:
                break
            continue
        try:
            values = [_to_float(value) for value in fields[2:]]
        except ValueError:
            if rows:
                break
            continue
        if len(values) != ncomponents:
            if rows:
                break
            continue
        rows.append(values)
        if len(rows) == natoms:
            break
    if len(rows) != natoms:
        return None
    return np.asarray(rows, dtype=float)


def read_deltaspin_state(
    job: Path,
    *,
    nspin: int,
    natoms: int,
) -> DeltaspinState:
    """Read the final DeltaSpin magnetic force and convergence state."""
    ncomponents = len(magnetic_axes(nspin))
    log_path = find_job_log(str(job))
    if log_path is None:
        raise FileNotFoundError(f"could not find an ABACUS running log in {job}")
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()

    force_tables: list[np.ndarray] = []
    for index, line in enumerate(lines):
        if "magnetic force (ev/ub)" not in line.lower():
            continue
        table = _parse_force_table(lines, index, ncomponents, natoms)
        if table is not None:
            force_tables.append(table)
    if not force_tables:
        raise RuntimeError(
            f"could not find a complete Magnetic force (eV/uB) table in {log_path}"
        )

    moment: Optional[np.ndarray] = None
    moment_headers = [
        index
        for index, line in enumerate(lines)
        if "after-optimization spin (ub)" in line.lower()
    ]
    for index in reversed(moment_headers):
        table = _parse_atom_table(lines, index, ncomponents, natoms)
        if table is not None:
            moment = table
            break

    lambda_converged = False
    lambda_steps: Optional[int] = None
    final_rms: Optional[float] = None
    for line in lines:
        lower = line.lower()
        if "deltaspin:" in lower and "lambda loop" in lower:
            if "converged" in lower:
                lambda_converged = True
            elif "reached max steps" in lower or "reached maximum" in lower:
                lambda_converged = False
        inner = re.search(r"inner steps\s*=\s*(\d+)", lower)
        if inner is not None:
            lambda_steps = int(inner.group(1))
        maximum = re.search(r"max steps\s*\(\s*(\d+)\s*\)", lower)
        if maximum is not None:
            lambda_steps = int(maximum.group(1))
        rms = re.search(r"\brms\s*(?:<=|=|<)\s*([-+0-9.eEdD]+)", line, re.IGNORECASE)
        if rms is not None:
            try:
                final_rms = _to_float(rms.group(1))
            except ValueError:
                pass

    scf_converged = any(
        "#scf is converged#" in line.lower() or "scf is converged" in line.lower()
        for line in lines
    )
    return DeltaspinState(
        magnetic_force=force_tables[-1],
        magnetic_moment=moment,
        scf_converged=scf_converged,
        lambda_converged=lambda_converged,
        lambda_steps=lambda_steps,
        final_rms=final_rms,
    )


@dataclass(frozen=True)
class MagneticHessian:
    """A symmetrized constrained magnetic Hessian.

    Attributes:
        hessian: Symmetrized matrix in eV/uB^2.
        components: Ordered records describing every Hessian row and column.
        stepsize: Magnetic-moment perturbation in uB.
        force_sign: Sign ``s`` in ``H = s d(q)/dM``.
        asymmetry_max: Largest raw asymmetry before symmetrization.
    """

    hessian: np.ndarray
    components: tuple[dict[str, Any], ...]
    stepsize: float
    force_sign: float
    asymmetry_max: float

    @classmethod
    def from_force_sets(
        cls,
        force_sets: dict[str, np.ndarray],
        tasks: Sequence[dict[str, Any]],
        components: Sequence[dict[str, Any]],
        stepsize: float,
        *,
        force_sign: float = -1.0,
        natoms: Optional[int] = None,
    ) -> "MagneticHessian":
        """Build a Hessian from central differences of magnetic forces."""
        step = validate_stepsize(stepsize)
        sign = float(force_sign)
        if sign not in (-1.0, 1.0):
            raise ValueError("force_sign must be -1 or 1")
        component_list = tuple(dict(item) for item in components)
        if not component_list:
            raise ValueError("at least one magnetic component is required")
        selected_max = max(int(item["atom"]) for item in component_list)
        if natoms is None:
            natoms = selected_max
        else:
            natoms = int(natoms)
        if natoms < selected_max:
            raise ValueError("natoms must cover every selected magnetic atom")
        axes = tuple(
            dict.fromkeys(str(item["axis"]) for item in component_list)
        )
        if axes not in (("z",), _AXES):
            raise ValueError("magnetic component axes must be z or x, y, z")
        axis_columns = {axis: index for index, axis in enumerate(axes)}
        if any(str(item["axis"]) not in axis_columns for item in component_list):
            raise ValueError("magnetic components use inconsistent axes")

        grouped: dict[tuple[int, str], dict[str, str]] = {}
        for item in tasks:
            key = (int(item["atom"]), str(item["axis"]))
            grouped.setdefault(key, {})[str(item["sign"])] = str(item["task"])

        dimension = len(component_list)
        hessian = np.zeros((dimension, dimension), dtype=float)
        for column, item in enumerate(component_list):
            key = (int(item["atom"]), str(item["axis"]))
            signs = grouped.get(key)
            if signs is None or set(signs) != {"+", "-"}:
                raise RuntimeError(
                    f"magnetic component atom {key[0]} {key[1]} needs plus and minus tasks"
                )
            try:
                plus = np.asarray(force_sets[signs["+"]], dtype=float)
                minus = np.asarray(force_sets[signs["-"]], dtype=float)
            except KeyError as error:
                raise RuntimeError(f"missing magnetic force set: {error.args[0]}") from error
            expected = (natoms, len(axes))
            if plus.shape != expected or minus.shape != expected:
                raise RuntimeError(
                    "magnetic force arrays must have shape "
                    f"{expected}, got {plus.shape} and {minus.shape}"
                )
            if not np.all(np.isfinite(plus)) or not np.all(np.isfinite(minus)):
                raise RuntimeError("magnetic force arrays contain non-finite values")

            difference = plus - minus
            values = np.asarray(
                [
                    difference[int(other["atom"]) - 1, axis_columns[str(other["axis"])]]
                    for other in component_list
                ],
                dtype=float,
            )
            hessian[:, column] = sign * values / (2.0 * step)

        if not np.all(np.isfinite(hessian)):
            raise RuntimeError("magnetic Hessian contains non-finite values")
        asymmetry = float(np.max(np.abs(hessian - hessian.T)))
        hessian = 0.5 * (hessian + hessian.T)
        return cls(
            hessian=hessian,
            components=component_list,
            stepsize=step,
            force_sign=sign,
            asymmetry_max=asymmetry,
        )

    @property
    def eigenvalues(self) -> np.ndarray:
        """Return the Hessian eigenvalues in eV/uB^2."""
        return np.linalg.eigvalsh(self.hessian)

    @property
    def eigenvectors(self) -> np.ndarray:
        """Return the orthonormal eigenvectors as columns."""
        return np.linalg.eigh(self.hessian)[1]

    def negative_modes(self, tolerance: float = 1.0e-6) -> list[int]:
        """Return the zero-based indices of modes below ``-tolerance``."""
        values = self.eigenvalues
        return [int(index) for index in np.flatnonzero(values < -abs(float(tolerance)))]

    def zero_modes(self, tolerance: float = 1.0e-6) -> list[int]:
        """Return the zero-based indices of modes within ``tolerance`` of zero."""
        values = self.eigenvalues
        return [int(index) for index in np.flatnonzero(np.abs(values) <= abs(float(tolerance)))]

    def is_stable(self, tolerance: float = 1.0e-6) -> bool:
        """Return whether no mode is negative beyond ``tolerance``."""
        return not self.negative_modes(tolerance)

    def summary(self, tolerance: float = 1.0e-6) -> list[dict[str, Any]]:
        """Return one record per mode with eigenvalue, vector and classification."""
        values = self.eigenvalues
        vectors = self.eigenvectors
        records: list[dict[str, Any]] = []
        for index, value in enumerate(values):
            if value < -abs(float(tolerance)):
                classification = "unstable"
            elif abs(value) <= abs(float(tolerance)):
                classification = "zero"
            else:
                classification = "stable"
            records.append(
                {
                    "mode": index + 1,
                    "eigenvalue": float(value),
                    "eigenvalue_unit": "eV/uB^2",
                    "classification": classification,
                    "vector": [float(item) for item in vectors[:, index]],
                }
            )
        return records


def max_abs(values: Iterable[float]) -> float:
    """Return the largest absolute value, or zero for an empty input."""
    array = np.asarray(list(values), dtype=float)
    return 0.0 if array.size == 0 else float(np.max(np.abs(array)))
