"""Tests for the finite-difference magnetic Hessian workflow."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from abacustools.commands.workflow import maghessian as maghessian_workflow
from abacustools.data.magnetic_hessian import (
    DeltaspinState,
    MagneticHessian,
    magnetic_components,
    magnetic_perturbation_tasks,
    read_deltaspin_state,
)


def _job_with_log(tmp_path: Path, log_text: str, *, nspin: int = 4) -> Path:
    (tmp_path / "INPUT").write_text(
        "INPUT_PARAMETERS\n"
        "suffix ABACUS\n"
        "calculation scf\n"
        f"nspin {nspin}\n",
        encoding="utf-8",
    )
    output = tmp_path / "OUT.ABACUS"
    output.mkdir()
    (output / "running_scf.log").write_text(log_text, encoding="utf-8")
    return tmp_path


def _state_log(*, converged: bool = True) -> str:
    marker = (
        "DeltaSpin: lambda loop converged ( RMS < 1.0e-06 ), inner steps = 4"
        if converged
        else "DeltaSpin: lambda loop reached max steps ( 100 ), RMS = 1.0e-02"
    )
    return f"""\
#SCF IS CONVERGED#
{marker}
 after-optimization spin (uB): (print in the inner loop):
 ATOM      1         0.0000000000         0.0000000000         2.0000000000
 ATOM      2         0.0000000000         0.0000000000        -2.0000000000

 Magnetic force (eV/uB)                    x                    y                    z
 -------------------------------------------------------------------------
 Fe1         0.1000000000         0.2000000000         0.3000000000
 Fe2        -0.1000000000        -0.2000000000        -0.3000000000
 -------------------------------------------------------------------------
"""


def test_read_deltaspin_state_reads_force_moment_and_convergence(tmp_path: Path) -> None:
    job = _job_with_log(tmp_path, _state_log())

    state = read_deltaspin_state(job, nspin=4, natoms=2)

    assert state.scf_converged
    assert state.lambda_converged
    assert state.lambda_steps == 4
    assert state.final_rms == pytest.approx(1.0e-6)
    np.testing.assert_allclose(
        state.magnetic_force,
        [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]],
    )
    np.testing.assert_allclose(
        state.magnetic_moment,
        [[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]],
    )


def test_read_deltaspin_state_reads_collinear_force(tmp_path: Path) -> None:
    log = """\
#SCF IS CONVERGED#
 DeltaSpin: lambda loop converged ( RMS < 1.0e-06 ), inner steps = 2
 after-optimization spin (uB): (print in the inner loop):
 ATOM      1         1.5000000000
 Magnetic force (eV/uB)
 --------------------
 Fe1         0.2500000000
 --------------------
"""
    job = _job_with_log(tmp_path, log, nspin=2)

    state = read_deltaspin_state(job, nspin=2, natoms=1)

    np.testing.assert_allclose(state.magnetic_force, [[0.25]])
    np.testing.assert_allclose(state.magnetic_moment, [[1.5]])


def test_read_deltaspin_state_marks_max_steps_as_unconverged(tmp_path: Path) -> None:
    job = _job_with_log(tmp_path, _state_log(converged=False))

    state = read_deltaspin_state(job, nspin=4, natoms=2)

    assert state.scf_converged
    assert not state.lambda_converged
    assert state.lambda_steps == 100


def test_collinear_components_use_the_cartesian_z_index() -> None:
    components = magnetic_components([0], 2)

    assert components == [{"atom": 1, "axis": "z", "axis_index": 2}]

def test_magnetic_task_names_describe_the_perturbed_moment() -> None:
    tasks = magnetic_perturbation_tasks([0, 1], 4, prefix="maghess/SCF")

    assert [item["task"] for item in tasks] == [
        "maghess/SCF/mag_1_x+",
        "maghess/SCF/mag_1_x-",
        "maghess/SCF/mag_1_y+",
        "maghess/SCF/mag_1_y-",
        "maghess/SCF/mag_1_z+",
        "maghess/SCF/mag_1_z-",
        "maghess/SCF/mag_2_x+",
        "maghess/SCF/mag_2_x-",
        "maghess/SCF/mag_2_y+",
        "maghess/SCF/mag_2_y-",
        "maghess/SCF/mag_2_z+",
        "maghess/SCF/mag_2_z-",
    ]


def test_magnetic_hessian_uses_central_force_difference() -> None:
    components = magnetic_components([0], 4)
    tasks = magnetic_perturbation_tasks([0], 4, prefix="maghess/SCF")
    true_hessian = np.diag([2.0, 3.0, 4.0])
    step = 0.02
    force_sets: dict[str, np.ndarray] = {}
    for task in tasks:
        axis = int(task["axis_index"])
        sign = float(task["sign_value"])
        force_sets[task["task"]] = (-true_hessian[:, axis] * sign * step).reshape(1, 3)

    hessian = MagneticHessian.from_force_sets(
        force_sets,
        tasks,
        components,
        step,
        force_sign=-1.0,
    )

    np.testing.assert_allclose(hessian.hessian, true_hessian)
    assert hessian.asymmetry_max == pytest.approx(0.0)
    assert hessian.is_stable()


def test_magnetic_hessian_reports_a_negative_mode() -> None:
    components = magnetic_components([0], 4)
    tasks = magnetic_perturbation_tasks([0], 4, prefix="maghess/SCF")
    true_hessian = np.diag([-1.0, 2.0, 3.0])
    step = 0.02
    force_sets: dict[str, np.ndarray] = {}
    for task in tasks:
        axis = int(task["axis_index"])
        sign = float(task["sign_value"])
        force_sets[task["task"]] = (-true_hessian[:, axis] * sign * step).reshape(1, 3)

    hessian = MagneticHessian.from_force_sets(
        force_sets,
        tasks,
        components,
        step,
        force_sign=-1.0,
    )

    assert not hessian.is_stable()
    assert hessian.negative_modes() == [0]


def test_magnetic_hessian_accepts_full_arrays_for_a_partial_selection() -> None:
    components = magnetic_components([1], 4)
    tasks = magnetic_perturbation_tasks([1], 4, prefix="maghess/SCF")
    true_hessian = np.diag([2.0, 3.0, 4.0])
    step = 0.02
    force_sets: dict[str, np.ndarray] = {}
    for task in tasks:
        axis = int(task["axis_index"])
        sign = float(task["sign_value"])
        force = np.zeros((2, 3))
        force[1] = -true_hessian[:, axis] * sign * step
        force_sets[task["task"]] = force

    hessian = MagneticHessian.from_force_sets(
        force_sets,
        tasks,
        components,
        step,
        force_sign=-1.0,
        natoms=2,
    )

    np.testing.assert_allclose(hessian.hessian, true_hessian)

def test_target_residual_checks_only_selected_components() -> None:
    moment = np.array([[0.0], [0.7225]])
    target = np.array([[9.0, 9.0, 9.0], [0.0, 0.0, 0.7225001]])
    components = [{"atom": 2, "axis": "z", "axis_index": 2}]

    residual = maghessian_workflow._target_residual(
        moment,
        target,
        components,
        ("z",),
    )

    assert residual == pytest.approx(1.0e-7)

def _reference_job(tmp_path: Path) -> Path:
    (tmp_path / "INPUT").write_text(
        "INPUT_PARAMETERS\n"
        "suffix ABACUS\n"
        "calculation scf\n"
        "basis_type lcao\n"
        "gamma_only 1\n"
        "nspin 4\n"
        "noncolin 1\n"
        "sc_mag_switch 1\n"
        "sc_lambda_strategy bfgs\n"
        "scf_thr 1e-5\n"
        "sc_thr 1e-6\n",
        encoding="utf-8",
    )
    (tmp_path / "STRU").write_text(
        "ATOMIC_SPECIES\n"
        "Fe 55.845 Fe.upf\n"
        "\n"
        "LATTICE_CONSTANT\n"
        "1.8897261254578281\n"
        "\n"
        "LATTICE_VECTORS\n"
        "2.86 0 0\n"
        "0 2.86 0\n"
        "0 0 2.86\n"
        "\n"
        "ATOMIC_POSITIONS\n"
        "Cartesian\n"
        "\n"
        "Fe\n"
        "0.0\n"
        "1\n"
        "0.0 0.0 0.0 mag 0.0 0.0 2.0 sc 1 1 1 lambda 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    (tmp_path / "Fe.upf").write_text("dummy", encoding="utf-8")
    return tmp_path


def _two_atom_reference_job(tmp_path: Path) -> Path:
    job = _reference_job(tmp_path)
    (job / "STRU").write_text(
        "ATOMIC_SPECIES\n"
        "Fe 55.845 Fe.upf\n"
        "\n"
        "LATTICE_CONSTANT\n"
        "1.8897261254578281\n"
        "\n"
        "LATTICE_VECTORS\n"
        "2.86 0 0\n"
        "0 2.86 0\n"
        "0 0 2.86\n"
        "\n"
        "ATOMIC_POSITIONS\n"
        "Cartesian\n"
        "\n"
        "Fe\n"
        "0.0\n"
        "2\n"
        "0.0 0.0 0.0 mag 0.0 0.0 2.0 sc 1 1 1 lambda 0.0 0.0 0.0\n"
        "1.0 0.0 0.0 mag 0.0 0.0 0.0 sc 0 0 0 lambda 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    return job

def _prepare_args(job: Path) -> Namespace:
    return Namespace(
        job=job,
        stepsize=0.02,
        selected_atoms=[1],
        scf_thr=None,
        sc_thr=None,
        hessian_sign=-1.0,
        override=False,
        generate_scripts=None,
        submission_type=None,
        abacus_command=None,
    )


def test_prepare_writes_named_magnetic_tasks(tmp_path: Path) -> None:
    job = _reference_job(tmp_path)

    assert maghessian_workflow.prepare(_prepare_args(job)) == 0

    manifest = json.loads((job / "workflow_maghessian.json").read_text(encoding="utf-8"))
    assert manifest["equilibrium_task"] == "maghess/SCF/eq"
    assert len(manifest["tasks"]) == 7
    assert manifest["tasks"][1] == "maghess/SCF/mag_1_x+"
    assert (job / "maghess/SCF/eq/STRU").is_file()
    assert (job / "maghess/SCF/mag_1_x+/STRU").is_file()
    generated = (job / "maghess/SCF/mag_1_x+/STRU").read_text(encoding="utf-8")
    assert "mag" in generated
    assert "0.02000000" in generated
    assert "sc 1 1 1" in generated
    assert "lambda 0.0 0.0 0.0" in generated


def test_postprocess_accepts_partial_selection_in_a_larger_structure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    job = _two_atom_reference_job(tmp_path)
    assert maghessian_workflow.prepare(_prepare_args(job)) == 0

    true_hessian = np.diag([2.0, 3.0, 4.0])
    # The second atom is not selected and may differ from its stored baseline.
    baseline = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 0.5]])
    step = 0.02

    def fake_state(path: Path, *, nspin: int, natoms: int) -> DeltaspinState:
        name = Path(path).name
        moment = baseline.copy()
        force = np.zeros((2, 3))
        if name != "eq":
            axis = {"x": 0, "y": 1, "z": 2}[name[-2]]
            sign = 1.0 if name.endswith("+") else -1.0
            moment[0, axis] += sign * step
            force[0] = -true_hessian[:, axis] * sign * step
        return DeltaspinState(
            magnetic_force=force,
            magnetic_moment=moment,
            scf_converged=True,
            lambda_converged=True,
            lambda_steps=4,
            final_rms=1.0e-7,
        )

    monkeypatch.setattr(maghessian_workflow, "read_deltaspin_state", fake_state)
    args = Namespace(
        job=job,
        version="",
        stationarity_tol=1.0e-3,
        eigen_tol=1.0e-6,
        target_tol=1.0e-4,
        allow_unconverged=False,
        allow_nonstationary=False,
        output="maghessian_results.json",
    )

    assert maghessian_workflow.postprocess(args) == 0
    result = json.loads((job / "maghessian_results.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(result["hessian"], true_hessian)
    assert result["stable"] is True


def test_postprocess_builds_a_json_hessian(tmp_path: Path, monkeypatch) -> None:
    job = _reference_job(tmp_path)
    assert maghessian_workflow.prepare(_prepare_args(job)) == 0

    true_hessian = np.diag([2.0, 3.0, 4.0])
    baseline = np.array([[0.0, 0.0, 2.0]])
    step = 0.02

    def fake_state(path: Path, *, nspin: int, natoms: int) -> DeltaspinState:
        name = Path(path).name
        if name == "eq":
            moment = baseline.copy()
            force = np.zeros((1, 3))
        else:
            axis = {"x": 0, "y": 1, "z": 2}[name[-2]]
            sign = 1.0 if name.endswith("+") else -1.0
            moment = baseline.copy()
            moment[0, axis] += sign * step
            force = (-true_hessian[:, axis] * sign * step).reshape(1, 3)
        return DeltaspinState(
            magnetic_force=force,
            magnetic_moment=moment,
            scf_converged=True,
            lambda_converged=True,
            lambda_steps=4,
            final_rms=1.0e-7,
        )

    monkeypatch.setattr(maghessian_workflow, "read_deltaspin_state", fake_state)
    args = Namespace(
        job=job,
        version="",
        stationarity_tol=1.0e-3,
        eigen_tol=1.0e-6,
        target_tol=1.0e-4,
        allow_unconverged=False,
        allow_nonstationary=False,
        output="maghessian_results.json",
    )

    assert maghessian_workflow.postprocess(args) == 0
    result = json.loads((job / "maghessian_results.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(result["hessian"], true_hessian)
    assert result["stable"] is True
    assert result["negative_modes"] == []
