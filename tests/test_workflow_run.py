"""Tests for the local workflow execution backend selection."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from abacustools.commands.workflow.run import _expand_task_names, _normalise_workflow_name
from abacustools.core.execution import (
    _session_inputs,
    load_task_specs,
    plan_task_groups,
    run_workflow_tasks,
    task_complete,
)
from abacustools.data.task_result import result_path, structure_sha256


def write_task(
    directory: Path,
    positions: list[tuple[float, float, float]],
    *,
    cell: str = "5 0 0\n0 5 0\n0 0 5",
    calculation: str = "scf",
    gamma_only: str = "1",
    symmetry: str = "0",
    extra_input: str = "",
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "INPUT").write_text(
        f"INPUT_PARAMETERS\ncalculation {calculation}\ngamma_only {gamma_only}\n"
        f"symmetry {symmetry}\ncal_force 1\n{extra_input}",
        encoding="utf-8",
    )
    lines = "\n".join(f"{x} {y} {z}" for x, y, z in positions)
    (directory / "STRU").write_text(
        f"""ATOMIC_SPECIES
Si 28.0855 Si.upf

LATTICE_CONSTANT
1.889726

LATTICE_VECTORS
{cell}

ATOMIC_POSITIONS
Cartesian
Si
0.0
{len(positions)}
{lines}
""",
        encoding="utf-8",
    )


class TestWorkflowExecutionPlan(unittest.TestCase):
    def test_position_only_tasks_share_a_socket_group(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            write_task(job / "a", [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)])
            write_task(job / "b", [(0.0, 0.0, 0.0), (1.1, 1.0, 1.0)])
            write_task(
                job / "c",
                [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)],
                extra_input="ecutwfc 40\n",
            )

            tasks = load_task_specs(job, ["a", "b", "c"], workflow="vibration")
            groups = plan_task_groups(tasks)
            self.assertEqual(
                [[task.name for task in group.tasks] for group in groups], [["a", "b"], ["c"]]
            )

            report = run_workflow_tasks(
                job,
                "vibration",
                ["a", "b", "c"],
                backend="auto",
                dry_run=True,
            )
            self.assertEqual(
                [(group["backend"], group["tasks"]) for group in report["groups"]],
                [("socket", ["a", "b"]), ("fileio", ["c"])],
            )
            self.assertFalse(result_path(job / "a").exists())

    def test_different_cells_are_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            write_task(job / "a", [(0.0, 0.0, 0.0)])
            write_task(
                job / "b",
                [(0.0, 0.0, 0.0)],
                cell="5.1 0 0\n0 5.1 0\n0 0 5.1",
            )

            tasks = load_task_specs(job, ["a", "b"], workflow="vibration")
            groups = plan_task_groups(tasks)
            self.assertEqual(len(groups), 2)

    def test_ineligible_tasks_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            write_task(job / "relax", [(0.0, 0.0, 0.0)], calculation="relax")
            write_task(job / "berry", [(0.0, 0.0, 0.0)], extra_input="berry_phase 1\n")
            (job / "kpt").mkdir()
            write_task(
                job / "kpt",
                [(0.0, 0.0, 0.0)],
                gamma_only="0",
                symmetry="1",
            )
            (job / "kpt" / "KPT").write_text("K_POINTS\n0\nGamma\n1 1 1 0 0 0\n")

            tasks = load_task_specs(job, ["relax", "berry", "kpt"], workflow="vibration")
            reasons = {task.name: task.reason for task in tasks}
            self.assertIn("calculation=scf", reasons["relax"])
            self.assertIn("berry_phase", reasons["berry"])
            self.assertIn("symmetry=0", reasons["kpt"])

    def test_generated_kpt_allows_symmetry_override(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            write_task(
                job / "a",
                [(0.0, 0.0, 0.0)],
                gamma_only="0",
                symmetry="1",
                extra_input="kspacing 0.2\n",
            )
            task = load_task_specs(job, ["a"], workflow="vibration")[0]
            self.assertTrue(task.socket_eligible)
            group = plan_task_groups([task])[0]
            inputs = _session_inputs(group, task)
            self.assertEqual(inputs["symmetry"], 0)
            self.assertEqual(inputs["cal_force"], 1)
            self.assertEqual(inputs["cal_stress"], 0)

    def test_session_inputs_remove_relaxation_keys_and_force_properties(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            write_task(
                job / "a",
                [(0.0, 0.0, 0.0)],
                extra_input="cal_stress 1\nrelax_nmax 20\n",
            )
            task = load_task_specs(job, ["a"], workflow="vibration")[0]
            self.assertTrue(task.needs_forces)
            self.assertFalse(task.needs_stress)
            group = plan_task_groups([task])[0]
            inputs = _session_inputs(group, task)
            self.assertNotIn("relax_nmax", inputs)
            self.assertEqual(inputs["cal_force"], 1)
            self.assertEqual(inputs["cal_stress"], 0)

    def test_generic_workflow_marks_stress_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            write_task(job / "a", [(0.0, 0.0, 0.0)], extra_input="cal_stress 1\n")
            task = load_task_specs(job, ["a"], workflow="elastic")[0]
            self.assertFalse(task.socket_eligible)
            self.assertIn("stress", task.reason)

    def test_resume_skips_a_converged_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            write_task(job / "a", [(0.0, 0.0, 0.0)])
            write_task(job / "b", [(0.0, 0.0, 0.0)])
            result_path(job / "a").write_text(
                json.dumps(
                    {
                        "energy": -1.0,
                        "converged": True,
                        "structure_sha256": structure_sha256(job / "a"),
                    }
                ),
                encoding="utf-8",
            )

            tasks = load_task_specs(job, ["a", "b"], workflow="vibration")
            self.assertTrue(task_complete(tasks[0]))
            self.assertFalse(task_complete(tasks[1]))

            report = run_workflow_tasks(
                job,
                "vibration",
                ["a", "b"],
                backend="auto",
                resume=True,
                dry_run=True,
            )
            self.assertEqual(report["skipped"], ["a"])
            self.assertEqual(report["groups"][0]["tasks"], ["b"])

    def test_qha_aliases_resolve_to_thermodynamics(self) -> None:
        self.assertEqual(_normalise_workflow_name("qha"), "thermodynamics")
        self.assertEqual(_normalise_workflow_name("quasi-harmonic"), "thermodynamics")

    def test_thermodynamics_expands_static_volume_and_nested_phonon_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            volume = "thermo_v1.000"
            write_task(job / volume, [(0.0, 0.0, 0.0)])
            write_task(job / volume / "disp-0000", [(0.1, 0.0, 0.0)])
            nested = {
                "format": 1,
                "workflow": "phonon",
                "tasks": ["disp-0000"],
            }
            (job / volume / "workflow_phonon.json").write_text(json.dumps(nested), encoding="utf-8")
            manifest = {
                "format": 1,
                "workflow": "thermodynamics",
                "tasks": [volume],
            }
            (job / "workflow_thermodynamics.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            tasks = _expand_task_names(job, "thermodynamics")
            self.assertEqual(tasks, [volume, f"{volume}/disp-0000"])
            report = run_workflow_tasks(job, "thermodynamics", tasks, backend="auto", dry_run=True)
            self.assertEqual(report["task_count"], 2)

    def test_other_workflows_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            write_task(job / "a", [(0.0, 0.0, 0.0)])
            for backend in ("auto", "fileio", "native"):
                with self.assertRaises(RuntimeError):
                    run_workflow_tasks(
                        job,
                        "eos",
                        ["a"],
                        backend=backend,
                        dry_run=True,
                    )


if __name__ == "__main__":
    unittest.main()
