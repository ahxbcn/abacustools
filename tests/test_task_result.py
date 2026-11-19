"""Tests for the task-level JSON results of the ASE workflow backends."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from abacustools.data.task_result import (
    get_result_from_task,
    read_task_result,
    result_path,
    structure_sha256,
)


def write_task(directory: Path, symbol: str = "Si", position=(0.0, 0.0, 0.0)) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "INPUT").write_text(
        "INPUT_PARAMETERS\ncalculation scf\ngamma_only 1\nsymmetry 0\n",
        encoding="utf-8",
    )
    (directory / "STRU").write_text(
        f"""ATOMIC_SPECIES
{symbol} 28.0855 {symbol}.upf

LATTICE_CONSTANT
1.889726

LATTICE_VECTORS
5 0 0
0 5 0
0 0 5

ATOMIC_POSITIONS
Cartesian
{symbol}
0.0
1
{position[0]} {position[1]} {position[2]}
""",
        encoding="utf-8",
    )


class TestTaskResult(unittest.TestCase):
    def test_reads_matching_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            task = Path(temporary) / "task"
            write_task(task)
            data = {
                "energy": -1.25,
                "force": [[1.0, 2.0, 3.0]],
                "converged": True,
                "normal_end": True,
                "structure_sha256": structure_sha256(task),
            }
            result_path(task).write_text(json.dumps(data), encoding="utf-8")

            self.assertEqual(read_task_result(task)["energy"], -1.25)
            result = get_result_from_task(task, ["energy", "force", "converged"])
            self.assertEqual(result["energy"], -1.25)
            self.assertEqual(result["force"], [[1.0, 2.0, 3.0]])
            self.assertTrue(result["converged"])

    def test_stale_result_falls_back_to_the_log_reader(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            task = Path(temporary) / "task"
            write_task(task)
            data = {
                "energy": -1.25,
                "converged": True,
                "structure_sha256": "not-the-current-structure",
            }
            result_path(task).write_text(json.dumps(data), encoding="utf-8")

            self.assertIsNone(read_task_result(task))
            with patch(
                "abacustools.data.abacus_result.get_result_from_job",
                return_value={"energy": -2.0},
            ) as fallback:
                result = get_result_from_task(task, ["energy"])
            self.assertEqual(result["energy"], -2.0)
            fallback.assert_called_once()

    def test_missing_result_falls_back_to_the_log_reader(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            task = Path(temporary) / "task"
            write_task(task)
            with patch(
                "abacustools.data.abacus_result.get_result_from_job",
                return_value={"converged": False},
            ):
                result = get_result_from_task(task, ["converged"])
            self.assertFalse(result["converged"])

    def test_stress_is_converted_to_abacus_kbar_convention(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            task = Path(temporary) / "task"
            write_task(task)
            result_path(task).write_text(
                json.dumps(
                    {
                        "energy": -1.0,
                        "stress": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                        "stress_unit": "eV/Angstrom^3",
                        "converged": True,
                    }
                ),
                encoding="utf-8",
            )

            stress = np.asarray(
                get_result_from_task(task, ["stress"])["stress"], dtype=float
            )
            expected = -np.array(
                [[1.0, 6.0, 5.0], [6.0, 2.0, 4.0], [5.0, 4.0, 3.0]]
            ) * 1602.1757722389546
            np.testing.assert_allclose(stress, expected)


if __name__ == "__main__":
    unittest.main()
