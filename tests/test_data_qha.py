"""Tests for the validation helpers of the quasi-harmonic workflow."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from abacustools.data.qha import (
    MINIMUM_VOLUME_POINTS,
    qha_temperature_inputs,
    read_qha_energy,
    temperature_grid,
    volume_scale_grid,
)


def test_volume_scale_grid_covers_the_requested_range() -> None:
    scales = volume_scale_grid(0.96, 1.04, 0.02)

    assert len(scales) == MINIMUM_VOLUME_POINTS
    assert scales[0] == pytest.approx(0.96)
    assert scales[-1] == pytest.approx(1.04)


def test_volume_scale_grid_rejects_too_few_points() -> None:
    with pytest.raises(ValueError, match="at least five"):
        volume_scale_grid(0.99, 1.01, 0.01)


def test_temperature_grid_adds_one_finite_difference_point() -> None:
    reported = temperature_grid(0.0, 400.0, 100.0)
    inputs = qha_temperature_inputs(reported)

    assert reported == [0.0, 100.0, 200.0, 300.0, 400.0]
    assert inputs == [0.0, 100.0, 200.0, 300.0, 400.0, 500.0]


def test_temperature_grid_rejects_a_zero_width_range() -> None:
    with pytest.raises(ValueError, match="larger"):
        temperature_grid(300.0, 300.0, 10.0)


def test_read_qha_energy_uses_a_converged_task_result() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        job = Path(temporary)
        (job / "result.json").write_text(
            json.dumps({"energy": -12.5, "converged": True}),
            encoding="utf-8",
        )

        assert read_qha_energy(job, "") == pytest.approx(-12.5)


def test_read_qha_energy_rejects_an_unconverged_task() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        job = Path(temporary)
        (job / "result.json").write_text(
            json.dumps({"energy": -12.5, "converged": False}),
            encoding="utf-8",
        )

        with pytest.raises(RuntimeError, match="did not converge"):
            read_qha_energy(job, "")
