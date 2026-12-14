"""End-to-end tests for the quasi-harmonic thermodynamics workflow."""

from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import phonopy

from abacustools.commands.workflow.thermodynamics import postprocess, prepare
from abacustools.main import _create_parser
from abacustools.data.phonon import initialize_phonopy
from abacustools.io.stru import AbacusSTRU


STRU = """ATOMIC_SPECIES
Si 28.0855 Si.upf

LATTICE_CONSTANT
1.0

LATTICE_VECTORS
4 0 0
0 4 0
0 0 4

ATOMIC_POSITIONS
Cartesian

Si
0.0
1
0 0 0
"""

GAMMA = 1.5


def _source_job(job: Path) -> Path:
    """Write the reference ABACUS directory of the workflow."""
    job.mkdir(parents=True, exist_ok=True)
    (job / "INPUT").write_text(
        "INPUT_PARAMETERS\ncalculation scf\ngamma_only 1\nscf_thr 1e-8\n",
        encoding="utf-8",
    )
    (job / "STRU").write_text(STRU, encoding="utf-8")
    (job / "Si.upf").write_text("pseudo", encoding="utf-8")
    return job


def _prepare_args(job: Path, **overrides) -> Namespace:
    values = dict(
        job=job,
        start=0.96,
        end=1.04,
        step=0.02,
        supercell=[2, 2, 2],
        min_supercell_length=10.0,
        displacement_stepsize=0.01,
        override=False,
    )
    values.update(overrides)
    return Namespace(**values)


def _postprocess_args(job: Path, **overrides) -> Namespace:
    values = dict(
        job=job,
        version="",
        mesh=[2, 2, 2],
        temperature=300.0,
        tmin=0.0,
        tmax=400.0,
        tstep=100.0,
        eos="vinet",
        pressure=None,
        lattice_fit_degree=2,
        symmetrize=True,
        output="thermodynamics_results.json",
        plot="thermodynamic_properties.png",
        data="thermodynamic_properties.dat",
    )
    values.update(overrides)
    return Namespace(**values)


def _fill_synthetic_results(job: Path) -> None:
    """Write a known E(V) and phonon softening ``omega ∝ V ** -gamma``."""
    manifest = json.loads((job / "workflow_thermodynamics.json").read_text(encoding="utf-8"))
    reference_volume = float(manifest["reference_volume"])
    for point in manifest["points"]:
        volume_job = job / point["name"]
        volume = float(point["volume"])
        energy = 0.5 * (volume - reference_volume) ** 2 / reference_volume
        (volume_job / "result.json").write_text(
            json.dumps({"energy": energy, "converged": True}),
            encoding="utf-8",
        )

        phonon_manifest = json.loads(
            (volume_job / "workflow_phonon.json").read_text(encoding="utf-8")
        )
        phonon = initialize_phonopy(
            AbacusSTRU.read(volume_job / "STRU"),
            phonon_manifest["supercell"],
        )
        force_constant = 10.0 * (volume / reference_volume) ** (-2.0 * GAMMA)
        for entry in phonon_manifest["displacements"]:
            forces = np.zeros((len(phonon.supercell), 3))
            forces[int(entry["atom"])] = -force_constant * np.asarray(
                entry["displacement"], dtype=float
            )
            (volume_job / entry["task"] / "result.json").write_text(
                json.dumps({"force": forces.tolist(), "converged": True}),
                encoding="utf-8",
            )


class TestThermodynamicsWorkflow(unittest.TestCase):
    def test_thermodynamics_is_the_primary_name_with_qha_aliases(self) -> None:
        parser = _create_parser("abacustools")
        canonical = parser.parse_args(["workflow", "thermodynamics", "prepare", "-j", "job"])
        qha = parser.parse_args(["workflow", "qha", "prepare", "-j", "job"])
        quasi_harmonic = parser.parse_args(["workflow", "quasi-harmonic", "prepare", "-j", "job"])

        self.assertIs(qha.handler, canonical.handler)
        self.assertIs(quasi_harmonic.handler, canonical.handler)

    def test_prepare_writes_static_and_phonon_jobs_at_every_volume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = _source_job(Path(temporary) / "job")

            self.assertEqual(prepare(_prepare_args(job)), 0)

            manifest = json.loads((job / "workflow_thermodynamics.json").read_text())
            self.assertEqual(len(manifest["tasks"]), 5)
            self.assertEqual(manifest["volume_scales"], [0.96, 0.98, 1.0, 1.02, 1.04])
            for point in manifest["points"]:
                volume_job = job / point["name"]
                self.assertTrue((volume_job / "INPUT").is_file())
                self.assertTrue((volume_job / "STRU").is_file())
                self.assertTrue((volume_job / "workflow_phonon.json").is_file())
                inputs = (volume_job / "INPUT").read_text(encoding="utf-8")
                self.assertIn("calculation         scf", inputs)
                phonon_manifest = json.loads((volume_job / "workflow_phonon.json").read_text())
                self.assertEqual(phonon_manifest["supercell"], [2, 2, 2])

    def test_postprocess_reports_positive_thermal_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = _source_job(Path(temporary) / "job")
            self.assertEqual(prepare(_prepare_args(job)), 0)
            _fill_synthetic_results(job)

            self.assertEqual(postprocess(_postprocess_args(job)), 0)

            result = json.loads((job / "thermodynamics_results.json").read_text())
            self.assertEqual(result["temperatures_k"], [0.0, 100.0, 200.0, 300.0, 400.0])
            self.assertGreater(
                result["at_temperature"]["volumetric_thermal_expansion_1_per_k"],
                0.0,
            )
            self.assertAlmostEqual(
                result["at_temperature"]["linear_thermal_expansion_1_per_k"],
                result["at_temperature"]["volumetric_thermal_expansion_1_per_k"] / 3.0,
            )
            self.assertGreater(
                result["equilibrium_volumes_angstrom3"][-1],
                result["equilibrium_volumes_angstrom3"][0],
            )
            self.assertAlmostEqual(
                result["at_temperature"]["gruneisen_parameter"],
                GAMMA,
                delta=0.1,
            )
            self.assertTrue((job / "thermodynamic_properties.png").is_file())
            data = np.loadtxt(job / "thermodynamic_properties.dat")
            self.assertEqual(data.shape, (5, 8))

    def test_postprocess_uses_the_legacy_phonopy_qha_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = _source_job(Path(temporary) / "job")
            self.assertEqual(prepare(_prepare_args(job)), 0)
            _fill_synthetic_results(job)

            with patch.object(phonopy, "run_qha", None):
                self.assertEqual(
                    postprocess(
                        _postprocess_args(
                            job,
                            output="legacy_qha_results.json",
                            plot="legacy_qha.png",
                            data="legacy_qha.dat",
                        )
                    ),
                    0,
                )

            result = json.loads((job / "legacy_qha_results.json").read_text())
            self.assertGreater(
                result["at_temperature"]["volumetric_thermal_expansion_1_per_k"],
                0.0,
            )

    def test_postprocess_rejects_a_manifest_with_too_few_volumes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = _source_job(Path(temporary) / "job")
            self.assertEqual(prepare(_prepare_args(job)), 0)
            manifest_path = job / "workflow_thermodynamics.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["tasks"] = manifest["tasks"][:4]
            manifest["points"] = manifest["points"][:4]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "five volume points"):
                postprocess(_postprocess_args(job))


if __name__ == "__main__":
    unittest.main()
