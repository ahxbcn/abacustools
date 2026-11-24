"""Tests for the vacancy formation energy workflow."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from abacustools.commands.workflow import vacancy as vacancy_command
from abacustools.commands.workflow.vacancy import postprocess, prepare
from abacustools.data.efnv import EfnvCorrection
from abacustools.data.grid import Potential
from abacustools.data.vacancy import (
    build_elemental_crystal,
    read_band_edges,
    read_sigma0_energy,
    set_atom_empty,
    vacancy_formation_energy,
)
from abacustools.io.abacus import ReadInput
from abacustools.io.stru import AbacusSTRU


STRU = """\
ATOMIC_SPECIES
Si 28.0855 Si.upf

LATTICE_CONSTANT
1.0

LATTICE_VECTORS
5.43 0 0
0 5.43 0
0 0 5.43

ATOMIC_POSITIONS
Direct

Si
0.0
2
0.0 0.0 0.0
0.25 0.25 0.25
"""


def _base_job(tmp_path: Path) -> Path:
    job = tmp_path / "job"
    job.mkdir()
    (job / "INPUT").write_text(
        "INPUT_PARAMETERS\ncalculation scf\nsuffix ABACUS\necutwfc 40\nkpoint_file KPT\n",
        encoding="utf-8",
    )
    (job / "STRU").write_text(STRU, encoding="utf-8")
    (job / "Si.upf").write_text("pseudo", encoding="utf-8")
    (job / "KPT").write_text("K_POINTS\n0\nGamma\n2 2 2 0 0 0\n", encoding="utf-8")
    return job


def _write_log(job: Path, calculation: str, energy: float) -> None:
    output = job / "OUT.ABACUS"
    output.mkdir(parents=True, exist_ok=True)
    log = "running_scf.log" if calculation == "scf" else f"running_{calculation}.log"
    (output / log).write_text(
        f"E_KohnSham = {energy:.8f} eV\n"
        "charge density convergence is achieved\n"
        f"final etot is {energy:.8f} eV\n",
        encoding="utf-8",
    )


def _prepare_args(job: Path, *, charge=None) -> Namespace:
    return Namespace(
        job=job,
        supercell=[1, 1, 1],
        index=[1],
        index_file=None,
        charge=charge,
        out_pot=True,
        relax_cell=False,
        cal_reference=True,
        ref_dir="ref_element",
        max_step=100,
        force_thr_ev=0.01,
        stress_thr_kbar=0.5,
        relax_kspacing=None,
        scf_kspacing=None,
        override=False,
    )


def _postprocess_args(job: Path, **overrides) -> Namespace:
    values = dict(
        job=job,
        version="",
        ref_dir=None,
        ref_file="ref_energy.txt",
        correction="efnv",
        dielectric=None,
        dielectric_results=None,
        vbm=None,
        fermi_level=0.0,
        defect_region_radius=None,
        excluded_indices=None,
        site_radius=None,
        site_inner_radius=0.0,
        ewald_accuracy=15.0,
        output="vac.json",
    )
    values.update(overrides)
    return Namespace(**values)


def test_set_atom_empty_renames_and_reorders(tmp_path: Path) -> None:
    path = tmp_path / "STRU"
    path.write_text(STRU, encoding="utf-8")
    structure = AbacusSTRU.read(path)

    defect = set_atom_empty(structure, 0)

    assert defect.natoms == structure.natoms
    assert defect.labels[-1] == "Si_empty"
    assert defect.elements[-1] == "Si"


def test_build_elemental_crystal_uses_reference_table() -> None:
    crystal = build_elemental_crystal("Si", "Si.upf", None)

    assert crystal.natoms == 2
    assert set(crystal.elements) == {"Si"}
    assert crystal.pps[0] == "Si.upf"


def test_vacancy_formation_energy_uses_total_supercell_energies() -> None:
    energy = vacancy_formation_energy(
        defect_energy=-19.0,
        original_energy=-20.0,
        supercell_factor=8,
        reference_atom_energy=-5.0,
    )

    assert energy == -4.0


def test_charged_vacancy_formation_energy_adds_fermi_and_correction() -> None:
    energy = vacancy_formation_energy(
        defect_energy=-19.0,
        original_energy=-20.0,
        reference_atom_energy=-5.0,
        charge=1,
        vbm_ev=-5.0,
        fermi_level_ev=0.25,
        finite_size_correction_ev=0.5,
    )

    assert energy == pytest.approx(-8.25)


def test_charged_formation_energy_requires_vbm() -> None:
    with pytest.raises(ValueError, match="absolute VBM"):
        vacancy_formation_energy(-19.0, -20.0, 1, -5.0, charge=1)


def test_prepare_creates_original_defect_and_reference(tmp_path: Path) -> None:
    job = _base_job(tmp_path)

    assert prepare(_prepare_args(job)) == 0

    original = job / "vacancy_original_stru"
    assert ReadInput(original / "INPUT")["calculation"] == "relax"
    assert (original / "STRU").is_file()
    final_scf = ReadInput(original / "final_scf" / "INPUT")
    assert final_scf["out_pot"] == 2
    assert final_scf["out_app_flag"] == 0
    assert "nelec_delta" not in final_scf
    assert not (original / "final_scf" / "STRU").exists()

    defect = job / "vacancy_defect_1_Si_1_1_1"
    defect_stru = AbacusSTRU.read(defect / "STRU")
    assert "Si_empty" in defect_stru.labels
    reference = ReadInput(job / "ref_element" / "Si" / "INPUT")
    assert reference["calculation"] == "cell-relax"
    assert "nelec_delta" not in reference

    manifest = json.loads((job / "workflow_vacancy.json").read_text())
    assert manifest["tasks"][0] == "vacancy_original_stru"
    assert "vacancy_defect_1_Si_1_1_1" in manifest["tasks"]
    assert manifest["supercell"] == [1, 1, 1]
    assert manifest["defects"][0]["charge"] == 0


def test_prepare_creates_each_charge_state(tmp_path: Path) -> None:
    job = _base_job(tmp_path)

    assert prepare(_prepare_args(job, charge=[0, 1, -1])) == 0

    for charge in (0, 1, -1):
        task = job / f"vacancy_defect_1_Si_1_1_1_q{charge}"
        assert task.is_dir()
        for filename in ("INPUT", "final_scf/INPUT"):
            inputs = ReadInput(task / filename)
            if charge:
                assert inputs["nelec_delta"] == -charge
            else:
                assert "nelec_delta" not in inputs

    manifest = json.loads((job / "workflow_vacancy.json").read_text())
    assert manifest["charges"] == [0, 1, -1]
    assert [item["charge"] for item in manifest["defects"]] == [0, 1, -1]


def test_read_band_edges_supports_lts_and_develop_tables(tmp_path: Path) -> None:
    develop = tmp_path / "develop"
    develop.mkdir()
    (develop / "INPUT").write_text("suffix ABACUS\n", encoding="utf-8")
    outdir = develop / "OUT.ABACUS"
    outdir.mkdir()
    (outdir / "eig_occ.txt").write_text(
        "1 # ionic step\n"
        " Electronic state energy (eV) and occupations\n"
        " Spin number 1\n"
        " spin=1 k-point=1/1 Cartesian=0 0 0 (10 plane wave)\n"
        " 1 -6.0 1.0\n"
        " 2 -2.0 1.0\n"
        " 3 1.0 0.0\n",
        encoding="utf-8",
    )

    lts = tmp_path / "lts"
    lts.mkdir()
    (lts / "INPUT").write_text("suffix ABACUS\n", encoding="utf-8")
    lts_out = lts / "OUT.ABACUS"
    lts_out.mkdir()
    (lts_out / "istate.info").write_text(
        "BAND Energy(ev) Occupation Kpoint = 1 (0 0 0)\n 1 -7.0 1.0\n 2 -3.0 1.0\n 3 2.0 0.0\n",
        encoding="utf-8",
    )

    develop_edges = read_band_edges(develop)
    lts_edges = read_band_edges(lts)

    assert develop_edges.vbm_ev == pytest.approx(-2.0)
    assert develop_edges.cbm_ev == pytest.approx(1.0)
    assert develop_edges.band_gap_ev == pytest.approx(3.0)
    assert lts_edges.vbm_ev == pytest.approx(-3.0)
    assert lts_edges.cbm_ev == pytest.approx(2.0)


def test_sigma_zero_energy_is_used_when_available(tmp_path: Path) -> None:
    job = tmp_path / "scf"
    outdir = job / "OUT.ABACUS"
    outdir.mkdir(parents=True)
    (job / "INPUT").write_text("suffix ABACUS\n", encoding="utf-8")
    (outdir / "running_scf.log").write_text(
        "  E_KohnSham -10.0 -20.0\n  E_KS(sigma->0) -9.5 -19.25\n",
        encoding="utf-8",
    )

    assert read_sigma0_energy(job) == pytest.approx(-19.25)


def test_postprocess_computes_neutral_formation_energy(tmp_path: Path) -> None:
    job = _base_job(tmp_path)
    prepare(_prepare_args(job))

    _write_log(job / "vacancy_original_stru" / "final_scf", "scf", -20.0)
    _write_log(job / "vacancy_defect_1_Si_1_1_1" / "final_scf", "scf", -19.0)
    _write_log(job / "ref_element" / "Si", "cell-relax", -10.0)

    assert postprocess(_postprocess_args(job)) == 0

    report = json.loads((job / "vac.json").read_text())
    result = report["results"]["vacancy_defect_1_Si_1_1_1"]
    assert result["vacancy_formation_energy"] == -4.0
    assert result["charge"] == 0
    assert result["finite_size_correction_ev"] == 0.0
    assert report["reference_atom_energies"]["Si"] == -5.0


def test_postprocess_adds_fermi_term_and_efnv_correction(tmp_path: Path, monkeypatch) -> None:
    job = _base_job(tmp_path)
    prepare(_prepare_args(job, charge=[1]))
    task_name = "vacancy_defect_1_Si_1_1_1_q1"
    _write_log(job / "vacancy_original_stru" / "final_scf", "scf", -20.0)
    _write_log(job / task_name / "final_scf", "scf", -19.0)
    _write_log(job / "ref_element" / "Si", "cell-relax", -10.0)

    correction = EfnvCorrection(
        charge=1.0,
        point_charge_energy_ev=0.8,
        alignment_energy_ev=-0.3,
        correction_energy_ev=0.5,
        average_potential_difference_ev=0.3,
        standard_error_ev=0.01,
        defect_region_radius_angstrom=4.0,
        site_radius_angstrom=0.5,
        site_inner_radius_angstrom=0.0,
        ewald_accuracy=15.0,
        sites=(),
    )

    def fake_efnv(*args, **kwargs):
        return correction, job / "defect.cube", job / "bulk.cube"

    monkeypatch.setattr(vacancy_command, "_efnv_for_task", fake_efnv)

    assert (
        postprocess(
            _postprocess_args(
                job,
                dielectric=[10.0, 10.0, 10.0],
                vbm=-5.0,
                fermi_level=0.25,
            )
        )
        == 0
    )

    report = json.loads((job / "vac.json").read_text())
    result = report["results"][task_name]
    assert result["raw_formation_energy_ev"] == pytest.approx(-4.0)
    assert result["fermi_level_term_ev"] == pytest.approx(-4.75)
    assert result["finite_size_correction_ev"] == pytest.approx(0.5)
    assert result["formation_energy_ev"] == pytest.approx(-8.25)
    assert result["charge_correction"]["correction_energy_ev"] == pytest.approx(0.5)


def _write_synthetic_potential_cube(task: Path, value: float) -> None:
    (task / "final_scf").mkdir(parents=True)
    (task / "final_scf" / "INPUT").write_text("suffix ABACUS\n", encoding="utf-8")
    outdir = task / "final_scf" / "OUT.ABACUS" / "POT"
    outdir.mkdir(parents=True)
    cell = np.eye(3) * 5.4
    fractions = np.array(
        [
            [0.1, 0.1, 0.1],
            [0.6, 0.1, 0.1],
            [0.1, 0.6, 0.1],
            [0.1, 0.1, 0.6],
            [0.6, 0.6, 0.1],
            [0.6, 0.1, 0.6],
            [0.1, 0.6, 0.6],
            [0.6, 0.6, 0.6],
        ]
    )
    positions = fractions @ cell
    data = np.full((11, 11, 11), value)
    potential = Potential(
        data,
        cell,
        positions,
        np.full(8, 14),
        np.zeros(8),
        np.zeros(3),
    )
    potential.save_cube(str(outdir / "potes.cube"))


def test_efnv_task_reads_develop_potential_cubes(tmp_path: Path) -> None:
    job = _base_job(tmp_path)
    _write_synthetic_potential_cube(job / "vacancy_original_stru", 0.0)
    task_name = "vacancy_defect_1_Si_1_1_1_q1"
    _write_synthetic_potential_cube(job / task_name, 0.2)
    point = {
        "element": "Si",
        "index": 1,
        "fractional": [0.1, 0.1, 0.1],
    }

    correction, defect_file, bulk_file = vacancy_command._efnv_for_task(
        job,
        task_name,
        point,
        1,
        stru_filename="STRU",
        dielectric=np.diag([10.0, 11.0, 12.0]),
        defect_region_radius=2.6,
        excluded_indices=[],
        site_radius=0.5,
        site_inner_radius=0.0,
        ewald_accuracy=15.0,
    )

    assert correction.correction_energy_ev == pytest.approx(
        correction.point_charge_energy_ev + correction.alignment_energy_ev
    )
    assert all(site.actual_potential_difference_ev < 0.0 for site in correction.sites)
    assert defect_file.parent.name == "POT"
    assert bulk_file.parent.name == "POT"


def test_charged_efnv_requires_dielectric(tmp_path: Path) -> None:
    job = _base_job(tmp_path)
    prepare(_prepare_args(job, charge=[1]))
    task_name = "vacancy_defect_1_Si_1_1_1_q1"
    _write_log(job / "vacancy_original_stru" / "final_scf", "scf", -20.0)
    _write_log(job / task_name / "final_scf", "scf", -19.0)
    _write_log(job / "ref_element" / "Si", "cell-relax", -10.0)

    with pytest.raises(ValueError, match="need a dielectric tensor"):
        postprocess(_postprocess_args(job, vbm=-5.0))
