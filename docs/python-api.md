# Python API

[Documentation home](index.md)

## Public data types

The core data types are importable straight from the package, so a script can
work with structures, inputs and results without reaching into the `io`/`data`
submodules:

```python
from abacustools import AbacusSTRU, AbacusATOM, ReadInput, Unitcell, UPF

structure = AbacusSTRU.read("STRU")
inputs = ReadInput("INPUT")
```

The exported set covers the file-handling types: the structures
(`AbacusSTRU`, `AbacusATOM`, `AbacusAtomType`, `StructureConversionWarning`),
the cell helper `Unitcell`, `INPUT` (`ReadInput`, `WriteInput`), the
pseudopotential and orbital readers (`UPF`, `AbacusNAO`), the Molden types
(`MoldenShell`, `MoldenAtom`, `MoldenOrbital`), and the band-edge and eFNV result records
(`BandEdges`, `EfnvCorrection`, `EfnvSite`). The names resolve lazily, so `import
abacustools` stays cheap and a defining module is loaded only when its name is
first used; `dir(abacustools)` lists the whole set.

## Force-constant symmetrization

A finished Phonopy object can be symmetrized with either Phonopy's default
translation/permutation symmetrization or hiphive's crystal-symmetry
projection:

```python
from abacustools.data.phonon import symmetrize_force_constants

report = symmetrize_force_constants(
    phonon,
    backend="hiphive",
    symprec=1e-5,
    hiphive_cutoff=4.0,
)
```

The report records the chosen backend, the hiphive cutoff, the detected space
group and the number of symmetry-adapted parameters. The `hiphive` backend
needs the optional package and imports it only when selected; install it with
`python -m pip install -e '.[hiphive]'`.

## Extended FNV defect correction

The vacancy workflow uses the same correction API that scripts can call
directly. Potentials are `Potential` objects in eV and Angstrom, using the electron
potential-energy sign convention shared by VASP `LOCPOT` and DOPED. For ABACUS
cubes use `read_abacus_efnv_potential`, which avoids the sign flip of the
general surface-potential reader. Charges are in elementary charges, and
positive `charge` means electrons were removed:

```python
from abacustools.data.efnv import (
    efnv_correction_energy,
    read_abacus_efnv_potential,
)

defect_potential = read_abacus_efnv_potential("OUT.ABACUS/potes.cube")
correction = efnv_correction_energy(
    defect_potential,
    bulk_potential,
    charge=1,
    dielectric=dielectric_tensor,
    vacancy_fractional=[0.0, 0.0, 0.0],
    vacancy_atomic_number=14,
    defect_region_radius=5.0,
    site_radius=1.4,
    site_inner_radius=0.8,
)
print(correction.correction_energy_ev)
```

`EfnvCorrection.as_dict()` stores the point-charge and alignment terms, the
sampling radius, atomic-site potential differences, and the standard error for
the workflow JSON report. See `workflow vacancy` in
[commands/workflows.md](commands/workflows.md) for the full CLI and convergence
guidance.

## ABACUS ASE interface

The separate `abacuslite` ASE interface can be used as an optional calculation
backend while ABACUSTools continues to provide job and structure management.
It is loaded only when requested, so it is not required for the normal command
line workflows.

```python
from ase.optimize import BFGS
from abacustools.io.stru import AbacusSTRU
from abacustools.integrations.abacuslite import (
    attach_calculator,
    calculator_from_structure,
    make_profile,
    structure_to_atoms,
)

structure = AbacusSTRU.read("STRU")
profile = make_profile(
    "mpirun -np 8 abacus",
    pseudo_dir="/path/to/pseudopotentials",
    orbital_dir="/path/to/orbitals",
)
atoms = structure_to_atoms(structure)
calculator = calculator_from_structure(
    structure,
    profile,
    directory="ase-relax",
    inp={"calculation": "scf", "basis_type": "lcao", "cal_force": 1},
)
attach_calculator(atoms, calculator)
BFGS(atoms).run(fmax=0.05)
```

The same adapter can build a calculator from an existing ABACUS job with
`calculator_from_job`. The returned ASE calculator can then be used by ASE
relaxation, cell-relaxation, NEB, MD, or `fixed_density()` band workflows.
Use `result_to_dict()` or `write_result()` to place ASE results in the
repository's JSON-compatible result format.

## Socket workflow execution

Prepared workflow tasks can also be executed from Python. The execution layer
groups tasks that share a cell and an electronic-structure context, then uses
one `AbacusSocketIO` session per group or falls back to a FileIO calculator:

```python
from abacustools.core.execution import (
    load_task_specs,
    plan_task_groups,
    run_workflow_tasks,
)
from abacustools.integrations.abacuslite import profile_from_job

job = "phonon-job"
profile = profile_from_job(
    job,
    "mpirun -np 8 abacus",
    fallback_dir=f"{job}/disp-0000",
    omp_num_threads=1,
)
tasks = load_task_specs(job, ["disp-0000", "disp-0001"], workflow="phonon")
groups = plan_task_groups(tasks)
report = run_workflow_tasks(
    job,
    "phonon",
    ["disp-0000", "disp-0001"],
    profile=profile,
    backend="socket",
    resume=True,
)
```

Each completed task gets a `result.json` next to its prepared `INPUT`/`STRU`.
The force and energy readers in `abacustools.data.phonon` and
`abacustools.commands.workflow.fdforce` use
`abacustools.data.task_result.get_result_from_task`, which prefers that file
and falls back to the running log. A result whose recorded structure hash no
longer matches the task is ignored, so regenerating a prepare stage cannot
silently reuse an old value.
