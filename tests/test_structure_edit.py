"""Tests for structure editing recipes and the ``file editstru`` command."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from abacustools.data.structure import (
    StructureEditError,
    build_slab,
    fix_atoms,
    fix_slab_bottom,
    make_supercell,
    select_atoms,
    select_indices,
    set_coordinate_mode,
    symmetrize_structure,
    with_vacuum,
)
from abacustools.core.config import CONFIG
from abacustools.data.doping import (
    SubstitutionError,
    resolve_dopant_resources,
    substitute_atoms,
)
from abacustools.io.stru import AbacusATOM, AbacusSTRU
from abacustools.main import main


def _structure() -> AbacusSTRU:
    """Return a three-atom structure with every attribute filled."""
    return AbacusSTRU(
        cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 8.0]],
        atoms=[
            AbacusATOM(
                label="Si",
                element="Si",
                coord=(0.0, 0.0, 0.0),
                pp="Si.upf",
                orb="Si.orb",
                move=(False, True, True),
                mag=1.5,
            ),
            AbacusATOM(
                label="O",
                element="O",
                coord=(1.0, 1.0, 1.0),
                pp="O.upf",
                orb="O.orb",
            ),
            AbacusATOM(
                label="O",
                element="O",
                coord=(1.0, 1.0, 5.0),
                pp="O.upf",
                orb="O.orb",
            ),
        ],
        metadata={"atom_type": "cartesian"},
    )


def test_stru_reading_uses_the_declared_atomic_masses(tmp_path: Path) -> None:
    """The masses of ATOMIC_SPECIES reach the atoms, whatever the block order."""
    path = tmp_path / "STRU"
    path.write_text(
        """ATOMIC_SPECIES
H 2.014 D.upf
O 15.9994 O.upf

LATTICE_CONSTANT
1.0

LATTICE_VECTORS
10 0 0
0 10 0
0 0 10

ATOMIC_POSITIONS
Cartesian

O
0.0
1
0 0 0
H
0.0
2
0 0 1
0 1 0
""",
        encoding="utf-8",
    )
    structure = AbacusSTRU.read(path)
    assert structure is not None
    assert structure.labels == ["O", "H", "H"]
    assert structure.masses == [15.9994, 2.014, 2.014]

    written = tmp_path / "roundtrip.STRU"
    assert structure.write(written)
    assert "H 2.014 D.upf" in written.read_text(encoding="utf-8")
    reread = AbacusSTRU.read(written)
    assert reread is not None
    assert reread.masses == structure.masses


def test_structure_masses_can_be_overridden_by_element_or_label() -> None:
    """Mass overrides replace elements, or single atoms through their label."""
    structure = AbacusSTRU(
        cell=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        atoms=[
            AbacusATOM(label="H", element="H", coord=(0.0, 0.0, 0.0), mass=1.0079),
            AbacusATOM(label="H1", element="H", coord=(0.0, 0.0, 1.0), mass=1.0079),
            AbacusATOM(label="O", element="O", coord=(0.0, 0.0, 2.0), mass=15.9994),
        ],
        metadata={"atom_type": "cartesian"},
    )
    assert structure.masses_with_overrides() == [1.0079, 1.0079, 15.9994]
    assert structure.masses_with_overrides({}) == [1.0079, 1.0079, 15.9994]
    assert structure.masses_with_overrides({"H": 2.014}) == [2.014, 2.014, 15.9994]
    assert structure.masses_with_overrides({"H": 2.014, "O": 18.0}) == [
        2.014,
        2.014,
        18.0,
    ]
    assert structure.masses_with_overrides({"H1": 2.014}) == [1.0079, 2.014, 15.9994]
    with pytest.raises(ValueError):
        structure.masses_with_overrides({"C": 12.0})


def test_make_supercell_replicates_and_keeps_attributes() -> None:
    structure = _structure()

    supercell = make_supercell(structure, [2, 1, 1])

    assert supercell.natoms == 6
    assert supercell.cell[0][0] == pytest.approx(8.0)
    assert supercell.cell[2][2] == pytest.approx(8.0)
    assert supercell.pps[:3] == ["Si.upf", "O.upf", "O.upf"]
    assert supercell.orbs[:3] == ["Si.orb", "O.orb", "O.orb"]
    assert supercell.moves[0] == (False, True, True)
    assert supercell.atom_mags[0] == pytest.approx(1.5)
    # The source is untouched.
    assert structure.natoms == 3 and structure.cell[0][0] == pytest.approx(4.0)


@pytest.mark.parametrize("repeats", [[0, 1, 1], [1, 2], [1, 1, 1.5]])
def test_make_supercell_rejects_bad_factors(repeats) -> None:
    with pytest.raises(StructureEditError):
        make_supercell(_structure(), repeats)


def test_with_vacuum_extends_one_lattice_vector() -> None:
    structure = _structure()

    slab = with_vacuum(structure, 6.0, direction="c")

    lengths = np.linalg.norm(np.asarray(slab.cell, dtype=float), axis=1)
    assert lengths[0] == pytest.approx(4.0)
    assert lengths[1] == pytest.approx(4.0)
    assert lengths[2] == pytest.approx(14.0)
    np.testing.assert_allclose(np.asarray(slab.coords), np.asarray(structure.coords))


def test_with_vacuum_center_moves_the_atoms() -> None:
    structure = _structure()

    slab = with_vacuum(structure, 6.0, direction="c", center=True)

    # Half the added vacuum ends up below the atoms, so they move 3 Angstrom.
    before = np.asarray(structure.coords, dtype=float)[:, 2]
    after = np.asarray(slab.coords, dtype=float)[:, 2]
    np.testing.assert_allclose(after - before, 3.0)


def test_with_vacuum_rejects_a_bad_thickness() -> None:
    with pytest.raises(StructureEditError):
        with_vacuum(_structure(), 0.0)


def test_select_indices_filters() -> None:
    structure = _structure()

    assert select_indices(structure, elements=["O"]) == [1, 2]
    assert select_indices(structure, indices=[0]) == [0]
    # Cartesian z from 0 to 2 Angstrom holds the first two atoms.
    assert (
        select_indices(
            structure, coordinate_range=(0.0, 2.0), direction="z", cartesian=True
        )
        == [0, 1]
    )
    # Filters combine: the last oxygen is not the selected index.
    assert select_indices(structure, indices=[1, 2], elements=["O"]) == [1, 2]
    assert select_indices(structure, indices=[0], elements=["O"]) == []


def test_select_indices_rejects_bad_input() -> None:
    structure = _structure()
    with pytest.raises(StructureEditError, match="needs atom indices"):
        select_indices(structure)
    with pytest.raises(StructureEditError, match="not present"):
        select_indices(structure, elements=["Fe"])
    with pytest.raises(StructureEditError, match="outside 1..3"):
        select_indices(structure, indices=[9])
    with pytest.raises(StructureEditError, match="unknown direction"):
        select_indices(structure, coordinate_range=(0.0, 1.0), direction="q")
    with pytest.raises(StructureEditError, match="larger than maximum"):
        select_indices(structure, coordinate_range=(2.0, 1.0))


def test_select_atoms_keeps_or_drops() -> None:
    structure = _structure()

    oxygens = select_atoms(structure, elements=["O"])
    assert oxygens.natoms == 2
    assert oxygens.elements == ["O", "O"]
    assert oxygens.cell == structure.cell

    without_silicon = select_atoms(structure, indices=[0], remove=True)
    assert without_silicon.elements == ["O", "O"]

    assert structure.natoms == 3


def test_select_atoms_rejects_an_empty_result() -> None:
    with pytest.raises(StructureEditError, match="no atoms"):
        # The index and the element filter cannot both match.
        select_atoms(_structure(), indices=[0], elements=["O"])


def test_set_coordinate_mode_switches_the_representation() -> None:
    structure = _structure()

    direct = set_coordinate_mode(structure, "direct")
    assert direct.metadata["atom_type"] == "direct"
    # The positions themselves do not move.
    np.testing.assert_allclose(np.asarray(direct.coords), np.asarray(structure.coords))
    assert structure.metadata["atom_type"] == "cartesian"

    assert set_coordinate_mode(direct, "fractional").metadata["atom_type"] == "direct"
    assert set_coordinate_mode(direct, "cartesian").metadata["atom_type"] == "cartesian"
    assert set_coordinate_mode(structure, "cart").metadata["atom_type"] == "cartesian"


def test_set_coordinate_mode_rejects_an_unknown_mode() -> None:
    with pytest.raises(StructureEditError, match="unknown coordinate mode"):
        set_coordinate_mode(_structure(), "polar")


def test_fix_atoms_by_index_and_range() -> None:
    structure = _structure()

    fixed = fix_atoms(structure, indices=[0])
    assert fixed.moves[0] == (False, False, False)
    assert fixed.moves[1] == (True, True, True)

    # The oxygen at fractional z = 0.125 sits below the window.
    windowed = fix_atoms(
        structure, coordinate_range=(0.0, 0.1), direction="c", cartesian=False
    )
    assert windowed.moves[0] == (False, False, False)
    assert windowed.moves[1] == (True, True, True)

    partial = fix_atoms(structure, elements=["O"], move=(True, False, False))
    assert partial.moves[1] == (True, False, False)
    assert partial.moves[2] == (True, False, False)
    assert partial.moves[0] == (False, True, True)

    freed = fix_atoms(structure, elements=["O"], free_others=True)
    assert freed.moves[1] == (False, False, False)
    assert freed.moves[0] == (True, True, True)
    assert structure.moves[1] == (True, True, True)


def test_fix_atoms_rejects_an_empty_selection() -> None:
    with pytest.raises(StructureEditError, match="no atom matches"):
        fix_atoms(_structure(), indices=[], elements=None)


def test_build_slab_cuts_a_surface_with_vacuum_along_c() -> None:
    structure = _structure()

    slab = build_slab(structure, miller_indices=(1, 0, 0), layers=2, vacuum=15.0)

    lengths = np.linalg.norm(np.asarray(slab.cell, dtype=float), axis=1)
    assert slab.natoms > 0
    assert lengths[2] >= 15.0
    assert lengths[2] > lengths[0]
    # The pseudopotential data survives the ASE round trip.
    assert set(slab.pps) == {"Si.upf", "O.upf"}
    assert set(slab.orbs) == {"Si.orb", "O.orb"}
    # Only the element that had a moment keeps one; ASE's zero fill is removed.
    assert {atom.mag for atom in slab.atoms} == {1.5, None}
    assert structure.natoms == 3


def test_build_slab_moves_the_vacuum_to_the_requested_direction() -> None:
    structure = _structure()

    slab = build_slab(
        structure,
        miller_indices=(1, 0, 0),
        layers=1,
        vacuum=12.0,
        vacuum_direction="a",
    )

    lengths = np.linalg.norm(np.asarray(slab.cell, dtype=float), axis=1)
    assert lengths[0] >= 12.0
    assert lengths[0] > lengths[1]


def test_build_slab_applies_an_in_plane_supercell() -> None:
    structure = _structure()

    plain = build_slab(structure, layers=1, vacuum=5.0)
    wider = build_slab(structure, layers=1, vacuum=5.0, surface_supercell=(2, 1))

    assert wider.natoms == 2 * plain.natoms
    assert set(wider.pps) == {"Si.upf", "O.upf"}


def test_build_slab_adds_atoms_with_more_layers() -> None:
    structure = _structure()

    one = build_slab(structure, layers=1, vacuum=5.0)
    three = build_slab(structure, layers=3, vacuum=5.0)

    assert three.natoms > one.natoms


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"miller_indices": (0, 0, 0)}, "must not all be zero"),
        ({"miller_indices": (1, 0)}, "three integers"),
        ({"layers": 0}, "must be positive"),
        ({"vacuum": -1.0}, "non-negative"),
        ({"vacuum_direction": "d"}, "unknown vacuum direction"),
        ({"surface_supercell": (1,)}, "two factors"),
    ],
)
def test_build_slab_rejects_bad_parameters(kwargs, message: str) -> None:
    with pytest.raises(StructureEditError, match=message):
        build_slab(_structure(), **kwargs)


def test_build_slab_rejects_empty_atoms() -> None:
    structure = _structure()
    structure.atoms[0].label = "Si_empty"

    with pytest.raises(StructureEditError, match="empty atoms"):
        build_slab(structure)


def test_fix_slab_bottom_fixes_the_lower_half() -> None:
    # Fractional c is 0, 0.125 and 0.625, so the cut sits at 0.3125.
    fixed = fix_slab_bottom(_structure(), direction="c")

    assert fixed.moves[0] == (False, False, False)
    assert fixed.moves[1] == (False, False, False)
    assert fixed.moves[2] == (True, True, True)


def test_fix_slab_bottom_honours_the_fraction() -> None:
    everything = fix_slab_bottom(_structure(), fraction=1.0)
    assert everything.moves == [(False, False, False)] * 3

    lowest_only = fix_slab_bottom(_structure(), fraction=0.0)
    assert lowest_only.moves[0] == (False, False, False)
    assert lowest_only.moves[1] == (True, True, True)


@pytest.mark.parametrize("fraction", [-0.1, 1.5])
def test_fix_slab_bottom_rejects_a_bad_fraction(fraction: float) -> None:
    with pytest.raises(StructureEditError, match="between 0 and 1"):
        fix_slab_bottom(_structure(), fraction=fraction)


def test_build_slab_can_fix_the_bottom_half() -> None:
    slab = build_slab(_structure(), layers=3, vacuum=10.0, fix_fraction=0.5)

    moves = slab.moves
    assert (False, False, False) in moves
    assert (True, True, True) in moves
    # The fixed atoms are the ones lower along the vacuum direction.
    direct = np.asarray(slab.coords_direct, dtype=float)[:, 2]
    fixed = [value for value, move in zip(direct, moves) if move == (False, False, False)]
    free = [value for value, move in zip(direct, moves) if move == (True, True, True)]
    assert max(fixed) < min(free)


def _write_structure(tmp_path: Path) -> Path:
    source = tmp_path / "source.STRU"
    assert _structure().write(str(source))
    return source


def test_editstru_supercell_writes_a_new_file(tmp_path: Path) -> None:
    source = _write_structure(tmp_path)
    output = tmp_path / "super.STRU"

    assert main(["file", "editstru", "supercell", str(source), "-o", str(output), "-n", "2", "1", "1"]) == 0

    result = AbacusSTRU.read(str(output))
    assert result is not None
    assert result.natoms == 6
    assert result.pps[:3] == ["Si.upf", "Si.upf", "O.upf"]


def test_editstru_supercell_groups_atoms_into_one_species_block(tmp_path: Path) -> None:
    source = _write_structure(tmp_path)
    output = tmp_path / "super.STRU"

    assert main(["file", "editstru", "supercell", str(source), "-o", str(output), "-n", "2", "1", "1"]) == 0

    text = output.read_text(encoding="utf-8")
    species = [
        line.split()[0]
        for line in text.split("ATOMIC_SPECIES", 1)[1].split("NUMERICAL_ORBITAL", 1)[0].strip().splitlines()
    ]
    assert species == ["Si", "O"]

    result = AbacusSTRU.read(str(output))
    assert result is not None
    assert result.labels == ["Si", "Si", "O", "O", "O", "O"]


def test_editstru_refuses_to_overwrite(tmp_path: Path) -> None:
    source = _write_structure(tmp_path)
    output = tmp_path / "super.STRU"
    output.write_text("keep me", encoding="utf-8")

    with pytest.raises(RuntimeError, match="already exists"):
        main(["file", "editstru", "supercell", str(source), "-o", str(output), "-n", "2", "1", "1"])

    assert output.read_text(encoding="utf-8") == "keep me"

    assert main([
        "file", "editstru", "supercell", str(source),
        "-o", str(output), "-n", "2", "1", "1", "--override",
    ]) == 0


def test_editstru_vacuum_reports_json(tmp_path: Path, capsys) -> None:
    source = _write_structure(tmp_path)
    output = tmp_path / "slab.STRU"

    assert main([
        "file", "editstru", "vacuum", str(source),
        "-o", str(output), "-t", "6", "--direction", "c", "--json",
    ]) == 0

    stdout = capsys.readouterr().out
    payload = json.loads(stdout[stdout.index("{") :])
    assert payload["action"] == "vacuum"
    assert payload["atoms_after"] == 3
    assert payload["cell_lengths"][2] == pytest.approx(14.0)


def test_editstru_slab_writes_a_slab(tmp_path: Path) -> None:
    source = _write_structure(tmp_path)
    output = tmp_path / "slab.STRU"

    assert main([
        "file", "editstru", "slab", str(source),
        "-o", str(output), "--miller", "1", "0", "0",
        "--layers", "2", "--vacuum", "10", "--vacuum-direction", "c",
    ]) == 0

    slab = AbacusSTRU.read(str(output))
    assert slab is not None
    assert slab.natoms > 0
    assert set(slab.pps) == {"Si.upf", "O.upf"}
    lengths = np.linalg.norm(np.asarray(slab.cell, dtype=float), axis=1)
    assert lengths[2] >= 10.0


def test_editstru_slab_fix_flag_sets_constraints(tmp_path: Path) -> None:
    source = _write_structure(tmp_path)
    output = tmp_path / "fixed.STRU"

    assert main([
        "file", "editstru", "slab", str(source),
        "-o", str(output), "--layers", "3", "--vacuum", "10", "--fix",
    ]) == 0

    slab = AbacusSTRU.read(str(output))
    assert slab is not None
    assert (False, False, False) in slab.moves
    assert (True, True, True) in slab.moves

    free_output = tmp_path / "free.STRU"
    assert main([
        "file", "editstru", "slab", str(source),
        "-o", str(free_output), "--layers", "3", "--vacuum", "10",
    ]) == 0
    free_slab = AbacusSTRU.read(str(free_output))
    assert free_slab is not None
    assert set(free_slab.moves) == {(True, True, True)}


def test_editstru_coordinate_actions_write_each_representation(tmp_path: Path) -> None:
    source = _write_structure(tmp_path)
    original = AbacusSTRU.read(str(source))
    assert original is not None

    direct = tmp_path / "direct.STRU"
    assert main([
        "file", "editstru", "direct", str(source), "-o", str(direct),
    ]) == 0
    assert "ATOMIC_POSITIONS\nDirect" in direct.read_text(encoding="utf-8")
    converted = AbacusSTRU.read(str(direct))
    assert converted is not None
    np.testing.assert_allclose(
        np.asarray(converted.coords_direct, dtype=float),
        np.asarray(original.coords_direct, dtype=float),
        atol=1e-8,
    )

    cartesian = tmp_path / "cartesian.STRU"
    assert main([
        "file", "editstru", "cartesian", str(direct), "-o", str(cartesian),
    ]) == 0
    assert "ATOMIC_POSITIONS\nCartesian" in cartesian.read_text(encoding="utf-8")
    back = AbacusSTRU.read(str(cartesian))
    assert back is not None
    np.testing.assert_allclose(
        np.asarray(back.coords, dtype=float),
        np.asarray(original.coords, dtype=float),
        atol=1e-8,
    )
    assert back.pps == original.pps


def test_editstru_coordinate_actions_are_idempotent(tmp_path: Path) -> None:
    source = _write_structure(tmp_path)
    output = tmp_path / "cartesian.STRU"

    # Asking for the representation the structure already uses changes nothing.
    assert main([
        "file", "editstru", "cartesian", str(source), "-o", str(output),
    ]) == 0

    original = AbacusSTRU.read(str(source))
    converted = AbacusSTRU.read(str(output))
    assert original is not None and converted is not None
    np.testing.assert_allclose(
        np.asarray(converted.coords, dtype=float),
        np.asarray(original.coords, dtype=float),
        atol=1e-8,
    )


# Tests for primitive/standardize/conventional cell functions

def test_find_primitive_reduces_atoms(tmp_path):
    """Primitive cell should have fewer atoms than the input."""
    from abacustools.data.structure import find_primitive
    from abacustools.io.stru import AbacusSTRU

    # Create an FCC structure (4 atoms in conventional cell)
    structure = AbacusSTRU.read("tests/fixtures/FCC_STRU")
    if structure is None:
        pytest.skip("FCC_STRU fixture not available")

    primitive = find_primitive(structure)
    assert primitive.natoms < structure.natoms


def test_find_primitive_preserves_attributes(tmp_path):
    """Primitive cell should preserve pseudopotential and orbital files."""
    from abacustools.data.structure import find_primitive
    from abacustools.io.stru import AbacusSTRU

    # Use NiO structure
    structure = AbacusSTRU.read("/mnt/e/profsoftfiles/abacusfiles/sp/NiO-DFTU/DFTU/STRU")
    if structure is None:
        pytest.skip("NiO STRU not available")

    primitive = find_primitive(structure)

    # Check that pseudopotential files are preserved
    pp_files = {atom.pp for atom in primitive.atoms if atom.pp}
    original_pp = {atom.pp for atom in structure.atoms if atom.pp}
    assert pp_files == original_pp

    # Check that orbital files are preserved
    orb_files = {atom.orb for atom in primitive.atoms if atom.orb}
    original_orb = {atom.orb for atom in structure.atoms if atom.orb}
    assert orb_files == original_orb


def test_find_conventional_increases_atoms(tmp_path):
    """Conventional cell may have more atoms than primitive."""
    from abacustools.data.structure import find_conventional
    from abacustools.io.stru import AbacusSTRU

    # Use NiO structure (rhombohedral setting)
    structure = AbacusSTRU.read("/mnt/e/profsoftfiles/abacusfiles/sp/NiO-DFTU/DFTU/STRU")
    if structure is None:
        pytest.skip("NiO STRU not available")

    conventional = find_conventional(structure)
    # Conventional cell should have at least as many atoms
    assert conventional.natoms >= structure.natoms


def test_standardize_cell_default(tmp_path):
    """Standardize should return a standardized conventional cell."""
    from abacustools.data.structure import standardize_cell
    from abacustools.io.stru import AbacusSTRU

    structure = AbacusSTRU.read("/mnt/e/profsoftfiles/abacusfiles/sp/NiO-DFTU/DFTU/STRU")
    if structure is None:
        pytest.skip("NiO STRU not available")

    standardized = standardize_cell(structure)
    # Should have valid structure
    assert standardized.natoms > 0
    assert len(standardized.cell) == 3


def test_standardize_cell_to_primitive(tmp_path):
    """Standardize with to_primitive should reduce to primitive cell."""
    from abacustools.data.structure import standardize_cell
    from abacustools.io.stru import AbacusSTRU

    structure = AbacusSTRU.read("/mnt/e/profsoftfiles/abacusfiles/sp/NiO-DFTU/DFTU/STRU")
    if structure is None:
        pytest.skip("NiO STRU not available")

    standardized = standardize_cell(structure, to_primitive=True)
    # Should have fewer atoms than original
    assert standardized.natoms <= structure.natoms


def _rutile(noise: float = 0.0, seed: int = 3) -> AbacusSTRU:
    """Return a rutile-like tetragonal cell, perturbed when ``noise`` is set."""
    lattice = np.diag([4.594, 4.594, 2.959]).astype(float)
    u = 0.3053
    fractional = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [u, u, 0.0],
            [-u, -u, 0.0],
            [0.5 + u, 0.5 - u, 0.5],
            [0.5 - u, 0.5 + u, 0.5],
        ]
    )
    if noise:
        generator = np.random.default_rng(seed)
        lattice = lattice + generator.normal(0.0, noise, lattice.shape)
        fractional = fractional + generator.normal(0.0, noise, fractional.shape)
    atoms = [
        AbacusATOM(
            label=symbol,
            element=symbol,
            coord=(0.0, 0.0, 0.0),
            pp=f"{symbol}.upf",
            orb=f"{symbol}.orb",
            move=(True, True, True),
        )
        for symbol in ("Ti", "Ti", "O", "O", "O", "O")
    ]
    structure = AbacusSTRU(
        cell=lattice.tolist(), atoms=atoms, metadata={"atom_type": "direct"}
    )
    structure.coords_direct = fractional.tolist()
    return structure


def _space_group_number(structure: AbacusSTRU, symprec: float) -> int:
    """Return the spglib space group number of a structure."""
    import spglib
    from ase.data import atomic_numbers

    numbers = [
        int(atomic_numbers[str(atom.element or atom.label).capitalize()])
        for atom in structure.atoms
    ]
    dataset = spglib.get_symmetry_dataset(
        (
            np.asarray(structure.cell, dtype=float),
            np.asarray(structure.coords_direct, dtype=float),
            numbers,
        ),
        symprec=symprec,
    )
    return 0 if dataset is None else int(dataset.number)


def test_find_primitive_converts_spglib_fractional_coordinates_to_cartesian():
    """The primitive cell keeps the R-3c symmetry of a corundum structure."""
    from pymatgen.core import Lattice, Structure

    from abacustools.data.structure import find_primitive

    conventional = AbacusSTRU.from_pymatgen(
        Structure.from_spacegroup(
            "R-3c",
            Lattice.hexagonal(5.09190205, 13.77429765),
            ["Fe", "O"],
            [[0.0, 0.0, 0.14517717], [0.0, 0.3054009, 0.75]],
        )
    )

    primitive = find_primitive(conventional)

    assert conventional.natoms == 30
    assert primitive.natoms == 10
    assert _space_group_number(primitive, symprec=1e-6) == 167
    assert abs(np.linalg.det(np.asarray(primitive.cell))) == pytest.approx(
        abs(np.linalg.det(np.asarray(conventional.cell))) / 3
    )


def test_symmetrize_removes_small_errors_and_keeps_the_atoms(tmp_path):
    """Noise below symprec is averaged away and the symmetry becomes exact."""
    noisy = _rutile(noise=1e-4)
    assert _space_group_number(noisy, symprec=1e-8) == 1
    before = np.asarray(noisy.coords_direct, dtype=float)

    clean = symmetrize_structure(noisy, symprec=1e-2)

    assert _space_group_number(clean, symprec=1e-8) == 136
    metric = np.asarray(clean.cell, dtype=float) @ np.asarray(clean.cell, dtype=float).T
    assert metric[0, 0] == pytest.approx(metric[1, 1])
    assert metric[0, 1] == pytest.approx(0.0, abs=1e-10)
    assert metric[1, 2] == pytest.approx(0.0, abs=1e-10)
    assert clean.natoms == noisy.natoms
    assert clean.labels == noisy.labels
    assert clean.atoms[0].pp == "Ti.upf"
    assert clean.atoms[0].orb == "Ti.orb"
    assert clean.atoms[0].move == (True, True, True)
    # The recipe copies the structure instead of editing it in place.
    assert np.array_equal(np.asarray(noisy.coords_direct, dtype=float), before)


def test_symmetrize_keep_cell_leaves_the_lattice_alone():
    noisy = _rutile(noise=1e-4)

    clean = symmetrize_structure(noisy, symprec=1e-2, keep_cell=True)

    assert np.array_equal(np.asarray(clean.cell, dtype=float), np.asarray(noisy.cell, dtype=float))
    shift = np.asarray(clean.coords_direct, dtype=float) - np.asarray(
        noisy.coords_direct, dtype=float
    )
    shift -= np.rint(shift)
    assert np.max(np.abs(shift)) > 0


def test_symmetrize_leaves_an_ideal_structure_unchanged():
    ideal = _rutile()

    clean = symmetrize_structure(ideal)

    shift = np.asarray(clean.coords_direct, dtype=float) - np.asarray(
        ideal.coords_direct, dtype=float
    )
    shift -= np.rint(shift)
    assert np.allclose(shift, 0.0, atol=1e-12)
    assert np.allclose(np.asarray(clean.cell, dtype=float), np.asarray(ideal.cell, dtype=float))


def test_symmetrize_needs_a_periodic_cell():
    structure = _rutile()
    structure.cell = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    with pytest.raises(StructureEditError, match="periodic cell"):
        symmetrize_structure(structure)


def test_editstru_symmetrize_writes_a_clean_file(tmp_path: Path, capsys) -> None:
    source = tmp_path / "noisy.STRU"
    assert _rutile(noise=1e-4).write(str(source))
    output = tmp_path / "clean.STRU"

    assert main([
        "file", "editstru", "symmetrize", str(source),
        "-o", str(output), "--symprec", "0.01", "--json",
    ]) == 0

    stdout = capsys.readouterr().out
    payload = json.loads(stdout[stdout.index("{"):])
    assert payload["action"] == "symmetrize"
    assert payload["space_group_number"] == 136
    assert payload["space_group"] == "P4_2/mnm"
    assert payload["cell_idealized"] is True
    assert payload["max_displacement_angstrom"] > 0
    assert payload["atoms_before"] == payload["atoms_after"] == 6

    clean = AbacusSTRU.read(str(output))
    assert clean is not None
    assert _space_group_number(clean, symprec=1e-8) == 136


def test_editstru_symmetrize_notes_a_p1_result(tmp_path: Path, capsys) -> None:
    source = tmp_path / "noisy.STRU"
    assert _rutile(noise=1e-4).write(str(source))
    output = tmp_path / "clean.STRU"

    assert main([
        "file", "editstru", "symmetrize", str(source), "-o", str(output),
    ]) == 0

    stdout = capsys.readouterr().out
    assert "P1 (No. 1)" in stdout
    assert "raise --symprec" in stdout


def test_editstru_primitive_cli(tmp_path):
    """Test the primitive CLI command."""
    from abacustools.io.stru import AbacusSTRU

    structure = AbacusSTRU.read("/mnt/e/profsoftfiles/abacusfiles/sp/NiO-DFTU/DFTU/STRU")
    if structure is None:
        pytest.skip("NiO STRU not available")

    input_file = tmp_path / "STRU"
    output_file = tmp_path / "STRU_primitive"
    structure.write(str(input_file))

    from abacustools.main import main
    import sys

    sys.argv = [
        "abacustools", "file", "editstru", "primitive",
        str(input_file), "-o", str(output_file)
    ]
    result = main()
    assert result == 0
    assert output_file.exists()

    primitive = AbacusSTRU.read(str(output_file))
    assert primitive.natoms < structure.natoms


def test_editstru_conventional_cli(tmp_path):
    """Test the conventional CLI command."""
    from abacustools.io.stru import AbacusSTRU

    structure = AbacusSTRU.read("/mnt/e/profsoftfiles/abacusfiles/sp/NiO-DFTU/DFTU/STRU")
    if structure is None:
        pytest.skip("NiO STRU not available")

    input_file = tmp_path / "STRU"
    output_file = tmp_path / "STRU_conventional"
    structure.write(str(input_file))

    from abacustools.main import main
    import sys

    sys.argv = [
        "abacustools", "file", "editstru", "conventional",
        str(input_file), "-o", str(output_file)
    ]
    result = main()
    assert result == 0
    assert output_file.exists()


def test_editstru_standardize_cli(tmp_path):
    """Test the standardize CLI command."""
    from abacustools.io.stru import AbacusSTRU

    structure = AbacusSTRU.read("/mnt/e/profsoftfiles/abacusfiles/sp/NiO-DFTU/DFTU/STRU")
    if structure is None:
        pytest.skip("NiO STRU not available")

    input_file = tmp_path / "STRU"
    output_file = tmp_path / "STRU_standardized"
    structure.write(str(input_file))

    from abacustools.main import main
    import sys

    sys.argv = [
        "abacustools", "file", "editstru", "standardize",
        str(input_file), "-o", str(output_file)
    ]
    result = main()
    assert result == 0
    assert output_file.exists()


# Tests for substituting atoms and choosing the dopant resources


def _host_structure() -> AbacusSTRU:
    """Return a Si2O structure whose atoms carry resources and moments."""
    return AbacusSTRU(
        cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        atoms=[
            AbacusATOM(
                label="Si", element="Si", coord=(0.0, 0.0, 0.0),
                pp="Si.upf", orb="Si.orb", mag=0.5, angle1=90.0,
            ),
            AbacusATOM(
                label="Si", element="Si", coord=(2.0, 2.0, 2.0),
                pp="Si.upf", orb="Si.orb",
            ),
            AbacusATOM(
                label="O", element="O", coord=(1.0, 1.0, 1.0),
                pp="O.upf", orb="O.orb",
            ),
        ],
        metadata={"atom_type": "cartesian"},
    )


def _dopant_library(tmp_path: Path) -> Path:
    """Return a library directory holding iron files."""
    library = tmp_path / "library"
    library.mkdir()
    (library / "Fe.upf").write_text("pseudo", encoding="utf-8")
    (library / "Fe_gga_7au_100Ry_2s2p1d.orb").write_text("orb", encoding="utf-8")
    return library


def _configure_library(monkeypatch, library: Path) -> None:
    """Point the default resource library at a temporary directory."""
    monkeypatch.setitem(
        CONFIG,
        "resources",
        {
            "default": "test",
            "orb_variant": "DZP",
            "libraries": {"test": {"pp": str(library), "orb": str(library)}},
        },
    )


def test_substitute_reuses_the_files_of_an_element_in_the_structure() -> None:
    host = _host_structure()

    resources = resolve_dopant_resources(host, "O")

    assert resources.pp == "O.upf"
    assert resources.orb == "O.orb"
    assert resources.pp_source == "structure"
    assert resources.orb_source == "structure"
    assert "already present" in resources.pp_reason
    assert "reused" in resources.orb_reason

    edited = substitute_atoms(host, element="O", indices=[0], resources=resources)

    assert edited.atoms[0].element == "O"
    assert edited.atoms[0].label == "O"
    assert edited.atoms[0].pp == "O.upf"
    assert edited.atoms[0].orb == "O.orb"
    assert edited.atoms[0].mass == pytest.approx(15.999, abs=1e-3)
    assert edited.atoms[2].pp == "O.upf"
    assert host.atoms[0].element == "Si"


def test_substitute_uses_the_configured_library_for_a_missing_element(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_library(monkeypatch, _dopant_library(tmp_path))
    host = _host_structure()

    resources = resolve_dopant_resources(host, "Fe")

    assert resources.pp == "Fe.upf"
    assert resources.orb == "Fe_gga_7au_100Ry_2s2p1d.orb"
    assert resources.pp_source == "library"
    assert resources.orb_source == "library"
    assert resources.library == "test"
    assert "not present" in resources.pp_reason
    assert "'test'" in resources.orb_reason
    assert "DZP" in resources.orb_reason

    edited = substitute_atoms(host, element="Fe", indices=[0, 1], resources=resources)

    assert [atom.element for atom in edited.atoms] == ["Fe", "Fe", "O"]
    assert {atom.label for atom in edited.atoms} == {"Fe", "O"}
    assert edited.atoms[0].pp == "Fe.upf"
    assert edited.atoms[0].mass == pytest.approx(55.845, abs=1e-3)


def test_substitute_clears_the_moments_unless_they_are_kept() -> None:
    host = _host_structure()
    resources = resolve_dopant_resources(host, "O")

    cleared = substitute_atoms(host, element="O", indices=[0], resources=resources)
    assert cleared.atoms[0].mag is None
    assert cleared.atoms[0].angle1 is None
    assert cleared.atoms[0].type_mag == 0.0

    kept = substitute_atoms(
        host, element="O", indices=[0], resources=resources, keep_moments=True
    )
    assert kept.atoms[0].mag == 0.5
    assert kept.atoms[0].angle1 == 90.0


def test_substitute_rejects_an_element_with_several_resources() -> None:
    host = _host_structure()
    host.atoms[1].pp = "Si_other.upf"

    with pytest.raises(SubstitutionError, match="several pp"):
        resolve_dopant_resources(host, "Si")


def test_substitute_rejects_a_label_that_belongs_to_another_element() -> None:
    host = _host_structure()
    resources = resolve_dopant_resources(host, "O")

    with pytest.raises(SubstitutionError, match="already belongs"):
        substitute_atoms(
            host, element="O", indices=[0], resources=resources, label="Si"
        )


def test_editstru_substitute_explains_the_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _configure_library(monkeypatch, _dopant_library(tmp_path))
    source = tmp_path / "STRU"
    assert _host_structure().write(str(source))
    output = tmp_path / "doped.STRU"

    assert main([
        "file", "editstru", "substitute", str(source),
        "-o", str(output), "--element", "Fe", "--indices", "1",
    ]) == 0
    report = capsys.readouterr().out

    assert "Fe is not present in the input structure" in report
    assert "configured resource library 'test'" in report
    assert "pseudopotential: Fe.upf" in report
    assert "orbital: Fe_gga_7au_100Ry_2s2p1d.orb" in report

    doped = AbacusSTRU.read(str(output))
    assert doped is not None
    assert doped.atoms[0].element == "Fe"
    assert doped.atoms[0].pp == "Fe.upf"
    assert doped.atoms[0].orb == "Fe_gga_7au_100Ry_2s2p1d.orb"
    assert doped.atoms[1].pp == "Si.upf"


def test_editstru_substitute_accepts_explicit_files(tmp_path: Path, capsys) -> None:
    source = tmp_path / "STRU"
    assert _host_structure().write(str(source))
    output = tmp_path / "doped.STRU"

    assert main([
        "file", "editstru", "substitute", str(source), "-o", str(output),
        "--element", "Fe", "--elements", "Si",
        "--pp", "MY.upf", "--orb", "MY.orb", "--json",
    ]) == 0
    stdout = capsys.readouterr().out
    payload = json.loads(stdout[stdout.index("{"):])

    assert payload["dopant"] == "Fe"
    assert payload["pseudopotential"] == "MY.upf"
    assert payload["pseudopotential_source"] == "command line"
    assert payload["orbital"] == "MY.orb"
    assert payload["substituted_atoms"] == [1, 2]

    doped = AbacusSTRU.read(str(output))
    assert doped is not None
    assert [atom.pp for atom in doped.atoms] == ["MY.upf", "MY.upf", "O.upf"]
