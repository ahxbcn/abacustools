"""Vacancy formation energy helpers."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, cast

import numpy as np

from abacustools.data.grid_files import output_directory
from abacustools.io.abacus import ReadInput
from abacustools.io.stru import AbacusATOM, AbacusSTRU


ELEMENT_CRYSTAL_STRUCTURES = {
    "Li": {"crystal": "bcc", "a": 3.51},
    "Be": {"crystal": "hcp", "a": 2.27, "c": 3.59},
    "Na": {"crystal": "bcc", "a": 4.23},
    "Mg": {"crystal": "hcp", "a": 3.21, "c": 5.21},
    "Al": {"crystal": "fcc", "a": 4.05},
    "Si": {"crystal": "diamond", "a": 5.43},
    "K": {"crystal": "bcc", "a": 5.23},
    "Ca": {"crystal": "fcc", "a": 5.58},
    "Sc": {"crystal": "hcp", "a": 3.31, "c": 5.27},
    "Ti": {"crystal": "hcp", "a": 2.95, "c": 4.68},
    "V": {"crystal": "bcc", "a": 3.03},
    "Cr": {"crystal": "bcc", "a": 2.88},
    "Mn": {"crystal": "bcc", "a": 2.91},
    "Fe": {"crystal": "bcc", "a": 2.87},
    "Co": {"crystal": "hcp", "a": 2.51, "c": 4.07},
    "Ni": {"crystal": "fcc", "a": 3.52},
    "Cu": {"crystal": "fcc", "a": 3.61},
    "Zn": {"crystal": "hcp", "a": 2.66, "c": 4.95},
    "Ga": {"crystal": "fcc", "a": 4.50},
    "Ge": {"crystal": "diamond", "a": 5.69},
    "Rb": {"crystal": "bcc", "a": 5.58},
    "Sr": {"crystal": "fcc", "a": 6.08},
    "Y": {"crystal": "hcp", "a": 3.65, "c": 5.73},
    "Zr": {"crystal": "hcp", "a": 3.23, "c": 5.15},
    "Nb": {"crystal": "bcc", "a": 3.30},
    "Mo": {"crystal": "bcc", "a": 3.15},
    "Tc": {"crystal": "hcp", "a": 2.74, "c": 4.44},
    "Ru": {"crystal": "hcp", "a": 2.71, "c": 4.28},
    "Rh": {"crystal": "fcc", "a": 3.80},
    "Pd": {"crystal": "fcc", "a": 3.89},
    "Ag": {"crystal": "fcc", "a": 4.09},
    "Cd": {"crystal": "hcp", "a": 2.98, "c": 5.62},
    "In": {"crystal": "bcc", "a": 3.25},
    "Sn": {"crystal": "diamond", "a": 6.49},
    "Cs": {"crystal": "bcc", "a": 6.05},
    "Ba": {"crystal": "bcc", "a": 5.02},
    "La": {"crystal": "hcp", "a": 3.75, "c": 5.75},
    "Ce": {"crystal": "fcc", "a": 5.16},
    "Pr": {"crystal": "hcp", "a": 3.65, "c": 5.75},
    "Nd": {"crystal": "hcp", "a": 3.65, "c": 5.73},
    "Pm": {"crystal": "hcp", "a": 3.65, "c": 5.73},
    "Sm": {"crystal": "hcp", "a": 3.65, "c": 5.73},
    "Eu": {"crystal": "bcc", "a": 4.58},
    "Gd": {"crystal": "hcp", "a": 3.63, "c": 5.78},
    "Tb": {"crystal": "hcp", "a": 3.60, "c": 5.70},
    "Dy": {"crystal": "hcp", "a": 3.59, "c": 5.65},
    "Ho": {"crystal": "hcp", "a": 3.58, "c": 5.62},
    "Er": {"crystal": "hcp", "a": 3.56, "c": 5.59},
    "Tm": {"crystal": "hcp", "a": 3.54, "c": 5.56},
    "Yb": {"crystal": "fcc", "a": 5.48},
    "Lu": {"crystal": "hcp", "a": 3.50, "c": 5.55},
    "Hf": {"crystal": "hcp", "a": 3.19, "c": 5.05},
    "Ta": {"crystal": "bcc", "a": 3.30},
    "W": {"crystal": "bcc", "a": 3.16},
    "Re": {"crystal": "hcp", "a": 2.76, "c": 4.46},
    "Os": {"crystal": "hcp", "a": 2.74, "c": 4.32},
    "Ir": {"crystal": "fcc", "a": 3.84},
    "Pt": {"crystal": "fcc", "a": 3.92},
    "Au": {"crystal": "fcc", "a": 4.08},
    "Hg": {"crystal": "hcp", "a": 2.99, "c": 5.01},
    "Tl": {"crystal": "hcp", "a": 3.46, "c": 5.52},
    "Pb": {"crystal": "fcc", "a": 4.95},
}


def build_elemental_crystal(
    element: str,
    pp: Optional[str] = None,
    orb: Optional[str] = None,
) -> AbacusSTRU:
    """Build the most stable elemental crystal structure for ``element``.

    Uses the ASE ``bulk`` builder with the reference lattice parameters from
    :data:`ELEMENT_CRYSTAL_STRUCTURES` (the same table used by abacus-test).
    """
    from ase.build import bulk

    if element not in ELEMENT_CRYSTAL_STRUCTURES:
        raise ValueError(f"element {element!r} is not supported for reference crystals")
    info = ELEMENT_CRYSTAL_STRUCTURES[element]
    crystal = info["crystal"]
    if crystal == "bcc":
        atoms = bulk(element, "bcc", a=info["a"])
    elif crystal == "fcc":
        atoms = bulk(element, "fcc", a=info["a"])
    elif crystal == "hcp":
        atoms = bulk(element, "hcp", a=info["a"], c=info["c"])
    elif crystal == "diamond":
        atoms = bulk(element, "diamond", a=info["a"])
    else:
        raise ValueError(f"crystal structure {crystal!r} is not supported")

    if pp is not None:
        atoms.info["pp"] = {element: pp}
    if orb is not None:
        atoms.info["orb"] = {element: orb}
    return AbacusSTRU.from_ase(atoms)


def set_atom_empty(structure: AbacusSTRU, index: int) -> AbacusSTRU:
    """Return a copy with the atom at 0-based ``index`` turned into an empty atom.

    The atom keeps its position but is renamed to ``<element>_empty`` and moved
    to the end of the structure. ABACUS treats any label containing ``empty`` as
    an empty element, which is the same convention abacus-test uses for
    vacancies.
    """
    if index < 0 or index >= structure.natoms:
        raise IndexError(f"atom index {index} is out of range for {structure.natoms} atoms")

    new = copy.deepcopy(structure)
    atom = cast(AbacusATOM, new[index])
    element = atom.element or atom.label
    vacancy = atom.model_copy(deep=True)
    vacancy.label = f"{element}_empty"
    vacancy.element = element
    del new[index]
    new.append(vacancy)
    return new


@dataclass(frozen=True)
class BandEdges:
    """Band edges read from an ABACUS eigenvalue/occupation table."""

    vbm_ev: float
    cbm_ev: Optional[float]
    band_gap_ev: Optional[float]
    source: Path


def _last_ionic_step(lines: list[str]) -> list[str]:
    """Keep the last appended ionic-step block of an ``eig_occ.txt`` file."""
    starts = [
        index
        for index, line in enumerate(lines)
        if re.match(r"^\s*\d+\s+#\s*ionic step\s*$", line, re.IGNORECASE)
    ]
    return lines[starts[-1] :] if starts else lines


def _read_band_levels(path: Path) -> list[tuple[float, float]]:
    """Read all ``(energy, occupation)`` pairs from either file spelling."""
    lines = _last_ionic_step(path.read_text(encoding="utf-8", errors="ignore").splitlines())
    levels: list[tuple[float, float]] = []
    spin_polarized = False
    in_spin_block = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("BAND"):
            spin_polarized = "Spin up" in stripped
            in_spin_block = False
            continue
        if stripped.lower().startswith("spin=") and "k-point=" in stripped.lower():
            in_spin_block = True
            continue
        values = stripped.split()
        if not values or not values[0].isdigit() or len(values) < 3:
            continue
        try:
            if stripped.startswith("BAND") or in_spin_block or len(values) <= 4:
                levels.append((float(values[1]), float(values[2])))
                if spin_polarized and len(values) >= 5:
                    levels.append((float(values[3]), float(values[4])))
            elif len(values) >= 5:
                levels.append((float(values[1]), float(values[2])))
                levels.append((float(values[3]), float(values[4])))
        except ValueError:
            continue
    return levels


_SIGMA0_ENERGY = re.compile(
    r"E_KS\(sigma->0\)\s+[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
    r"\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)"
)


def read_sigma0_energy(job: str | Path) -> Optional[float]:
    """Read the final ABACUS ``E_KS(sigma->0)`` energy in eV.

    Smearing makes the free energy differ from the zero-width Kohn-Sham
    energy. Defect formation energies use the latter to match the VASP
    ``E0`` convention. ``None`` is returned for older or partial logs that do
    not contain the marker, allowing callers to fall back to the final total
    energy.
    """
    job_path = Path(job)
    inputs = ReadInput(str(job_path / "INPUT"))
    outdir = output_directory(job_path, inputs)
    log_dirs = [outdir]
    if job_path != outdir:
        log_dirs.append(job_path)
    logs: list[Path] = []
    for directory in log_dirs:
        if directory.is_dir():
            logs.extend(directory.glob("running_*.log"))
    if not logs:
        return None
    preferred = [path for path in logs if "running_scf.log" in path.name]
    for path in preferred or sorted(logs):
        matches = list(_SIGMA0_ENERGY.finditer(path.read_text(encoding="utf-8", errors="ignore")))
        if matches:
            return float(matches[-1].group(1).replace("D", "E").replace("d", "e"))
    return None


def read_band_edges(job: str | Path) -> BandEdges:
    """Read the VBM and CBM from an ABACUS SCF output.

    Both the LTS ``istate.info`` spelling and the develop ``eig_occ.txt`` /
    ``eig.txt`` spellings are accepted. The latter may carry a ``g<step>``
    token when ``out_app_flag`` is two; the latest step is selected.

    Args:
        job: ABACUS calculation directory holding ``INPUT`` and ``OUT.*``.

    Returns:
        The occupied maximum, optional empty minimum, and optional gap.

    Raises:
        FileNotFoundError: If no eigenvalue/occupation table exists.
        ValueError: If the table contains no occupied states or no clean gap.
    """
    job_path = Path(job)
    inputs = ReadInput(str(job_path / "INPUT"))
    candidates: list[Path] = []
    outdir = output_directory(job_path, inputs)
    search_dirs = [outdir]
    if job_path != outdir:
        search_dirs.append(job_path)
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in ("eig_occ.txt", "eig.txt", "istate.info"):
            candidate = directory / name
            if candidate.is_file() and candidate not in candidates:
                candidates.append(candidate)
        stepped = []
        for path in directory.glob("eig_occg*.txt"):
            match = re.fullmatch(r"eig_occg(\d+)\.txt", path.name)
            if match:
                stepped.append((int(match.group(1)), path))
        if stepped:
            candidates.append(max(stepped, key=lambda item: item[0])[1])
    if not candidates:
        raise FileNotFoundError(
            "could not find an ABACUS band-edge table in "
            f"{outdir}; expected eig_occ.txt, eig_occg<step>.txt, eig.txt "
            "or istate.info"
        )

    for source in candidates:
        levels = _read_band_levels(source)
        if not levels:
            continue
        maximum_occupation = max(occupation for _energy, occupation in levels)
        if maximum_occupation <= 0.0:
            raise ValueError(f"all band occupations are zero in {source}")
        threshold = max(1e-8, 1e-4 * maximum_occupation)
        occupied = [energy for energy, occupation in levels if occupation > threshold]
        empty = [energy for energy, occupation in levels if occupation <= threshold]
        if not occupied:
            raise ValueError(f"no occupied band states were found in {source}")
        vbm = max(occupied)
        cbm = min(empty) if empty else None
        if cbm is not None and cbm < vbm:
            raise ValueError(
                f"the occupied and empty states overlap in {source}; pass "
                "--vbm explicitly rather than relying on the smeared occupations"
            )
        gap = None if cbm is None else cbm - vbm
        return BandEdges(vbm_ev=float(vbm), cbm_ev=cbm, band_gap_ev=gap, source=source)
    raise ValueError(f"no band levels could be parsed from the ABACUS output in {outdir}")


def vacancy_formation_energy(
    defect_energy: float,
    original_energy: float,
    supercell_factor: int = 1,
    reference_atom_energy: float = 0.0,
    *,
    charge: float = 0.0,
    vbm_ev: Optional[float] = None,
    fermi_level_ev: float = 0.0,
    finite_size_correction_ev: float = 0.0,
) -> float:
    """Return a neutral or charged vacancy formation energy in eV.

    ``defect_energy`` and ``original_energy`` are both total energies of the
    same supercell. The charged-state term follows
    ``q * (E_VBM + E_F) + E_corr``, where the Fermi level is relative to the
    VBM and the eFNV alignment is already contained in ``E_corr``.
    """
    if int(supercell_factor) != supercell_factor or supercell_factor < 1:
        raise ValueError("supercell_factor must be a positive integer")
    values = np.asarray(
        [
            defect_energy,
            original_energy,
            reference_atom_energy,
            charge,
            fermi_level_ev,
            finite_size_correction_ev,
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("formation-energy inputs must be finite")
    if charge != 0.0 and vbm_ev is None:
        raise ValueError("a charged vacancy formation energy needs the absolute VBM")
    fermi_term = 0.0
    if charge != 0.0:
        if vbm_ev is None or not np.isfinite(vbm_ev):
            raise ValueError("vbm_ev must be finite for a charged vacancy")
        fermi_term = float(charge) * (float(vbm_ev) + float(fermi_level_ev))
    return (
        float(defect_energy)
        + float(reference_atom_energy)
        - float(original_energy)
        + fermi_term
        + float(finite_size_correction_ev)
    )
