from __future__ import annotations
from pydantic import BaseModel
from typing import List, Tuple, Union, Dict, Any, Optional, Literal, overload
import copy
import traceback
import os
import sys
import re
import warnings

import numpy as np

from abacustools.core.constant import ANG_TO_BOHR, BOHR_TO_ANG
from abacustools.data.unitcell import Unitcell

MASS_DICT = {
    "H": 1.0079,
    "He": 4.0026,
    "Li": 6.941,
    "Be": 9.0122,
    "B": 10.811,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
    "F": 18.9984,
    "Ne": 20.1797,
    "Na": 22.9897,
    "Mg": 24.305,
    "Al": 26.9815,
    "Si": 28.0855,
    "P": 30.9738,
    "S": 32.065,
    "Cl": 35.453,
    "K": 39.0983,
    "Ar": 39.948,
    "Ca": 40.078,
    "Sc": 44.9559,
    "Ti": 47.867,
    "V": 50.9415,
    "Cr": 51.9961,
    "Mn": 54.938,
    "Fe": 55.845,
    "Ni": 58.6934,
    "Co": 58.9332,
    "Cu": 63.546,
    "Zn": 65.39,
    "Ga": 69.723,
    "Ge": 72.64,
    "As": 74.9216,
    "Se": 78.96,
    "Br": 79.904,
    "Kr": 83.8,
    "Rb": 85.4678,
    "Sr": 87.62,
    "Y": 88.9059,
    "Zr": 91.224,
    "Nb": 92.9064,
    "Mo": 95.94,
    "Tc": 98,
    "Ru": 101.07,
    "Rh": 102.9055,
    "Pd": 106.42,
    "Ag": 107.8682,
    "Cd": 112.411,
    "In": 114.818,
    "Sn": 118.71,
    "Sb": 121.76,
    "I": 126.9045,
    "Te": 127.6,
    "Xe": 131.293,
    "Cs": 132.9055,
    "Ba": 137.327,
    "La": 138.9055,
    "Ce": 140.116,
    "Pr": 140.9077,
    "Nd": 144.24,
    "Pm": 145,
    "Sm": 150.36,
    "Eu": 151.964,
    "Gd": 157.25,
    "Tb": 158.9253,
    "Dy": 162.5,
    "Ho": 164.9303,
    "Er": 167.259,
    "Tm": 168.9342,
    "Yb": 173.04,
    "Lu": 174.967,
    "Hf": 178.49,
    "Ta": 180.9479,
    "W": 183.84,
    "Re": 186.207,
    "Os": 190.23,
    "Ir": 192.217,
    "Pt": 195.078,
    "Au": 196.9665,
    "Hg": 200.59,
    "Tl": 204.3833,
    "Pb": 207.2,
    "Bi": 208.9804,
    "Po": 209,
    "At": 210,
    "Rn": 222,
    "Fr": 223,
    "Ra": 226,
    "Ac": 227,
    "Pa": 231.0359,
    "Th": 232.0381,
    "Np": 237,
    "U": 238.0289,
    "Am": 243,
    "Pu": 244,
    "Cm": 247,
    "Bk": 247,
    "Cf": 251,
    "Es": 252,
    "Fm": 257,
    "Md": 258,
    "No": 259,
    "Rf": 261,
    "Lr": 262,
    "Db": 262,
    "Bh": 264,
    "Sg": 266,
    "Mt": 268,
    "Rg": 272,
    "Hs": 277,
}

ABACUS_STRU_KEY_WORD = [
    "ATOMIC_SPECIES",
    "NUMERICAL_ORBITAL",
    "LATTICE_CONSTANT",
    "LATTICE_VECTORS",
    "ATOMIC_POSITIONS",
    "NUMERICAL_DESCRIPTOR",
    "PAW_FILES"
]

BOHR2A = BOHR_TO_ANG
A2BOHR = ANG_TO_BOHR


def mag_to_angle(magx,magy,magz):
    '''return the angle1 and angle2 of the magnetization'''
    mag = np.array([magx,magy,magz])
    mag /= np.linalg.norm(mag)
    angle1 = np.arccos(mag[2]) * 180 / np.pi
    angle2 = np.arctan2(mag[1],mag[0]) * 180 / np.pi
    return angle1,angle2

def angle_to_mag(totmag,angle1,angle2):
    '''return the magnetization of the magnetization'''
    if angle1 is None:
        angle1 = 0
    if angle2 is None:
        angle2 = 0
    angle1 = angle1 * np.pi / 180
    angle2 = angle2 * np.pi / 180
    mag = np.array([np.sin(angle1)*np.cos(angle2),np.sin(angle1)*np.sin(angle2),np.cos(angle1)])
    mag *= totmag
    return mag.tolist()


class AbacusAtomType(BaseModel):
    """ABACUS Atom Type class, which defines the common properties for a type of atoms.

    Args:
        label (str): Atom label.
        element (str): Element symbol.
        mass (float): Atomic mass.
        pp (str, optional): Pseudopotential file name.
        orb (str, optional): Orbital file name.
        paw (str, optional): PAW file name.
        type_mag (float, optional): Default magnetic moment for the atom type. Default is 0.0.
        natom (int, optional): Number of atoms of this type. Default is 0.
    """
    label: str
    element: Optional[str] = None
    mass: Optional[float] = None
    pp: Optional[str] = None
    pp_type: Optional[str] = None
    orb: Optional[str] = None
    paw: Optional[str] = None
    type_mag: float = 0.0
    natom: int = 0

    # define equivalence method
    def __eq__(self, other):
        if not isinstance(other, AbacusAtomType):
            return NotImplemented
        mass1 = round(self.mass, 6) if self.mass is not None else None
        mass2 = round(other.mass, 6) if other.mass is not None else None
        mag1 = round(self.type_mag, 6)
        mag2 = round(other.type_mag, 6)
        return (self.label == other.label and
                self.element == other.element and
                mass1 == mass2 and
                self.pp == other.pp and
                self.pp_type == other.pp_type and
                self.orb == other.orb and
                self.paw == other.paw and
                mag1 == mag2)

    def _default_list(self):
        out = [self.label]
        out.append(self.element if self.element is not None else "")
        out.append(self.mass if self.mass is not None else 0.0)
        out.append(self.pp if self.pp is not None else "")
        out.append(self.pp_type if self.pp_type is not None else "")
        out.append(self.orb if self.orb is not None else "")
        out.append(self.paw if self.paw is not None else "")
        out.append(self.type_mag)
        return out

    def __lt__(self, other):
        return self._default_list() < other._default_list()

class AbacusATOM(BaseModel):
    """ABACUS ATOM class.

    Args:
        label (str): Atom label.
        coord (Tuple[float, float, float] or np.ndarray): Atom coordinate in cartesian type with unit Angstrom.
        element (str, optional): Element symbol. If not provided, it will be inferred from the label.
        mass (float, optional): Atomic mass. If not provided, it will be set according to the element.
        pp (str, optional): Pseudopotential file name.
        orb (str, optional): Orbital file name.
        paw (str, optional): PAW file name.
        type_mag (float, optional): Default magnetic moment for the atom type. Default is 0.0.
        move (Tuple[bool, bool, bool], optional): Movement constraints along x, y, z directions. Default is (True, True, True).
        mag (float or Tuple[float, float, float], optional): Magnetic moment for the atom. Can be a scalar or a 3D vector.
        angle1 (float, optional): For non-collinear magnetism, the magnetic moment direction with respect to z-axis.
        angle2 (float, optional): For non-collinear magnetism, the magnetic moment direction projection on xy-plane with respect to x-axis.
        velocity (Tuple[float, float, float], optional): Velocity of the atom.
        constrain (bool or Tuple[bool, bool, bool], optional): If do delta_spin constrain on this atom.
        lambda_ (float or Tuple[float, float, float], optional): Lambda parameter for the atom. Can be a scalar or a 3D tuple.

    NOTE: 
        1. type_mag is referred as the value defined in STRU file for each atom type, such as:
            O   # atom label
            0.0  # magnetic moment for this atom type
            2    # atom number
            0 0 0  # coord of atom 1
            0.5 0.5 0.5  # coord of atom 2
          If mag is defined for the atom, then type_mag will be ignored.
        2. mag/angle1/angle2 are the values defined for each atom individually, such as below:
            0 0 0 mag 2 angle1 90 angle2 45  # for atom 1
            0.5 0.5 0.5 mag 0 0 2  # for atom 2
        3. for non-collinear case, ABACUS supports to set mag and angle1/angle2 at the same time, and the real magnetic moment should calculated as:
            mag_z = |mag| * cos(angle1)
            mag_x = |mag| * sin(angle1) * cos(angle2)
            mag_y = |mag| * sin(angle1) * sin(angle2)
            When only one of angle1/angle2 is provided, the another angle will be set the default value 0.0.
        4. When read/write STRU file, the type_mag/mag/angle1/angle2 is exactly the same as in the file. None value means not set in the file.
        5. Use atommag to get the real magnetic moment vector (mag_x, mag_y, mag_z) for noncolinear case, and mag for collinear case. If mag is None will return type_mag.
        6. Use set_atommag() method to set the mag/angle1/angle2 values for the atom.
    """
    label: str
    coord: Union[Tuple[float, float, float]]
    # optional
    element: Optional[str] = None
    mass: Optional[float] = None
    pp: Optional[str] = None
    pp_type: Optional[str] = None
    orb: Optional[str] = None
    paw: Optional[str] = None
    type_mag: Optional[float] = 0.0
    move: Optional[Tuple[bool, bool, bool]] = (True, True, True)
    velocity: Optional[Tuple[float, float, float]] = None
    constrain: Optional[Union[bool, Tuple[bool, bool, bool]]] = None
    lambda_: Optional[Union[float, Tuple[float, float, float]]] = None
    force: Optional[Tuple[float, float, float]] = None  # force in eV/Angstrom

    mag: Optional[Union[float, Tuple[float, float, float]]] = None  # magnitude of magnetic moment
    angle1: Optional[float] =  None  # angle between magnetic moment and z-axis
    angle2: Optional[float] =  None  # angle between projection of magnetic moment on xy-plane and x-axis

    def __init__(self, **data):
        super().__init__(**data)

        if self.element is None:
            self.element = self._infer_element_from_label()
        if self.mass is None:
            self.mass = MASS_DICT.get(self.element, 0.0)

    def _infer_element_from_label(self) -> Optional[str]:
        """Infer the element symbol from the atom label."""
        if len(self.label) >= 2 and self.label[:2].capitalize() in MASS_DICT:
            return self.label[:2].capitalize()
        elif self.label[0].capitalize() in MASS_DICT:
            return self.label[0].capitalize()
        return None

    def __str__(self):
        c = f"Label: {self.label}, Element: {self.element}, Mass: {self.mass:.4f}\n"
        c += f"PP: {self.pp}\nORB: {self.orb}\n"
        c += f"Type mag: {self.type_mag}, mag: {self.mag}, angle1: {self.angle1}, angle2: {self.angle2}\n"
        c += f"Coord: {self.coord[0]:%12.7f} {self.coord[1]:%12.7f} {self.coord[2]:%12.7f}\n"
        c += f"Move: {self.move}, Velocity: {self.velocity}\n"
        c += f"Constrain: {self.constrain}, Lambda: {self.lambda_}\n"
        c += f"Real atomic mag/magnitude: {self.atommag} / {self.atommag_magnitude}\n"
        return c

    @property
    def atomtype(self) -> AbacusAtomType:
        """Get the AbacusAtomType object for this atom."""
        return AbacusAtomType(
            label=self.label,
            element=self.element,
            mass=self.mass,
            pp=self.pp,
            pp_type=self.pp_type,
            orb=self.orb,
            paw=self.paw,
            type_mag=self.type_mag,
            natom=1
        )

    @property
    def noncolinear(self) -> bool:
        """Check if the atom is non-collinear magnetic. Only when angle1 or angle2 is set, or mag is a 3D vector, the atom is non-collinear magnetic."""
        
        if self.angle1 is not None or self.angle2 is not None:
            return True
        if isinstance(self.mag, (list, tuple)) and len(self.mag) == 3:
            return True
        return False

    @property
    def atommag_magnitude(self) -> float:
        """Get the magnitude of the magnetic moment.

        Returns:
            float: Magnitude of the magnetic moment.
        """
        import numpy as np
        if self.mag is None:
            return abs(self.type_mag)
        else:
            return np.linalg.norm(self.mag)

    @property
    def atommag(self) -> Union[float, Tuple[float, float, float]]:
        """Get the atomic magnetic moment: one float for colinear case, or a tuple of three floats for non-colinear case.

        A moment given as three Cartesian components in the STRU file is
        returned unchanged. Otherwise the magnitude stored in ``mag`` is
        combined with ``angle1`` and ``angle2`` when they are set.
        """
        import numpy as np
        if isinstance(self.mag, (list, tuple)) and len(self.mag) == 3:
            return tuple(float(value) for value in self.mag)
        if self.noncolinear:
            mag_norm = self.mag
            angle1 = angle2 = 0.0
            if self.angle1 is not None:
                angle1 = self.angle1    
            if self.angle2 is not None:
                angle2 = self.angle2
            mag_z = mag_norm * np.cos(np.radians(angle1))
            mag_x = mag_norm * np.sin(np.radians(angle1)) * np.cos(np.radians(angle2))
            mag_y = mag_norm * np.sin(np.radians(angle1)) * np.sin(np.radians(angle2))
            return (mag_x, mag_y, mag_z)
        else:
            if self.mag is None:
                return self.type_mag
            else:
                return self.mag
    
    @atommag.setter
    def atommag(self, value:Optional[Union[float, Tuple[float, float, float]]]):
        """Set the atomic magnetic moment
        """
        self.set_atommag(value)
    
    def mag_angle(self):
        # Calculate angle of noncollinear magnetic moment
        if self.noncolinear:
            if self.angle1 is None and self.angle2 is None:
                angle1, angle2 = mag_to_angle(*self.mag)
            else:
                angle1, angle2 = 0, 0
                if self.angle1:
                    angle1 = self.angle1
                if self.angle2:
                    angle2 = self.angle2
            return (angle1, angle2)
        else:
            return (None, None)

    def set_atommag(self, mag: Optional[Union[float,Tuple[float,float,float]]],
                    angle1: float = None,
                    angle2: float = None):
        """Set magnetic moment for the atom.

        Args:
            mag (float or Tuple[float,float,float]): Magnetic moment value.
            angle1 (float, optional): The angle between the magnetic moment and the z-axis in degrees.
            angle2 (float, optional): The angle between the projection of the magnetic moment on the xy-plane and the x-axis in degrees.
        
        If angle1 or angle2 is None, then this value will not write to STRU file.
        """
        if isinstance(mag, (list, tuple)):
            if len(mag) != 3:
                raise ValueError(f"Magnetic moment tuple must have three components, got {mag}.")
        elif isinstance(mag, np.ndarray):
            mag = mag.tolist()
        elif isinstance(mag, (int, float, type(None))):
            pass
        else:
            raise TypeError("Magnetic moment must be float or tuple of three floats")

        self.mag = mag
        self.angle1 = angle1
        self.angle2 = angle2

    @staticmethod
    def sort(atom_list: List["AbacusATOM"],
             keep_first_order=True,
             only_label=False) -> List["AbacusATOM"]:
        """Rearrange atom list according to atomtype.

        Args:
            atom_list (List[AbacusATOM]): List of AbacusATOM objects.
            keep_first_order (bool): If True, keep the order of first appearance of atom types. Default is True.
            only_label (bool): If True, only sort according to label, ignoring other properties (element/mass/pp/orb/paw/type_mag).

        Returns:
            List[AbacusATOM]: Rearranged list of AbacusATOM objects.
            List[int]: Indices of the rearranged atoms in the original list.
        """
        key = "label" if only_label else "atomtype"
        unique_atom = []
        for i in atom_list:
            attr = getattr(i, key)
            if attr not in unique_atom:
                unique_atom.append(attr)

        if not keep_first_order:
            unique_atom.sort()
        new_atom_list = []
        index = []
        for atomtype in unique_atom:
            for i, atom in enumerate(atom_list):
                attr = getattr(atom, key)
                if attr == atomtype:
                    new_atom_list.append(atom)
                    index.append(i)
        return new_atom_list, index

    @staticmethod
    def find_uniq_atomtypes(atom_list: List['AbacusATOM']
                            ) -> List[AbacusAtomType]:
        """Return a list of unique AbacusAtomType objects for atom list.
        NOTE: It only merge the consecutive same atom types, which means there may be duplicate types in the returned list.
        If you want to get the true unique atom types, please use sort() method first.
        """
        unique_types = []
        if not atom_list:
            return unique_types
        unique_types.append(atom_list[0].atomtype)
        natom = 1
        for i in range(1, len(atom_list)):
            if atom_list[i].atomtype != atom_list[i-1].atomtype:
                unique_types[-1].natom = natom
                unique_types.append(atom_list[i].atomtype)
                natom = 1
            else:
                natom += 1
        unique_types[-1].natom = natom
        if sum(atype.natom for atype in unique_types) != len(atom_list):
            raise ValueError("Sum of unique atom types' natom does not equal to total number of atoms.")
        return unique_types

    @staticmethod
    def same_type(atomlist: List['AbacusATOM']) -> bool:
        """Check if all atoms in the list are of the same type by comparing their label/element/mass/pp/orb/paw/type_mag.

        Args:
            atom_list (List[AbacusATOM]): List of AbacusATOM objects.
        Returns:
            bool: True if all atoms are of the same type, False otherwise.
        """
        if len(atomlist) in [0, 1]:
            return True
        
        for i in range(1, len(atomlist)):
            if atomlist[i].atomtype != atomlist[0].atomtype:
                return False
        return True
    
    def rotate(self, rot_mat: np.ndarray):
        """
        Rotate the cartesian coordinates of an atom. Related properties, including velocity will be updated.
        """
        # Rotate cartesian coordinate
        self.coord = tuple(np.dot(rot_mat, np.array(self.coord)))

        # Rotate velocity
        if self.velocity is not None:
            self.velocity = tuple(np.dot(rot_mat, np.array(self.velocity)))
        
        # Rotate non-collinear magnetic moment
        if self.noncolinear:
            new_mag = np.dot(rot_mat, np.array(self.atommag))
            if self.angle1 is None or self.angle2 is None:
                self.set_atommag(new_mag.tolist())
            else:
                angle1, angle2 = mag_to_angle(*new_mag)
                self.set_atommag(np.linalg.norm(new_mag).tolist(),
                                 angle1,
                                 angle2)


_SUPPORTED_FORMATS = {
    "stru": ("stru", "abacus/stru"),
    "poscar": ("poscar", "vasp"),
    "vasp": ("poscar", "vasp"),
    "cif": ("cif",),
    "xyz": ("xyz",),
    "extxyz": ("extxyz",),
    "xsf": ("xsf",),
}


class StructureConversionWarning(UserWarning):
    """Warning emitted when a structure conversion cannot preserve fields."""


def _guess_format(path: str) -> str:
    """Guess the file format from its filename.

    Args:
        path (str): Path to the structure file.

    Returns:
        str: Guessed format ("stru", "poscar", "cif"), or None if cannot guess.
    """
    name = os.path.basename(path)
    lower_name = name.lower()
    if name in ["POSCAR", "CONTCAR"] or lower_name.endswith(".vasp") or lower_name.endswith(".poscar"):
        return "poscar"
    if name in ["STRU", "STRU_ION_D"] or lower_name.endswith(".stru"):
        return "stru"
    if lower_name.endswith(".cif"):
        return "cif"
    if lower_name.endswith(".extxyz"):
        return "extxyz"
    if lower_name.endswith(".xyz"):
        return "xyz"
    if lower_name.endswith(".xsf"):
        return "xsf"
    return None


def normalize_structure_format(fmt: Optional[str], filename: str) -> str:
    """Return the canonical format a read or write will use.

    Args:
        fmt: Explicit format name, or ``None`` to guess it from the filename.
        filename: Structure file the format belongs to.

    Returns:
        str: Canonical format name: ``stru``, ``poscar``, ``cif``, ``xyz``,
        ``extxyz`` or ``xsf``.
    """
    if fmt is None:
        fmt = _guess_format(filename) or "stru"
    fmt = fmt.lower()
    return _SUPPORTED_FORMATS.get(fmt, (fmt,))[0]


def _warn_conversion_losses(losses: List[str], source: str, target: str) -> None:
    """Emit one readable warning for all fields lost by a conversion."""
    if not losses:
        return
    details = "; ".join(losses)
    warnings.warn(
        f"Converting {source} to {target} may lose information: {details}",
        StructureConversionWarning,
        stacklevel=3,
    )


def _ase_conversion_losses(ase_stru) -> List[str]:
    """Return ASE fields that ``AbacusSTRU.from_ase`` cannot retain."""
    supported_arrays = {
        "numbers",
        "positions",
        "masses",
        "initial_magmoms",
        "momenta",
    }
    losses: List[str] = []
    extra_arrays = sorted(set(ase_stru.arrays) - supported_arrays)
    if extra_arrays:
        losses.append("ASE per-atom fields: " + ", ".join(extra_arrays))
    extra_info = sorted(
        str(key)
        for key in ase_stru.info
        if key not in {"pp", "orb", "paw", "dpks"}
    )
    if extra_info:
        losses.append("ASE structure metadata: " + ", ".join(extra_info))
    if not np.all(np.asarray(ase_stru.pbc, dtype=bool)):
        losses.append("non-periodic PBC flags (STRU is periodic)")
    return losses


def _source_conversion_losses(filename: str, source_format: str) -> List[str]:
    """Detect source-format metadata discarded before ASE creates ``Atoms``."""
    if source_format == "cif":
        return ["CIF crystallographic metadata such as symmetry and occupancy"]
    if source_format != "extxyz":
        return []

    try:
        with open(filename, encoding="utf-8") as handle:
            next(handle)
            comment = next(handle, "")
    except (OSError, StopIteration):
        return []
    match = re.search(r"(?:^|\s)Properties=([^\s]+)", comment)
    if not match:
        return []
    fields = match.group(1).split(":")
    names = fields[::3] if len(fields) % 3 == 0 else []
    supported = {
        "species",
        "element",
        "pos",
        "vel",
        "Z",
        "initial_magmoms",
        "momenta",
    }
    extra = [name for name in names if name not in supported]
    if extra:
        return ["EXTXYZ per-atom fields: " + ", ".join(extra)]
    return []


def conversion_loss_report(structure: "AbacusSTRU", target_format: str) -> List[str]:
    """Return information that cannot be represented in a target format.

    The report is intentionally conservative: a warning is preferable to a
    silently incomplete structure, especially for calculations where masses,
    constraints, or magnetic moments affect the result.
    """
    target = normalize_structure_format(target_format, target_format)
    if target in ("stru", "abacus/stru"):
        return []

    losses: List[str] = []
    atoms = structure.atoms
    if any(atom.pp or atom.orb or atom.paw for atom in atoms):
        losses.append("pseudopotential/orbital/PAW filenames")
    if any(atom.velocity is not None for atom in atoms):
        if target != "extxyz":
            losses.append("atomic velocities")
    if any(atom.constrain is not None for atom in atoms):
        losses.append("ABACUS spin constraints")
    if any(atom.lambda_ is not None for atom in atoms):
        losses.append("ABACUS lambda parameters")
    if structure.dpks:
        losses.append("NUMERICAL_DESCRIPTOR/DPKS information")
    if any(atom.label != atom.element for atom in atoms):
        losses.append("custom ABACUS atom labels")
    if any(
        atom.mass is not None
        and abs(atom.mass - MASS_DICT.get(atom.element, atom.mass)) > 1e-8
        for atom in atoms
    ):
        losses.append("custom atomic masses")
    if any(not all(atom.move) for atom in atoms) and target not in ("poscar", "vasp"):
        losses.append("atomic movement constraints")
    if any(
        atom.type_mag not in (None, 0.0)
        or atom.mag is not None
        or atom.angle1 is not None
        or atom.angle2 is not None
        for atom in atoms
    ) and target != "extxyz":
        losses.append("magnetic moments and spin directions")
    if target == "xyz":
        losses.append("periodic cell and PBC flags")
    return list(dict.fromkeys(losses))


class AbacusSTRU:
    """ABACUS STRU class

    """

    def __init__(self,
                 cell: Union[List[Tuple[float,float,float]], np.ndarray],
                 atoms: List[AbacusATOM],
                 dpks: Optional[str] = None,
                 metadata: Dict[str, Any] = {}, 
                 ):
        self._cell = cell
        self._atoms = atoms
        self.dpks = dpks
        if isinstance(self.cell, np.ndarray):
            if self.cell.ndim != 2 or self.cell.shape != (3, 3):
                raise ValueError("Cell numpy array must be two-dimensional with shape (3,3).")
            self.cell = [tuple(self.cell[i].tolist()) for i in range(3)]
        self.metadata = {
            "lattice_constant": 1.0,
            "atom_type": "cartesian", # or "direct"
        }
        if metadata:
            self.metadata.update(metadata)

    def __str__(self):
        """Summarise the composition, such as ``ABACUS STRU object:Si2O1``."""
        chem_labels = "".join(
            f"{label}{self.labels.count(label)}" for label in dict.fromkeys(self.labels)
        )
        c = f"ABACUS STRU object:{chem_labels}\n"
        c += f"NAtoms: {self.natoms}\n"
        c += "Cell vectors (Angstrom):\n"
        for vec in self.cell:
            c += f"  {vec[0]:12.7f} {vec[1]:12.7f} {vec[2]:12.7f}\n"
        return c

    # write len function
    def __len__(self):
        return len(self._atoms)

    @overload
    def __getitem__(self, key: int) -> AbacusATOM: ...

    @overload
    def __getitem__(self, key: slice) -> List[AbacusATOM]: ...

    def __getitem__(self, key):
        """Get one or list of atoms"""
        if isinstance(key, (int, slice)):
            return self._atoms[key]
        else:
            raise TypeError(f"{type(key)}")
    
    def __setitem__(self, key:int, value: AbacusATOM):
        """set a new atom"""
        if isinstance(key, int):
            if isinstance(value, AbacusATOM):
                self._atoms[key] = value
            else:
                raise TypeError(f"{type(value)}")
        else:
            raise TypeError(f"{type(key)}")

    def __delitem__(self, key):
        """delete an atom"""
        if isinstance(key, int):
            del self._atoms[key]
        else:
            raise TypeError(f"{type(key)}")

    def append(self, atom: AbacusATOM):
        """add one atom at the last"""
        if isinstance(atom, AbacusATOM):
            self._atoms.append(atom)
        else:
            raise TypeError(f"{type(atom)}")
    
    def extend(self, atoms: List[AbacusATOM]):
        """extend a list of atoms to current structure"""
        if all(isinstance(i, AbacusATOM) for i in atoms):
            self._atoms.extend(atoms)
        else:
            raise TypeError(f"{[type(a) for a in atoms]}")
    
    def insert(self, idx:int, atom: AbacusATOM):
        """insert a new atom to current structure"""
        if isinstance(atom, AbacusATOM):
            self._atoms.insert(idx, atom)
        else:
            raise TypeError(f"{type(atom)}")


    def sort(self,
             keep_first_order=True,
             only_label=False) -> List[int]:
        """Classify atoms according to their atom types.
        The new atom type order is the order of first appearance in the original atom list.

        Returns:
            List[int]: Indices of the rearranged atoms in the original list.
        """
        new_atom_list, index = AbacusATOM.sort(self._atoms, keep_first_order=keep_first_order, only_label=only_label)
        self._atoms = new_atom_list
        return index
    
    @property
    def natoms(self):
        # Number of atoms in the structure
        return len(self._atoms)
    
    @property
    def cell(self):
        # Return the cell vectors
        return self._cell
    
    @property
    def atoms(self):
        # Return the list of AbacusATOM objects
        return self._atoms

    @property
    def atomtypes(self):
        """Return a list of AbacusAtomType objects for unique atom types in the structure.
        """
        return [atom.atomtype for atom in self._atoms]

    @property
    def uniq_atomtypes(self):
        """Return a list of unique AbacusAtomType objects for the structure.
        NOTE: It only merge the consecutive same atom types, which means there may be duplicate types in the returned list.
        If you want to get the true unique atom types, please use sort() method first.
        """
        return AbacusATOM.find_uniq_atomtypes(self._atoms)

    @property
    def labels(self):
        # Return the list of labels of all atoms
        return [atom.label for atom in self._atoms]

    @property
    def elements(self):
        # Return the list of elements of all atoms
        return [atom.element for atom in self._atoms]
    
    @property
    def masses(self):
        # Return the list of masses of all atoms
        return [atom.mass for atom in self._atoms]
    
    @property
    def pps(self):
        # Return the list of pseudopotential file names of all atoms
        return [atom.pp for atom in self._atoms]
    
    @property
    def orbs(self):
        # Return the list of orbital file names of all atoms
        return [atom.orb for atom in self._atoms]
    
    @property
    def paws(self):
        # Return the list of PAW file names of all atoms
        return [atom.paw for atom in self._atoms]
    
    @property
    def coords(self):
        # Return the list of coordinates of all atoms
        return [atom.coord for atom in self._atoms]
    
    @property
    def coords_direct(self):
        return Unitcell(self.cell).cart_to_frac(self.coords, wrap=False)
    
    @property
    def moves(self):
        # Return the list of move flags of all atoms
        return [atom.move for atom in self._atoms]
    
    @property
    def atom_mags(self) -> List[Union[float,Tuple[float,float,float]]]:
        # return magnetic moments of all atoms, will transfer to same type if needed
        # e.g., if one atom is noncolinear, all will be noncolinear
        # if atom.mag is None, value will be atom.type_mag
        noncolinear = any(atom.noncolinear for atom in self._atoms)
        mags = []
        for atom in self._atoms:
            if noncolinear and not atom.noncolinear:
                mags.append( (0.0, 0.0, atom.type_mag) )
            else:
                mags.append(atom.atommag)
        return mags

    @atom_mags.setter
    def atom_mags(self, mags:List[Optional[Union[float,Tuple[float,float,float]]]]):
        if len(mags) != len(self._atoms):
            raise ValueError(f"Length of mags is {len(mags)}, which is not equal to the atom number ({len(self._atoms)})")
        for i, imag in enumerate(mags):
            self._atoms[i].atommag = imag


    @cell.setter
    def cell(self, value: Union[List[Tuple[float,float,float]], np.ndarray]):
        if isinstance(value, np.ndarray):
            if value.ndim != 2 or value.shape != (3, 3):
                raise ValueError("Cell numpy array must be two-dimensional with shape (3,3).")
            value = [tuple(value[i].tolist()) for i in range(3)]
        else:
            if len(value) != 3 or not all(len(vec) == 3 for vec in value):
                raise ValueError("Cell must be a list of three 3D vectors.")
        self._cell = value
    
    @coords.setter
    def coords(self, value: List[Tuple[float,float,float]]):
        if len(value) != self.natoms:
            raise ValueError("Number of coordinates must match number of atoms.")
        for i in range(self.natoms):
            self._atoms[i].coord = value[i]
    
    @coords_direct.setter
    def coords_direct(self, value: List[Tuple[float,float,float]]):
        if len(value) != self.natoms:
            raise ValueError("Number of coordinates must match number of atoms.")
        cart_coords = Unitcell(self.cell).frac_to_cart(value, wrap=False)
        for i in range(self.natoms):
            self._atoms[i].coord = cart_coords[i]
    
    @pps.setter
    def pps(self, value: List[str]):
        """set the pseudopotential for each atom"""
        if len(value) != len(self._atoms):
            raise ValueError("pseudopotential list must have one entry per atom: "
                f"{len(value)} / {len(self._atoms)}")
        for i, iv in enumerate(value):
            self._atoms[i].pp = iv
    
    @orbs.setter
    def orbs(self, value: List[str]):
        """set the orbital for each atom"""
        if len(value) != len(self._atoms):
            raise ValueError("orbital list must have one entry per atom: "
                f"{len(value)} / {len(self._atoms)}")
        for i, iv in enumerate(value):
            self._atoms[i].orb = iv
    
    @moves.setter
    def moves(self, value: List[Tuple[bool,bool,bool]]):
        """set the move for each atom"""
        if len(value) != len(self._atoms):
            raise ValueError("move list must have one entry per atom: "
                f"{len(value)} / {len(self._atoms)}")
        for i, iv in enumerate(value):
            if len(iv) != 3:
                raise ValueError(f"move must be a tuple of three bools, got {iv}")
            self._atoms[i].move = [bool(iv[0]), bool(iv[1]), bool(iv[2])]

    def set_pp(self, pp_dict: Dict[str, str], key_type:Literal["element","label"]="element"):
        """Set pseudopotential file names for atoms based on a provided dictionary.

        Args:
            pp_dict (Dict[str, str]): Dictionary mapping element symbols to pseudopotential file names.
        """
        for atom in self._atoms:
            key = atom.element if key_type == "element" else atom.label
            if key in pp_dict:
                atom.pp = pp_dict[key]
            else:
                raise KeyError(f"Pseudopotential for {key_type}: {key} not found in provided dictionary.")

    def set_orb(self, orb_dict: Dict[str, str], key_type: Literal["element","label"]="element"):
        """Set orbital file names for atoms based on a provided dictionary.

        Args:
            orb_dict (Dict[str, str]): Dictionary mapping element symbols to orbital file names.
        """
        for atom in self._atoms:
            key = atom.element if key_type == "element" else atom.label
            if key in orb_dict:
                atom.orb = orb_dict[key]
            else:
                raise KeyError(f"Orbital for {key_type}: {key} not found in provided dictionary.")
    
    def set_paw(self, paw_dict: Dict[str, str], key_type: Literal["element","label"]="element"):
        """Set PAW file names for atoms based on a provided dictionary.

        Args:
            paw_dict (Dict[str, str]): Dictionary mapping element symbols to PAW file names.
        """
        for atom in self._atoms:
            key = atom.element if key_type == "element" else atom.label
            if key in paw_dict:
                atom.paw = paw_dict[key]
            else:
                raise KeyError(f"PAW for {key_type}: {key} not found in provided dictionary.")
    
    def set_coords(self, coords: List[Tuple[float,float,float]], direct: bool=False):
        """
        Set coordinates of all atoms using given coordinates.
        Args:
            coords (List[Tuple[float,float,float]]): List of coordinates for each atom. If direct is False, the unit of coordinates is Angstrom.
            direct (bool): Whether the coordinates are in direct or cartesian coordinates. Default is False.
        """
        if direct:
            coords = Unitcell(self.cell).frac_to_cart(coords, wrap=False)
        for i in range(len(self._atoms)):
            self._atoms[i].coord = coords[i]
    
    def set_masses(self, masses: Union[List[float], Dict[str, float]], key_type: Literal["element","label"]="element"):
        """Set atomic masses for atoms based on a provided list or dictionary.

        Args:
            masses (List[float] or Dict[str, float]): List of masses for each atom or a dictionary mapping element symbols to masses.
            key_type (str): If masses is a dictionary, this specifies whether to use the element symbol or label as the key. Default is "element".
        """
        if isinstance(masses, list):
            if len(masses) != len(self._atoms):
                raise ValueError(f"Length of masses list ({len(masses)}) does not match number of atoms ({len(self._atoms)}).")
            for i, mass in enumerate(masses):
                self._atoms[i].mass = mass
        elif isinstance(masses, dict):
            for atom in self._atoms:
                key = atom.element if key_type == "element" else atom.label
                if key in masses:
                    atom.mass = masses[key]
                else:
                    raise KeyError(f"Mass for {key_type}: {key} not found in provided dictionary.")
        else:
            raise TypeError("masses must be a list or a dictionary.")

    def masses_with_overrides(
        self,
        overrides: Optional[Dict[str, float]] = None,
    ) -> List[float]:
        """Return the atomic masses with per-element or per-label overrides.

        The overrides replace the masses that were read from the structure,
        which is useful for isotope effects, for example a deuterated
        structure.  An override key is matched against the element of every
        atom first and against its label afterwards, so that custom ABACUS
        labels such as ``H1`` can be addressed as well.

        Args:
            overrides (Dict[str, float], optional): Mapping of element symbol
                or atom label to the relative atomic mass to use instead.

        Returns:
            List[float]: One mass in amu per atom.

        Raises:
            ValueError: If an override matches no atom of the structure.
        """
        if not overrides:
            return [float(mass) for mass in self.masses]
        masses = []
        used = set()
        for atom in self._atoms:
            if atom.element is not None and atom.element in overrides:
                masses.append(float(overrides[atom.element]))
                used.add(atom.element)
            elif atom.label in overrides:
                masses.append(float(overrides[atom.label]))
                used.add(atom.label)
            else:
                masses.append(float(atom.mass))
        missing = sorted(set(overrides) - used)
        if missing:
            raise ValueError(
                "no atom of the structure matches the mass override(s): "
                + ", ".join(missing)
            )
        return masses
    
    def get_cell_param(self):
        # return the box parameter: a,b,c,alpha,beta,gamma, unit is Angstrom and degree
        cell = np.array(self.cell)
        a = np.linalg.norm(cell[0])
        b = np.linalg.norm(cell[1])
        c = np.linalg.norm(cell[2])
        alpha = np.arccos(np.dot(cell[1],cell[2])/(b*c)) * 180 / np.pi
        beta = np.arccos(np.dot(cell[0],cell[2])/(a*c)) * 180 / np.pi
        gamma = np.arccos(np.dot(cell[0],cell[1])/(a*b)) * 180 / np.pi
        return a,b,c,alpha,beta,gamma

    def pp_dict(self):
        """
        Get dict of pps
        """
        pps = {}
        for atom in self._atoms:
            if atom.label not in pps.keys():
                pps[atom.label] = atom.pp
        return pps
    
    def orb_dict(self):
        """
        Get dict of orbs
        """
        orbs = {}
        for atom in self._atoms:
            if atom.label not in orbs.keys():
                orbs[atom.label] = atom.orb
        return orbs
    
    def paw_dict(self):
        """
        Get dict od paws
        """
        paws = {}
        for atom in self._atoms:
            if atom.label not in paws.keys():
                paws[atom.label] = atom.paw
        return paws

    @staticmethod
    def read(filename: str, fmt: Optional[str] = None, cell=None) -> "AbacusSTRU":
        """Read structure from a file in the specified format.

        Args:
            filename (str): Input file name.
            fmt (str, optional): Format of the input file. Options are "stru", "poscar", "cif".
                If None, the format will be guessed from the filename. Default is None.

        Returns:
            AbacusSTRU: An AbacusSTRU object representing the structure.
        """
        if not os.path.exists(filename):
            print(f"Error: file '{filename}' does not exist.")
            return None
        fmt = normalize_structure_format(fmt, filename)
        try:
            if fmt in ["stru", "abacus/stru"]:
                stru_data = read_stru_file(stru=filename)
                cell = (np.array(stru_data["cell"]) * stru_data['lattice_constant'] * BOHR2A).tolist()
                coords = _convert_stru_coords(stru_data, cell)
                atom_list = []
                label_tot = get_total_property(stru_data, "label")
                mass_tot = get_total_property(stru_data, "mass")
                pp_tot = get_total_property(stru_data, "pp")
                pp_type_tot = get_total_property(stru_data, "pp_type")
                orb_tot = get_total_property(stru_data, "orb")
                paw_tot = get_total_property(stru_data, "paw")
                type_mag_tot = get_total_property(stru_data, "magmom")

                for i in range(len(coords)):
                    atom = AbacusATOM(
                        label=label_tot[i],
                        coord=tuple(coords[i]),
                        element=None,
                        mass=None if len(stru_data["mass"]) == 0 else mass_tot[i],
                        pp=None if len(stru_data['pp']) == 0 else pp_tot[i],
                        pp_type=None if len(stru_data.get('pp_type') or []) == 0 else pp_type_tot[i],
                        orb=None if len(stru_data['orb']) == 0 else orb_tot[i],
                        paw=None if len(stru_data['paw']) == 0 else paw_tot[i],
                        type_mag=type_mag_tot[i],
                        move=stru_data["move"][i],
                        mag=stru_data["magmom_atom"][i],
                        angle1=stru_data["angle1"][i],
                        angle2=stru_data["angle2"][i],
                        velocity=stru_data["velocity"][i],
                        constrain=stru_data["constrain"][i],
                        lambda_=stru_data["lambda_"][i],
                        force=(stru_data["force"][i] if stru_data.get("force") else None),
                    )
                    atom_list.append(atom)
                dpks = stru_data.get("dpks", None)
                metadata = {
                    "lattice_constant": stru_data.get("lattice_constant", 1.0),
                    "atom_type": "cartesian" if stru_data.get("cartesian", True) else "direct",
                }
                return AbacusSTRU(cell=cell, atoms=atom_list, dpks=dpks, metadata=metadata)
            elif fmt in ["poscar", "vasp", "cif", "xyz", "extxyz", "xsf"]:
                # Use ASE for formats that do not have an ABACUSTools parser.
                from ase.io import read as ase_read
                ase_format = "vasp" if fmt == "poscar" else fmt
                ase_stru = ase_read(filename, format=ase_format, index=-1)
                if cell is not None:
                    ase_stru.set_cell(np.asarray(cell, dtype=float).reshape(3, 3))
                    ase_stru.set_pbc(True)
                elif ase_stru.cell.rank < 3:
                    _warn_conversion_losses(
                        ["periodic cell (provide cell=... when converting to STRU)"],
                        fmt.upper(),
                        "STRU",
                    )
                _warn_conversion_losses(
                    _source_conversion_losses(filename, fmt),
                    fmt.upper(),
                    "STRU",
                )
                atom_type = "direct" if fmt == "poscar" else "cartesian"
                return AbacusSTRU.from_ase(ase_stru, metadata={
                    "lattice_constant": A2BOHR,
                    "atom_type": atom_type,
                })
            else:
                print(f"Error: unsupported format '{fmt}'.")
                return None
        except Exception as e:
            print(f"Error reading '{filename}' as {fmt}: {e}")
            traceback.print_exc()
            return None

    def write(self, filename: str,
              fmt: Optional[str] = None,
              empty2x: bool = False,
              direct: Optional[bool]=None) -> bool:
        """Write the structure to a file in the specified format.

        Args:
            filename (str): Output file name.
            fmt (str, optional): Format of the output file. Options are "stru", "poscar", "cif".
                If None, the format will be guessed from the filename. Default is None.
            empty2x (bool): If True, convert 'empty' atoms to 'X' element before writing. Default is False.
            direct (bool, optional): If True, write atomic positions in direct coordinates. If False, write in cartesian coordinates. If None, use the value from metadata. Default is None.

        Returns:
            bool: True if write succeeded, False otherwise.
        """
        fmt = normalize_structure_format(fmt, filename)
        _warn_conversion_losses(
            conversion_loss_report(self, fmt),
            "STRU",
            fmt.upper(),
        )
        if direct is None:
            direct = (self.metadata.get("atom_type","cartesian").lower() == "direct")
        else:
            direct = direct
        
        elements = copy.deepcopy(self.elements)
        if empty2x:
            for i in range(len(self.labels)):
                if "empty" in self.labels[i]:
                    elements[i] = 'X'

        try:
            if fmt in ["stru", "abacus/stru"]:
                atom_list = copy.deepcopy(self._atoms)
                atom_list, _ = AbacusATOM.sort(atom_list, keep_first_order=True)
                unique_types = AbacusATOM.find_uniq_atomtypes(atom_list)
                lc = self.metadata.get("lattice_constant", 1.0)
                cell = np.array(self.cell) * A2BOHR / lc
                coord = np.array([atom.coord for atom in atom_list]) * A2BOHR / lc
                if direct:
                    coord = Unitcell(cell).cart_to_frac(coord.tolist(), wrap=False)
                else:
                    coord = coord.tolist()
                cell = cell.tolist()

                write_stru_file(cell=cell, coord=coord, 
                                label=[ut.label for ut in unique_types],
                                atom_number=[ut.natom for ut in unique_types],
                                struf=filename,
                                direct=direct,
                                pp =[ut.pp for ut in unique_types],
                                mass = [ut.mass for ut in unique_types],
                                pp_type = [ut.pp_type for ut in unique_types],
                                orb = [ut.orb for ut in unique_types],
                                paw = [ut.paw for ut in unique_types],
                                magmom_global=[ut.type_mag for ut in unique_types],
                                lattice_constant=lc,
                                move = [atom.move for atom in  atom_list],
                                magmom = [atom.mag for atom in atom_list],
                                velocity = [atom.velocity for atom in atom_list],
                                angle1 = [atom.angle1 for atom in atom_list],
                                angle2 = [atom.angle2 for atom in atom_list],
                                constrain = [atom.constrain for atom in atom_list],
                                lambda_ = [atom.lambda_ for atom in atom_list],
                                force = [atom.force for atom in atom_list],
                                dpks = self.dpks)
            elif fmt in  ["poscar", "vasp"]:
                write_poscar(cell = self.cell,
                             coord=self.coords if not direct else self.coords_direct,
                             label=elements, poscar=filename, direct=direct, move=self.moves)
            elif fmt in ["cif", "xyz", "extxyz", "xsf"]:
                ase_stru = self.to(fmt="ase", empty2x=empty2x)
                if any(atom.velocity is not None for atom in self.atoms):
                    velocities = [
                        atom.velocity if atom.velocity is not None else (0.0, 0.0, 0.0)
                        for atom in self.atoms
                    ]
                    ase_stru.set_velocities(velocities)
                ase_stru.write(filename, format=fmt)
            else:
                print(f"Error: unsupported format '{fmt}'.")
                return False
        except Exception as e:
            print(f"Error writing to '{filename}' as {fmt}: {e}")
            traceback.print_exc()
            return False
        return True
    
    @staticmethod
    def from_ase(ase_stru,
                 metadata: Dict[str, Any] = {}) -> "AbacusSTRU":
        """Create an AbacusSTRU object from an ASE Atoms object.
        pps, orbs and paws in the obtained AbacusSTRU object will be from ase_stru.info, which should be a dictionary with keys "pp", "orb", "paw".
        ase_stru.info['pp'] should be a dictionary with keys being element symbols and values being the pp file. "orb" abd "paw" should also be given as "pp".
        Args:
            ase_stru: ASE Atoms object.
            metadata (Dict[str, Any], optional): Additional metadata for the AbacusSTRU object. Default is an empty dictionary.
        Returns:
            AbacusSTRU: An AbacusSTRU object representing the structure.
        """
        from ase import Atoms
        if not isinstance(ase_stru, Atoms):
            raise TypeError("Input structure must be an ASE Atoms object.")
        _warn_conversion_losses(_ase_conversion_losses(ase_stru), "ASE", "STRU")
        cell = ase_stru.get_cell().tolist()
        atom_list = []
        mags = ase_stru.arrays["initial_magmoms"] if "initial_magmoms" in ase_stru.arrays.keys() else [None]*len(ase_stru)
        velocities = ase_stru.get_velocities()
        for i in range(len(ase_stru)):
            atom_move = (True, True, True)
            # Get atom coordinate fix from constraints
            for constraint in ase_stru.constraints:
                const_type = type(constraint).__name__
                if const_type == "FixAtoms":
                    if i in constraint.index:
                        atom_move = (False, False, False)
                elif const_type in ["FixCartesian", "FixScaled"]:
                    if i in constraint.index:
                        # ASE masks fixed directions, while ABACUS ``m``
                        # flags mark directions that are allowed to move.
                        atom_move = tuple(not fixed for fixed in constraint.mask)

            atom = AbacusATOM(
                label=ase_stru[i].symbol,
                coord=tuple(ase_stru[i].position.tolist()),
                element=ase_stru[i].symbol,
                mass=ase_stru[i].mass,
                pp=ase_stru.info.get("pp", {}).get(ase_stru[i].symbol, None),
                orb=ase_stru.info.get("orb", {}).get(ase_stru[i].symbol, None),
                paw=ase_stru.info.get("paw", {}).get(ase_stru[i].symbol, None),
                type_mag=0.0,
                move=atom_move,
                mag= mags[i],
                velocity=None if velocities is None else tuple(velocities[i].tolist()),
            )
            atom_list.append(atom)

        return AbacusSTRU(cell=cell, atoms=atom_list, metadata=metadata)

    @staticmethod
    def from_pymatgen(pymatgen_stru,
        meta_data: Dict[str, Any] = {}) -> "AbacusSTRU":
        """Create an AbacusSTRU object from a Pymatgen Structure object.
        Args:
            pymatgen_stru: Pymatgen Structure object.
            meta_data (Dict[str, Any], optional): Additional metadata for the AbacusSTRU object. Default is an empty dictionary.
        Returns:
            AbacusSTRU: An AbacusSTRU object representing the structure.
        """
        from pymatgen.core import Structure
        if not isinstance(pymatgen_stru, Structure):
            raise TypeError("Input structure must be a Pymatgen Structure object.")
        cell = pymatgen_stru.lattice.matrix.tolist()
        atom_list = []
        for site in pymatgen_stru.sites:
            atom = AbacusATOM(
                label=site.specie.symbol,
                coord=tuple(site.coords.tolist()),
                element=site.specie.symbol,
                mass=site.specie.atomic_mass,
                type_mag=0.0,
                move=(True, True, True),
            )
            atom_list.append(atom)

        return AbacusSTRU(cell=cell, atoms=atom_list, metadata=meta_data)
    
    @staticmethod
    def from_dpdata(dpdata_stru,
                    index : int = 0,
                    meta_data: Dict[str, Any] = {}) -> "AbacusSTRU":
        """Create an AbacusSTRU object from a DPData System object.
        Args:
            dpdata_stru: DPData System object.
            index (int): Index of the configuration in the DPData System to convert. Default is 0.
            meta_data (Dict[str, Any], optional): Additional metadata for the AbacusSTRU object. Default is an empty dictionary.
        Returns:
            AbacusSTRU: An AbacusSTRU object representing the structure.
        """
        from dpdata import System
        if not isinstance(dpdata_stru, System):
            raise TypeError("Input structure must be a DPData System object.")
        data = dpdata_stru.data
        coords = data['coords'][index]
        atom_list = []
        for i in range(dpdata_stru.get_natoms()):
            atom_list.append(AbacusATOM(
                label=data['atom_names'][data["atom_types"][i]],
                coord=tuple(coords[i].tolist()),
                element=data['atom_names'][data["atom_types"][i]],
                mass=data["masses"][data["atom_types"][i]],
                type_mag=0.0,
                move=(True, True, True) if "move" not in data else tuple(data["move"][index][i]),
                mag = None if "spins" not in data else data["spins"][index][i]
            ))
        cell = data['cells'][index].tolist()
        return AbacusSTRU(cell=cell, atoms=atom_list, metadata=meta_data)
        
    @staticmethod
    def from_phonopy(phonopy_stru,
                     meta_data: Dict[str, Any] = {}) -> "AbacusSTRU":
        """Create an AbacusSTRU object from a Phonopy Atoms object.
        Args:
            phonopy_stru: Phonopy Atoms object.
            meta_data (Dict[str, Any], optional): Additional metadata for the AbacusSTRU object
        Returns:
            AbacusSTRU: An AbacusSTRU object representing the structure.
        """
        from phonopy.structure.atoms import PhonopyAtoms
        if not isinstance(phonopy_stru, PhonopyAtoms):
            raise TypeError("Input structure must be a Phonopy Atoms object.")
        cell = phonopy_stru.cell.tolist()
        symbols = list(phonopy_stru.symbols)
        masses = phonopy_stru.masses
        positions = phonopy_stru.positions
        magnetic_moments = phonopy_stru.magnetic_moments
        atom_list = []
        for i, symbol in enumerate(symbols):
            atom = AbacusATOM(
                label=symbol,
                coord=tuple(positions[i].tolist()),
                element=symbol,
                mass=None if masses is None else float(masses[i]),
                type_mag=0.0,
                move=(True, True, True),
                mag=None if magnetic_moments is None else float(magnetic_moments[i]),
            )
            atom_list.append(atom)
        return AbacusSTRU(cell=cell, atoms=atom_list, metadata=meta_data)
        

    def to(self, fmt: Literal["ase", "pymatgen", "dpdata", "phonopy"],
           empty2x: bool = False):
        """Convert the structure to another format.

        Args:
            fmt (str): Target format. Options are:
             - "ase": ASE Atoms object.
             - "pymatgen": Pymatgen Structure object.
             - "dpdata": DPData System object.
             - "phonopy": Phonopy Atoms object.
            empty2x (bool): If True, convert 'empty' atoms to 'X' element. Default is False.

        Returns:
            Converted structure object.
        """
        elements = self.elements
        if empty2x:
            labels = self.labels
            for i in range(len(labels)):
                if 'empty' in labels[i]:
                    elements[i] = 'X'

        if fmt == "ase":
            from ase import Atoms
            return Atoms(symbols=elements, positions=self.coords, cell=self.cell, pbc=True, magmoms=self.atom_mags,
                          info={"pp": self.pp_dict(),"orb": self.orb_dict(),"paw": self.paw_dict(),"dpks": self.dpks})
        elif fmt == "pymatgen":
            from pymatgen.core import Structure
            return Structure(lattice=self.cell, species=elements, coords=self.coords, coords_are_cartesian=True,labels=self.labels,)
        elif fmt == "dpdata":
            raise NotImplementedError("DPData format conversion is not implemented yet.")
        elif fmt == "phonopy":
            from phonopy.structure.atoms import PhonopyAtoms
            return PhonopyAtoms(symbols=elements, positions=self.coords, cell=self.cell, masses=self.masses,
                            magnetic_moments=self.atom_mags)
        else:
            raise ValueError(f"Unsupported format: {fmt}")

    def rotate(self, rot_mat):
        # rotate the cell using given rotation matric
        self.cell = np.dot(rot_mat, np.array(self.cell).T).T.tolist()
        for i in range(len(self._atoms)):
            self._atoms[i].rotate(rot_mat)

    def fix_atom_by_index(self, indices: List[int],
                          move: Optional[Tuple[bool, bool, bool]] = (False, False, False),
                          only: Optional[bool]=False):
        """
        Fix atoms by index.
        
        Args:
            indices (List[int]): List of indices of atoms to fix. Starts from 0.
            move (Tuple[bool, bool, bool]): Tuple indicating whether the atom is allowed to move in each direction. Default is (False, False, False), which means all 3 directions are fixed.
            only (bool): If True, override the move settings for unselected atoms and allow all unselected atoms to move. Default is False.
        """
        for i in range(self.natoms):
            if i in indices:
                self._atoms[i].move = move
            elif only:
                self._atoms[i].move = (True, True, True)

    def fix_atom_by_coord(self,
                          min: float,
                          max: float,
                          cartesian: Optional[bool]=True,
                          direction: Optional[Literal[0, 1, 2]]=2, 
                          move: Optional[Tuple[bool, bool, bool]]=(False, False, False),
                          only: Optional[bool]=False):
        """
        Fix atoms by coordinates (cartesian or direct).
        
        Args:
            min (float): Minimum height of atoms to fix.
            max (float): Maximum height of atoms to fix.
            cartesian (bool): Whether to use cartesian coordinates. Default is True.
            direction (int): Direction of atoms to fix. Can be 0, 1 or 2, means 'x', 'y' and 'z' respectively. Default is 2.
            move: Tuple[bool, bool, bool]: Tuple indicating whether the selected atoms are allowed to move in each direction. Default is (False, False, False), which means all 3 directions are fixed.
            only (bool): If True, override the move settings for unselected atoms and allow all unselected atoms to move. Default is False.
        """
        for i in range(self.natoms):
            if cartesian:
                if self.coords[i][direction] >= min and self.coords[i][direction] <= max:
                    self._atoms[i].move = move
                elif only:
                    self._atoms[i].move = (True, True, True)
            else:
                if self.coords_direct[i][direction] >= min and self.coords_direct[i][direction] <= max:
                    self._atoms[i].move = move
                elif only:
                    self._atoms[i].move = (True, True, True)
    
    def permute_lat_vec(self, mode=Literal["bca", "cab"], rotate_cart_coord=False):
        """
        Permute the axis of the structure.
        Args:
            mode (str): The mode of permuting axis. Can be "bca" or "cab", which means transform from (\vec{a}, \vec{b}, \vec{c}).T to (\vec{b}, \vec{c}, \vec{a}).T or (\vec{c}, \vec{a}, \vec{b}).T).
        """
        if mode == "bca":
            trans_mat = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        elif mode == "cab":
            trans_mat = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        else:
            raise ValueError(f"Invalid mode: {mode}")
        
        self.cell = np.dot(trans_mat, self.cell)

        # rotate cartesian coordinates
        if rotate_cart_coord:
            self.rotate(trans_mat)

        return trans_mat
    
    def create_subset(self, indices: List[int]):
        """
        Using a subset of indices to create a new structure.
        
        Args:
            indices (List[int]): List of indices of atoms to include in the subset. Starts from 0.
        
        Returns:
            Subset of the structure.
        """
        subset_atoms = []
        for idx in indices:
            if not 0 <= idx < self.natoms:
                raise ValueError(f"atom index {idx} is outside the structure (0..{self.natoms - 1})")
            subset_atoms.append(self._atoms[idx])
        
        return AbacusSTRU(self.cell, subset_atoms, self.dpks, self.metadata)
    
    def supercell(self, nrep: Union[List[int], Tuple[int, int, int]] = [1, 1, 1]):
        """
        Build a supercell of the structure.
        
        Args:
            nrep (List[int] or Tuple[int, int, int] or np.ndarray): Replication factors along the three lattice vectors. 
                For example, [2, 2, 2] creates a 2x2x2 supercell.
        
        Returns:
            AbacusSTRU: A new AbacusSTRU object representing the supercell.
        
        Example:
            >>> stru = AbacusSTRU.read("STRU")
            >>> stru_super = stru.supercell([2, 2, 2])  # 2x2x2 supercell
            >>> stru_super.write("STRU_2x2x2", fmt="stru")
        """
        nrep = np.array(nrep, dtype=int)
        if nrep.shape != (3,):
            raise ValueError("nrep must be a list/tuple/array of 3 integers")
        if not all(n > 0 for n in nrep):
            raise ValueError("All replication factors must be positive integers")
        
        # Build new cell
        new_cell = [
            [self.cell[i][j] * nrep[i] for j in range(3)]
            for i in range(3)
        ]
        
        # Build new atoms
        new_atoms = []
        for i in range(nrep[0]):
            for j in range(nrep[1]):
                for k in range(nrep[2]):
                    for atom in self._atoms:
                        # Deep copy the atom
                        new_atom = copy.deepcopy(atom)
                        # Calculate shift vector
                        shift = (
                            i * np.array(self.cell[0]) +
                            j * np.array(self.cell[1]) +
                            k * np.array(self.cell[2])
                        )
                        # Apply shift to coordinates
                        new_atom.coord = tuple(np.array(atom.coord) + shift)
                        new_atoms.append(new_atom)
        
        return AbacusSTRU(cell=new_cell, atoms=new_atoms, dpks=self.dpks, metadata=copy.deepcopy(self.metadata))
    
    def get_kline(self,
                  with_time_reversal: bool=True,
                  recipe: Literal["hpkot"] = "hpkot",
                  threshold: float=1e-7,
                  symprec: float=1e-5,
                  angle_tolerance: float=-1.0):
        """
        Find high symmetry kpoints, recommended k-point path and other information related to the symmetry of the structure.
        """
        from ase.atom import atomic_numbers
        import seekpath

        # Ensure atom.element is not None
        atom_nums = []
        for atom in self._atoms:
            if atom.element is None:
                # Try to infer element from label
                element = atom._infer_element_from_label()
                if element is None:
                    raise ValueError(f"Cannot determine element for atom with label '{atom.label}'")
                atom.element = element
            atom_nums.append(atomic_numbers[atom.element])

        direct_coords = Unitcell(self.cell).cart_to_frac(self.coords, wrap=False)

        kpath = seekpath.get_path(
            (self.cell, direct_coords, atom_nums),
            with_time_reversal=with_time_reversal,
            recipe=recipe,
            threshold=threshold,
            symprec=symprec,
            angle_tolerance=angle_tolerance,
        )

        # Replace GAMMA with G in point_coords and path
        point_coords = {}
        for label, coord in kpath["point_coords"].items():
            point_coords[label.replace("GAMMA", "G")] = coord

        path = [(start.replace("GAMMA", "G"), end.replace("GAMMA", "G"))
                for start, end in kpath["path"]]

        return point_coords, path


def parse_stru_position(pos_line):
    '''
  The content in atom position block:
  - `m` or NO key word: three numbers, which take value in 0 or 1, control how the atom move in geometry relaxation calculations. In example below, the numbers `0 0 0` following the coordinates of the first atom means this atom are *not allowed* to move in all three directions, and the numbers `1 1 1` following the coordinates of the second atom means this atom *can* move in all three directions.
  - `v` or `vel` or `velocity`: set the three components of initial velocity of atoms in geometry relaxation calculations(e. g. `v 1.0 1.0 1.0`).
  - `mag` or `magmom` : set the start magnetization for each atom. In colinear case only one number should be given. In non-colinear case one have two choice:either set one number for the norm of magnetization here and specify two polar angle later(e. g. see below), or set three number for the xyz commponent of magnetization here (e. g. `mag 0.0 0.0 1.0`). Note that if this parameter is set, the initial magnetic moment setting in the second line will be overrided.
    - `angle1`: in non-colinear case, specify the angle between c-axis and real spin, in angle measure instead of radian measure
    - `angle2`: in non-colinear case, specify angle between a-axis and real spin in projection in ab-plane , in angle measure instead of radian measure

      e.g.:

      ```
      Fe
      1.0
      2
      0.0 0.0 0.0 m 0 0 0 mag 1.0 angle1 90 angle2 0 cs 0 0 0
      0.5 0.5 0.5 m 1 1 1 mag 1.0 angle1 90 angle2 180
      ```
    '''
    sline = pos_line.split()
    pos = [float(i) for i in sline[:3]]
    move = None
    velocity = None
    magmom = None
    angle1 = None
    angle2 = None
    constrain = None
    lambda1 = None
    force = None
    if len(sline) > 3:
        mag_list = []
        velocity_list = []
        move_list = []
        angle1_list = []
        angle2_list = []
        constrain_list = []
        lambda_list = []
        force_list = []
        label = "move"
        for i in range(3,len(sline)):
            # firstly read the label
            if sline[i] == "m":
                label = "move"
                move_list = []
            elif sline[i] in ["v","vel","velocity"]:
                label = "velocity"
                velocity_list = []
            elif sline[i] in ["mag","magmom"]:
                label = "magmom"
                mag_list = []
            elif sline[i] == "angle1":
                label = "angle1"
                angle1_list = []
            elif sline[i] == "angle2":
                label = "angle2"
                angle2_list = []
            elif sline[i] in ["constrain","sc"]:
                label = "constrain"
                constrain_list = []
            elif sline[i] in ["lambda"]:
                label = "lambda"
                lambda_list = []
            elif sline[i] in ["f","force","forces"]:
                label = "force"
                force_list = []
            
            # the read the value to the list    
            elif label == "move":
                move_list.append(int(sline[i]))
            elif label == "velocity":
                velocity_list.append(float(sline[i]))
            elif label == "magmom":
                mag_list.append(float(sline[i]))
            elif label == "angle1":
                angle1_list.append(float(sline[i]))
            elif label == "angle2":
                angle2_list.append(float(sline[i]))
            elif label == "constrain":
                constrain_list.append(bool(int(sline[i])))
            elif label == "lambda":
                lambda_list.append(float(sline[i]))
            elif label == "force":
                force_list.append(float(sline[i]))
        if len(move_list) == 3:
            move = move_list
        if len(velocity_list) == 3:
            velocity = velocity_list
        if len(mag_list) in [1,3]:
            magmom = mag_list if len(mag_list) == 3 else mag_list[0]
        if len(angle1_list) == 1:
            angle1 = angle1_list[0]
        if len(angle2_list) == 1:
            angle2 = angle2_list[0]
        if len(constrain_list) == 3:
            constrain = constrain_list
        elif len(constrain_list) == 1:
            constrain = constrain_list[0]
        if len(lambda_list) == 3:
            lambda1 = lambda_list
        elif len(lambda_list) == 1:
            lambda1 = lambda_list[0]
        if len(force_list) == 3:
            force = force_list

    return pos,move,velocity,magmom,angle1,angle2,constrain,lambda1,force

def _stru_lattice_center(cell, axes: str) -> np.ndarray:
    """Center of the cell along the requested axes, in units of ``lat0``.

    The ``Cartesian_angstrom_center_*`` coordinate modes shift the positions by
    half the cell along the axes named in ``axes`` (a string such as ``"xy"``).
    """
    cell = np.asarray(cell, dtype=float)
    center = np.zeros(3)
    if "x" in axes:
        center[0] = cell[:, 0].sum() / 2.0
    if "y" in axes:
        center[1] = cell[:, 1].sum() / 2.0
    if "z" in axes:
        center[2] = cell[:, 2].sum() / 2.0
    return center


def _convert_stru_coords(stru_data: Dict[str, Any], cell) -> list:
    """Convert the raw STRU coordinates to Cartesian Angstrom.

    Handles every coordinate keyword the current ABACUS reader accepts:
    ``Direct``, the classic ``Cartesian`` (multiples of ``lat0``), the newer
    ``Cartesian_angstrom``/``Cartesian_au`` and the centered
    ``Cartesian_angstrom_center_{xy,xz,yz,xyz}`` modes.
    """
    lat0 = stru_data.get("lattice_constant", 1.0)
    coord = np.asarray(stru_data["coord"], dtype=float)
    mode = str(stru_data.get("coord_type", "cartesian")).lower()
    if mode.startswith("dire"):
        return Unitcell(cell).frac_to_cart(coord.tolist(), wrap=False)
    if mode == "cartesian_angstrom":
        return coord.tolist()
    if mode == "cartesian_au":
        return (coord * BOHR2A).tolist()
    if mode.startswith("cartesian_angstrom_center"):
        axes = mode.rsplit("_", 1)[-1]
        center = _stru_lattice_center(stru_data["cell"], axes) * lat0 * BOHR2A
        return (coord + center).tolist()
    # Classic Cartesian: the values are multiples of lat0, which is in Bohr.
    return (coord * lat0 * BOHR2A).tolist()


def read_stru_file(stru:str = "STRU"):
    '''Read ABACUS STRU file and return a dictionary with structure information.
    Args:
        stru (str): Path to the STRU file. Default is "STRU".
    Returns:
        dict: A dictionary containing structure information with keys:
            - label: list of labels for each atom type
            - mass: list of relative atomic masses, as declared in
              ATOMIC_SPECIES, for each atom type
            - atom_number: list of atom numbers for each atom type
            - cell: 3x3 list of cell vectors
            - coords: list of coordinates for each atom
            - pp: list of pseudopotential files for each atom type
            - orb: list of orbital files for each atom type
            - paw: list of PAW files for each atom type
            - lattice_constant: lattice constant value
            - move: list of move flags for each atom
            - magmom_global: list of global magnetic moments for each atom type
            - magmom: list of magnetic moments for each atom
            - velocity: list of velocities for each atom
            - angle1: list of angle1 values for each atom
            - angle2: list of angle2 values for each atom
            - constrain: list of constraints for each atom
            - lambda1: list of lambda values for each atom
    
    NOTE:
        1. Do not support bravais lattice now.
        2. the value for cell/coords/lattice_constant are the exact values in STRU file
        3. Only direct/cartesian coordinate type is supported.
    
    '''
    def get_block(keyname):
        block = []
        for i,line in enumerate(lines):
            if line.strip() == "":
                continue
            elif line.split('#')[0].strip() == keyname:
                for ij in range(i+1,len(lines)):
                    if lines[ij].strip() == "" or \
                        lines[ij].strip()[0] in ["#"] or\
                        ("//" in lines[ij] and lines[ij].strip()[:2] in ["//"]):
                        continue
                    elif lines[ij].strip() in ABACUS_STRU_KEY_WORD:
                        return block
                    else:
                        block.append(lines[ij].split("#")[0].split("//")[0].strip())
                return block
        return None
    
    if not os.path.isfile(stru):
        return None
    with open(stru) as f1:
        lines = f1.readlines()
    atomic_species = get_block("ATOMIC_SPECIES")
    numerical_orbital = get_block("NUMERICAL_ORBITAL")
    lattice_constant = get_block("LATTICE_CONSTANT")
    lattice_vector = get_block("LATTICE_VECTORS")
    atom_positions = get_block("ATOMIC_POSITIONS")
    dpks = get_block("NUMERICAL_DESCRIPTOR")
    pawf = get_block("PAW_FILES")
    lattice_constant = 1.0 if lattice_constant is None else float(lattice_constant[0].split()[0]) 
    dpks = None if dpks is None else dpks[0].strip()
    
    #read species
    pp = []
    pp_type = []
    labels = []
    mass = []
    for line in atomic_species:
        sline = line.split()
        labels.append(sline[0])
        mass.append(float(sline[1]))
        if len(sline) > 2: 
            pp.append(sline[2])
        if len(sline) > 3:
            pp_type.append(sline[3])
    if len(pp) == 0:
        pp = None
    if len(pp_type) != len(labels):
        pp_type = None
        
    #read orbital
    if numerical_orbital is None:
        orb = None
    else:
        orb = []
        for line in numerical_orbital:
            orb.append(line.split()[0])
    
    # read paw files
    if pawf is None:
        paw = None
    else:
        paw = []
        for line in pawf:
            paw.append(line.split("#")[0].strip())
    
    #read cell
    cell = []
    try:
        for line in lattice_vector:
            cell.append([float(i) for i in line.split()[:3]])
    except (TypeError, ValueError):
        traceback.print_exc()
        print("WARNING: LATTICE_VECTORS is incorrect !!!!!!")
    #read coordinate and coordinate type and atom number of each type
    atom_number = []
    coords = []
    magmom_global = [] # the initial magmom of each type
    magmom = [] # the initial magmom of each atom
    move = []
    velocity = []
    angle1 = []
    angle2 = []
    constrain = [] # the constrain of each atom
    lambda1 = [] # the lambda for delta spin
    force = [] # the force of each atom, in eV/Angstrom
    coord_type = atom_positions[0].split("#")[0].strip().lower()
    if coord_type.startswith("dire"):
        cartesian = False
    elif coord_type.startswith("cart"):
        cartesian = True
    else:
        print("Not support coordinate type %s now." % atom_positions[0].strip())
        sys.exit(1)
    i = 1
    real_label = []
    real_mass = []
    real_pp = []
    real_orb = []
    real_paw = []
    while i < len(atom_positions):
        label = atom_positions[i].strip()
        if label not in labels:
            print("label '%s' is not matched that in ATOMIC_SPECIES" % label)
            sys.exit(1)
        an = int(atom_positions[i+2].split()[0])
        if an == 0:
            i += 3
            continue
        
        real_label.append(label)
        label_idx = labels.index(label)
        if mass:
            real_mass.append(mass[label_idx])
        if pp:
            real_pp.append(pp[label_idx])
        if orb:
            real_orb.append(orb[label_idx])
        if paw:
            real_paw.append(paw[label_idx])
            
        magmom_global.append(float(atom_positions[i+1].split()[0]))
            
        atom_number.append(an)
            
        i += 3
        for j in range(atom_number[-1]):
            (pos,imove,ivelocity,imag,iangle1,iangle2,iconstrain,ilambda1,
             iforce) = parse_stru_position(atom_positions[i+j])
            coords.append(pos)
            move.append(imove)
            velocity.append(ivelocity)
            magmom.append(imag)
            angle1.append(iangle1)
            angle2.append(iangle2)
            constrain.append(iconstrain)
            lambda1.append(ilambda1)
            force.append(iforce)
            
        i += atom_number[-1]

    return {
        "label": real_label,   # list of labels for each atom type
        "mass": real_mass,     # list of atomic masses for each atom type
        "atom_number": atom_number,  # list of atom numbers for each atom type
        "cell": cell,              # 3x3 list of cell vectors
        "coord": coords,       # list of coordinates for each atom
        "pp": real_pp,          # list of pseudopotential files for each atom type
        "pp_type": pp_type if pp_type is None else [pp_type[labels.index(l)] for l in real_label],
        "orb": real_orb,        # list of orbital files for each atom type
        "paw": real_paw,        # list of PAW files for each atom type
        "lattice_constant": lattice_constant,  # lattice constant value
        "move": move,              # list of move flags for each atom
        "magmom": magmom_global, # list of global magnetic moments for each atom type
        "magmom_atom": magmom,       # list of magnetic moments for each atom
        "velocity": velocity,    # list of velocities for each atom
        "angle1": angle1,       # list of angle1 values for each atom
        "angle2": angle2,       # list of angle2 values for each atom
        "constrain": constrain, # list of constrain flags for each atom
        "lambda_": lambda1,     # list of lambda1 values for each atom
        "force": force,         # list of forces (eV/Angstrom) for each atom
        "dpks": dpks,           # dpks value
        "cartesian": cartesian,  # boolean indicating if coordinates are cartesian
        "coord_type": coord_type  # coordinate keyword as written in the file
    }



def write_stru_file(
          cell:List[Tuple[float,float,float]],
          coord: List[Tuple[float,float,float]],
          label:List[str],
          atom_number:List[int],
          struf: str ="STRU", 
          direct:bool=False,
          pp:Optional[List[str]] = None,
          mass:Optional[List[float]] = None,
          pp_type:Optional[List[Optional[str]]] = None,
          orb:Optional[List[str]] = None,
          paw:Optional[List[str]] = None,
          magmom_global:Optional[List[float]] = None,
          lattice_constant:float=1.0,
          move:Optional[List[Optional[Tuple[bool,bool,bool]]]] = None,
          magmom:Optional[List[float]] = None,
          velocity:Optional[List[Optional[Tuple[float,float,float]]]] = None,
          angle1:Optional[List[Optional[float]]] = None,
          angle2:Optional[List[Optional[float]]] = None,
          constrain:Optional[List[Optional[Union[bool,Tuple[bool,bool,bool]]]]] = None,
          lambda_:Optional[List[Optional[Union[float,Tuple[float,float,float]]]]] = None,
          force:Optional[List[Optional[Tuple[float,float,float]]]] = None,
          dpks:Optional[str] = None,
          ):
    '''Write to ABACUS STRU file. 
    1. The value will be directly write to STRU file, no unit conversion.
       So the unit of cell/coord/lattice_constant should be bohr, and the coord should be in direct/cartesian type according to `direct` parameter.
       The real cell should be cell * lattice_constant.
    2. The order of pp/mass/orb/paw/magmom_global should be the same as label list.
    3. The coord should be in the order of label and atom_number.
    4. The order of coord/move/magmom/velocity/angle1/angle2/constrain/lambda_ should be the same as coord list.
    '''
    # check parameters
    if len(label) != len(atom_number):
        raise ValueError("label and atom_number length mismatch")
    natoms = sum(atom_number)
    if len(coord) != natoms:
        raise ValueError("coord length mismatch with atom_number")
    for key, lst in [("pp",pp),("mass",mass),("magmom_global",magmom_global),
                     ("orb",orb),("paw",paw),("pp_type",pp_type)]:
        if lst is not None:
            if len(lst) != len(label):
                raise ValueError(f"{key} length mismatch with label")
    for key, lst in [("move",move),("magmom",magmom),("velocity",velocity),
                     ("angle1",angle1),("angle2",angle2),("constrain",constrain),("lambda_",lambda_),
                     ("force",force)]:
        if lst is not None:
            if len(lst) != natoms:
                raise ValueError(f"{key} length mismatch with natoms")
    
    cc = ""
    #write species
    cc += "ATOMIC_SPECIES\n"
    for i, ilabel in enumerate(label):
        cc += f"{ilabel} "
        if mass and mass[i] is not None:
            cc += f"{mass[i]} "
        else:
            cc += "1.0 "
        if pp and pp[i] is not None:
            cc += f"{pp[i]}"
        else:
            cc += ""
        if pp_type and pp_type[i]:
            cc += f" {pp_type[i]}"
        cc += "\n"
    
    if orb and None not in orb:
        #write orb
        cc += "\nNUMERICAL_ORBITAL\n"
        for i in orb:
            cc += i + "\n"
    elif all([i is None for i in orb]):
        pass
    elif orb and None in orb:
        print("WARNING: orb list contains None, skip writing NUMERICAL_ORBITAL block")
    
    if paw and None not in paw:
        # write pawfile
        cc += "\nPAW_FILES\n"
        for i in paw:
            cc += i + "\n"
    elif all([i is None for i in paw]):
        pass
    elif paw and None in paw:
        print("WARNING: paw list contains None, skip writing PAW_FILES block")
    
    # write LATTICE_CONSTANT
    cc += "\nLATTICE_CONSTANT\n%f\n" % lattice_constant
    #write LATTICE_VECTORS
    cc += "\nLATTICE_VECTORS\n"
    for i in cell:
        cc += "%17.11f %17.11f %17.11f\n" % tuple(i)
    #write ATOMIC_POSITIONS
    cc += "\nATOMIC_POSITIONS\n"
    if not direct:
        cc += "Cartesian\n"
    else:
        cc += "Direct\n"
    icoord = 0
    for i,ilabel in enumerate(label):
        cc += "\n%s\n" % ilabel
        if magmom_global and magmom_global[i] is not None:
            cc += "%f\n" % magmom_global[i]
        else:
            cc += "0.0\n"
        cc += "%d\n" % atom_number[i]
        for j in range(atom_number[i]):
            cc += "%17.11f %17.11f %17.11f " % tuple(coord[icoord + j])
            if move and move[icoord + j] and len(move[icoord + j]) == 3:
                cc += "%d %d %d " % tuple(move[icoord + j])
            if velocity and velocity[icoord + j] and len(velocity[icoord + j]) == 3:
                cc += "v %f %f %f " % tuple(velocity[icoord + j])
            if force and force[icoord + j] and len(force[icoord + j]) == 3:
                cc += "f %.6f %.6f %.6f " % tuple(force[icoord + j])
            # A moment is either a scalar or a sequence of one or three numbers.
            # Pydantic turns the three components read from a STRU file into a
            # tuple, so both sequences have to be accepted here.
            if magmom and magmom[icoord + j] is not None:
                value = magmom[icoord + j]
                if isinstance(value, (list, tuple)):
                    if len(value) == 3:
                        cc += "mag %12.8f %12.8f %12.8f " % tuple(value)
                    elif len(value) == 1:
                        cc += "mag %12.8f " % value[0]
                else:
                    cc += "mag %12.8f " % value
            if angle1 and angle1[icoord + j] is not None:
                    cc += "angle1 %f " % angle1[icoord + j]
            if angle2 and angle2[icoord + j] is not None:
                    cc += "angle2 %f " % angle2[icoord + j]
            constraint = constrain[icoord + j] if constrain else None
            if constraint:
                if isinstance(constraint, (list, tuple)) and len(constraint) == 3:
                    cc += "sc " + " ".join(["1" if ic else "0" for ic in constraint]) + " "
                elif isinstance(constraint, (list, tuple)) and len(constraint) == 1:
                    cc += "sc " + ("1" if constraint[0] else "0") + " "
                elif not isinstance(constraint, (list, tuple)):
                    cc += "sc " + ("1" if constraint else "0") + " "
                else:
                    print("ERROR: the constraint is not a list, tuple or bool value, skip it")
                    print("\t\tconstraint:", constraint)
            lambda_value = lambda_[icoord + j] if lambda_ else None
            if lambda_value:
                if isinstance(lambda_value, (list, tuple)):
                    cc += "lambda " + " ".join(str(ic) for ic in lambda_value) + " "
                else:
                    cc += "lambda " + str(lambda_value) + " "
            cc += "\n"
        icoord += atom_number[i]

    if dpks:
        cc += "\nNUMERICAL_DESCRIPTOR\n"
        cc += dpks    

    os.makedirs(os.path.dirname(os.path.abspath(struf)), exist_ok=True)
    with open(struf,"w") as f1:
        f1.write(cc)
    
    return cc

def write_poscar(
          cell:List[Tuple[float,float,float]],
          coord: List[Tuple[float,float,float]],
          label:List[str],
          poscar: str ="POSCAR", 
          direct:bool=True,
          move:Optional[List[Optional[Tuple[bool,bool,bool]]]] = None,
          velocities:Optional[List[Tuple[float,float,float]]] = None,
          ):
    '''Write to VASP POSCAR file. 
    
    Args:
        cell (List[Tuple[float,float,float]]): 3x3 list of cell vectors in Angstrom.
        coord (List[Tuple[float,float,float]]): List of coordinates for each atom in Angstrom (if direct=False) or in direct coordinates (if direct=True).
        label (List[str]): List of labels for each atom.
        poscar (str): Path to the POSCAR file. Default is "POSCAR".
        direct (bool): If True, write atomic positions in direct coordinates. If False, write in cartesian coordinates. Default is True.
        move (Optional[List[Optional[Tuple[bool,bool,bool]]]]): List of move flags for each atom. Default is None.
        velocities (Optional[List[Tuple[float,float,float]]]): Cartesian velocities in Angstrom/fs, written as the velocity block of an MD-style POSCAR. Default is None.
    '''
    # check parameters
    if len(label) != len(coord):
        raise ValueError("label and coord length mismatch")
    if move:
        if len(move) != len(coord):
            raise ValueError("move length mismatch with coord")
    if velocities:
        if len(velocities) != len(coord):
            raise ValueError("velocities length mismatch with coord")
    
    # find unique labels and their counts
    unique_labels = [label[0]]
    atom_number = []
    natoms = 1
    for i in range(1,len(label)):
        if label[i] != label[i-1]:
            atom_number.append(natoms)
            unique_labels.append(label[i])
            natoms = 1
        else:
            natoms += 1
    atom_number.append(natoms) 

    cc = ""
    #write header
    cc += "poscar\n"
    cc += "1.0\n"
    #write cell
    for i in cell:
        cc += "%17.11f %17.11f %17.11f\n" % tuple(i)
    #write atom types and numbers
    cc += " ".join(unique_labels) + "\n"
    cc += " ".join([str(num) for num in atom_number]) + "\n"
    #write coordinates
    # if there has False in move, write "Selective dynamics" line
    if move and any([mv and not all(mv) for mv in move]):
        cc += "Selective dynamics\n"
    if direct:
        cc += "Direct\n"
    else:
        cc += "Cartesian\n"
    for i in range(len(coord)):
        cc += "%17.11f %17.11f %17.11f" % tuple(coord[i])
        if move and move[i] and len(move[i]) == 3:
            cc += " " + " ".join(["T" if mv else "F" for mv in move[i]])
        cc += "\n"
    if velocities:
        cc += "Cartesian\n"
        for i in range(len(velocities)):
            cc += "%17.11f %17.11f %17.11f\n" % tuple(velocities[i])
    out_dir = os.path.dirname(poscar)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(poscar,"w") as f1:
        f1.write(cc)
    return cc

def get_total_property(stru_data: Dict[str, Any],
                       prop: Literal['label', 'magmom', 'pp', 'pp_type', 'orb', 'paw']):
    """
    Get selected property in stru_data (read by read_stru_file) for each atom stored for each type .
    Args:
        stru_data (Dict[str, Any]): The structure data.
        prop (Literal['label', 'magmom', 'pp', 'orb', 'paw']): The property name.
    Returns:
        float: The total property.
    """
    result = []
    if len(stru_data.get(prop) or []) == 0:
        return []
    else:
        if len(stru_data[prop]) != len(stru_data['atom_number']):
            raise ValueError(f"per-atom property {prop!r} must have one entry per atom")
        for item, count in zip(stru_data[prop], stru_data['atom_number']):
            result.extend([item] * count)

        return result


def convert_structure(
    source: str,
    destination: str,
    input_format: Optional[str] = None,
    output_format: Optional[str] = None,
    *,
    cell=None,
    empty2x: bool = False,
    direct: Optional[bool] = None,
) -> AbacusSTRU:
    """Convert a structure file and warn about fields not in the target format.

    Args:
        source: Input structure path.
        destination: Output structure path.
        input_format: Optional input format; otherwise inferred from ``source``.
        output_format: Optional output format; otherwise inferred from
            ``destination``.
        cell: Optional 3x3 cell used to complete formats such as XYZ.
        empty2x: Write ABACUS ``empty`` labels as the dummy element ``X``.
        direct: Coordinate mode for POSCAR/STRU output. ``None`` keeps the
            source mode when available.

    Returns:
        The intermediate :class:`AbacusSTRU` object.
    """
    structure = AbacusSTRU.read(source, fmt=input_format, cell=cell)
    if structure is None:
        raise ValueError(f"failed to read structure file: {source}")
    if not structure.write(
        destination,
        fmt=output_format,
        empty2x=empty2x,
        direct=direct,
    ):
        raise IOError(f"failed to write structure file: {destination}")
    return structure


def periodic_lattice(structure: "AbacusSTRU"):
    """Return a pymatgen lattice used for periodic distance and image searches.

    Every periodic distance in the package goes through pymatgen, which
    LLL-reduces the basis before scanning the neighbouring cells, so strongly
    skewed cells stay correct.

    Args:
        structure: Structure whose cell defines the lattice.

    Returns:
        pymatgen.core.Lattice: Lattice built from the cell of ``structure``.

    Raises:
        ValueError: If the cell is not a finite, non-singular 3x3 matrix.
    """
    from pymatgen.core import Lattice

    cell = np.asarray(structure.cell, dtype=float)
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
        raise ValueError("a finite 3x3 cell is required for periodic distances")
    # pymatgen accepts a singular cell and then fails deep inside the LLL
    # reduction with a linear-algebra error, so reject it up front.
    if abs(float(np.linalg.det(cell))) <= 1e-12:
        raise ValueError(
            "a non-singular cell is required for periodic distances: "
            "the lattice volume is zero"
        )
    return Lattice(cell)
