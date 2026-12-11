"""Prepare complete, self-contained ABACUS input directories."""

from __future__ import annotations

import difflib
import json
import os
import re
import warnings
from copy import deepcopy
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

from abacustools.core.config import CONFIG
from abacustools.data.dimensionality import classify_dimensionality
from abacustools.io.abacus import (
    FormatKpt,
    IsEnabled,
    KnownInputKeywords,
    NormalizeKptModel,
    ReadInput,
    WriteInput,
    WriteKpt,
)
from abacustools.io.atomic import (
    atomic_copy,
    atomic_symlink,
    backup_directory,
    install_directory,
    remove_directory,
    restore_directory,
    staging_directory,
)
from abacustools.io.pseudo import UPF
from abacustools.io.stru import MASS_DICT, AbacusATOM, AbacusSTRU


PathLike = Union[str, Path]

_MAGNETIC_D_ELEMENTS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "La", "Ac",
    "Th",
}
_MAGNETIC_F_ELEMENTS = {
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er",
    "Tm", "Yb", "Lu", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr",
}
_ORBITAL_INDEX = {"p": 1, "d": 2, "f": 3, "1": 1, "2": 2, "3": 3}
_ORBITAL_CUTOFF = re.compile(r"(?<![0-9.])(\d+(?:\.\d+)?)\s*Ry", re.IGNORECASE)
_ORBITAL_RADIUS = re.compile(r"(?<![0-9.])(\d+(?:\.\d+)?)au(?![0-9])", re.IGNORECASE)


class InputPreparationError(RuntimeError):
    """Raised when a complete ABACUS input directory cannot be prepared."""


@dataclass(frozen=True)
class PreparedJob:
    """Description of one generated ABACUS input directory."""

    path: Path
    source: Path


def _unique(values: Iterable[str]) -> list[str]:
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def parse_input_value(value: str) -> Any:
    """Parse a command-line parameter value like ``ReadInput`` does."""
    values = value.split()
    if len(values) > 1:
        parsed = [parse_input_value(item) for item in values]
        if all(isinstance(item, (int, float)) for item in parsed):
            return parsed
        return value
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _keyword_hint(name: str, known: Iterable[str]) -> str:
    """Suggest the closest known INPUT keyword for a mistyped one."""
    matches = difflib.get_close_matches(name, sorted(known), n=1)
    return f" (did you mean {matches[0]}?)" if matches else ""


def _normalize_kpt(kpt: Sequence[Any], model: str) -> list:
    """Return the mesh values of a gamma or MP k-point setting.

    ``job prepare`` writes only the two mesh models; a band path or an explicit
    k-point list is prepared with ``file kpt`` or a KPT file instead.  The mesh
    itself is validated by the shared KPT writer.
    """
    name = NormalizeKptModel(model)
    if name not in ("gamma", "mp"):
        raise ValueError(f"unsupported KPT model for job prepare: {model}")
    values = list(kpt)
    if not values:
        raise ValueError("kpt must not be empty")
    if all(isinstance(value, (list, tuple)) for value in values):
        if len(values) != 1:
            raise ValueError("gamma/mp kpt accepts a single mesh group")
        values = list(values[0])
    return values


def _dftu_orbital_and_u(configured: Any, label: str, element: str) -> tuple[int, float]:
    """Return the correlated orbital index and the U value of one species.

    The orbital may be given explicitly (``p``, ``d`` or ``f``, or the ABACUS
    codes 1, 2, 3) as ``[orbital, U]``.  When only U is given, the orbital is
    inferred from the element: d for the magnetic d block, f for the magnetic f
    block, and p otherwise.
    """
    if isinstance(configured, (list, tuple)):
        if len(configured) != 2:
            raise ValueError(
                f"invalid DFT+U setting for {label}: {configured!r}; give the "
                "orbital and the U value, for example ['d', 4.0]"
            )
        orbital = _ORBITAL_INDEX.get(str(configured[0]).lower())
        if orbital is None:
            raise ValueError(
                f"invalid DFT+U orbital for {label}: {configured[0]!r}; use p, d or f"
            )
        raw_u = configured[1]
    else:
        orbital = (
            2
            if element in _MAGNETIC_D_ELEMENTS
            else 3
            if element in _MAGNETIC_F_ELEMENTS
            else 1
        )
        raw_u = configured
    try:
        u_value = float(raw_u)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"invalid DFT+U U value for {label}: {raw_u!r}"
        ) from error
    return orbital, u_value


def _element_from_filename(filename: str) -> Optional[str]:
    match = re.match(r"^([A-Z][a-z]?)(?:[^A-Za-z]|$)", Path(filename).name)
    if match is None:
        return None
    element = match.group(1)
    return element if element in MASS_DICT else None


def _orbital_cutoff(filename: str) -> Optional[float]:
    """Return the plane-wave cutoff a numerical orbital was generated with.

    Orbital file names encode it, such as ``Si_gga_8au_100Ry_2s2p1d.orb``.

    Args:
        filename: Orbital file name or path.

    Returns:
        The cutoff energy in Ry, or ``None`` when the name does not carry one.
    """
    match = _ORBITAL_CUTOFF.search(Path(filename).name)
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _orbital_radii(paths: Iterable[Path]) -> list[float]:
    """Return the cutoff radii encoded in a set of orbital file names."""
    radii = set()
    for path in paths:
        for match in _ORBITAL_RADIUS.finditer(path.name):
            try:
                radii.add(float(match.group(1)))
            except ValueError:
                continue
    return sorted(radii)


def _spin_orbit_support(path: Path) -> Optional[bool]:
    """Return whether a pseudopotential supports spin-orbit calculations.

    Fully relativistic (spinor) pseudopotentials either declare
    ``relativistic="full"`` in ``PP_HEADER`` or carry tabulated spin-orbit
    projectors (``has_so``).  Files that cannot be read as UPF return ``None``.

    Args:
        path: Pseudopotential file.

    Returns:
        ``True`` when spin-orbit support is declared, ``False`` when the file
        declares another flavour, and ``None`` when it cannot be interpreted.
    """
    try:
        header = UPF.read_from_file(path).header
    except (OSError, ValueError):
        return None
    attributes = {
        str(key).lower(): str(value).strip().lower() for key, value in header.items()
    }
    if attributes.get("relativistic") == "full":
        return True
    return attributes.get("has_so") in {"t", "true", "1"}


_RESOURCE_DIRECTORY_PREFIXES = {
    "pp": ("pseudopotential",),
    "orb": ("orbital",),
}


def _resolve_library_path(path: Path, resource_type: Optional[str]) -> Path:
    """Return a resource path, recovering from a reorganisation of the library.

    Upstream libraries are occasionally reorganised, so a configured
    ``.../Orbitals`` can become ``.../Orbitals_v2.0``.  When the configured path
    is missing, a uniquely matching sibling directory of the same resource type
    is used instead of failing.
    """
    if path.exists():
        return path
    prefixes = _RESOURCE_DIRECTORY_PREFIXES.get(resource_type or "", ())
    candidates = []
    if prefixes and path.parent.is_dir():
        candidates = sorted(
            child
            for child in path.parent.iterdir()
            if child.is_dir()
            and any(child.name.lower().startswith(prefix) for prefix in prefixes)
        )
    if len(candidates) == 1:
        warnings.warn(
            f"resource path {path} does not exist; using {candidates[0]} instead",
            stacklevel=4,
        )
        return candidates[0]
    message = f"resource path does not exist: {path}"
    if candidates:
        message += "; candidate directories: " + ", ".join(str(item) for item in candidates)
    raise InputPreparationError(message)


def _standard_rcut_index(root: Path, variant: Optional[str]) -> dict[str, float]:
    """Read the standard orbital cutoffs published next to an orbital library.

    Upstream libraries ship ``<orbital directory>_<VARIANT>_..._StandardRcut.json``
    files that name the recommended cutoff radius of every element, with an
    ``Others`` fallback.  The index is only read when a variant is requested,
    because the file name identifies the variant it belongs to.
    """
    if not variant:
        return {}
    for directory in (root, root.parent):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            name = path.name.lower()
            if "standardrcut" not in name or variant.lower() not in name:
                continue
            try:
                values = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise InputPreparationError(
                    f"invalid standard cutoff index: {path}"
                ) from error
            if not isinstance(values, Mapping):
                raise InputPreparationError(f"invalid standard cutoff index: {path}")
            index = {}
            for element, value in values.items():
                try:
                    index[str(element)] = float(value)
                except (TypeError, ValueError):
                    continue
            return index
    return {}


def _variant_token(path: Path, root: Path, element: str) -> Optional[str]:
    """Return the SZ/DZP/TZDP-style token of a resource path, if it has one.

    Resource libraries such as SG15 and Dojo store one directory per element
    and variant, named like ``Si_DZP``.
    """
    directories = path.relative_to(root).parts[:-1]
    if not directories:
        return None
    name = Path(directories[0]).name
    for separator in ("_", "-", "."):
        prefix = f"{element}{separator}"
        if name.lower().startswith(prefix.lower()):
            return name[len(prefix) :] or None
    return None


def _matches_variant(path: Path, root: Path, element: str, variant: str) -> bool:
    """Return whether a resource path belongs to the requested variant."""
    token = _variant_token(path, root, element)
    if token is not None:
        return token.lower() == variant.lower()
    directories = path.relative_to(root).parts[:-1]
    return bool(directories) and Path(directories[0]).name.lower() == variant.lower()


def _select_resource(
    element: str,
    resources: Sequence[Path],
    root: Path,
    variant: Optional[str],
    cutoffs: Optional[Mapping[str, float]] = None,
    variant_required: bool = False,
) -> tuple[Path, list[float]]:
    """Pick one resource file for an element, honouring the orbital variant.

    A library without variant directories is unaffected.  A library that only
    provides other variants raises instead of silently using a different basis.
    Within the selected variant the cutoff radius recommended by the library
    index is preferred, falling back to the ``Others`` entry.

    Args:
        element: Element symbol the resources belong to.
        resources: Candidate files of this element, best first.
        root: Resource directory the candidates were collected from.
        variant: Requested variant such as ``DZP`` or ``precision``.
        cutoffs: Recommended cutoff radii published by the library.
        variant_required: Warn when an explicitly requested variant cannot be
            honoured, instead of silently picking the best candidate.

    Returns:
        tuple: The chosen file and, when it had to fall back although the element
        offers several cutoff radii, the radii that were available.
    """
    candidates = list(resources)
    matched = False
    if variant:
        matching = [
            path for path in candidates if _matches_variant(path, root, element, variant)
        ]
        if matching:
            candidates = matching
            matched = True
        else:
            available = sorted(
                {
                    token
                    for path in candidates
                    if (token := _variant_token(path, root, element)) is not None
                }
            )
            if available:
                raise InputPreparationError(
                    f"no {variant} resource for {element} in {root}; available variants: "
                    + ", ".join(available)
                )
    if variant_required and not matched:
        warnings.warn(
            f"the configured orbital library {root} has no {variant} variant; "
            "using its default orbital set",
            stacklevel=4,
        )
    if cutoffs:
        cutoff = cutoffs.get(element, cutoffs.get("Others"))
        if cutoff is not None:
            pattern = re.compile(rf"(?<![0-9]){cutoff:g}au(?![0-9])")
            matching = [path for path in candidates if pattern.search(path.name)]
            if matching:
                return matching[0], []
    return candidates[0], _orbital_radii(candidates)


def _collect_library(
    path: Optional[PathLike],
    resource_type: Optional[str] = None,
    variant: Optional[str] = None,
    elements: Optional[Iterable[str]] = None,
    variant_required: bool = False,
) -> dict[str, Path]:
    """Collect element-to-file mappings from a resource directory.

    Args:
        path: Library file or directory.
        resource_type: Either ``pp`` or ``orb``.
        variant: Orbital variant such as ``DZP``, see :func:`_select_resource`.
        elements: Elements to resolve; all of them when omitted.  Restricting
            the mapping keeps an unrelated element that lacks the requested
            variant, such as La in Dojo-NC-SR, from failing the whole run.
        variant_required: Warn when the requested variant is unavailable.
    """
    if path is None:
        return {}
    root = Path(path).expanduser()
    root = _resolve_library_path(root, resource_type)
    if root.is_file():
        element = _element_from_filename(root.name)
        if element is None:
            raise InputPreparationError(f"cannot infer element from resource file: {root}")
        return {element: root.resolve()}

    wanted = None if elements is None else {str(element) for element in elements}
    mapping: dict[str, Path] = {}
    element_file = root / "element.json"
    if element_file.is_file():
        try:
            configured = json.loads(element_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise InputPreparationError(f"invalid element.json: {element_file}") from error
        for element, filename in configured.items():
            resource = root / str(filename)
            if not resource.is_file():
                raise InputPreparationError(
                    f"element.json maps {element} to a missing file: {resource}"
                )
            mapping[str(element).capitalize()] = resource.resolve()
        missing = sorted(wanted - set(mapping)) if wanted is not None else []
        if missing:
            raise InputPreparationError(
                f"element.json in {root} does not list {', '.join(missing)}; add the "
                "missing entries or remove the index to search the directory instead"
            )
        return mapping

    preferred_suffixes = {
        "pp": {".upf"},
        "orb": {".orb"},
    }.get(resource_type)
    candidates = []
    for resource in root.rglob("*"):
        if not resource.is_file():
            continue
        element = _element_from_filename(resource.name)
        if element is None:
            continue
        priority = 0 if preferred_suffixes and resource.suffix.lower() in preferred_suffixes else 1
        candidates.append((priority, resource.name, element, resource.resolve()))

    by_element: dict[str, list[Path]] = {}
    for _, _, element, resource in sorted(candidates):
        by_element.setdefault(element, []).append(resource)
    cutoffs = _standard_rcut_index(root, variant) if resource_type == "orb" else {}
    ambiguous: list[tuple[str, list[float], Path]] = []
    for element, resources in by_element.items():
        if wanted is not None and element not in wanted:
            continue
        selected, radii = _select_resource(
            element, resources, root, variant, cutoffs, variant_required
        )
        mapping[element] = selected
        # Only orbitals encode a cutoff radius; pseudopotential directories that
        # happen to sit next to them must not report the same ambiguity.
        if resource_type == "orb" and len(radii) > 1:
            ambiguous.append((element, radii, selected))
    if ambiguous:
        warnings.warn(
            f"no standard cutoff index was found for {root} and several orbital "
            f"cutoffs exist for {_describe_ambiguity(ambiguous)}; the first file of "
            "each element is used. Add an "
            "'<orbital directory>_<VARIANT>_..._StandardRcut.json' index mapping "
            "elements to cutoffs, or keep one radius per element, to choose them "
            "explicitly.",
            stacklevel=3,
        )
    return mapping


def _describe_ambiguity(
    ambiguous: Sequence[tuple[str, list[float], Path]],
) -> str:
    """Summarise elements that had several cutoff radii to choose from."""
    described = [
        f"{element} ({', '.join(f'{radius:g}au' for radius in radii)} -> {path.name})"
        for element, radii, path in ambiguous[:3]
    ]
    if len(ambiguous) > 3:
        described.append(f"and {len(ambiguous) - 3} more element(s)")
    return ", ".join(described)


def _recommended_cutoffs(path: Optional[PathLike]) -> dict[str, float]:
    """Read optional recommended plane-wave cutoffs from a resource library."""
    if path is None:
        return {}
    root = Path(path).expanduser()
    if not root.is_dir():
        return {}
    cutoff_file = root / "ecutwfc.json"
    if not cutoff_file.is_file():
        return {}
    try:
        values = json.loads(cutoff_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InputPreparationError(f"invalid ecutwfc.json: {cutoff_file}") from error
    result = {}
    for element, value in values.items():
        try:
            result[str(element).capitalize()] = float(value)
        except (TypeError, ValueError):
            continue
    return result


def _resolve_resource(
    filename: str,
    source_dir: Path,
    library: Mapping[str, Path],
) -> Optional[Path]:
    path = Path(filename).expanduser()
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend((source_dir / path, library.get(path.name, Path())))
        candidates.extend(resource for resource in library.values() if resource.name == path.name)
    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate.resolve()
    return None


def _resource_assignments(
    structure: AbacusSTRU,
    source_dir: Path,
    library: Mapping[str, Path],
    attribute: str,
    required: bool,
    configured_path: Optional[PathLike] = None,
    library_name: Optional[str] = None,
) -> dict[Path, str]:
    """Resolve one STRU resource type and return its source files."""
    assignments: dict[str, tuple[str, Path]] = {}
    missing = []
    for element in _unique(structure.elements):
        atoms = [atom for atom in structure.atoms if atom.element == element]
        filename = next((getattr(atom, attribute) for atom in atoms if getattr(atom, attribute)), None)
        resource = _resolve_resource(filename, source_dir, library) if filename else None
        if resource is None:
            resource = library.get(element)
        if resource is None:
            if required:
                missing.append(element)
            continue
        assignments[element] = (resource.name, resource)

    if missing:
        resource_name = {
            "pp": "pseudopotential",
            "orb": "orbital",
        }[attribute]
        message = f"missing {resource_name} for element(s): {', '.join(missing)}"
        if configured_path is None:
            if library_name is not None:
                message += (
                    f"; configure resources.libraries.{library_name}.{attribute} "
                    "in ~/.abacustools/config.yaml"
                )
        else:
            message += f"; no matching file in {configured_path}"
        raise InputPreparationError(message)

    setter = {"pp": structure.set_pp, "orb": structure.set_orb}[attribute]
    if assignments and (required or len(assignments) == len(_unique(structure.elements))):
        setter({element: filename for element, (filename, _) in assignments.items()})
    return {resource: filename for filename, resource in assignments.values()}


def _install_resources(
    resources: Mapping[Path, str], destination: Path, copy_resources: bool
) -> None:
    """Install resolved resources, replacing an existing file atomically.

    The files are written to a temporary sibling first, so a failed copy or
    link creation leaves the previous resource untouched.
    """
    for source, filename in resources.items():
        target = destination / filename
        if copy_resources:
            atomic_copy(source, target)
        else:
            atomic_symlink(source, target)


_FOLDER_FIELD = re.compile(r"^(?P<name>[xi])(?:\[(?P<index>[^\]]*)\])?$")


def _apply_folder_index(value: Any, index: Optional[str]) -> Any:
    """Apply the ``[...]`` part of a folder field to its value."""
    if index is None:
        return value
    parts = [part.strip() for part in index.split(":")]
    if len(parts) > 3:
        raise InputPreparationError(f"invalid folder syntax index: [{index}]")
    bounds = []
    for part in parts:
        if part == "":
            bounds.append(None)
            continue
        try:
            bounds.append(int(part))
        except ValueError as error:
            raise InputPreparationError(f"invalid folder syntax index: [{index}]") from error
    if len(parts) == 1:
        try:
            return value[bounds[0]]
        except IndexError as error:
            raise InputPreparationError(f"folder syntax index out of range: [{index}]") from error
    return value[slice(*bounds)]


def _render_folder_name(syntax: str, source_name: str, index: int) -> str:
    """Render a folder syntax with the source file name and index.

    Only the ``{x}`` and ``{i}`` fields are evaluated, optionally sliced
    (``{x[:-5]}``) or index-selected (``{x[0]}``) and formatted (``{i:03d}``).
    The syntax is never handed to ``eval``, so it cannot reach any other name.

    Args:
        syntax: Configured folder f-string.
        source_name: Source file name bound to ``x``.
        index: Source index bound to ``i``.

    Returns:
        str: The rendered folder name.
    """
    import string

    rendered = []
    for literal, field, spec, conversion in string.Formatter().parse(syntax):
        rendered.append(literal)
        if field is None:
            continue
        if conversion is not None:
            raise InputPreparationError(
                f"folder syntax does not support conversions: {syntax}"
            )
        match = _FOLDER_FIELD.match(field)
        if match is None:
            raise InputPreparationError(
                "folder syntax only supports the {x} and {i} fields, such as "
                f"{{x[:-5]}} or {{i:03d}}: {syntax}"
            )
        value = _apply_folder_index(
            source_name if match.group("name") == "x" else index, match.group("index")
        )
        try:
            rendered.append(format(value, spec))
        except (TypeError, ValueError) as error:
            raise InputPreparationError(f"invalid folder syntax format: {syntax}") from error
    return "".join(rendered)


def _folder_name(source: Path, index: int, syntax: Optional[str]) -> str:
    if syntax is None:
        return f"{index:06d}"
    value = _render_folder_name(syntax, source.name, index)
    folder = Path(value)
    if (
        not value
        or folder.is_absolute()
        or folder.drive
        or ".." in folder.parts
        or not folder.parts
    ):
        raise InputPreparationError(f"folder syntax escapes output directory: {syntax}")
    return folder.as_posix()


def job_relative_path(value: Any, *, name: str, default: str) -> str:
    """Validate a file name that INPUT says lives inside the job directory.

    ``stru_file`` and ``kpoint_file`` are written as given, so an absolute path
    or a ``..`` component would make the generated job reference or overwrite a
    file outside its own directory.  A nested relative path is allowed.

    Args:
        value: Value read from an INPUT template or set with ``--set``.
        name: INPUT keyword, used in the error message.
        default: File name used when the value is unset or empty.

    Returns:
        The validated path, relative to the job directory.

    Raises:
        InputPreparationError: When the value is absolute or leaves the job
            directory.
    """
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    path = Path(text)
    if path.is_absolute() or path.drive or "\\" in text or ".." in path.parts:
        raise InputPreparationError(
            f"{name} must stay inside the job directory; got {text!r}"
        )
    if not path.parts:
        return default
    return path.as_posix()


def available_job_types() -> tuple[str, ...]:
    templates = CONFIG.get("input_templates", {})
    return tuple(templates)


def available_resource_libraries() -> tuple[str, ...]:
    """Return the configured pseudopotential/orbital library names."""
    libraries = CONFIG.get("resources", {}).get("libraries", {})
    return tuple(sorted(libraries))


def configured_library(name: Optional[str]) -> Mapping[str, Any]:
    """Return one configured resource library and validate its name.

    Args:
        name: Library name from ``resources.libraries``, or ``None``.

    Returns:
        Mapping: The configured ``pp``/``orb`` paths and their options, empty
        for ``None``.

    Raises:
        ValueError: When the name is unknown or the configuration is malformed.
    """
    libraries = CONFIG.get("resources", {}).get("libraries", {})
    if name is None:
        return {}
    if name not in libraries:
        available = ", ".join(sorted(libraries)) or "none"
        raise ValueError(
            f"unsupported resource library: {name}; available libraries: {available}"
        )
    configured = libraries[name]
    if not isinstance(configured, Mapping):
        raise ValueError(f"invalid resource library configuration: resources.libraries.{name}")
    return configured


@dataclass(frozen=True)
class ResolvedResource:
    """One pseudopotential or orbital file resolved from a configured library.

    Attributes:
        element: Element symbol of the resource.
        kind: ``pp`` or ``orb``.
        path: Resolved file.
        library: Configured library the file came from.
        variant: Orbital variant that was honoured, when one applies.
    """

    element: str
    kind: str
    path: Path
    library: Optional[str] = None
    variant: Optional[str] = None

    @property
    def filename(self) -> str:
        """Return the file name written into the STRU."""
        return self.path.name


def resolve_library_resource(
    element: str,
    kind: str,
    *,
    library: Optional[str] = None,
    variant: Optional[str] = None,
    pp_path: Optional[PathLike] = None,
    orb_path: Optional[PathLike] = None,
) -> ResolvedResource:
    """Resolve the pseudopotential or orbital file of one element.

    The library, its orbital variant and the fallback environment variables are
    read exactly as :class:`InputPreparer` reads them, so a structure edited
    with this helper and a job prepared from it agree on the files.

    Args:
        element: Element symbol, such as ``Fe``.
        kind: ``pp`` for a pseudopotential or ``orb`` for a numerical orbital.
        library: Configured library name, the default when omitted.
        variant: Orbital variant such as ``DZP``; ignored for a pseudopotential.
        pp_path: Explicit pseudopotential directory, overriding the library.
        orb_path: Explicit orbital directory, overriding the library.

    Returns:
        ResolvedResource: The file and where it came from.

    Raises:
        ValueError: When the kind or the library name is unknown.
        InputPreparationError: When no path is configured or the library has no
            file for the element.
    """
    kind = str(kind).lower()
    if kind not in ("pp", "orb"):
        raise ValueError(f"unknown resource kind: {kind!r}; use 'pp' or 'orb'")
    symbol = str(element).strip().capitalize()

    name = library or CONFIG.get("resources", {}).get("default")
    configured = configured_library(name)
    override = pp_path if kind == "pp" else orb_path
    legacy = library is None
    legacy_env = (
        os.environ.get("ABACUS_PP_PATH" if kind == "pp" else "ABACUS_ORB_PATH")
        if legacy
        else None
    )
    root = override if override is not None else configured.get(kind) or legacy_env
    if root is None:
        raise InputPreparationError(
            f"no {kind} path is configured for library {name!r}; set "
            f"resources.libraries.{name}.{kind} in ~/.abacustools/config.yaml"
            if name is not None
            else f"no {kind} path is configured; set resources.default and "
            "resources.libraries in ~/.abacustools/config.yaml"
        )

    mapped_variants = configured.get("orb_variants")
    mapped_variants = mapped_variants if isinstance(mapped_variants, Mapping) else {}
    selected_variant = None
    if kind == "orb":
        configured_variant = (
            variant
            if variant is not None
            else configured.get("orb_variant") or CONFIG.get("resources", {}).get("orb_variant")
        )
        if configured_variant is not None:
            selected_variant = str(configured_variant)
            root = mapped_variants.get(selected_variant.lower(), root)

    resources = _collect_library(
        root,
        kind,
        variant=selected_variant,
        elements=[symbol],
        variant_required=variant is not None
        and (selected_variant or "").lower() not in mapped_variants,
    )
    path = resources.get(symbol)
    if path is None:
        raise InputPreparationError(
            f"library {name!r} has no {kind} for {symbol} below {root}; "
            "install the file, pick another library or pass --pp/--orb explicitly"
        )
    return ResolvedResource(
        element=symbol, kind=kind, path=path, library=name, variant=selected_variant
    )


class InputPreparer:
    """Generate complete ABACUS input directories from structure files.

    Resource libraries are selected from ``CONFIG``. The explicit ``pp_path``
    and ``orb_path`` arguments remain available for programmatic compatibility.

    ``abacus_version`` selects the INPUT parameter registry used to validate
    ``set_params`` and to categorize the written ``INPUT``; ``None`` follows
    ``abacus.input_version``.
    """

    def __init__(
        self,
        files: Union[PathLike, Sequence[PathLike]],
        *,
        output_dir: PathLike = ".",
        filetype: Optional[str] = None,
        job_type: str = "scf",
        abacus_version: Optional[str] = None,
        library: Optional[str] = None,
        pp_path: Optional[PathLike] = None,
        orb_path: Optional[PathLike] = None,
        orb_variant: Optional[str] = None,
        input_template: Optional[PathLike] = None,
        kpt: Optional[Sequence[int]] = None,
        kpt_model: Optional[str] = None,
        basis: Optional[str] = None,
        nspin: Optional[int] = None,
        soc: bool = False,
        dftu: bool = False,
        dftu_param: Optional[Mapping[str, Any]] = None,
        init_mag: Optional[Mapping[str, float]] = None,
        afm: bool = False,
        set_params: Optional[Mapping[str, Any]] = None,
        copy_resources: bool = False,
        folder_syntax: Optional[str] = None,
        overwrite: bool = False,
    ) -> None:
        self.files = [files] if isinstance(files, (str, Path)) else list(files)
        self.output_dir = Path(output_dir).expanduser().absolute()
        self.filetype = filetype
        self.job_type = job_type
        self.abacus_version = abacus_version
        self.library = library or CONFIG.get("resources", {}).get("default")
        configured_resources = self._resource_library(self.library)
        legacy_pp = os.environ.get("ABACUS_PP_PATH") if library is None else None
        legacy_orb = os.environ.get("ABACUS_ORB_PATH") if library is None else None
        self.pp_path = (
            pp_path
            if pp_path is not None
            else configured_resources.get("pp") or legacy_pp
        )
        self.orb_path = (
            orb_path
            if orb_path is not None
            else configured_resources.get("orb") or legacy_orb
        )
        configured_variant = (
            configured_resources.get("orb_variant")
            or CONFIG.get("resources", {}).get("orb_variant")
        )
        self.orb_variant = (
            orb_variant if orb_variant is not None else configured_variant
        )
        self.orb_variant_explicit = orb_variant is not None
        if self.orb_variant is not None:
            self.orb_variant = str(self.orb_variant)
        configured_variants = configured_resources.get("orb_variants") or {}
        self.orb_variants = (
            {str(name).lower(): path for name, path in configured_variants.items()}
            if isinstance(configured_variants, Mapping)
            else {}
        )
        self.input_template = input_template
        self.kpt = list(kpt) if kpt is not None else None
        self.kpt_model = kpt_model or "gamma"
        self.kpt_model_explicit = kpt_model is not None
        self.basis = basis.lower() if basis else None
        self.nspin = 1 if nspin is None else nspin
        self.nspin_explicit = nspin is not None
        self.soc = soc
        self.dftu = dftu
        self.dftu_param = dict(dftu_param) if dftu_param is not None else None
        self.init_mag = dict(init_mag) if init_mag is not None else None
        self.afm = afm
        self.set_params = (
            {str(key).lower(): value for key, value in set_params.items()}
            if set_params is not None
            else {}
        )
        self.copy_resources = copy_resources
        self.folder_syntax = folder_syntax
        self.overwrite = overwrite
        self._validate_options()

    @staticmethod
    def _resource_library(name: Optional[str]) -> Mapping[str, Any]:
        """Return one configured resource library and validate its name."""
        return configured_library(name)

    def _validate_options(self) -> None:
        if self.job_type not in available_job_types():
            raise ValueError(
                f"unsupported job type: {self.job_type}; "
                f"supported types are {list(available_job_types())}"
            )
        configured_bases = CONFIG.get("basis_settings", {})
        if self.basis is not None and self.basis not in configured_bases:
            raise ValueError(f"unsupported basis: {self.basis}")
        requested_basis = self.set_params.get("basis_type")
        if requested_basis is not None:
            requested_basis = str(requested_basis).lower()
            if requested_basis not in configured_bases:
                raise ValueError(
                    f"unsupported basis_type: {requested_basis}; configured bases are "
                    f"{', '.join(sorted(configured_bases)) or 'none'}"
                )
            if self.basis is not None and requested_basis != self.basis:
                raise ValueError(
                    f"--basis {self.basis} conflicts with --set basis_type "
                    f"{requested_basis}; use a single basis"
                )
        known_keywords = KnownInputKeywords(self.abacus_version)
        if known_keywords:
            unknown = sorted(set(self.set_params) - known_keywords)
            if unknown:
                raise ValueError(
                    "unknown INPUT parameter(s) for --set: "
                    + ", ".join(
                        name + _keyword_hint(name, known_keywords) for name in unknown
                    )
                    + "; a parameter of a newer ABACUS can be passed through an "
                    "INPUT template (--input) instead"
                )
        for key, value in (self.dftu_param or {}).items():
            _dftu_orbital_and_u(value, str(key), str(key))
        if self.nspin not in (1, 2, 4):
            raise ValueError("nspin must be 1, 2, or 4")
        if self.soc:
            if self.nspin_explicit and self.nspin != 4:
                raise ValueError(
                    "--soc implies nspin 4; remove --nspin or set it to 4"
                )
            self.nspin = 4
        if (self.init_mag or self.afm) and self.nspin == 1:
            raise ValueError(
                "initial magnetic moments need a spin-polarized run; "
                "pass --nspin 2 or --nspin 4"
            )
        if self.kpt_model_explicit and self.kpt is None:
            warnings.warn(
                "--kpt-model has no effect without --kpt; the k mesh comes from "
                "kspacing/gamma_only in INPUT or from a KPT file",
                stacklevel=2,
            )
        self._validate_solver_basis()
        self.kpt_model = NormalizeKptModel(self.kpt_model)
        if self.kpt is not None:
            self.kpt = _normalize_kpt(self.kpt, self.kpt_model)
            # Validate before any directory is created.
            FormatKpt(self.kpt, self.kpt_model)

    @staticmethod
    def _allowed_solvers(basis: str) -> tuple[str, ...]:
        """Return the ``ks_solver`` values ABACUS accepts for a basis."""
        if str(basis).startswith("lcao"):
            # cg_in_lcao is LTS-only and under testing, so it is not accepted.
            return (
                "genelpa",
                "elpa",
                "lapack",
                "scalapack_gvx",
                "cusolver",
                "cusolvermp",
                "pexsi",
            )
        return ("cg", "dav", "bpcg", "dav_subspace")

    def _validate_solver_basis(self) -> None:
        """Cross-check a requested diagonalizer against the basis.

        Only the values the tool can inject are checked: ``--set ks_solver``
        and the configured ``basis_settings`` default. An INPUT template keeps
        arbitrary keywords and stays an escape hatch, so its ``ks_solver`` is
        not validated here.
        """
        template_basis = None
        if self.input_template is not None:
            template_path = Path(self.input_template).expanduser()
            if template_path.is_file():
                template_basis = ReadInput(template_path).get("basis_type")
        basis = (
            self.basis
            or self.set_params.get("basis_type")
            or template_basis
            or CONFIG.get("abacus", {}).get("default_basis", "lcao")
        )
        basis = str(basis).lower()
        allowed = self._allowed_solvers(basis)
        configured = CONFIG.get("basis_settings", {}).get(basis, {})
        configured_solver = configured.get("ks_solver") if isinstance(configured, Mapping) else None
        for solver in (self.set_params.get("ks_solver"), configured_solver):
            if solver is None:
                continue
            if str(solver).lower() not in allowed:
                raise ValueError(
                    f"ks_solver {solver} is not available for basis_type {basis}; "
                    f"use one of {', '.join(allowed)}"
                )

    def _sources(self) -> list[Path]:
        sources = []
        for pattern in self.files:
            matches = sorted(Path(match) for match in glob(str(Path(pattern).expanduser())))
            if not matches and Path(pattern).is_file():
                matches = [Path(pattern)]
            if not matches:
                raise InputPreparationError(f"structure file does not exist: {pattern}")
            sources.extend(match.resolve() for match in matches if match.is_file())
        if not sources:
            raise InputPreparationError("no structure files were found")
        unique: list[Path] = []
        for source in sources:
            if source not in unique:
                unique.append(source)
        return unique

    def _base_inputs(self) -> dict[str, Any]:
        inputs = deepcopy(CONFIG["input_templates"][self.job_type])
        self.kspacing_explicit = "kspacing" in self.set_params
        explicit_basis = self.basis
        if self.input_template is not None:
            template_path = Path(self.input_template).expanduser()
            if not template_path.is_file():
                raise InputPreparationError(f"INPUT template does not exist: {template_path}")
            template = ReadInput(template_path)
            template.pop("calculation", None)
            inputs.update(template)
            if "kspacing" in template:
                self.kspacing_explicit = True
        if explicit_basis is not None:
            template_basis = inputs.get("basis_type")
            if template_basis is not None and str(template_basis).lower() != explicit_basis:
                raise InputPreparationError(
                    f"INPUT template requests basis_type {template_basis} but "
                    f"--basis {explicit_basis} was given; use a single basis"
                )
            inputs["basis_type"] = explicit_basis

        basis = explicit_basis or str(
            inputs.get("basis_type", CONFIG["abacus"].get("default_basis", "lcao"))
        ).lower()

        inputs.update(self.set_params)
        # The job type always wins over a template or --set calculation value.
        inputs["calculation"] = self.job_type
        basis = str(inputs.get("basis_type", basis)).lower()
        settings = CONFIG.get("basis_settings", {})
        if basis not in settings:
            raise InputPreparationError(
                f"unsupported basis_type: {basis}; configured bases are "
                f"{', '.join(sorted(settings)) or 'none'}"
            )
        for key, value in settings[basis].items():
            inputs.setdefault(key, deepcopy(value))
        inputs["basis_type"] = basis
        if self.nspin == 2:
            inputs.update({"nspin": 2, "mixing_beta": 0.4, "symmetry": 0})
            if basis.startswith("lcao"):
                inputs["out_mul"] = 1
        elif self.nspin == 4:
            inputs.update({"nspin": 4, "noncolin": 1, "mixing_beta": 0.4, "symmetry": -1})
            if self.soc:
                inputs["lspinorb"] = 1
            if basis.startswith("lcao"):
                inputs["out_mul"] = 1
        if basis.startswith("pw"):
            for key in ("out_mul", "onsite_radius"):
                if key in inputs:
                    warnings.warn(
                        f"{key} needs numerical atomic orbitals and is ignored "
                        "for the plane-wave basis; remove it or use the LCAO "
                        "basis.",
                        stacklevel=3,
                    )
                    inputs.pop(key)
        return inputs

    def _dftu_inputs(self, inputs: dict[str, Any], structure: AbacusSTRU) -> None:
        if not self.dftu:
            return
        # ABACUS reads orbital_corr and hubbard_u per ATOMIC_SPECIES block, so
        # follow the atom-type runs the STRU writer emits rather than the
        # elements: a structure may hold several species of the same element.
        label_elements: dict[str, Optional[str]] = {}
        for atom in structure.atoms:
            label_elements.setdefault(atom.label, atom.element)
        corrections = []
        values = []
        for atom_type in AbacusATOM.find_uniq_atomtypes(structure.atoms):
            label = str(atom_type.label)
            element = str(label_elements.get(label) or label)
            configured = None
            if self.dftu_param:
                configured = self.dftu_param.get(label)
                if configured is None:
                    configured = self.dftu_param.get(element)
            if configured is None:
                if self.dftu_param is None and element in _MAGNETIC_D_ELEMENTS:
                    corrections.append(2)
                    values.append(4.0)
                elif self.dftu_param is None and element in _MAGNETIC_F_ELEMENTS:
                    corrections.append(3)
                    values.append(6.0)
                else:
                    corrections.append(-1)
                    values.append(0.0)
                continue
            orbital, u_value = _dftu_orbital_and_u(configured, label, element)
            corrections.append(orbital)
            values.append(u_value)
        inputs.update({"dft_plus_u": 1, "orbital_corr": corrections, "hubbard_u": values})
        if any(orbital >= 0 for orbital in corrections):
            if inputs.get("basis_type", "pw").startswith("pw"):
                inputs["uramping"] = max(values)
            else:
                inputs["mixing_dmr"] = 1
        inputs["mixing_restart"] = 0.001

    def _set_initial_magnets(self, structure: AbacusSTRU) -> None:
        if not self.init_mag and not self.afm:
            return
        values = []
        configured = self.init_mag or {}
        magnetic_indices: dict[str, list[int]] = {}
        for index, atom in enumerate(structure.atoms):
            value = float(configured.get(atom.element, 0.0))
            if atom.element in configured:
                magnetic_indices.setdefault(atom.element, []).append(index)
            values.append(value)
        if self.afm and not self.init_mag:
            for index, atom in enumerate(structure.atoms):
                if atom.element in _MAGNETIC_D_ELEMENTS or atom.element in _MAGNETIC_F_ELEMENTS:
                    values[index] = 3.0
                    magnetic_indices.setdefault(atom.element, []).append(index)
        if self.afm:
            for indices in magnetic_indices.values():
                for index in indices[::2]:
                    values[index] = -values[index]
        if self.nspin == 4:
            structure.atom_mags = [(0.0, 0.0, value) for value in values]
        else:
            structure.atom_mags = values

    def _prepare_structure(
        self, source: Path, structure: AbacusSTRU, basis: str
    ) -> tuple[dict[Path, str], dict[Path, str]]:
        """Resolve the resources of one structure.

        Returns:
            tuple: All resources to install, followed by the pseudopotentials,
            which are the only ones that carry spin-orbit metadata.
        """
        source_dir = source.parent
        elements = _unique(structure.elements)
        paw_files = sorted({paw for paw in structure.paws if paw})
        if paw_files:
            raise InputPreparationError(
                "PAW files are not supported when preparing input directories; "
                f"{source.name} references {', '.join(paw_files)}. Remove the "
                "PAW_FILES block or prepare the job manually."
            )
        pp_resources = _resource_assignments(
            structure,
            source_dir,
            _collect_library(self.pp_path, "pp", elements=elements),
            "pp",
            required=True,
            configured_path=self.pp_path,
            library_name=self.library,
        )
        if basis.startswith("lcao"):
            orbital_library = self._orbital_library()
            orb_resources = _resource_assignments(
                structure,
                source_dir,
                _collect_library(
                    orbital_library,
                    "orb",
                    variant=self.orb_variant,
                    elements=elements,
                    variant_required=self.orb_variant_explicit
                    and not self._variant_is_mapped(),
                ),
                "orb",
                required=True,
                configured_path=orbital_library,
                library_name=self.library,
            )
        else:
            # A plane-wave job neither ships nor references numerical orbitals.
            structure.set_orb({element: None for element in elements})
            orb_resources = {}
        resources = {}
        resources.update(pp_resources)
        resources.update(orb_resources)
        return resources, pp_resources

    def _orbital_library(self) -> Optional[PathLike]:
        """Return the orbital directory holding the requested variant.

        SG15 and Dojo express variants as subdirectories of one directory,
        while APNS ships a separate directory per variant (efficiency,
        precision).  ``orb_variants`` maps the latter, so the same ``--variant``
        and ``orb_variant`` settings select either kind.
        """
        if self._variant_is_mapped():
            return self.orb_variants[(self.orb_variant or "").lower()]
        return self.orb_path

    def _variant_is_mapped(self) -> bool:
        """Return whether ``orb_variants`` maps the selected variant."""
        variant = (self.orb_variant or "").lower()
        return bool(variant) and variant in self.orb_variants

    def _destination(
        self, source: Path, index: int, reserved: Optional[set[Path]] = None
    ) -> Path:
        """Return the job directory, without touching an existing one.

        The destination may not be the output directory itself or leave it,
        which rejects a folder syntax such as ``.`` or ``../x``.  An existing
        job is only replaced later, after the new directory has been written
        completely, so a failure never removes the old job.
        """
        name = _folder_name(source, index, self.folder_syntax)
        root = self.output_dir.resolve()
        base = self.output_dir / name
        resolved = base.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise InputPreparationError(
                f"folder syntax escapes output directory: {self.folder_syntax or name!r}"
            )
        candidate = base
        if not self.overwrite:
            suffix = 1
            while (
                candidate.exists()
                or candidate.is_symlink()
                or (reserved is not None and candidate.resolve() in reserved)
            ):
                candidate = Path(f"{base}.{suffix}")
                suffix += 1
        if reserved is not None:
            reserved.add(candidate.resolve())
        return candidate

    @staticmethod
    def _source_kpt_path(inputs: Mapping[str, Any], source: Path) -> Optional[Path]:
        """Return the KPT file next to the source structure, if one exists."""
        filename = job_relative_path(
            inputs.get("kpoint_file"), name="kpoint_file", default="KPT"
        )
        path = source.parent / filename
        return path if path.is_file() else None

    def _reconcile_ksampling(self, inputs: dict[str, Any], source: Path) -> None:
        """Make INPUT's k sampling agree with the KPT that will be written.

        An explicit ``--kpt`` wins over the template's ``kspacing``, and a KPT
        file next to the structure wins over the default kspacing but not over
        one the user set explicitly.
        """
        if IsEnabled(inputs.get("gamma_only")):
            inputs.pop("kspacing", None)
            return
        if self.kpt is not None:
            inputs.pop("kspacing", None)
            return
        if not IsEnabled(inputs.get("kspacing")):
            return
        if not getattr(self, "kspacing_explicit", False):
            if self._source_kpt_path(inputs, source) is not None:
                inputs.pop("kspacing", None)

    @staticmethod
    def _warn_about_vacuum(source: Path, structure: AbacusSTRU) -> None:
        """Warn when the structure carries a vacuum layer.

        A vacuum direction should not carry the same k spacing as the periodic
        directions; with ``kspacing`` the three-value form lets the vacuum
        direction be set to a large value.
        """
        try:
            report = classify_dimensionality(structure, min_vacuum=5.0)
        except (TypeError, ValueError):
            return
        if report.get("dimensionality") == "bulk":
            return
        directions = ", ".join(report.get("vacuum_directions", [])) or "an axis"
        warnings.warn(
            f"{source.name} has a vacuum layer along {directions} and looks like "
            f"a {report.get('label', 'low-dimensional system')}; the k-point "
            "sampling should be coarse along the vacuum. With kspacing, give the "
            "vacuum direction a large value, for example 'kspacing 0.14 0.14 1.0', "
            "or pass a KPT file.",
            stacklevel=3,
        )

    def _write_kpt(self, inputs: Mapping[str, Any], source: Path, destination: Path) -> None:
        filename = job_relative_path(
            inputs.get("kpoint_file"), name="kpoint_file", default="KPT"
        )
        target = destination / filename
        if self.kpt is not None:
            WriteKpt(self.kpt, target, model=self.kpt_model)
            return
        if IsEnabled(inputs.get("gamma_only")) or IsEnabled(inputs.get("kspacing")):
            return
        source_kpt = self._source_kpt_path(inputs, source)
        if source_kpt is not None:
            if self.copy_resources:
                atomic_copy(source_kpt, target)
            else:
                atomic_symlink(source_kpt.resolve(), target)
            return
        warnings.warn(
            f"no KPT file found for {source.name}; writing a 1x1x1 Gamma mesh. "
            "Pass --kpt, or set kspacing/gamma_only in INPUT, to choose the mesh.",
            stacklevel=2,
        )
        WriteKpt([1, 1, 1, 0, 0, 0], target, model="gamma")

    def _apply_orbital_cutoff(
        self, inputs: dict[str, Any], resources: Mapping[Path, str]
    ) -> None:
        """Set the LCAO cutoff energy from the selected numerical orbitals.

        ABACUS needs ``ecutwfc`` to cover the cutoff the orbitals were generated
        with, which their file names encode.  An explicitly requested value is
        kept, but a value below the orbital cutoff is reported.
        """
        cutoffs = [
            cutoff
            for path in resources
            if path.suffix.lower() == ".orb"
            if (cutoff := _orbital_cutoff(path.name)) is not None
        ]
        if not cutoffs:
            return
        required = max(cutoffs)
        current = inputs.get("ecutwfc")
        if current is None:
            inputs["ecutwfc"] = required
            return
        try:
            current_value = float(current)
        except (TypeError, ValueError):
            return
        if current_value < required:
            warnings.warn(
                f"ecutwfc {current_value:g} Ry is below the {required:g} Ry cutoff of the "
                "selected numerical orbitals; ABACUS needs at least the orbital cutoff",
                stacklevel=3,
            )

    def _check_spin_orbit_pseudopotentials(
        self, pseudopotentials: Mapping[Path, str]
    ) -> None:
        """Warn when a spinor calculation uses pseudopotentials without SO data.

        ``nspin=4`` needs a fully relativistic pseudopotential, but the job is
        still prepared: the warning names the files that do not declare it.
        """
        unsupported = []
        for path in pseudopotentials:
            support = _spin_orbit_support(path)
            if support is True:
                continue
            unsupported.append(path.name if support is False else f"{path.name} (unreadable)")
        if unsupported:
            warnings.warn(
                "nspin=4 requires pseudopotentials that explicitly support fully "
                "relativistic (spinor) calculations; these do not declare it: "
                + ", ".join(sorted(unsupported))
                + ". The job was still prepared.",
                stacklevel=3,
            )

    def run(self) -> list[PreparedJob]:
        """Prepare every source, touching existing jobs only after success.

        Each job is assembled in a hidden staging directory next to its
        destination.  Only when every file of every job has been written is a
        destination replaced, and a failure during that promotion restores the
        jobs that were already installed.  A failure therefore never leaves a
        half-written job in place of an existing one.
        """
        inputs_template = self._base_inputs()
        # Validate the names before creating the output directory, so an INPUT
        # template that points outside a job fails without touching anything.
        job_relative_path(
            inputs_template.get("stru_file"), name="stru_file", default="STRU"
        )
        job_relative_path(
            inputs_template.get("kpoint_file"), name="kpoint_file", default="KPT"
        )
        sources = self._sources()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        pp_cutoffs = _recommended_cutoffs(self.pp_path)
        reserved: set[Path] = set()
        # (staging directory, final directory, source)
        staged: list[tuple[Path, Path, Path]] = []
        try:
            for index, source in enumerate(sources):
                structure = AbacusSTRU.read(source, fmt=self.filetype)
                if structure is None:
                    raise InputPreparationError(f"failed to read structure: {source}")
                inputs = deepcopy(inputs_template)
                basis = str(inputs.get("basis_type", "pw")).lower()
                resources, pseudopotentials = self._prepare_structure(
                    source, structure, basis
                )
                self._set_initial_magnets(structure)
                self._dftu_inputs(inputs, structure)
                if basis.startswith("lcao"):
                    self._apply_orbital_cutoff(inputs, resources)
                elif "ecutwfc" not in inputs:
                    recommendations = [pp_cutoffs[element] for element in _unique(structure.elements) if element in pp_cutoffs]
                    if recommendations:
                        inputs["ecutwfc"] = max(recommendations)
                if self.nspin == 4:
                    self._check_spin_orbit_pseudopotentials(pseudopotentials)
                self._reconcile_ksampling(inputs, source)
                self._warn_about_vacuum(source, structure)

                stru_filename = job_relative_path(
                    inputs.get("stru_file"), name="stru_file", default="STRU"
                )
                job_relative_path(
                    inputs.get("kpoint_file"), name="kpoint_file", default="KPT"
                )
                destination = self._destination(source, index, reserved)
                staging = staging_directory(destination)
                staged.append((staging, destination, source))
                WriteInput(
                    inputs,
                    staging / "INPUT",
                    version=self.abacus_version,
                )
                if not structure.write(staging / stru_filename, fmt="stru"):
                    raise InputPreparationError(
                        f"failed to write structure: {staging / stru_filename}"
                    )
                _install_resources(resources, staging, self.copy_resources)
                self._write_kpt(inputs, source, staging)

            backup_root = backup_directory(self.output_dir)
            installed: list[tuple[Path, Optional[Path]]] = []
            try:
                for staging, destination, _ in staged:
                    backup = install_directory(
                        staging,
                        destination,
                        backup_dir=backup_root,
                        overwrite=self.overwrite,
                    )
                    installed.append((destination, backup))
            except BaseException:
                for destination, backup in reversed(installed):
                    restore_directory(destination, backup)
                raise
            else:
                remove_directory(backup_root)
            finally:
                # Keep a non-empty backup directory if restoring failed, so a
                # displaced job can still be recovered by hand.
                if backup_root.is_dir() and not any(backup_root.iterdir()):
                    remove_directory(backup_root)
        finally:
            for staging, _, _ in staged:
                remove_directory(staging)

        return [
            PreparedJob(path=destination, source=source)
            for _, destination, source in staged
        ]
