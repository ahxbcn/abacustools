"""Version-selected ABACUS INPUT parameter registries.

ABACUS branches do not share one INPUT keyword list: the LTS 3.10.1 release
and the develop branch add, remove and rename parameters.  The packaged
``input-params-<version>.json`` files describe one branch each, and this module
selects the registry used by :func:`abacustools.io.abacus.WriteInput` and
:func:`abacustools.io.abacus.KnownInputKeywords`.

The registry key is resolved from an explicit name, the ``abacus.input_version``
configuration entry, or the ``auto`` mode, which merges all packaged branches.
An unknown explicit name also falls back to the merged registry so a user
configuration written for a newer branch keeps working.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any, Optional

from abacustools.core.config import CONFIG

LTS_REGISTRY_KEY = "3.10.1LTS"
DEVELOP_REGISTRY_KEY = "develop"
AUTO_REGISTRY_KEY = "auto"

_REGISTRY_FILES = {
    LTS_REGISTRY_KEY: "input-params-lts-3.10.1.json",
    DEVELOP_REGISTRY_KEY: "input-params-develop.json",
}

# Aliases mirror the built-in version profiles in ``data/versions.py``.  The
# duplicated table keeps the IO layer independent from the output readers; a
# test pins both spellings to the configured profiles.
_LTS_ALIASES = frozenset(
    {"3.10.1lts", "lts3.10.1", "3.10.1", "3.10", "lts"}
)
_DEVELOP_ALIASES = frozenset({"develop", "dev", "3.11", "3.12", "beta"})
_LTS_PREFIXES = ("3.8", "3.9", "3.10")
_DEVELOP_PREFIXES = ("3.11", "3.12", "4.", "5.")
_AUTO_NAMES = frozenset({"", AUTO_REGISTRY_KEY})


@dataclass(frozen=True)
class InputParameter:
    """Metadata of one INPUT keyword in a specific ABACUS branch.

    Attributes:
        name: Canonical lowercase keyword.
        category: Documentation category used to group the keyword on write.
        type: Type label of the ABACUS parameter documentation.
        description: Parameter description.
        options: Allowed values, when the branch publishes them.
        default: Default value, as text.
        unit: Unit of the parameter, when documented.
        availability: Availability expression, when documented.
    """

    name: str
    category: str
    type: str = ""
    description: str = ""
    options: tuple[str, ...] = ()
    default: str = ""
    unit: str = ""
    availability: str = ""


@dataclass(frozen=True)
class InputRegistry:
    """Parameter metadata and category order of one ABACUS branch."""

    key: str
    categories: tuple[str, ...]
    parameters: Mapping[str, InputParameter]

    def known_keywords(self) -> frozenset[str]:
        """Return every canonical keyword of this branch."""
        return frozenset(self.parameters)

    def category_of(self, keyword: str) -> Optional[str]:
        """Return the category of a keyword, or ``None`` when it is unknown."""
        parameter = self.parameters.get(str(keyword).strip().lower())
        return None if parameter is None else parameter.category

    def keywords_in(self, category: str) -> tuple[str, ...]:
        """Return the keywords of one category in registry order."""
        return tuple(
            name
            for name, parameter in self.parameters.items()
            if parameter.category == category
        )


def _normalize_version(value: Any) -> str:
    """Normalize a version name or alias for registry lookups."""
    return str(value).strip().lower().replace(" ", "").lstrip("v")


def _registry_key(name: str) -> Optional[str]:
    """Return the built-in registry key of a normalized version name."""
    if name in _LTS_ALIASES:
        return LTS_REGISTRY_KEY
    if name in _DEVELOP_ALIASES:
        return DEVELOP_REGISTRY_KEY
    if any(name.startswith(prefix) for prefix in _LTS_PREFIXES):
        return LTS_REGISTRY_KEY
    if any(name.startswith(prefix) for prefix in _DEVELOP_PREFIXES):
        return DEVELOP_REGISTRY_KEY
    return None


def default_input_version() -> str:
    """Return the configured default version used for INPUT handling."""
    section = CONFIG.get("abacus", {}) if isinstance(CONFIG, Mapping) else {}
    value = section.get("input_version", AUTO_REGISTRY_KEY) if isinstance(section, Mapping) else None
    return AUTO_REGISTRY_KEY if value is None else str(value)


def _read_entries(path: Any) -> list[Mapping[str, Any]]:
    """Read the JSON parameter list of one registry file."""
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError) as error:
        raise FileNotFoundError(f"cannot read INPUT parameter registry {path}: {error}") from error
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid INPUT parameter registry {path}: {error}") from error
    if isinstance(parsed, Mapping):
        parsed = parsed.get("parameters", [])
    if not isinstance(parsed, list):
        raise ValueError(f"INPUT parameter registry {path} must contain a JSON list")
    entries = []
    for item in parsed:
        if not isinstance(item, Mapping):
            raise ValueError(f"INPUT parameter registry {path} holds a non-object entry")
        entries.append(item)
    return entries


@lru_cache(maxsize=None)
def _load_registry(key: str) -> InputRegistry:
    """Load and cache one packaged registry."""
    path = files("abacustools.io").joinpath(_REGISTRY_FILES[key])
    categories: list[str] = []
    parameters: dict[str, InputParameter] = {}
    for item in _read_entries(path):
        names = [
            name.strip().lower()
            for name in str(item.get("name", "")).split(",")
            if name.strip()
        ]
        if not names:
            continue
        category = str(item.get("category") or "Other")
        options = item.get("options") or item.get("allowed_values") or ()
        if isinstance(options, str):
            options = (options,)
        default = item.get("default", item.get("default_value", ""))
        parameter = InputParameter(
            name=names[0],
            category=category,
            type=str(item.get("type") or ""),
            description=str(item.get("description") or ""),
            options=tuple(str(value) for value in options),
            default="" if default is None else str(default),
            unit=str(item.get("unit") or ""),
            availability=str(item.get("availability") or ""),
        )
        for name in names:
            parameters[name] = InputParameter(
                name=name,
                category=parameter.category,
                type=parameter.type,
                description=parameter.description,
                options=parameter.options,
                default=parameter.default,
                unit=parameter.unit,
                availability=parameter.availability,
            )
        if category not in categories:
            categories.append(category)
    return InputRegistry(
        key=key,
        categories=tuple(categories),
        parameters=parameters,
    )


@lru_cache(maxsize=None)
def _merged_registry() -> InputRegistry:
    """Return the union of every packaged registry."""
    registries = [
        _load_registry(LTS_REGISTRY_KEY),
        _load_registry(DEVELOP_REGISTRY_KEY),
    ]
    categories: list[str] = []
    parameters: dict[str, InputParameter] = {}
    for registry in registries:
        for category in registry.categories:
            if category not in categories:
                categories.append(category)
        for name, parameter in registry.parameters.items():
            parameters.setdefault(name, parameter)
    return InputRegistry(
        key=AUTO_REGISTRY_KEY,
        categories=tuple(categories),
        parameters=parameters,
    )


@lru_cache(maxsize=None)
def load_input_registry(version: Optional[str] = None) -> InputRegistry:
    """Return the INPUT parameter registry of an ABACUS version.

    Args:
        version: Version name, alias, or ``None`` for ``abacus.input_version``.
            ``auto`` merges the packaged registries, and an unknown explicit
            name falls back to the merged registry with a warning.

    Returns:
        InputRegistry: The selected registry.

    Raises:
        FileNotFoundError: When a packaged registry file is missing.
        ValueError: When a packaged registry file is malformed.
    """
    requested = default_input_version() if version is None else version
    name = _normalize_version(requested)
    key = _registry_key(name)
    if key is None:
        if name in _AUTO_NAMES:
            return _merged_registry()
        warnings.warn(
            f"unknown ABACUS version {requested!r} for INPUT parameters; "
            "using the merged registry",
            stacklevel=2,
        )
        return _merged_registry()
    return _load_registry(key)


def clear_input_registry_cache() -> None:
    """Clear the registry cache, for tests that change the configuration."""
    load_input_registry.cache_clear()
    _load_registry.cache_clear()
    _merged_registry.cache_clear()


__all__ = [
    "AUTO_REGISTRY_KEY",
    "DEVELOP_REGISTRY_KEY",
    "LTS_REGISTRY_KEY",
    "InputParameter",
    "InputRegistry",
    "clear_input_registry_cache",
    "default_input_version",
    "load_input_registry",
]
