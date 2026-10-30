"""Tests for the version-selected INPUT parameter registries."""

from __future__ import annotations

import warnings

import pytest

from abacustools.io.input_registry import (
    AUTO_REGISTRY_KEY,
    DEVELOP_REGISTRY_KEY,
    LTS_REGISTRY_KEY,
    clear_input_registry_cache,
    default_input_version,
    load_input_registry,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    """Drop cached registries so configuration changes are visible."""
    clear_input_registry_cache()
    yield
    clear_input_registry_cache()


def test_lts_registry_keeps_the_lts_keywords() -> None:
    registry = load_input_registry("3.10.1LTS")

    assert registry.key == LTS_REGISTRY_KEY
    assert "out_dm" in registry.known_keywords()
    assert "out_dm1" in registry.known_keywords()
    assert "cell_replica" not in registry.known_keywords()
    assert registry.category_of("out_dm") == (
        "Variables related to output information"
    )


def test_develop_registry_contains_the_develop_keywords() -> None:
    registry = load_input_registry("develop")

    assert registry.key == DEVELOP_REGISTRY_KEY
    assert "cell_replica" in registry.known_keywords()
    assert "out_dmk" in registry.known_keywords()
    assert "out_dmr" in registry.known_keywords()
    assert "bse_tda" in registry.known_keywords()
    assert "out_dm" not in registry.known_keywords()
    assert registry.category_of("cell_replica") == "System variables"
    assert registry.category_of("bse_tda") == "Bethe-Salpeter Equation"


@pytest.mark.parametrize(
    "name",
    ["develop", "dev", "3.11", "3.12", "beta", "v3.11"],
)
def test_develop_aliases_resolve_to_the_develop_registry(name: str) -> None:
    assert load_input_registry(name).key == DEVELOP_REGISTRY_KEY


@pytest.mark.parametrize(
    "name",
    ["3.10.1LTS", "LTS3.10.1", "3.10.1", "3.10", "lts", "3.9.2"],
)
def test_lts_aliases_resolve_to_the_lts_registry(name: str) -> None:
    assert load_input_registry(name).key == LTS_REGISTRY_KEY


def test_auto_registry_is_the_union_with_lts_precedence() -> None:
    lts = load_input_registry("3.10.1LTS")
    develop = load_input_registry("develop")
    merged = load_input_registry(AUTO_REGISTRY_KEY)

    assert merged.known_keywords() == lts.known_keywords() | develop.known_keywords()
    # A keyword present in both branches keeps the LTS category so an INPUT
    # written with the default setting stays ordered as before.
    for keyword in lts.known_keywords() & develop.known_keywords():
        assert merged.category_of(keyword) == lts.category_of(keyword)
    assert merged.categories[: len(lts.categories)] == lts.categories


def test_none_follows_the_configured_default() -> None:
    assert load_input_registry(None) == load_input_registry(default_input_version())


def test_unknown_version_warns_and_falls_back_to_the_union() -> None:
    with pytest.warns(UserWarning, match="unknown ABACUS version"):
        registry = load_input_registry("9.99")

    assert registry == load_input_registry(AUTO_REGISTRY_KEY)


def test_no_warning_for_auto() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_input_registry(AUTO_REGISTRY_KEY).key == AUTO_REGISTRY_KEY
