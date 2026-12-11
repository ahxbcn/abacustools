"""Tests for INPUT writing against version-selected keyword registries."""

from __future__ import annotations

from pathlib import Path

import pytest

from abacustools.io.abacus import KnownInputKeywords, ReadInput, WriteInput
from abacustools.io.input_registry import clear_input_registry_cache


@pytest.fixture(autouse=True)
def _clear_cache():
    """Drop cached registries between tests."""
    clear_input_registry_cache()
    yield
    clear_input_registry_cache()


def test_write_input_uses_the_develop_categories(tmp_path: Path) -> None:
    path = tmp_path / "INPUT"
    WriteInput(
        {
            "calculation": "scf",
            "suffix": "develop",
            "cell_replica": "2 2 2",
            "bse_tda": True,
        },
        path,
        version="develop",
    )

    text = path.read_text(encoding="utf-8")
    assert text.startswith("INPUT_PARAMETERS\n")
    assert "# System variables\n" in text
    assert "cell_replica        2 2 2\n" in text
    assert "# Bethe-Salpeter Equation\n" in text
    assert "bse_tda" in text
    assert "# Other Parameters\n" not in text


def test_write_input_keeps_the_lts_layout(tmp_path: Path) -> None:
    path = tmp_path / "INPUT"
    WriteInput(
        {"calculation": "scf", "suffix": "lts", "out_dm": True},
        path,
        version="3.10.1LTS",
    )

    text = path.read_text(encoding="utf-8")
    assert "# Variables related to output information\n" in text
    assert "out_dm" in text
    assert "cell_replica" not in text


def test_write_input_auto_categorizes_both_branches(tmp_path: Path) -> None:
    path = tmp_path / "INPUT"
    WriteInput(
        {
            "calculation": "scf",
            "out_dm": True,
            "cell_replica": "1 1 1",
            "bse_tda": True,
        },
        path,
        version="auto",
    )

    text = path.read_text(encoding="utf-8")
    # LTS keyword and category ...
    assert "# Variables related to output information\n" in text
    assert "out_dm" in text
    # ... and develop-only keywords stay categorized rather than falling into
    # the trailing "Other Parameters" block.
    assert "cell_replica" in text
    assert "bse_tda" in text
    assert "# Other Parameters\n" not in text


def test_write_input_leaves_unknown_keywords_in_other(tmp_path: Path) -> None:
    path = tmp_path / "INPUT"
    WriteInput(
        {"calculation": "scf", "not_a_parameter": 1},
        path,
        version="develop",
    )

    text = path.read_text(encoding="utf-8")
    assert "# Other Parameters\n" in text
    assert "not_a_parameter" in text


def test_write_input_without_categories_keeps_dictionary_order(tmp_path: Path) -> None:
    path = tmp_path / "INPUT"
    WriteInput({"cell_replica": "2 2 2", "calculation": "scf"}, path, categorized=False)

    assert path.read_text(encoding="utf-8") == (
        "INPUT_PARAMETERS\n"
        "cell_replica        2 2 2\n"
        "calculation         scf\n"
    )


def test_write_input_round_trips_through_read_input(tmp_path: Path) -> None:
    path = tmp_path / "INPUT"
    inputs = {"calculation": "scf", "cell_replica": [2, 2, 2], "bse_tda": True}
    WriteInput(inputs, path, version="develop")

    assert ReadInput(path) == {"calculation": "scf", "cell_replica": [2, 2, 2], "bse_tda": "True"}


def test_known_keywords_follow_the_version() -> None:
    lts = KnownInputKeywords("3.10.1LTS")
    develop = KnownInputKeywords("develop")
    merged = KnownInputKeywords("auto")

    assert "out_dm" in lts
    assert "cell_replica" not in lts
    assert "cell_replica" in develop
    assert "out_dm" not in develop
    assert {"out_dm", "cell_replica"} <= merged


def test_known_keywords_of_an_unknown_version_are_the_union() -> None:
    with pytest.warns(UserWarning, match="unknown ABACUS version"):
        known = KnownInputKeywords("9.99")

    assert {"out_dm", "cell_replica"} <= known
