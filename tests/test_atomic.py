"""Tests for the atomic file and directory helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from abacustools.io import atomic
from abacustools.io.atomic import (
    atomic_copy,
    atomic_write_text,
    install_directory,
    restore_directory,
)


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_atomic_write_text_keeps_the_old_file_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "INPUT"
    target.write_text("old", encoding="utf-8")

    def fail_replace(source, destination) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(atomic.os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        atomic_write_text(target, "new")

    assert target.read_text(encoding="utf-8") == "old"
    assert _names(tmp_path) == ["INPUT"]


def test_atomic_copy_keeps_the_old_file_when_the_source_is_missing(
    tmp_path: Path,
) -> None:
    target = tmp_path / "H.upf"
    target.write_text("old", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        atomic_copy(tmp_path / "missing.upf", target)

    assert target.read_text(encoding="utf-8") == "old"
    assert _names(tmp_path) == ["H.upf"]


def test_install_directory_can_be_restored(tmp_path: Path) -> None:
    target = tmp_path / "job"
    target.mkdir()
    (target / "INPUT").write_text("old", encoding="utf-8")
    staging = tmp_path / "stage"
    staging.mkdir()
    (staging / "INPUT").write_text("new", encoding="utf-8")
    backups = tmp_path / "backups"

    backup = install_directory(staging, target, backup_dir=backups, overwrite=True)

    assert (target / "INPUT").read_text(encoding="utf-8") == "new"
    restore_directory(target, backup)
    assert (target / "INPUT").read_text(encoding="utf-8") == "old"


def test_install_directory_leaves_an_existing_target_without_overwrite(
    tmp_path: Path,
) -> None:
    target = tmp_path / "job"
    target.mkdir()
    (target / "INPUT").write_text("old", encoding="utf-8")
    staging = tmp_path / "stage"
    staging.mkdir()
    (staging / "INPUT").write_text("new", encoding="utf-8")

    with pytest.raises(FileExistsError):
        install_directory(staging, target, backup_dir=tmp_path / "backups", overwrite=False)

    assert (target / "INPUT").read_text(encoding="utf-8") == "old"
    assert (staging / "INPUT").read_text(encoding="utf-8") == "new"
