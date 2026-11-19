"""Atomic file and directory operations for generated ABACUS inputs.

Preparing an input directory writes several files that may already exist: a
re-run of ``job prepare --override`` replaces a job, ``job setpporb`` replaces
pseudopotentials and orbitals, and an INPUT template may be rewritten in place.
If such a write is interrupted halfway through, the old file is truncated or
lost, so every replacement here is performed with a temporary sibling and
``os.replace``: the destination changes only after the new content is complete,
and a failure leaves the previous file untouched.

The directory helpers extend the same idea to a whole job directory: the new
directory is assembled next to its destination, and promoted only when every
file inside it has been written successfully.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union

PathLike = Union[str, Path]

_TEMPORARY_PREFIX = ".abacustools-"
_STAGING_PREFIX = f"{_TEMPORARY_PREFIX}stage-"
_BACKUP_PREFIX = f"{_TEMPORARY_PREFIX}backup-"


def _directory(path: Path) -> Path:
    """Return the directory that holds a path, including a bare file name."""
    parent = path.parent
    return parent if str(parent) else Path(".")


def _file_mode(path: Path) -> int:
    """Return the permission bits a replacement of ``path`` should keep."""
    try:
        return path.stat().st_mode & 0o777
    except OSError:
        umask = os.umask(0)
        os.umask(umask)
        return 0o666 & ~umask


def _prepare_parent(path: Path) -> Path:
    """Create the parent of a file and return it."""
    directory = _directory(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _replace(temporary: Path, path: Path, mode: Optional[int] = None) -> None:
    """Apply the mode and atomically move a finished temporary onto ``path``."""
    if mode is not None:
        try:
            os.chmod(temporary, mode)
        except OSError:
            pass
    os.replace(temporary, path)


def _discard(path: Path) -> None:
    """Remove a temporary file or directory if it still exists."""
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists() or path.is_symlink():
            path.unlink()
    except OSError:
        pass


def atomic_write_text(path: PathLike, text: str, *, encoding: str = "utf-8") -> None:
    """Write text to ``path`` without ever exposing a partially written file.

    Args:
        path: Destination file.
        text: Complete file content.
        encoding: Text encoding.

    The previous file keeps its permission bits; a new file gets the process
    umask, as a plain ``open(path, "w")`` would.
    """
    path = Path(path)
    directory = _prepare_parent(path)
    mode = _file_mode(path)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=directory)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(temporary, path, mode)
    except BaseException:
        _discard(temporary)
        raise


def atomic_copy(source: PathLike, target: PathLike) -> None:
    """Copy a file over ``target`` atomically.

    The copy keeps the metadata of ``source``, including its permission bits;
    an existing ``target`` survives if the copy fails.
    """
    source = Path(source)
    target = Path(target)
    directory = _prepare_parent(target)
    descriptor, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=directory)
    os.close(descriptor)
    temporary = Path(name)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    except BaseException:
        _discard(temporary)
        raise


def atomic_symlink(source: PathLike, target: PathLike) -> None:
    """Point ``target`` at ``source`` atomically.

    The link is created under a temporary name first, so an existing ``target``
    is replaced in one step and survives a failure.
    """
    source = Path(source)
    target = Path(target)
    directory = _prepare_parent(target)
    descriptor, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=directory)
    os.close(descriptor)
    temporary = Path(name)
    temporary.unlink()
    try:
        temporary.symlink_to(source)
        os.replace(temporary, target)
    except BaseException:
        _discard(temporary)
        raise


@contextmanager
def atomic_output(path: PathLike, *, suffix: Optional[str] = None) -> Iterator[Path]:
    """Yield a temporary sibling that replaces ``path`` when the block ends.

    This is the escape hatch for writers that cannot return their content as a
    string, such as the ASE format writers.  Nothing is changed at ``path``
    unless the block completes successfully.

    Args:
        path: Final destination file.
        suffix: Suffix of the temporary file; the suffix of ``path`` by default.

    Yields:
        Path: Temporary file the caller writes.
    """
    path = Path(path)
    directory = _prepare_parent(path)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=suffix if suffix is not None else path.suffix,
        dir=directory,
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        _replace(temporary, path, _file_mode(path))
    except BaseException:
        _discard(temporary)
        raise


def _backup_name(backup_dir: Path, target: Path) -> Path:
    """Reserve an unused backup path for ``target``."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f"{target.name}-", dir=backup_dir)
    os.close(descriptor)
    path = Path(name)
    path.unlink()
    return path


def install_file(staged: PathLike, target: PathLike, *, backup_dir: PathLike) -> Optional[Path]:
    """Move a staged file onto ``target``, keeping the old file as a backup.

    Args:
        staged: Fully written file, usually inside a staging directory.
        target: Final path.
        backup_dir: Directory that receives an existing ``target``.

    Returns:
        The backup path of a replaced file, or ``None`` when ``target`` was new.
    """
    staged = Path(staged)
    target = Path(target)
    backup_dir = Path(backup_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    backup: Optional[Path] = None
    if target.exists() or target.is_symlink():
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = _backup_name(backup_dir, target)
        os.replace(target, backup)
    try:
        os.replace(staged, target)
    except BaseException:
        if backup is not None:
            os.replace(backup, target)
        raise
    return backup


def set_aside(target: PathLike, *, backup_dir: PathLike) -> Optional[Path]:
    """Move an existing file out of the way, returning its backup path.

    The caller can restore it with :func:`restore_file` if a later change of
    the same transaction fails.
    """
    target = Path(target)
    backup_dir = Path(backup_dir)
    if not (target.exists() or target.is_symlink()):
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = _backup_name(backup_dir, target)
    os.replace(target, backup)
    return backup


def restore_file(target: PathLike, backup: Optional[PathLike]) -> None:
    """Undo :func:`install_file` or :func:`set_aside` for one file."""
    target = Path(target)
    if target.exists() or target.is_symlink():
        _discard(target)
    if backup is not None:
        backup = Path(backup)
        if backup.exists() or backup.is_symlink():
            os.replace(backup, target)


def staging_directory(target: PathLike) -> Path:
    """Create a temporary directory next to ``target`` for a new directory.

    The staging directory lives on the same filesystem as the target, so it can
    later be promoted with :func:`install_directory` and a single rename.
    """
    target = Path(target)
    _prepare_parent(target)
    return Path(tempfile.mkdtemp(prefix=f"{_STAGING_PREFIX}{target.name}-", dir=_directory(target)))


def backup_directory(anchor: PathLike) -> Path:
    """Create a temporary directory that holds the replaced originals."""
    anchor = Path(anchor)
    anchor.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=_BACKUP_PREFIX, dir=anchor))


def install_directory(
    staging: PathLike,
    target: PathLike,
    *,
    backup_dir: PathLike,
    overwrite: bool,
) -> Optional[Path]:
    """Move a fully written staging directory onto ``target``.

    An existing ``target`` is moved into ``backup_dir`` first and returned, so
    the caller can restore it with :func:`restore_directory` if a later job of
    the same batch fails.  ``target`` is never deleted before the replacement
    is complete.

    Args:
        staging: Directory assembled next to the destination.
        target: Final job directory.
        backup_dir: Directory that receives a replaced ``target``.
        overwrite: Whether an existing ``target`` may be replaced.

    Returns:
        The backup path of the replaced directory, or ``None`` when the target
        did not exist.

    Raises:
        FileExistsError: When ``target`` exists and ``overwrite`` is false.  The
            existing target is left untouched.
    """
    staging = Path(staging)
    target = Path(target)
    backup_dir = Path(backup_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    backup: Optional[Path] = None
    if target.exists() or target.is_symlink():
        if not overwrite:
            raise FileExistsError(f"destination already exists: {target}")
        backup = _backup_name(backup_dir, target)
        os.replace(target, backup)
    try:
        os.replace(staging, target)
    except BaseException:
        if backup is not None:
            os.replace(backup, target)
        raise
    return backup


def restore_directory(target: PathLike, backup: Optional[PathLike]) -> None:
    """Undo :func:`install_directory`, restoring the replaced directory."""
    target = Path(target)
    if target.exists() or target.is_symlink():
        _discard(target)
    if backup is not None:
        backup = Path(backup)
        if backup.exists() or backup.is_symlink():
            os.replace(backup, target)


def remove_directory(path: PathLike) -> None:
    """Remove a temporary directory, ignoring an already removed path."""
    _discard(Path(path))
