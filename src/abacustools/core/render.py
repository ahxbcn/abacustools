"""Shared rich rendering for CLI output.

The CLI layer renders through rich.  The plain informative prints of the
commands go through :func:`cli_output`, which prints text with the exact
semantics of :func:`print` (same byte output on a terminal) while routing
it through a rich ``Console`` so that styling can be adopted per call site.
"""

from __future__ import annotations

from typing import Any, IO, Optional

from rich.console import Console


def cli_output(
    *values: object,
    sep: str = " ",
    end: str = "\n",
    stderr: bool = False,
    file: Optional[IO[str]] = None,
) -> None:
    """Print CLI output through rich with friendly print semantics.

    Args:
        values: The objects to print; rendered with ``str()`` like ``print``.
        sep: Separator inserted between the values.
        end: Text written after the values, ``"\\n"`` by default.
        stderr: Write to stderr instead of stdout (ignored with ``file``).
        file: Optional file object that overrides the default stream.

    The console parses no markup, applies no highlighting and soft-wraps
    nothing, so the printed text matches what :func:`print` produces.
    """
    kwargs: dict = {"markup": False, "highlight": False, "soft_wrap": True}
    if file is not None:
        kwargs["file"] = file
    else:
        kwargs["stderr"] = stderr
    console = Console(**kwargs)
    text = sep.join(str(value) for value in values)
    console.print(text, end=end)


def cli_path_summary(
    description: dict[str, Any],
    *,
    path_label: str = "path",
) -> None:
    """Print the high-symmetry points and selected path of a structure.

    Args:
        description: Path description returned by a data-layer helper, with
            ``high_symmetry_points`` entries holding a ``label`` and a
            fractional ``coordinate`` and a printable ``path`` string.
        path_label: Label placed before the printable path, such as
            ``"k-point path"`` or ``"q-point path"``.
    """
    points = description.get("high_symmetry_points")
    cli_output("  high-symmetry points (fractional):")
    if isinstance(points, list) and points:
        for point in points:
            if not isinstance(point, dict):
                continue
            label = str(point.get("label", "?"))
            coordinates = point.get("coordinate", [])
            try:
                values = [float(value) for value in coordinates]
            except (TypeError, ValueError):
                values = []
            text = ", ".join(
                f"{0.0 if abs(value) < 1e-12 else value:.6f}"
                for value in values
            )
            cli_output(f"    {label}: ({text})")
    else:
        cli_output("    (none)")
    path_text = description.get("path")
    if not isinstance(path_text, str) or not path_text:
        path_text = "-"
    cli_output(f"  {path_label}: {path_text}")
