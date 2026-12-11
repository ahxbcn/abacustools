"""Implementation of the ``abacustools job prepare`` command."""

from __future__ import annotations

import argparse
from pathlib import Path

from abacustools.core.input_prep import (
    InputPreparer,
    available_job_types,
    available_resource_libraries,
    parse_input_value,
)
from abacustools.core.submission import write_batch_config
from abacustools.core.render import cli_output


def _pairs(values, *, value_type=float) -> dict:
    result = {}
    for key, value in values or []:
        result[key] = value_type(value)
    return result


def _dftu_pairs(values) -> dict:
    """Return ``{element: U}`` or ``{element: [orbital, U]}`` settings.

    ``--dftu-param`` accepts ``ELEMENT U`` (the orbital is inferred from the
    element) or ``ELEMENT ORBITAL U`` (the orbital is explicit).
    """
    result = {}
    for entry in values or []:
        fields = list(entry)
        if len(fields) == 3:
            element, orbital, u_value = fields
            result[element] = [orbital, u_value]
        elif len(fields) == 2:
            element, u_value = fields
            result[element] = u_value
        else:
            raise ValueError(
                "--dftu-param takes ELEMENT U or ELEMENT ORBITAL U, got: "
                + " ".join(str(field) for field in fields)
            )
    return result


def register_parser(subparsers) -> None:
    """Register the ``job prepare`` parser."""
    parser = subparsers.add_parser(
        "prepare",
        help="Prepare complete ABACUS input directories.",
    )
    parser.add_argument(
        "-f", "--file", required=True, action="extend", nargs="+", metavar="STRUCTURE",
        help="Structure files or glob patterns.",
    )
    parser.add_argument("--ftype", default=None, help="Input structure format; inferred by default.")
    parser.add_argument("-o", "--output-dir", default=".", type=Path, help="Directory for generated jobs.")
    parser.add_argument(
        "--job-type",
        default="scf",
        choices=available_job_types(),
        help="ABACUS calculation type; default: scf.",
    )
    parser.add_argument(
        "-v",
        "--version",
        default=None,
        help=(
            "ABACUS version whose INPUT parameter registry is used to validate "
            "--set and categorize INPUT; defaults to abacus.input_version."
        ),
    )
    parser.add_argument(
        "--library", choices=available_resource_libraries(), default=None,
        help="Configured pseudopotential/orbital library; uses the configured default by default.",
    )
    parser.add_argument(
        "--variant", default=None,
        help="Orbital variant such as SZ, DZP or TZDP; defaults to resources.orb_variant.",
    )
    parser.add_argument("--input", default=None, type=Path, metavar="INPUT", help="INPUT template.")
    parser.add_argument(
        "--kpt",
        default=None,
        nargs="+",
        type=parse_input_value,
        metavar="N",
        help="K-point mesh for the gamma or MP model: three or six values.",
    )
    parser.add_argument(
        "--kpt-model",
        default=None,
        choices=("gamma", "mp"),
        help="KPT model used with --kpt, default: gamma.",
    )
    # The effective default is lcao (``abacus.default_basis``); leaving the
    # argparse default as None keeps an INPUT template or ``--set basis_type``
    # able to choose the basis without conflicting with an implicit --basis.
    parser.add_argument(
        "--basis",
        choices=("pw", "lcao"),
        default=None,
        help="Basis (pw or lcao); default: lcao.",
    )
    parser.add_argument("--nspin", default=None, type=int, choices=(1, 2, 4))
    parser.add_argument("--soc", action="store_true", help="Enable spin-orbit coupling.")
    parser.add_argument(
        "--dftu-param", action="append", nargs="+", metavar="ELEMENT [ORBITAL] U",
        help=(
            "Enable DFT+U for an element: set U in eV, and optionally the "
            "correlated orbital (p, d or f) before it; the orbital is inferred "
            "from the element when omitted. Repeat for multiple elements."
        ),
    )
    parser.add_argument(
        "--init-mag", action="append", nargs=2, metavar=("ELEMENT", "MAG"),
        help="Initial magnetic moment for an element; repeat for multiple elements.",
    )
    parser.add_argument("--afm", action="store_true", help="Alternate initial moments for magnetic atoms.")
    parser.add_argument(
        "--set", action="append", nargs=2, metavar=("PARAMETER", "VALUE"),
        help="Override an INPUT parameter; repeat for multiple parameters.",
    )
    parser.add_argument(
        "--copy-resources", "--copy-pp-orb", dest="copy_resources", action="store_true",
        help="Copy pseudopotentials/orbitals instead of creating symlinks.",
    )
    parser.add_argument(
        "--folder-syntax",
        default=None,
        help=(
            "Generated folder name as an f-string over {x} (source file name) and "
            "{i} (index), such as {x[:-5]} or {i:03d}."
        ),
    )
    parser.add_argument("--override", "--overwrite", dest="override", action="store_true", help="Replace existing folders.")
    parser.add_argument(
        "--submit-config",
        dest="generate_config",
        action="store_true",
        default=None,
        help="Write the configured batch submission file next to the prepared jobs.",
    )
    parser.add_argument(
        "--abacus-command",
        help="ABACUS command used in the batch submission file; otherwise use the config default.",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    """Prepare one or more complete ABACUS input directories."""
    dftu_param = _dftu_pairs(args.dftu_param)
    init_mag = _pairs(args.init_mag)
    set_params = {name.lower(): parse_input_value(value) for name, value in args.set or []}
    preparer = InputPreparer(
        args.file,
        output_dir=args.output_dir,
        filetype=args.ftype,
        job_type=args.job_type,
        abacus_version=getattr(args, "version", None),
        library=args.library,
        orb_variant=args.variant,
        input_template=args.input,
        kpt=args.kpt,
        kpt_model=args.kpt_model,
        basis=args.basis,
        nspin=args.nspin,
        soc=args.soc,
        dftu=bool(dftu_param),
        dftu_param=dftu_param,
        init_mag=init_mag,
        afm=args.afm,
        set_params=set_params,
        copy_resources=args.copy_resources,
        folder_syntax=args.folder_syntax,
        overwrite=args.override,
    )
    jobs = preparer.run()
    cli_output("Prepared ABACUS jobs:")
    for job in jobs:
        cli_output(f"  {job.path}  (source: {job.source})")
    if jobs:
        submission = write_batch_config(
            preparer.output_dir,
            [job.path for job in jobs],
            job_type=args.job_type,
            generate=args.generate_config,
            abacus_command=args.abacus_command,
        )
        if submission is not None:
            cli_output(
                f"  batch config: {preparer.output_dir / submission['config_file']}"
                f"  ({submission['job_count']} jobs)"
            )
    return 0
