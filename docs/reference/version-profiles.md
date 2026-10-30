# Version profiles

[Documentation home](../index.md)

## Detection and extension

Results are read with a *version profile* describing the markers each ABACUS
branch writes into its running log. The profile of a job is detected from the
`ABACUS v...` banner of `OUT.*/running_*.log`, so the same command reads LTS
3.10 and develop (3.11) output:

```text
abacustools postprocess result -j JOB -p energy drho efermi converged
abacustools postprocess result -j JOB -v develop -p energy efermi
abacustools job monitor JOB
```

`-v/--version` selects a dialect explicitly. When the log declares a different
version, the version found in the output wins and a warning is printed. The
default comes from `abacus.version` in `~/.abacustools/config.yaml`, whose
packaged value is `auto`. Profiles can be extended from that file without
changing the code:

```yaml
abacus:
  version: develop
  versions:
    develop:
      density_error_keywords: ["electron density deviation"]
    my-branch:
      aliases: ["mybranch"]
      version_prefixes: ["6."]
      scf_converged_keywords: ["#SCF DONE#"]
```

The marker fields of a profile are `aliases`, `version_prefixes`,
`energy_keywords`, `final_energy_keywords`, `density_error_keywords`,
`scf_converged_keywords`, `fermi_keywords`, `normal_end_keywords`,
`vdw_keywords`, `total_mag_keywords`, `absolute_mag_keywords`,
`orbital_mag_header_keywords`, `force_header_keywords`, `stress_header_keywords`,
`scf_step_patterns`, `ion_step_patterns`, `md_step_patterns`, `relax_step_patterns`,
`relax_energy_patterns`, `relax_force_patterns`, `relax_stress_patterns`,
`relax_force_threshold_patterns`, `relax_stress_threshold_patterns`, and
`relax_converged_keywords`. Keywords are matched case-insensitively; the
regular-expression fields must capture the value as their first group.

## INPUT parameter registries

Writing and validating `INPUT` files uses a separate, version-selected registry
of keyword metadata: the parameter categories used to group a written `INPUT`
and the keyword list used to accept or reject `--set` / unknown keywords. The
packaged registries live next to the reader:

| version | file | keywords | categories |
| --- | --- | ---: | ---: |
| LTS 3.10.1 | `io/input-params-lts-3.10.1.json` | 423 | 27 |
| develop | `io/input-params-develop.json` | 558 | 35 |

The develop registry is generated from the machine-readable parameter dump of
the ABACUS source tree (`abacus --generate-parameters-yaml`), so an update is a
regeneration of the JSON, not a code change. It is not read at runtime from an
installed ABACUS. The packaged file was generated from commit `a7dabd4d0`
(2026-10-29).

The version is chosen by the first of:

1. `--version` / `-v` on `file input`, `job prepare`, and `job checkinput`;
2. `abacus.input_version` in `~/.abacustools/config.yaml`.

`auto` (the packaged default) merges both registries: shared keywords keep the
LTS category so an existing `INPUT` keeps its layout, and develop-only keywords
and categories are appended. An unknown explicit version warns and falls back to
the merged registry.

The branches differ materially: develop adds 158 keywords (`cell_replica`,
`out_dmk`, `bse_tda`, `dfpt_*`, ...) and drops or renames 23 LTS keywords
(`out_dm`/`out_dm1` to `out_dmk`/`out_dmr`, `exx_hybrid_alpha` to
`exx_fock_alpha`, `exx_hse_omega` to `exx_erfc_omega`, ...). Phase 1 does not
rename parameters automatically: an `INPUT` carrying an LTS-only name is still
read unchanged, and `job checkinput --version develop` reports that the keyword
is unknown instead of rewriting it.
