# NaCl charged-vacancy eFNV validation

[Documentation home](../index.md)

This page records a real-data validation of the charged-vacancy workflow on
NaCl. It compares ABACUS LCAO and VASP plane-wave calculations, documents the
eFNV postprocessing, and shows the effect of changing ABACUS from the APNS
efficiency basis to the precision basis while retaining the efficiency-basis
geometry.

The report is a validation record, not a set of recommended production numbers.
Raw ABACUS/VASP outputs used for the validation were removed after the results
and conclusions were transcribed here.

## Scope and charge-state convention

Two vacancy calculations are included:

- Na vacancy with effective charge `q=+1`;
- Cl vacancy formed by removing a Cl- ion, which leaves the supercell with
  effective charge `q=+1`.

A positive `q` means that electrons were removed relative to the neutral
defect cell. ABACUS therefore uses:

```text
nelec_delta = -q
```

For both cases the reported formation energy is evaluated at the valence-band
maximum:

```text
E_F = E_VBM
```

If a different Fermi level is required, the `q=+1` results shift according to:

```text
E_f(E_F) = E_f(E_F=VBM) + (E_F - E_VBM)
```

## Computational setup

The conventional NaCl cell contains 8 atoms. A `2x2x2` expansion produces a
64-atom pristine supercell and a 63-atom vacancy supercell.

Common settings:

| item | value |
| --- | --- |
| spin | `nspin/ISPIN = 1` |
| bulk k mesh | `6x6x6` |
| supercell k mesh | `3x3x3` |
| eFNV dielectric tensor | `5.9 I` |
| eFNV site shell | `0.8-1.4 Angstrom` |
| defect-region radius | Wigner-Seitz default |
| Slurm allocation | 8 MPI ranks, one thread per rank |

### ABACUS

- Version: ABACUS `v3.11.0-beta13` (`runabacus.sh -v latest`).
- Pseudopotentials: APNS-PP v1 `Na.upf` (9 valence electrons) and `Cl.upf`
  (7 valence electrons).
- Efficiency basis:
  - `Na_gga_10au_100Ry_4s2p1d.orb`
  - `Cl_gga_6au_100Ry_2s2p1d.orb`
- Precision basis:
  - `Na_gga_10au_100Ry_5s4p3d2f.orb`
  - `Cl_gga_10au_100Ry_3s3p2d.orb`
- `ecutwfc = 100 Ry`.
- Gaussian smearing with `smearing_sigma = 0.01 Ry`.
- Bulk equilibrium lattice constant from the efficiency-basis cell relaxation:
  `5.703906 Angstrom`.

### VASP

- Version: VASP 6.4.3 AOCC (`runvasp-aocc.sh`).
- Pseudopotentials:
  - `PAW_PBE Na_pv 19Sep2006` (7 valence electrons);
  - `PAW_PBE Cl 06Sep2000` (7 valence electrons).
- `ENCUT = 400 eV`.
- Gaussian smearing with `ISMEAR=0`, `SIGMA=0.05 eV`.
- Bulk equilibrium lattice constant: `5.684233 Angstrom`.
- `LVHAR=.TRUE.` was set for the final SCF calculations to write `LOCPOT`.

The VASP `Na_sv` potential has 9 valence electrons and would better match the
APNS Na valence count, but its `ENMAX` is 645.640 eV. It failed in the 400 eV
relaxation with an orbital-orthonormalization error. The comparison therefore
uses `Na_pv`; this Na valence-core mismatch is a documented limitation.

## Calculation sequence

### 1. Bulk equilibrium cells

The conventional cell was relaxed independently in each code using the
`6x6x6` k mesh. The relaxed lattice constants are recorded above.

### 2. Efficiency-basis ABACUS vacancy workflow

The ABACUS pristine and vacancy supercells were relaxed at fixed cell using the
efficiency basis, followed by separate final SCF calculations. Final SCF jobs
used:

```text
calculation scf
out_pot 2
out_app_flag 0
```

The eFNV calculation used the resulting `potes.cube` files and the relaxed
structures.

### 3. VASP vacancy calculations

The VASP supercells were relaxed at fixed cell, then a separate final SCF wrote
`LOCPOT`. The defect electron counts were:

```text
pristine 64 atoms:       448 electrons
vacancy q=+1, 63 atoms:  440 electrons
```

Both vacancies have the same `NELECT` because `Na_pv` and `Cl` both use seven
valence electrons, while the pristine supercell has one fewer atom and the
charged state removes one additional electron.

### 4. ABACUS precision single points

The efficiency-basis optimized structures were copied unchanged and only the
orbital files were replaced with the precision basis. All five single-point
SCFs used:

- the same cells and atomic coordinates as the efficiency run;
- the same k meshes and pseudopotentials;
- `calculation scf`;
- `ecutwfc = 100 Ry`;
- `nspin = 1`.

The five precision jobs were:

1. pristine 64-atom NaCl supercell;
2. Na vacancy `q=+1`;
3. Cl vacancy `q=+1`;
4. bcc Na element reference;
5. Cl2 molecule reference.

No ionic or cell relaxation was performed in these precision runs.

## ABACUS precision-basis energy terms

The following are the final `E_KS(sigma->0)` energy terms, in eV, read from
the ABACUS precision single-point logs. All values are cell totals, except the
reference energies shown per atom.

| term | pristine | Na vacancy q=+1 | Cl vacancy q=+1 | bcc Na | Cl2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `E_KohnSham` | -54204.700658 | -52956.580523 | -53759.119996 | -1244.004018 | -892.156963 |
| `E_KS(sigma->0)` | -54204.700658 | -52956.434035 | -53759.119996 | -1243.995593 | -892.156963 |
| `E_Harris` | -54204.700308 | -52956.580195 | -53759.119996 | -1244.004012 | -892.156967 |
| `E_entropy(-TS)` | 0.000000 | -0.292977 | 0.000000 | -0.016849 | 0.000000 |
| `E_band` | -7669.885470 | -7520.182726 | -7692.920389 | -241.998151 | -174.824481 |
| `E_one_elec` | -32876.362434 | -32651.214226 | -33609.133898 | -1106.748210 | -1378.907545 |
| `E_Hartree` | 18232.111738 | 18063.196589 | 18528.058600 | 553.453562 | 707.699582 |
| `E_xc` | -9939.172545 | -9737.143164 | -9808.879804 | -186.626138 | -241.834026 |
| `E_Ewald` | -29621.277417 | -28631.126745 | -28869.164894 | -504.066382 | 20.885025 |
| `E_localpp` | -51048.427710 | -50451.240780 | -51558.189636 | -1460.507160 | -1800.528239 |

The Na vacancy has a non-zero `E_entropy(-TS)` term of about `-0.293 eV`. The
formation energies below use `E_KS(sigma->0)`, matching the VASP `E0`
convention. The Cl vacancy and pristine NaCl are effectively entropy-free at
the chosen smearing.

Precision-basis reference energies per atom are:

```text
mu_Na = E_KS(sigma->0)[bcc Na] = -1243.9955934314 eV
mu_Cl = E_KS(sigma->0)[Cl2] / 2 = -446.0784816013 eV
```

The Cl-rich chemical-potential choice is used for the Cl vacancy. A different
Cl reservoir changes the Cl-vacancy formation energy by the corresponding
change in `mu_Cl`.

## Formation-energy formula

For a vacancy with charge `q`:

```text
E_f(q) = E_defect(q) - E_pristine + mu_removed
         + q (E_F + E_VBM) + E_corr
```

Thus for the two `q=+1` states at `E_F=E_VBM`:

```text
E_f = E_defect - E_pristine + mu_removed + E_VBM + E_corr
```

## eFNV implementation used for the comparison

The VASP calculation does not produce an eFNV correction internally. The same
`abacustools.data.efnv.efnv_correction_energy()` implementation was applied to
both codes using their electrostatic potential files.

### Cube and potential inputs

- ABACUS: `OUT.<suffix>/potes.cube` or `OUT.<suffix>/POT/potes.cube`.
- VASP: `LOCPOT`, read with `pymatgen.io.vasp.outputs.Locpot`.
- ABACUS and VASP values are used in the electron-potential-energy sign
  convention. The general `Potential.from_cube()` surface-workflow sign flip is
  not used for eFNV.
- The dielectric tensor was fixed to the NaCl static value `5.9 I` for both
  codes; it was not recomputed in this validation.

### Atomic-site averaging

For each atom, the local potential is averaged over a periodic spherical shell:

```text
0.8 Angstrom <= |r - R_atom| <= 1.4 Angstrom
```

The same shell is used for defect and pristine calculations. Defect atoms are
matched to pristine atoms by atomic number and minimum-image periodic distance.
The vacancy is the unmatched pristine atom.

Only atoms outside the Wigner-Seitz defect-region radius are used for the
potential-alignment average:

```text
r_site > R_WS
```

No `excluded_indices` were used in this validation.

### Correction terms

The anisotropic Ewald calculation gives the periodic point-charge lattice
energy `E_lattice`. For charge `q`:

```text
E_PC = -E_lattice q^2 * 180.95128169876497 eV
```

For each sampled site:

```text
Delta V_i = V_defect,i - V_pristine,i
D_i = Delta V_i - q V_PC,i
```

The alignment and total eFNV corrections are:

```text
E_align = -q mean(D_i)
E_corr = E_PC + E_align
```

The reported sampling error is:

```text
SEM = std(D_i, ddof=1) / sqrt(N) * |q|
```

The SEM is recorded for convergence assessment and is not added to the
formation energy.

### Convergence checks

For the efficiency-basis ABACUS and VASP calculations, the eFNV shell was
checked by varying the inner and outer radii:

| code | vacancy | correction range over 0.8-1.2 to 1.0-1.5 Angstrom |
| --- | --- | ---: |
| ABACUS | Na q=+1 | 0.347972-0.357443 eV |
| VASP | Na q=+1 | 0.278931-0.337122 eV |
| ABACUS | Cl q=+1 | 0.250919-0.265754 eV |
| VASP | Cl q=+1 | 0.234446-0.275731 eV |

In those calculations, the defect-region radius was also checked from
`4.5 Angstrom` to the Wigner-Seitz radius. The resulting correction changed by
about 15 meV for ABACUS and by roughly 25 meV for VASP.

## Results with the efficiency basis

| quantity | Na vacancy q=+1 | Cl vacancy q=+1 |
| --- | ---: | ---: |
| ABACUS uncorrected energy | 5.132415 eV | 0.500364 eV |
| ABACUS `E_PC` | 0.303509 eV | 0.303509 eV |
| ABACUS `E_align` | +0.047471 eV | -0.043409 eV |
| ABACUS `E_corr` | 0.350980 eV | 0.260100 eV |
| ABACUS corrected energy | **5.483396 eV** | **0.760464 eV** |
| VASP uncorrected energy | 5.075657 eV | 0.188140 eV |
| VASP `E_corr` | 0.300627 eV | 0.245565 eV |
| VASP corrected energy | **5.376284 eV** | **0.433704 eV** |
| ABACUS minus VASP | +107.11 meV | +326.76 meV |

## Results with the precision basis

The efficiency-basis atomic structures were kept fixed. The VASP numbers are
unchanged.

| quantity | value |
| --- | ---: |
| pristine supercell | -54204.700658 eV |
| Na vacancy q=+1 | -52956.434035 eV |
| Cl vacancy q=+1 | -53759.119996 eV |
| bcc Na per atom | -1243.995593 eV |
| Cl2 per atom | -446.078482 eV |
| pristine VBM | 0.823470 eV |
| pristine gap | 5.009538 eV |

### Na vacancy q=+1

```text
raw energy before Fermi term = 4.271030 eV
Fermi/VBM term               = 0.823470 eV
uncorrected formation energy = 5.094500 eV
point-charge term             = 0.303509 eV
alignment term                = 0.046726 eV
eFNV correction               = 0.350235 eV
SEM                           = 0.008055 eV
sampled sites                 = 34
corrected formation energy    = 5.444735 eV
```

ABACUS precision minus VASP:

```text
uncorrected difference = 18.84 meV
eFNV difference        = 49.61 meV
final difference       = 68.45 meV
```

### Cl vacancy q=+1, Cl- removed

```text
raw energy before Fermi term = -0.497819 eV
Fermi/VBM term               = 0.823470 eV
uncorrected formation energy = 0.325650 eV
point-charge term             = 0.303509 eV
alignment term                = -0.039231 eV
eFNV correction               = 0.264279 eV
SEM                           = 0.017096 eV
sampled sites                 = 36
corrected formation energy    = 0.589929 eV
```

ABACUS precision minus VASP:

```text
uncorrected difference = 137.51 meV
eFNV difference        = 18.71 meV
final difference       = 156.22 meV
```

## Effect of the precision basis

| vacancy | efficiency ABACUS | precision ABACUS | VASP |
| --- | ---: | ---: | ---: |
| Na q=+1 | 5.483396 eV | 5.444735 eV | 5.376284 eV |
| Cl q=+1 | 0.760464 eV | 0.589929 eV | 0.433704 eV |

| vacancy | efficiency difference | precision difference | improvement |
| --- | ---: | ---: | ---: |
| Na q=+1 | 107.11 meV | 68.45 meV | 38.66 meV |
| Cl q=+1 | 326.76 meV | 156.22 meV | 170.54 meV |

The precision basis changed the Cl2 reference energy by about `-202.3 meV` per
atom and the bcc Na reference by about `-11.3 meV` per atom. This is the main
reason the Cl vacancy result moved substantially.

## Interpretation of the remaining differences

After the precision-basis correction:

- For Na `q=+1`, the uncorrected difference is about `18.8 meV`; most of the
  remaining `68.5 meV` final difference comes from the eFNV alignment term.
  The Na pseudopotential valence partitions also differ: APNS Na has 9 valence
  electrons while VASP `Na_pv` has 7.
- For Cl `q=+1`, the uncorrected difference remains about `137.5 meV`, while
  the eFNV correction difference is only about `18.7 meV`. The remaining error
  is dominated by the Cl chemical potential and pseudopotential/basis
  differences, not by eFNV.
- The Cl2 bond length was `2.010543 Angstrom` from the ABACUS efficiency-basis
  relaxation and `1.992628 Angstrom` in VASP. This shows that the Cl2 reference
  is sensitive to the basis and pseudopotential. The precision calculation used
  the efficiency-optimized Cl2 geometry, as requested; it tests the energy
  basis effect but does not re-optimize the molecule.
- The VASP final Cl-vacancy structure had a residual maximum force of about
  `0.026 eV/Angstrom`; the ABACUS vacancy relaxation reached about
  `0.008 eV/Angstrom`. This is a secondary source of uncertainty.
- The `3x3x3` supercell k mesh, finite supercell size, and charge-localization
  differences between LCAO and PW remain unquantified without additional
  convergence calculations.

The practical conclusion is:

- Na vacancy: after basis improvement, eFNV potential alignment is the largest
  remaining term;
- Cl vacancy: the Cl2 reference and the underlying pseudopotential/basis
  description remain the largest terms even after precision-basis single points.

## Reproducibility notes

ABACUS final SCF calculations must use:

```text
calculation scf
out_pot 2
out_app_flag 0
```

The precision single points were prepared by copying the efficiency-optimized
`STRU` files, changing only the `NUMERICAL_ORBITAL` entries, setting
`orbital_dir` to the APNS precision directory, and setting `calculation scf`.
No atomic coordinates or cell vectors were changed.

VASP final SCF calculations must use:

```text
LVHAR = .TRUE.
```

and read the final `LOCPOT` together with the final `vasprun.xml`/eigenvalue
data. The eFNV dielectric tensor and site-shell radii must be recorded with the
results; they cannot be inferred from the DFT output alone.

## Cleanup

The raw ABACUS and VASP run directories, logs, `LOCPOT`, `potes.cube`, `OUT.*`
and other temporary SCF artifacts from this validation were removed after this
report was written. The numerical inputs, final energies, correction terms, and
conclusions are retained here for reproducibility and review.
