# Embedded-ion interactions and inferred charges

`EIM` (also exported as `EmbeddedIon`) / `eim` implements the embedded-ion
method. The model infers ionic charges from the surrounding elements and
then includes the forces caused by that charge dependence. It reads the
source `ffield.eim` format and supports both exponential and inverse-power
pair functions.

## Inferred charges, energy and complete force chain

For a center i and neighbor j, define the directed transfer function
`eta_i<-j = A_eta*(chi_j-chi_i)*fc_eta(r)`. Its reverse has the opposite
sign. The local charge and electrical potential are:

```text
q_i = sum_j eta_i<-j(r_ij)
sigma_i = sum_j q_j*psi_ij(r_ij)
E = sum_(i<j) (phi_ij-q0_i*q0_j*psi_ij) + .5*sum_i q_i*sigma_i
```

The published file uses q0=0. Native also supports the source
implementation's constant q0 baseline subtraction shown above. That
baseline does not add to the inferred q. Transfers conserve total charge
mathematically, including periodic image sums.

The radial derivative for each physical pair is:

```text
dE/dr = phi' + (q_i*q_j-q0_i*q0_j)*psi'
             + (sigma_i-sigma_j)*eta'_i<-j
```

The final term accounts for changes in both inferred charges and all
their coupling energies. Native performs the full three-pass calculation:
charges, electrical potentials, then forces. Every radial force and cell
virial differentiates the chosen energy representation.

`ionic_charges(state)`, `electric_potentials(state)` and
`atomic_energies(state)` expose the inferred quantities in primary
particle order. These are model observables. State.charges is neither
read nor overwritten, and no separate charge minimization is needed.
The fitted finite-range psi already supplies this model's charge coupling;
there is no implicit point-Coulomb conversion constant or reciprocal term.

## Pair functions and source taper

The pair energy has two independently tapered channels:

```text
phi(r) = Eb/(beta-alpha) * (beta*f_alpha(r)*fc_phi_r(r)
                                  -alpha*f_beta(r)*fc_phi_a(r))
f_n(r) = exp(-n*(r/r0-1)),  kind 1
f_n(r) = (r0/r)^n,          kind 2

psi(r) = A_psi*exp(-zeta*r)*fc_psi(r)
```

Each channel is zero at or beyond its own cutoff. For start rp and
cutoff rc, the taper inside the cutoff is:

```text
x = rbig+(rsmall-rbig)*(r-rp)/(rc-rp)
fc(r) = (erfc(x)-erfc(rsmall))/(erfc(rbig)-erfc(rsmall))
```

It is evaluated as written below rp as well; it is not clipped to one.
The default global arguments are -1.645 and 1.645. Native derives the
normalization from those values, matching the source rather than using
the manual's rounded decimal coefficients.

## Spline and analytic representations

The default `mode='spline'`, `grid_points=5000`, `core_radius=.2` follows
the source's generated uniform radial grid. Its outer range is the largest
cutoff among all pairs of declared, actively mapped elements. Samples use
`max(r, core_radius)`, then the source's cubic Hermite interpolation with
five-point interior slopes and a zero final nodal slope. Forces use the
derivatives of these same interpolants.

`mode='analytic'` evaluates the underlying radial functions and their
derivatives directly. It retains the configured core clamp; use
`core_radius=0` for an unclamped analytic law. Active inverse powers then
require positive separation. A spline representation requires finite
samples at its origin. The scalar
`radial_functions(r, first=1, second=1)` returns
`(phi, phi_prime, eta_i<-j, eta_prime, psi, psi_prime)`.

The two modes differ near interpolation boundaries. In a separate charge-
tail control at r=2.2001 with nominal transfer cutoff 2.2, the source and
native spline both retain inferred charges of magnitude
`7.000796755355685e-7` and energy `-5.732954442202149e-14`. The analytic
mode gives zero charge and energy there. This small spline tail is
preserved as part of the source representation.

At coincident centers inside the flat default core, source energy is
finite but its force calculation divides a zero derivative by zero
distance. A separate audit retains source energy `45.55453678645238` and
nonfinite forces. Native returns that same energy with zero forces and
virial, consistent with its locally constant radial functions. An active
nonzero radial force at overlap fails explicitly.

## Files, metadata and masses

`EIM.from_file(path, type_elements=...)` reads global, element and pair
records, comments and ampersand continuations. Native reads coefficients
as written without automatic energy or length conversion. The supplied
source `ffield.eim` uses metal units and the literal element name `Id`
for its iodine entry.

Element rows contain:

```text
name atomic_number mass chi atomic_radius ionic_radius Ec q0
```

Pair rows contain:

```text
element_i element_j cut_phi_a cut_phi_r Eb r0 alpha beta
cut_eta A_eta start_eta cut_psi A_psi zeta start_psi kind
```

Both phi cutoffs are retained and honored independently. Mass is positive,
atomic number is a nonnegative integer, and all metadata is finite. Eb,
transfer/coupling amplitudes and q0 may be signed. Distances, cutoff
parameters, exponents and zeta are nonnegative. Active phi channels need
positive r0 and distinct exponents; kind 2 needs positive exponents.
Active taper starts lie below their cutoffs. A zero cutoff disables its
channel. The global division value is retained as file metadata; the
explicit pair functions determine charge transfer in the inspected source.

Type mappings are `(positive_type, element)` rows, with aliases and None
or `NULL` exclusions. Default types follow element-file order. Every
active element pair must have explicit parameters. Excluded particles
receive zero force and zero inferred observables. The grid range depends
on the declared active mappings, including mapped species absent from a
particular snapshot, as in the source.

The source assigns file masses during pair_coeff. Native honors the
caller-provided State masses; `masses_for_types(types)` returns file
reference masses for active mapped types. Both source benchmarks and
examples use those explicit matching masses. Historical element radii
and Ec are retained without being used in the force calculation.

JSON accepts `file` and mapping/control settings, or embedded `elements`,
`pairs` and `global_parameters`. Both forms embed the resolved model and
continue after deleting the original run and potential files. See the
[spline example](../examples/eim.json) and
[analytic example](../examples/eim-analytic.json), which use synthetic
coefficients in consistent native units.

## Images and continued dynamics

Small cells automatically enumerate complete finite-range images;
PeriodicImages selects that enumeration explicitly. Charges and electrical
potentials include all physical copies. Self-image pair and coupling terms
retain their cell work, and the complete charge-force chain reduces onto
the owning primary particles. Ordinary large cells use nearest images.
The model does not accept molecular exclusion weights; ImageSpecialBonds
on its wrapper is rejected.

Controls include search, max_images=100000, max_pairs=1000000 and
max_table_values=10000000. They bound image candidates, stored physical
pairs and generated spline samples, failing explicitly when exceeded.
Grid points must be at least five with a finite positive spacing.
Point, sphere and body NVE/NVT/NPT and Langevin runs support exact native
continuation in both modes. Site forces add no intrinsic rotational torque.
Checkpoints embed coefficients, mappings, core/grid choices and limits;
splines regenerate deterministically without the source file.

## Validation and references

The [benchmark](../benchmarks/eim.py) and
[archive](../benchmarks/results/eim/README.md) retain 40 matched source
controls, 472 frames, two convention audits and 84 exact continuations.
Controls cover both pair kinds, zero/nonzero baselines, inferred-charge
coupling, single/mixed primitive cells, orthogonal/skewed images and
NVE/NVT/NPT. Four static controls use the published file's Na/Cl, Li/F,
K/Br and Cs/Id combinations, preserving the original checksum.

Reduced-unit maximum energy, force and pressure differences are
`1.34e-15`, `2.16e-14` and `2.02e-16`. Published-file maxima are
`4.55e-13` eV in energy, `7.28e-12` eV/Angstrom in force and
`1.61e-11` eV in virial. All comparisons use raw source values.

There are 180 independent 110-digit radial/environment controls. Their
maximum scaled radial error is `7.84e-16`; maximum absolute environment
energy/charge/potential/force error is `7.71e-16`. Tests check every
Cartesian derivative, all nine cell derivatives in both modes/kinds,
charge conservation, electronegativity-shift and transfer-sign symmetry,
flat cores, primitive/supercell equivalence, metadata/masses, NULL aliases,
file independence and staged continuation. Forty-eight additional native
particle/bath cases continue exactly. Four NVE refinement series have
drift ratios `3.99897` to `4.00022`. Refining grids from 501 to 4001 points
reduces maximum radial-value error from `1.57e-9` to `3.50e-13` and
derivative error from `5.32e-7` to `1.20e-9` in the recorded controls.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_eim.rst),
[serial implementation and reader](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_eim.cpp),
[OPENMP variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_eim_omp.cpp), and
[published potential file](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/potentials/ffield.eim).
