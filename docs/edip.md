# Environment-dependent interatomic potential

`EDIP` / `edip` implements the analytic EDIP equations, including mixed
elements, all coordination-force terms and complete periodic image
environments. Its matched source evaluator is `edip/multi`. The older
single-element source `edip` evaluates several functions through lookup
grids; those numerical differences are audited separately below.

## Directed site energy and coordination forces

For each primary center i, the effective coordination is
`Z_i=sum_j f_ij(r_ij)`. The contribution f is one through cutoff c, zero
at or above a, and `exp(-alpha*x^3/(1-x^3))` between them, where
`x=(r-c)/(a-c)`. The site energy is:

```text
U_i = sum_j A_ij*((B_ij/r_ij)^rho_ij-exp(-beta_ij*Z_i^2))
              *exp(-sigma_ij/(a_ij-r_ij))
    + sum_(j<k) exp(-gamma_ij/(a_ij-r_ij))
                *exp(-gamma_ik/(a_ik-r_ik))*h_ijk(cos(theta),Z_i)

Q(Z) = Q0*exp(-mu*Z)
tau(Z) = u1+u2*(u3*exp(-u4*Z)-exp(-2*u4*Z))
y = Q(Z)*(cos(theta)+tau(Z))^2
h = lambda*(1-exp(-y)+eta*y)
```

All legs lie strictly inside their directed a cutoff. Directed pair
terms are counted once per center, with no half factor. Pair i-j and
pair j-i can have different parameters and different center coordination.
The total energy is the sum of these complete site energies.

Forces include direct pair radial derivatives, both angular leg screens,
angular derivatives, and the full chain through Z. Each center first
accumulates `dU_i/dZ_i` from every pair and angular term, then applies it
to the derivative of each coordination leg. Omitting that last step
changes forces even when the reported energy is correct.

`coordination(state)` returns Z in primary particle order, including when
all energy strengths are zero. `atomic_energies(state)` returns the
complete site energies. Native uses compensated sums and a factored
coordination taper. Logarithmic strengths and screens retain finite
products, while `expm1` and logarithmic angular factors retain the
`1-exp(-y)` contribution when y is tiny. Undefined active pair cores,
angular sites or nonzero radial cusps at overlap fail explicitly;
inactive site penalties bypass unused geometry.

## Parameter files and mappings

Constructor inputs are `records`, optional `type_elements`,
`search='auto'`, `max_images=100000`, `max_sites=1000000` and
`max_terms=10000000`. A record has three element names and seventeen
numbers in source file order:

```text
center neighbor_j neighbor_k
A B a c alpha beta eta gamma lambda mu rho sigma Q0 u1 u2 u3 u4
```

The field following mu is rho, as read by the source implementation and
bundled potential files. Pair, coordination and leg-screen parameters
come from IJJ records. Eta, lambda, mu, Q0 and u1-u4 come from IJK for
the angular function. Those angular fields must be symmetric under
neighbor exchange. Directed pair fields need not be symmetric.

Every ordered active element triplet is required. A, B, all cutoff and
screen lengths, alpha, beta, eta, lambda, mu, rho and Q0 are nonnegative;
u1-u4 are signed. Cutoff c must not exceed a. Equal c/a gives a sharp
coordination cutoff; zero alpha gives unit coordination through the open
interval. Zero sigma or gamma gives a constant radial screen inside its
cutoff and a sharp boundary. Parameters use consistent caller units.

`EDIP.from_file(path, type_elements=...)` supports comments and multiline
records. Type mappings are `(positive_type, element)` rows; aliases are
allowed, and None or `NULL` excludes a type. Default types follow the
first occurrence of each element in the records. Excluded particles get
zero forces, coordination and site energy. No automatic force-field
assignment or energy/length conversion is performed. The bundled Si and
SiC files use metal units. EDIP has no electrostatic contribution and
does not use State.charges.

JSON accepts `file` and mapping/control settings or embedded records.
Both forms resolve to a complete embedded model. See the
[single-element example](../examples/edip.json) and
[mixed-element example](../examples/edip-mixed.json), which use synthetic
coefficients in consistent native units.

## Images, cell work and continuation

Large cells use nearest-image pairs. Smaller cells automatically build
complete directed neighbor-image stars. PeriodicImages selects that
enumeration explicitly. Different images of one primary atom remain
distinct neighbors in angular sums and in Z. Forces reduce onto their
owning primary particles, while physical leg vectors retain all pair,
angular and coordination contributions to the cell virial. Self-image
cell work remains present even when net center forces vanish.

EDIP does not accept molecular exclusion weights. ImageSpecialBonds on
its wrapper is rejected. max_images bounds lattice candidates, max_sites
bounds stored environments, and max_terms bounds active angular terms.
These limits fail explicitly and can be increased by the caller. Ordinary
direct geometry can handle finite distances whose squares underflow or
overflow; complete image enumeration keeps its finite squared-cutoff
domain requirement.

Point, sphere and body NVE/NVT/NPT and Langevin runs support exact native
continuation. Coefficients, mappings and resource controls are embedded
in checkpoints. Both JSON forms and staged runs continue after deletion
of the original run and potential files. Site forces add no intrinsic
sphere or body torque.

## Source numerical conventions and audits

Matched controls use analytic `edip/multi`, with nonzero physical screens
and contacts away from its small endpoint buffers. Five separate audits
retain other source conventions and their independent predictions:

- The single-element `edip` source interpolates radial functions on a grid
  with density 8000 and origin .1. At distance .913579, source energy is
  `-.03424642540699738`, while the analytic native result is
  `-.034246449569663114`. Source force is `2.424416613023301`, versus
  analytic `2.424416504459309`. Reconstructing its actual floating-point
  grid and interpolation predicts both values within `4.45e-16`. A
  second distance gives the same independently predicted convention.
- `edip/multi` sets its screens to zero within 1e-6 of a. A deliberate
  zero-sigma sharp-screen control at `a-5e-7` gives source energy/force
  zero, while the strict analytic cutoff gives `-.7949943511195172` and
  `.006257062078269622`. Native matches the closed form. With ordinary
  positive screens, the exponentially small endpoint is suppressed.
- A right-angle control with tau=1e-30 has analytic angular energy 6e-61.
  The source's `1-exp(-y)` subtraction rounds it to zero. Native retains
  `6.000000000000083e-61`; source and native forces agree within
  `1.23e-45`. Native energy and force remain derivatives of the same
  analytic expression.
- A unit-rescaled control uses lengths 1e-10 and energies 1e-21 times
  the native reference. The source's absolute 1e-6 buffers then cover the
  whole interaction range and return zero energy and force. Native retains
  energy `-8.075292431226587e-22` and peak force `1.1105611241220285e-11`,
  matching the rescaled analytic model. It also keeps the exact analytic
  coordination taper inside c/a rather than the source's buffer near c.

The OPENMP analytic evaluator inherits these functions; its KOKKOS
variant uses the same absolute buffers and angular subtraction.

The source files and raw results are retained without modification.
The older grid evaluator is not treated as an exact analytic oracle.

## Validation and references

The [benchmark](../benchmarks/edip.py) and
[archive](../benchmarks/results/edip/README.md) contain 42 matched source
controls, 402 frames, the five audits, and 54 exact native continuations.
Controls cover separate pair/angular terms, changing coordination,
single/mixed elements, directed leg parameters, primitive orthogonal/
skewed images and NVE/NVT/NPT. Two static controls load the published
Si and SiC files and retain their original checksums.

Reduced-unit maximum energy, force and pressure differences are
`6.89e-15`, `2.60e-14` and `4.52e-16`. Published-file energy and force
errors are at most `7.11e-15` eV and `1.78e-14` eV/Angstrom, with virial
error `1.05e-13` eV. No source correction is applied to matched cases.

Seventy-two independent 110-digit environment/site-energy controls have
maximum scaled error `4.45e-16`. A tiny-angle analytic check agrees within
`1.38e-14` relative error. Tests check every Cartesian derivative and all
nine cell derivatives for separate/combined terms in both element tables,
primitive/supercell equivalence, coordination without penalties, aliases,
NULL mappings, resource/symmetry checks and deleted-input continuation.
Twenty-four additional native particle/bath controls continue exactly.
Two NVE timestep series have energy-drift ratios `3.9773` to `4.0002`.
A separate energy/length covariance check has maximum scaled energy,
force and virial error `2.67e-15`, bringing the independent total to 74.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_edip.rst),
[analytic source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_edip_multi.cpp),
[grid source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_edip.cpp),
[analytic OPENMP variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_edip_multi_omp.cpp), and
[analytic KOKKOS variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/pair_edip_multi_kokkos.cpp).
