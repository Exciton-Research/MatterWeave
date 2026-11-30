# Modified Tersoff and MOD-C models

`TersoffModified` and `TersoffModifiedMixture` implement the source
`tersoff/mod` and `tersoff/mod/c` energy functions with analytic forces
and cell work. They add the smooth modified cutoff, a flexible angular
function, independent bond-order exponents and optional constant `c0`.

```python
from matterweave import TersoffModified, TersoffModifiedMixture

silicon = TersoffModified.from_file('Si.tersoff.mod', element='Si')
silicon_c = TersoffModified.from_file(
    'Si.tersoff.modc', element='Si', constant_term=True)
short_range = TersoffModifiedMixture.from_file(
    'GaN.streitz+tersoff.mod', type_elements=((1,'Ga'),(2,'N')))
```

Run files use `tersoff_modified` with `file` and `element`, or
`tersoff_modified_mixture` with `file` and `type_elements`.
`constant_term:true` selects a MOD-C file. The reader embeds every
coefficient; original files are unnecessary for checkpoint continuation.
GaN's distributed modified-Tersoff fit describes only its short-range
component and requires the corresponding fitted electrostatic component
for the complete ionic-covalent material model.

Within `R-D < r < R+D`, the cutoff is
`fc=.5-9/16*sin(x)-1/16*sin(3*x)`, `x=pi*(r-R)/(2*D)`.
It is one below and zero above, with continuous first and second
derivatives. The angular factor, for `q=(h-cos(theta))**2`, is
`g=c1+c2*q/(c3+q)*(1+c4*exp(-c5*q))`. Environment sums use
`fc(rik)*g*exp((lambda3*(rij-rik))**m)` for `m=1` or `3`.
Bond order is `(1+(beta*zeta)**eta)**(-1/(2*n))`, with independent
positive `eta` and `n`. Pair energy is the directed half sum of
`fc*(A*exp(-lambda1*r)-bond*B*exp(-lambda2*r)+c0)`.
The constant term changes forces within the cutoff taper as well as
energies; it is included in all work and persistence paths.

Source file rows have three ordered element labels followed by
`m lambda3 h eta beta lambda2 B R D lambda1 A n c1 c2 c3 c4 c5`
and optional final `c0`. Native mixture rows accept either length;
missing `c0` becomes zero in the embedded representation. Every active
ordered triplet is required. Pair-only exponents may be zero in pure
angular records because they are not used there.

The native model requires positive `eta,n,R,D,c3`, nonnegative
`beta,lambda1,lambda2,A,B,c1,c2,c4,c5`, and finite `h,lambda3,c0`.
These bounds keep the angular denominator positive and bond-order input
nonnegative. Native bond order uses the analytic logarithmic expression
without source asymptotic truncation, and environment exponentials are
not clipped at the source's saturation bounds. Evaluations must remain
finite. These choices retain energy derivatives in the supported range.

Coefficients use explicit consistent units. Distributed files use eV
and Angstrom; native temperature is in energy units and masses must
match the chosen time unit. The [source comparison](../benchmarks/tersoff_modified.py)
converts metal masses, kelvin temperatures and bar pressures explicitly.
Minimum-image half-face cutoff limits apply. Native `None`/JSON `null`
mappings omit central and neighbor terms; see [ignored types](covalent-null.md).
[ShiftedTersoff](shifted-tersoff.md) supplies source bond-length shifts.
Multiple-image reactive graphs require separate support.
The model works with serial/array evaluation, minimization, all native
ensembles, protocols and exact checkpoints.

Validation includes source Si MOD, Si MOD-C and GaN short-range
coefficients, independent directed-energy formulas, Cartesian/cell
derivatives, observable nonzero-`c0` effects and fixed-duration NVE/NPT
energy refinement. [Measurements and reproduction](../benchmarks/results/tersoff-modified/README.md).
References consulted: local `doc/src/pair_tersoff_mod.rst`,
`src/MANYBODY/pair_tersoff_mod.cpp`, `pair_tersoff_mod.h`,
`pair_tersoff_mod_c.cpp`, `pair_tersoff.cpp` and the three fitted files
at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
