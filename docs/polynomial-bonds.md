# GROMOS and quartic/exponential bonds

`GromosBonds` / `gromos_bonds` implements source `bond_style gromos`:

```text
U = K*(r^2-r0^2)^2
F_radial = -4*K*r*(r^2-r0^2)
```

Bond rows are `(i,j,type)` and coefficients are `(type,K,r0)`. The source
quarter factor is already included in K; native applies no additional
factor. Signed finite K and reference lengths are accepted. Positive and
negative reference lengths have identical energies. The difference of
squares is evaluated as `(r-abs(r0))*(r+abs(r0))` to preserve small
energies close to equilibrium. At overlap the finite energy has zero force.

`QuarticExponentialBonds` / `quartic_exp_bonds` implements `quartic/exp`:

```text
d = r-r0
U = K2*d^2 + K3*d^3 + K4*d^4 + A*exp(-r/B)
```

Coefficients are `(type,r0,K2,K3,K4,A,B)`. All values may be signed and
must be finite. B must be nonzero if A is active. A=0 disables the
exponential entirely, allowing B=0. The quartic coefficients have no extra
half factor. With K3=K4=A=0, the equivalent native harmonic stiffness is
`2*K2`. Signed negative B permits a growing exponential as in the source.

Analytic radial forces and full cell work use minimum-image bonds.
Exponential evaluation combines amplitude and exponent logarithmically at
extreme exponents, retaining finite results when separate evaluation
would underflow or overflow. Inactive polynomial terms avoid unnecessary
powers. Nonfinite results fail explicitly. Overlapping quartic bonds with
nonzero radial slope are Cartesian cusps and fail; stationary overlaps
retain their finite energy and zero force.

## Import and continuation

The [GROMOS example](../examples/gromos-bonds.json) and
[quartic/exponential example](../examples/quartic-exp-bonds.json) import
source topology and coefficient rows. Native and source coefficient units
agree without conversion. Both JSON forms support explicit or imported
rows and selected topology types. Bond topology supplies automatic
molecular pair exclusions. Checkpoints and protocols embed all imported
parameters and continue after input files are removed. Point, sphere and
body particles support NVE, NVT, NPT and Langevin.

## Validation and source references

The [benchmark](../benchmarks/polynomial_bonds.py) and
[archived results](../benchmarks/results/polynomial-bonds/README.md) retain
64 matched source controls and 280 frames. Six profiles cover signed
coefficients, negative references, disabled and growing exponentials,
distance scans, wound bonds and stationary overlaps. Sixty independent
100-digit energy/force checks include the nearest floating-point lengths
on either side of equilibrium. Twenty-four additional native ensembles
include finite particles and Langevin. All 42 dynamic controls continue
exactly, and NVE drift ratios approach four for both models.

Two unchanged source audits record intentional numerical/domain behavior:
at A=`1e300`, B=1, r=800, source evaluates zero while native energy
`3.6678745841776e-48` agrees with a 100-digit exponential within `2.37e-14`
relative error. A nonstationary quartic overlap gives zero source force
despite analytic radial force `2.86601142857`; native rejects the cusp.
Matched controls use raw source energy, force and pressure without
corrections. No parent source is changed.

Both manuals and implementations were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[GROMOS manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_gromos.rst),
[source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/bond_gromos.cpp),
[quartic/exponential manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_quartic_exp.rst),
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/bond_quartic_exp.cpp).
