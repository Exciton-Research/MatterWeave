# Explicit core-Drude Thole screening

`TholeCorrection(cutoff, pairs, coefficients, damping=2.6, dielectric=1)`
adds source-compatible Thole screening to explicitly charged core/Drude
particles. It is a correction to a separate Coulomb model. `pairs` contains
`(core_ID,Drude_ID)` rows; each particle belongs to at most one pair.
Particles outside those rows are nonpolar. Each type has a single core,
Drude or nonpolar role. Charges remain ordinary State/Frame charges.

```python
from matterweave import Coulomb, HarmonicBonds, TholeCorrection

pairs = ((0,1),(2,3))
screening = TholeCorrection(3.5, pairs,
    ((1,1,.8),(1,2,.9),(2,2,1.1)))
coulomb = Coulomb(3.5, special_bonds=screening.special_bonds)
springs = HarmonicBonds(pairs, stiffness=4., length=0.)
potentials = (screening,coulomb,springs)
```

Here particle types are `(1,2,1,2)`. Supply explicit masses, coordinates,
velocities and core/Drude charges. Coefficients are
`(type,type,alpha[,damping[,cutoff[,scale]]])`. Polarizability, damping
and cutoff are positive and finite; scale is finite. Every evaluated
polarizable type pair requires an explicit row. There is no implicit
mixing. To reproduce source `lj/cut/thole/long` mixing, construct rows with
`alpha_ij=sqrt(alpha_i*alpha_j)` and `a_ij=(a_i+a_j)/2`. The largest
resolved cutoff sets the neighbor radius. Dielectric divides pair energy,
force and work, with Coulomb conversion constant one.

For each pair of polarizable centers outside their own oscillator,
let `Q_core=-q_D`, `Q_D=q_D`, `s=a/alpha^(1/3)`, `u=s*r`, and `w` be
the inherited molecular Coulomb weight. The correction inside its cutoff is

```text
U_corr = Q_i*Q_j*scale/(epsilon*r) * (1-w-(1+u/2)*exp(-u))
F_i = Q_i*Q_j*scale/(epsilon*r^3)
      * (1-w-(1+u+u^2/2)*exp(-u)) * (x_i-x_j)
```

This replaces the ordinary weighted induced-charge interaction by the
screened one; it does not multiply the correction by `w`. The correction
depends on the partner's Drude charge, even when a core has a different
net charge. Nonpolar centers and each oscillator's own pair contribute
no correction. Coincident active centers from different oscillators are
rejected. Cutoffs are unshifted, matching source `thole`, so truncating a
non-negligible tail introduces an energy discontinuity. Screening does
not remove all other short-range singularities from a complete model.

`DrudeSpecialBonds(bonds, lj, coul, pairs=...)` supplies inherited molecular
exclusions to the correction, ordinary Coulomb/Ewald/PPPM, and pair
repulsion. Its graph contains core/nonpolar molecular bonds. Optional own
oscillator bonds are stripped before finding shortest core paths. Other
bonds to Drude particles are rejected. Drude particles inherit their
core's 1-2/1-3/1-4 distances to other cores, Drudes and nonpolar centers;
their own core relation uses the first weight. Thus adding a Drude
particle does not increase molecular path lengths. `TholeCorrection`
constructs this topology from an ordinary `SpecialBonds` input or accepts
it explicitly. With no topology, only each own core/Drude pair is excluded.
Use its `special_bonds` in the other electric terms, as above.

Explicit spring energy is `k*(r-r0)^2/2`. `HarmonicBonds` and `TypedBonds`
now accept nonnegative stiffness and rest length. At `r0=0` the force is
`-k*(x_i-x_j)`, including zero force at coincidence. A zero-stiffness bond
has zero energy and force. Native spring stiffness is twice source
`bond_style harmonic` K. Finite positive-rest-length bonds still reject
coincident endpoints when their energy gradient is undefined.

These explicit particles use the normal mechanical degrees of freedom
and the ordinary integrators, baths, minimizer and pressure work.
Core/Drude springs, repulsion and complete electrostatics must be supplied
explicitly. The separate [DrudeLangevin](drude-baths.md) supplies hot
center/cold internal baths. Automatic charge/mass splitting, adiabatic
Drude relaxation, fitted parameter-file import and AMOEBA/HIPPO damping
remain unsupported.
It is separate from the [variational point-dipole models](induced-dipoles.md).
Native charge solvers reject a separate correction that would lie outside
their complete functional. Molecular correction uses nearest images and
does not support `PeriodicImages` or translated image graphs.

Run files use `thole`; all pair tables and topology are embedded in
checkpoints. Nested `special_bonds` objects use `pairs` for Drude inheritance.
The same optional `pairs` field is accepted in top-level molecular
exclusions; bonds collected from spring potentials are handled as above.
The [complete example](../examples/drude-thole.json) uses synthetic values.
Optimized pair checkpoints preserve the inherited topology as well.

The [benchmark](../benchmarks/drude_thole.py) compares unchanged source
DRUDE corrections and Coulomb overlays, including zero molecular weights,
typed scales/cutoffs, altered core charges and zero Drude charge.
NVE/NVT/selected-axis NPT controls compare complete trajectories and
same-state energy, forces and pressure. Three timestep refinements and
15 exact continuations complete the checks.
[Measurements and reproduction](../benchmarks/results/drude-thole/README.md).

References consulted: local `doc/src/pair_thole.rst`, `fix_drude.rst`,
`bond_harmonic.rst`, `src/DRUDE/pair_thole.cpp`, `fix_drude.cpp`,
`src/neighbor.cpp` and `src/MOLECULE/bond_harmonic.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Source Thole neighbors retain
zero-weight special pairs; the native correction likewise evaluates them.
The native explicit pair table, inheritance and energy conventions match
these source controls; the integrator does not infer a Drude force field.
