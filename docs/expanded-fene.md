# Shifted FENE polymer bonds

`ExpandedFENEBonds` / `expanded_fene_bonds` supplies typed nonlinear polymer
bonds with a radial bead-size shift. Topology rows are `(i,j,type)`;
coefficient rows are `(type,K,R0,epsilon,sigma,shift)`. Python uses particle
IDs, while JSON uses zero-based particle rows. Parameters remain in the
caller's native distance/energy units. K, R0 and sigma are positive;
epsilon is nonnegative and shift can have either sign.

With `q=r-shift`, the bond energy is

```text
U_FENE = -K*R0^2/2 * log(1-q^2/R0^2)
U_WCA  = 4*epsilon*((sigma/q)^12-(sigma/q)^6)+epsilon
```

The WCA term acts only for `abs(q)<2^(1/6)*sigma`. Both terms use the same
shift, including its signed radial force derivative; the Cartesian force
also retains the actual center distance r. No extra one-half factor is
applied to imported coefficients. Zero shift recovers the existing FENE law.
The formal negative-q branch of the source equation is retained as well.

```json
"potentials":[
  {"style":"expanded_fene_bonds", "bonds":[[0,1,1],[1,2,2]],
   "coefficients":[[1,3,1.8,0.2,0.7,0.25],[2,2,1.6,0.1,0.6,-0.15]]},
  {"style":"lennard_jones", "epsilon":0.1, "sigma":0.4, "cutoff":2.5}
],
"special_bonds":{"lj":[0,1,1],"coul":[0,1,1]}
```

Bonded edges automatically supply the run-file exclusion graph when
`special_bonds` is selected. Exclusions are explicit and affect companion
nonbonded interactions; they do not scale the bond energy. The source's
usual `special_bonds fene` choice corresponds to the written 0/1/1 weights.
For data import, select `"topology":"system"` and
`"lammps_coefficients":"fene/expand"`; all five source parameters are
retained without conversion. Other coefficient conventions are rejected.

The mathematical logarithm requires `abs(q)<R0`; native evaluation rejects
the boundary and points beyond it. Positive epsilon also requires nonzero
q. With epsilon zero, q=0 has zero force and energy. Coincident centers
are accepted only for the smooth unshifted, nonrepulsive limit; otherwise
their Cartesian force direction is undefined.

The pinned source clamps the logarithm argument to 0.1 before its eventual
bond-length error. Native evaluation differentiates the stated logarithmic
energy throughout its valid domain instead. Source comparisons stay where
the logarithm argument is at least 0.1. Native also avoids the source's
zero-times-infinity expression for epsilon=0 at q=0.

## Validation and references

[Archived benchmark](../benchmarks/results/expanded-fene/README.md) compares
16 source controls, 176 frames and 24 exact NVE/NVT/NPT continuations.
Two bond types and an excluded nonbonded LJ companion are compared in
orthogonal, triclinic, partly periodic and open cells. Maximum trajectory
force/energy differences are 9.38e-13/3.91e-14; identical-coordinate force
differences are below 2.56e-13. Independent signed radial energy/force sums
agree within 1.34e-15/2.23e-15. Four energy refinements produce drift ratios
between 3.9976 and 4.0023 when halving the timestep. Tests additionally check
Cartesian/affine derivatives, arbitrary IDs, periodic translations, valid
and invalid domains, zero repulsion, the unshifted limit, data coefficients,
automatic molecular exclusions and restart after deleting input files.

References: [LAMMPS fene/expand manual](https://docs.lammps.org/bond_fene_expand.html)
and `src/MOLECULE/bond_fene_expand.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
