# Coupled spherical torsion and bending

`SphericalDihedrals` / `spherical_dihedrals` implements source
`dihedral_style spherical`:

```text
U = sum C*[u-cos(K*(phi-a))]
         *[v-cos(L*(theta1-b))]*[w-cos(M*(theta2-c))]
```

Topology rows are `(i,j,k,l,type)`. Coefficients are `(type,terms)`, with
each term `(C,K,a,u,L,b,v,M,c,w)`. All shifts use native radians. Phi is the
proper signed torsion mapped into `[0,2*pi)`; theta1 and theta2 are the
central bond angles i-j-k and j-k-l. Coefficients, offsets and frequencies
may be signed finite real numbers. Reversing a row swaps the two bending
roles; asymmetric reversed rows remain distinct and can coexist.

Analytic generalized angular forces are projected onto Cartesian bond
gradients. All three bond vectors use molecular minimum images. The model
conserves center momentum and angular momentum and provides complete cell
work. Since energy depends only on directions, isotropic virial trace is
zero. Stable trigonometric factors preserve small energy differences near
cosine extrema. Constant and identically zero terms bypass unused geometry.

## Collinear and periodic limits

Smooth sine-weighted torsion terms use direct vector identities instead of
dividing by vanishing plane normals. For example, multiplying a shifted
first-harmonic torsion by `sin(theta1)*sin(theta2)` permits an analytic
dot/triple-product evaluation. With zero torsional offset this extends
smoothly through either collinear plane. A single sine-weighted bend also
has a smooth limit when the other plane is defined and the torsional
offset is zero. Vanishing quadratic factors and constant/pure-bending
limits are handled separately.

A nonzero constant times one vanishing sine generally has a directional
cusp; native rejects it. Undefined bare torsions, nonstationary collinear
bending forces and active zero-length bonds also fail explicitly. Fractional
torsional frequencies follow the source branch away from zero; their
periodic branch has an undefined force and fails at exactly zero. Integer
torsional frequencies give ordinary periodic potentials. These checks
preserve genuine smooth limits without assigning arbitrary plane directions.

## Inputs and continuation

The [runnable example](../examples/spherical-dihedrals.json) imports source
topology and coefficient rows. Source rows are `type N` followed by N
ten-value terms; only the three shifts a,b,c are converted from degrees.
Both JSON forms accept explicit or imported terms and selected topology
types. Saved protocols/checkpoints embed all parameters, preserve endpoint
order and continue after the original inputs are removed. Point, sphere
and body NVE/NVT/NPT/Langevin dynamics support exact continuation.

## Validation and source conventions

The [benchmark](../benchmarks/spherical_dihedrals.py) and
[archived results](../benchmarks/results/spherical-dihedrals/README.md)
retain 46 source controls, 190 frames and 60 exact native continuations.
Four profiles cover signed multi-term coupling, smooth sine weights,
combined torsion/bend terms and fractional frequencies. Controls include
NVE/NVT/NPT, torsion and bend scans, asymmetric reversal, winding, pure
bending and constant energies. Sixty-four independent energy/angular-work
checks verify all three generalized forces, with maximum error below
`3.9e-16`. Tests additionally verify every Cartesian/affine derivative,
momentum, analytic collinear limits, large phases and deleted-file protocols.

Two source conventions are documented explicitly:

* Source passes `xj-xi` to a virial tally expecting `xi-xj`, giving a
  wrong first-bond moment. Benchmark pressure comparisons add the
  independently reconstructed `2*(xi-xj) outer F_i` correction. Raw
  pressure and per-frame corrections remain archived; energy, force and
  trajectories are uncorrected. The OpenMP and KOKKOS source variants use
  the same sign. The archived executable is serial.
* At a smooth collinear sine-weighted limit source returns zero force,
  while native force `.699867003745` agrees with the energy derivative
  within `3.1e-11`. Three unchanged source decks retain that audit. Native
  evaluates the smooth vector limit rather than the undefined plane angle.

Native NVE drift converges at second order for all four profiles. Parent
LAMMPS source code is unchanged. Both the
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_spherical.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/dihedral_spherical.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
