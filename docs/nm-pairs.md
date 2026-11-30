# N-M wells and split-core Lennard-Jones tails

`NMPair` / `nm` implements the minimum-based N-M law. `SplitNMPair` /
`nm_split` uses that law below its minimum and a normalized 12-6 LJ tail
above it. Both expose energy, conservative force and full cell virial.

## Equations and the common minimum

With well depth epsilon, minimum length r0 and positive powers n and m:

```text
U_NM(r) = epsilon/(n-m) * (m*(r0/r)^n - n*(r0/r)^m)
F_NM(r) = epsilon*n*m/((n-m)*r) * ((r0/r)^n-(r0/r)^m)

U_split(r) = U_NM(r),                         r < r0
U_split(r) = epsilon*((r0/r)^12-2*(r0/r)^6),  r >= r0
```

Both pieces have energy -epsilon and zero force at r0. The split energy
and first derivative are continuous. Its curvature generally changes
from epsilon*n*m/r0^2 to 72*epsilon/r0^2 at the join. Length is the minimum
position, unlike sigma in `Mie` or ordinary LJ.

Positive powers may occur in either order, including n<m for softened
cores. Native also supports their removable equal-power limit:

```text
t = log(r0/r)
U_equal = epsilon*exp(m*t)*(m*t-1)
F_equal = epsilon*m*m*exp(m*t)*t/r
```

The implementation uses the stable constant-exponent Pirani kernel, with
logarithmic factors and expm1 near equal powers or the minimum. This
retains finite values without constructing divergent 1/(n-m) terms.

## Inputs, weights and continuation

Constructor order is epsilon, length, repulsive, attractive, cutoff,
followed by cutoff_mode, search and special_bonds. NMPair defaults are
.2, 1.1, 12, 6 and 3. SplitNMPair defaults to length `2**(1/6)`.
Epsilon is nonnegative; both powers, length and cutoff are positive.
Zero epsilon disables the interaction, including unused overlap geometry.
An active inverse-power overlap fails clearly. Units are the caller's
consistent energy and length units.

Cutoff modes none, energy_shift and force_shift apply to the entire
chosen energy. Force shifting subtracts the cutoff force and adds its
linear energy correction. Cutoff may lie on either side of the split
minimum. These are finite-range interactions; no homogeneous tail
correction is added. Compose a separate `Coulomb` or `Ewald` model for
the charge term in source nm/cut/coul/cut or nm/cut/coul/long.

Start with the [N-M example](../examples/nm.json) or
[split example](../examples/nm-split.json). Both support explicit
`RadialMixture` children and require every evaluated type pair; no unlike
mixing rule is inferred. Ordinary molecular weights use the LJ channel.
`PeriodicImages` supports complete self/image sums and
`ImageSpecialBonds` supplies explicitly translated molecular topology.
Point, spherical and aspherical NVE/NVT/NPT/Langevin runs preserve exact
checkpoint continuation.

Source `Pair Coeffs` or `PairIJ Coeffs` import is available through
`read_lammps_data(...).radial_pairs("nm/cut", cutoff=...)` or
`"nm/cut/split"`. Rows contain epsilon, r0, n, m and an optional cutoff;
supply a global cutoff when it is omitted. Put the same source style in
`lammps_coefficients` on a JSON radial_mixture. Both JSON potential forms
and staged protocols embed resolved coefficients in checkpoints.

## Source conventions and deliberate differences

References are the [N-M manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_nm.rst),
[base implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_nm_cut.cpp) and
[split implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_nm_cut_split.cpp).
The plain, finite-cutoff N-M energy and force match the source, including
its energy shift. The source divides by n-m at equal powers and produces
nonfinite forces; native evaluates the analytic limit above.

The source split branch uses `4*epsilon*(r^-12-r^-6)` above r0, with a
fixed numeric sigma of one. Its two pieces join continuously only when
r0=2^(1/6). Native scales the LJ tail to the chosen r0, so the same
minimum and zero slope hold for every length and unit scale. This is an
intentional difference for other r0 values, including imported files.

The source also subtracts an offset computed from the N-M expression at
the cutoff only on the core branch. Its LJ tail receives no shift. This
can introduce an energy jump at r0 even at the canonical length. Native
shifts both pieces by the same actual tail value. Source shift=yes on
the split style therefore differs from native energy_shift. The source
OPENMP, KOKKOS and GPU variants inspected use the same fixed tail and
core-only offset. No parent source was changed.

For example, at r0=1.3 with epsilon=.2, n=4, m=6, cutoff=3 and shift=yes,
the source energies immediately below/above the join are
-.1814921585733882 and -.13140338289200937, and its force above is
-.4479959859582284. Native gives -.19736031302181145 on both sides and a
force tending to zero. Separate archived controls predict these source
values directly from its two equations rather than treating the jump as
a matched conservative result.

## Measured validation

The [reproducible archive](../benchmarks/results/nm/README.md) records
80 matched source controls, 656 frames, 220 independent 120-digit radial
checks, 25 separate source convention audits and 120 exact continuations.
Matched split cases use the canonical length and no energy shift. The
source controls cover both power orders, soft fractional powers, typed
coefficients, molecular weights, NVE/NVT/NPT and primitive image sums.
Maximum energy, force and pressure errors are 2.34e-15, 1.98e-14 and
8.33e-17 in the matched reduced-unit cases.

Independent checks include adjacent floating-point exponents, the equal
limit, both sides of every split join, lengths .9 and 1.3 and unit scales
1e-200 and 1e200. Maximum scaled/relative error is 6.16e-14. Native
particle/bath controls cover all three cutoff modes and three particle
shapes, with 72 additional exact continuations. Six NVE refinements give
error ratios 3.99985 through 4.00001 on halving the time step. Tests also
check Cartesian forces, all nine affine cell derivatives, 64-cell image
identity, input validation and continuation after deleting source files.
