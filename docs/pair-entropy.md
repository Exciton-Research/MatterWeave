# Local pair entropy

`pair_entropy` calculates a Gaussian-smoothed two-body entropy fingerprint
without a force field or NumPy. It distinguishes radial environments
without assuming a crystal structure. Its returned values have units of
the Boltzmann constant, k_B, and are nonpositive apart from roundoff.

```python
from matterweave import pair_entropy

result = pair_entropy(state, sigma=0.2, cutoff=2.8)
local = pair_entropy(state, 0.2, 2.8, local=True,
                     density_cutoff=3.3, average_cutoff=1.7)
print(result.values, local.values)
```

The [example](../examples/pair_entropy.py) analyzes an FCC crystal or
coordinates in a native JSON input:

```sh
python3 examples/pair_entropy.py --out entropy.json
python3 examples/pair_entropy.py --input examples/snap.json \
  --sigma 0.2 --cutoff 2.8 --local --density-cutoff 3.3 --average-cutoff 1.7
```

## Definition and discrete source convention

For each center, Gaussian smoothing gives

```text
g_i(r) = sum_j exp(-(r-r_ij)^2/(2*sigma^2))
         / (4*pi*rho*r^2*sqrt(2*pi)*sigma)
s_i/k_B = -2*pi*rho * integral (g*log(g)-g+1)*r^2 dr
```

Neighbors lie strictly inside cutoff. Following the source implementation,
sigma is both the Gaussian width and the quadrature spacing. The grid has
floor(cutoff/sigma)+1 points, from zero through floor(cutoff/sigma)*sigma.
Thus its integration endpoint can be smaller than cutoff. Each neighbor
contributes only to bins floor(r_ij/sigma)-3 through floor(r_ij/sigma)+3,
clipped to this grid. The integral uses the trapezoid rule. For g<1e-10,
the source replaces g*log(g)-g+1 by one; native preserves that convention.

The finite kernel window jumps when a neighbor crosses an integer radial
bin. Coordinates that differ by roundoff can therefore give a small finite
change, including between symmetry-equivalent sites. This is an inherited
discrete estimator, rather than a smooth energy suitable for force
calculation. Choose sigma away from exact lattice commensurabilities when
comparing implementations. The archive retains an HCP boundary case with
a 0.00177 source/native difference; ordinary controls avoid those boundaries.

At r=0 the displayed g(r) is singular. Source arithmetic becomes nonfinite
if a neighbor contributes to its zero bin, because it multiplies an
infinite integrand by zero. Native explicitly omits that quadrature sample
and assigns it zero. This makes short-bond and overlap inputs finite. It
does not evaluate the singular mathematical endpoint. With sigma>cutoff
the grid contains only zero, so this discrete estimate is zero. For
well-resolved ordinary controls, the source zero sample is already zero.
The same zero-bin arithmetic appears in its OPENMP and KOKKOS variants.

## Density, averaging and center groups

By default rho is the primary particle count divided by cell volume,
including particles outside the selected center group. Open systems can
supply an explicit positive `density`; otherwise a cell is required.
There is no element-dependent density or finite-population correction.
This is a three-dimensional estimator, including for partly open cells.

`local=True` instead uses the number of neighbors strictly inside
density_cutoff divided by the volume of that sphere. Its default is cutoff.
It must contain both smoothing and averaging neighborhoods. An empty local
density neighborhood has entropy zero. Explicit global density and local
density settings are mutually exclusive.

Source local density uses the active pair neighbor-list radius, including
its skin. To reproduce it, set density_cutoff to pair force cutoff plus
skin and provide complete images if needed. Native keeps this choice
explicit so that changing an unrelated force field or neighbor skin does
not silently change the fingerprint.

With `average_cutoff` supplied, values average the center and every
neighbor inside that strict radius, including centers outside `ids`.
Zero is allowed and retains only the center. All raw atomic entropies are
then calculated to supply the average. Otherwise only selected centers
are calculated. Output `values` is zero outside the selected group.

`PairEntropy` exposes primary ids, values, raw_values, neighbor_counts
inside the smoothing cutoff, density_counts inside the local density
radius (zero for global density), scaled_densities=rho*sigma^3, the
quadrature radii and sigma. Raw values and metadata are available for all
calculated centers, including unselected neighbors needed for averaging.

## Images, exclusions and numerical limits

`images`, `special_bonds`, `search`, `max_images` and `max_pairs` follow
[snapshot analysis](structure.md). Default nearest images obey the
half-cell rule for every requested neighborhood. `images=True` retains
all physical copies, including self images. Primitive crystal fingerprints
then agree with their supercells. A molecular pair excluded in both LJ
and Coulomb channels is omitted; any nonzero factor retains the whole
neighbor. Complete images require image-specific topology for exclusions.

Calculation uses dimensionless distances and rho*sigma^3, preserving
uniform length changes through scales 1e-200 to 1e200 when these ratios
are representable. Stable algebra evaluates g*log(g)-g+1 near g=1.
Skew-cell distance and face-height calculations also use scaled norms
when their ordinary squared norms underflow or overflow. Ordinary cell
calculations retain their existing arithmetic and checkpoint behavior.

Default limits are max_images=100000, max_pairs=1000000,
max_bins=100000 and max_terms=1000000. The work limit includes radial
integration across calculated centers and Gaussian-bin contributions.
Invalid groups, density modes, widths, cutoffs and resource settings fail
clearly. Densities and scaled radial products must be representable.

## Source references and validation

Conventions were checked against the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_entropy_atom.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_entropy_atom.cpp),
[OPENMP variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/compute_entropy_atom_omp.cpp)
and [KOKKOS variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/compute_entropy_atom_kokkos.cpp).
The [benchmark](../benchmarks/pair_entropy.py) retains raw inputs, dumps,
native values and [results](../benchmarks/results/pair-entropy/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.pair_entropy --lmp /path/to/lmp \
  --out benchmarks/results/pair-entropy
```

Controls cover global and local density, averaging, groups, explicit
density radii, empty shells and primitive FCC/BCC/HCP cells. Independent
80-digit quadrature constructs g(r) directly. Empty neighborhoods have a
closed discrete sum and show second-order convergence to the continuum
integral. Tests also check near-unity cancellation, kernel-window
boundaries, exclusions, rotations, extreme length units and skew-cell
geometry against direct lattice enumeration. Point, sphere and body
trajectories in four baths retain identical entropy observables after
checkpoint continuation.
