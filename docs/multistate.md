# Multistate energies and MBAR free energies

`multistate_energies` evaluates explicit native model states at one immutable
physical configuration. `multistate_free_energy` solves the multistate
Bennett acceptance ratio (MBAR) estimating equations on pooled reduced
potential data. Both use only the standard library.

```python
from dataclasses import replace
from matterweave import SoftCoreLennardJones, multistate_energies

pair = SoftCoreLennardJones(activation=.3)
models = [(replace(pair, activation=value),) for value in (0., .2, .7, 1.)]
observation = multistate_energies(state, models, temperature=.7)
print(observation.reduced_potentials)
```

Each model state is an explicit sequence of potentials, including complete
typed mixtures, reciprocal terms or periodic image sums. An optional
`charges_by_state` supplies a physical charge row for each target state;
a `None` row uses the original physical charges. The original positions,
cell, masses, types, charges, velocities, orientations and angular momenta
remain unchanged. The returned `MultistateObservation` contains energies,
reduced potentials, temperature, Boltzmann constant and reference choice.

The default reduced potential is `U_k/(boltzmann*temperature)`. An optional
integer `reference` instead returns `(U_k-U_reference)/kT`. This common
per-snapshot offset leaves MBAR differences unchanged and preserves small
component changes beneath a large common background. The raw energies
remain available. Temperature and Boltzmann constant are positive, with
`boltzmann=1` by default. All requested outputs must fit finite floats.
At least two target states are required; the default `max_states` is 128.

Collect a vector at every retained snapshot from each sampling ensemble.
The solver expects `reduced_potentials[k][n]`, with target state `k` in
rows and all pooled snapshots `n` in columns:

```python
from matterweave import multistate_free_energy

result = multistate_free_energy(reduced_potentials, sample_counts,
                                temperature=.7)
print(result.free_energies)
```

`sample_counts[k]` counts configurations sampled from state `k`; their sum
must equal the common row length. Zero counts allow unsampled target states,
provided at least one state supplies samples. The columns can be pooled in
any common order. Source `u_kln` arrays must first combine their sampling
state/sample axes into this shared column axis.

With reduced inputs `u_kn`, MBAR solves

```text
f_i = -log(sum_n exp(-u_in) / sum_k N_k*exp(f_k-u_kn))
```

Native uses logarithmic sums and removes common per-column offsets. One
sampled state has a direct solution, including unsampled targets. Two sampled
states use a bracketed scalar count equation with stable complementary
probabilities. Its bracket half-width must be at most `tolerance` (default
`1e-10`). This remains meaningful when tiny overlap makes an ordinary
self-consistent update round to zero far from the solution.

With three or more sampled states, self-consistent updates are supplemented
by a Newton correction from the occupancy gradient and overlap Hessian.
Convergence requires that correction to meet the tolerance; a small update
alone is insufficient. Decimal precision adapts to the inputs and unresolved
overlap, up to at least 2048 digits. Numerically unresolved overlap raises
`ValueError` rather than returning a falsely converged result. Exceeding
`max_iterations` (default 10,000) also reports an error. The first sampled
state fixes the internal gauge; final values use the requested reference
(default zero), including an unsampled reference. Nonrepresentable outputs fail.

`MultistateFreeEnergy` contains reduced and physical free-energy vectors,
sample counts, reference, iteration count, convergence residual, temperature
and Boltzmann constant. Physical results multiply by the supplied `kT`;
input reduced potentials must already use the intended ensemble convention.
The residual is the scalar bracket half-width for two sampled states, the
largest Newton correction for three or more, or zero for the direct solution.
The supplied temperature is a reporting conversion, and does not rescale
the input matrix. Pressure-volume or chemical-potential terms, if required,
must be included explicitly in the reduced input data.

Limits default to 128 states, one million samples and one million matrix
values. Inputs are read with bounded iteration. `max_states`, `max_samples`,
and `max_values` can be set explicitly along with the iteration budget.

These functions add no checkpoint phase. Retain and resume the physical
trajectory normally; evaluations do not perform dynamics or random draws.
The solver does not calculate uncertainty, remove equilibration, decorrelate
samples or assess the statistical adequacy of ensemble overlap. Its numerical
overlap resolution check is not a sampling-quality estimate. Poorly overlapping
states may require more informative sampling. Use the iteration result as a
numerical solution of the supplied data, with sampling assessed separately.

## References and validation

The source reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[compute mbar manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_mbar.rst),
[compute_mbar.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/compute_mbar.cpp), and
[source analysis workflow](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/fep/mbar.py).
The native estimating equation and iteration follow equations 11 and 25 of
[Shirts and Chodera (2008)](https://arxiv.org/html/0801.1426v3), including
zero-sample targets and the arbitrary reference constant.

Source mutates extracted parameters and then restores physical state.
Native evaluates explicit immutable models. Source scans absolute parameter
grids; native target models likewise contain absolute parameters. Every
supplied native energy contribution is included, so match source pair and
charge-dependent reciprocal terms explicitly when comparing. No tail term,
source wildcard assignment, automatic statistical preprocessing, or external
MBAR dependency is added. The native solver is independently checked against
exact finite-state partition functions and its two-state BAR reduction.

```sh
PYTHONPATH=. python3 -m benchmarks.multistate \
  --lmp build/reference-fep/lmp --out /tmp/multistate-results
```

The [saved benchmark](../benchmarks/results/multistate/README.md) compares
source multistate vectors, retained reference forces and trajectories for
LJ activation, nonlinear Morse alpha and physical charge changes. It covers
compact and explicit grids, two temperatures, supported energy shifts,
orthogonal and tilted cells, exact physical continuation, and independent
two-to-four-state partition functions.
