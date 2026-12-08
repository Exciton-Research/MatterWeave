# Physics demonstrations for the software paper

The fixed package-physics campaign completed **68 fresh cases** and 32
additional conservative branches. It adds interacting-fluid structure and
response, polymer conformational evolution, frictional collision mechanics,
and nonlinear field alignment. These address physical observables beyond
short execution and restart checks.

The [protocol](../benchmarks/package-physics-protocol.json) fixes all states,
seeds, durations, observables and analytic references before execution.
The [complete results](../benchmarks/results/package-physics-v1/results.json),
[case summaries](../benchmarks/results/package-physics-v1/cases.csv) and
[all sampled scalar traces](../benchmarks/results/package-physics-v1/traces.csv)
retain every completed case. No case or interval was removed on the basis
of its outcome. Full final checkpoints and original run records remain local
under `build/package-physics-v1-runs/`. An initial launcher attempt failed
before any case ran because the sandbox disallowed a forkserver socket;
the collector then used Python's spawn process mode with the same fixed design.

![Measured responses in four physical model families](media/package-physics/physics-overview.png)

[Vector figure](media/package-physics/physics-overview.pdf).
Error bars and shaded bands are approximate pointwise 95% Student intervals
across four independently seeded runs, using three degrees of freedom.
Correlated samples within a trajectory are not counted as independent
replicas. Timewise bands are not simultaneous confidence bands. Collision
measurements are deterministic controls with no statistical intervals.

## Interacting-fluid structure and response

Sixteen runs use 108 Lennard-Jones particles with epsilon, sigma and mass
equal to one, density 0.4 or 0.8, and target temperature 0.8 or 1.5. The
cutoff is 2.5 with linear force shifting. Each state has four seeded,
jittered FCC preparations with independently seeded velocities and baths.
The Langevin damping time is 0.5; mean random force is removed, and reported
temperature uses `3*N-3` translational degrees of freedom. Each run uses
1,000 warm-up steps and 2,000 measurement steps at timestep 0.004, with
measurements every 20 steps. This is a finite preparation and observation
window, not a demonstrated equilibration criterion.

| Density | Target temperature | Measured temperature, 95% interval | Pressure, 95% interval |
| --- | --- | --- | --- |
| 0.4 | 0.8 | 0.80175 [0.78461, 0.81889] | -0.020326 [-0.036198, -0.0044529] |
| 0.4 | 1.5 | 1.4793 [1.4330, 1.5255] | 0.54419 [0.46322, 0.62516] |
| 0.8 | 0.8 | 0.78771 [0.77287, 0.80255] | 1.0353 [0.89194, 1.1787] |
| 0.8 | 1.5 | 1.5190 [1.4479, 1.5901] | 4.4683 [4.1977, 4.7389] |

Pressure and pair structure respond to the specified density and temperature.
The low-temperature, lower-density negative pressure is retained. These small,
short trajectories do not establish coexistence, phase boundaries, a stable
liquid state at every target, or agreement with a measured material EOS.

Pair histograms use unordered pairs and finite-N ideal-gas shell normalization
`N*(N-1)*shell_volume/(2*V)`. They are accumulated below the minimum-image
half-box distance. Coordination below distance 1.5 ranges from about 5.46
to 11.38 across the four sampled states. The full radial distributions and
replica variations are retained in the results.

![Fluid structure and energy-conservation controls](media/package-physics/structure-conservation.png)

[Vector figure](media/package-physics/structure-conservation.pdf).
From each final thermostatted state, two NVE branches run for the same
duration of 2.0 with timesteps 0.004 and 0.002. Across the sixteen common
starting states, halving the timestep reduces the maximum energy change per
particle by factors 3.2869--4.4719. The largest errors are 0.00152813 and
0.000383273 respectively. This is a two-timestep numerical control for these
states, not a fitted convergence order or a sampling-convergence result.
These 32 branches reuse sixteen states and do not add independent preparations.

## Polymer conformational evolution

Eight runs use eight chains of eight beads at density 0.85, with the
existing WCA/FENE Hamiltonian and shuffled-lattice initialization. Four
seeded preparations are used at each target temperature, 0.8 and 1.2.
Langevin damping is 0.5. At timestep 0.005, 1,000 warm-up steps precede
4,000 measurement steps. Chain coordinates are unwrapped through their
bonds before computing gyration and end-to-end vectors.

| Target temperature | Mean squared gyration radius, 95% interval | End-to-end memory at measurement time 20, 95% interval |
| --- | --- | --- |
| 0.8 | 1.3493 [1.2295, 1.4692] | 0.91717 [0.093601, 1.7407] |
| 1.2 | 1.3301 [1.2590, 1.4011] | 0.68087 [0.42309, 0.93865] |

Memory is `sum_chains R(t).R(0) / sum_chains |R(0)|^2`, with the time origin
at the end of warm-up. Its denominator is fixed by that run's starting
conformations; an individual value can exceed one. Both finite-window
memory intervals remain above zero. The two temperature intervals overlap,
so a difference in relaxation rates is not resolved by this experiment.
Late-minus-early gyration intervals also include zero; that does not prove
equilibration. No relaxation time is fitted, and no entangled-chain or
chemically specific polymer interpretation is assigned.

## Frictional collision mechanics

Thirty-two deterministic two-sphere collisions cross two incoming speeds,
two tangential/normal speed ratios, two friction coefficients, two normal
damping coefficients and two timesteps. Unit masses and radii 0.5 use
Hooke normal stiffness 100, tangential damping 4, and no shear-history
spring. The overlap lever arm is selected to conserve combined orbital and
spin angular momentum. The normal damping is not clipped. Each run lasts
0.8 reduced time units; all final separations exceed the contact distance.

For a head-on collision, the independently evaluated damped-contact solution is
`e = exp(-gamma*pi/(2*sqrt(2*k-gamma^2/4)))` for these equal unit masses.
The maximum absolute restitution error is 0.000680752 at timestep 0.0005
and 0.000469440 at timestep 0.00025. These two points do not establish an
asymptotic order for contact creation and destruction.

Oblique frictional cases transfer translational motion into spin. Across
the complete grid, mechanical energy loss ranges from -0.0000102395 to
0.593321 of the initial energy. The small negative loss is an integration
error in nominally elastic controls, not energy generation by a physical
model. The maximum change in combined orbital and spin angular momentum
is approximately `4.33e-14`. The [contact convention guide](sphere-contacts.md)
explains stored elastic energy and the chosen lever arm; classic source
conventions are documented separately. [LAMMPS contact reference](https://docs.lammps.org/pair_gran.html).

## Nonlinear orientational response

Twelve runs contain eight independent spherical rigid dipoles with moment
0.5, temperature 0.2 and uniform field 0, 0.2 or 1.0. Equal semiaxes 0.5
give moment of inertia 0.1. Random orientations and angular momenta are
seeded independently. Rotational Langevin damping uses `angmom=1` and damping
time 0.3. There are no pair interactions in this controlled rotor study.
Each run uses 2,000 warm-up and 8,000 measurement steps at timestep 0.002.

The canonical angular partition function is proportional to
`sinh(alpha)/alpha`, where `alpha=mu*E/T`. Differentiating its logarithm gives
the analytic mean alignment `coth(alpha)-1/alpha`, with zero-field limit zero.

| Field | Measured mean alignment, 95% interval | Analytic canonical alignment |
| --- | --- | --- |
| 0 | -0.022764 [-0.19963, 0.15410] | 0 |
| 0.2 | 0.13833 [0.075987, 0.20068] | 0.16395 |
| 1.0 | 0.59320 [0.56407, 0.62232] | 0.61357 |

All three pointwise intervals contain the corresponding canonical value.
This is consistency within the measured uncertainty, not evidence of exact
canonical sampling, calibrated coverage, collective polarization, a phase
transition or a dipolar-fluid equation of state. The
[dipole guide](dipoles.md) specifies orientation, field and torque conventions.

## Reproduce and scope

From the engine checkout with NumPy installed, use a new output directory.
Plot generation additionally requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=. \
python3 -m benchmarks.package_physics --out build/package-physics-new --workers 6
python3 -m benchmarks.analyze_package_physics \
  --data build/package-physics-new --out build/package-physics-new-summary \
  --figures build/package-physics-new-figures
```

The collector checks that runtime modules and the fixed protocol are unchanged
during the campaign. The analyzer requires every planned case and verifies
the original scalar and checkpoint hashes before summarizing. It does not
rerun simulations, fit potential parameters, discard unfavorable results or
assign new author approval. Longer and larger studies, independent timestep
checks of the stochastic observables, and comparison with other engines
remain separate work.
