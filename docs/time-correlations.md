# Time correlations, integration and Green-Kubo scaling

`time_correlations` measures correlations of a finite scalar/vector sample
series using every available time origin. `correlation_integral` integrates
those values on their uniform time grid. `green_kubo_conductivity` applies
thermal-conductivity scaling to Cartesian heat-current correlations.

```python
from matterweave import time_correlations, correlation_integral, green_kubo_conductivity

correlation = time_correlations(currents, max_lag=100, pairs='full',
                                sample_interval=.01, demean=True)
integral = correlation_integral(correlation)
conductivity = green_kubo_conductivity(correlation, temperature=.4, volume=512.)
print(correlation.counts, conductivity.isotropic)
```

Samples are a nonempty sequence of finite scalars or constant-width vector
rows. For zero-based input columns i,j and lag k,

    correlation_ij(k) = prefactor * sum(V_i(t)*V_j(t+k))/(N-k)

The second column is always sampled later. The mean uses N-k contributing
pairs separately at every lag, preserving correlation amplitude rather
than dividing by the zero-lag variance. Default max_lag=N-1 includes all
available lags. Explicit larger lags return count zero and zero placeholders,
following source warm-up output. These placeholders cannot be integrated
as measured data; integral/transport functions require positive counts at
every requested lag.

## Pair selections and centering

Named pair selections preserve source output order:

| pairs | Included column pairs |
|---|---|
| auto | (i,i), in input-column order |
| upper | i<j, in row order |
| lower | i>j, in row order |
| auto/upper | i<=j, in row order |
| auto/lower | i>=j, in row order |
| full | every (i,j), in row order |
| first | (0,j) for every column j |

An explicit sequence of distinct index pairs is also accepted. Scalar
input has one column; upper/lower therefore yield no correlation columns,
while retaining lag times and counts. All indices in native results and
explicit pair arguments are zero-based.

Set demean=True to remove the full-series mean of each column before
multiplication. Local offsets preserve small fluctuations about a large
common origin. The result retains removed centers and the demeaned flag.
Default demean=False follows source raw-correlation behavior. Finite
signed prefactor scales the correlation; it defaults to 1.

SeriesCorrelations contains columns, samples, pairs, lags, times, counts,
values, sample_interval, centers, demeaned and prefactor. values has one
row per lag and one column per pair. lags are sample-index differences;
times are lags*sample_interval in the user's time units. If input frames
were collected every Nevery simulation steps of duration dt, supply
sample_interval=Nevery*dt for a physical time integral.

## Integration and thermal conductivity

correlation_integral returns CorrelationIntegral with pairs, times and
cumulative trapezoidal values. The first integral row is zero. Optional
finite signed prefactor multiplies the integral. All rows must have
measured sample pairs and a uniform lag grid starting at zero.

For extensive heat current J, the conductivity tensor is

    conductivity_ij(t) = integral(<J_i(0)*J_j(t)>)/(boltzmann*T*T*volume)

This is the default extensive=True convention, matching unnormalized
[heat_flux](heat-flux.md) currents. For input already divided by volume,
set extensive=False; the multiplier is instead volume/(boltzmann*T*T).
Temperature, volume, boltzmann (default 1) and conversion (default 1)
must be finite and positive. conversion is an additional unit-conversion
multiplier. The function scales products before integration, so an
unscaled integral or T*T need not fit separately.

Default dimension=3 requires three Cartesian input columns. dimension=2
accepts two columns, or three with z pairs excluded. Existing pair order
is retained. ThermalConductivity exposes pairs, times, values and its
CorrelationIntegral, plus parameters and dimension. isotropic is the
average of available xx/yy/zz diagonal coefficients in three dimensions,
or xx/yy in two. It is None if any required diagonal pair is absent.
Cross-pair values remain separate; no symmetry is imposed on finite-series
data. Temperature, observation volume and statistical window are explicit
inputs to this estimator.

## Bounds, sample windows and continuation

Limits default to max_samples=1000000, max_columns=256, max_pairs=65536,
max_lags=1000000 and max_products=10000000. They bound input, output lag
rows/pairs, multiplication count and stored correlation entries. Guards
run before correlation products. A long input can use a smaller max_lag
or explicit pairs. Integration has its own max_products guard for its
cumulative sums. Invalid widths, pair indices, time intervals, budgets
or nonfinite data raise ValueError.

These functions process supplied samples; they do not install a sampling
or output scheduler. To reproduce source ave running, pass all collected
samples through the current output time. For ave one, pass the samples
from the previous output time through the current one, including their
shared endpoint. The first applicable sample is the first multiple of
Nevery at or after start. Source's fix group is ignored; native input is
already a set of global samples.

Trajectory checkpoints provide the future frames. Retain the earlier
current samples when correlating across a restart. Reconstructing the
same full series from that prefix and restored frames reproduces
correlations, integrals and conductivity exactly. This does not imply
that a trajectory checkpoint stores an independent correlation accumulator.

The [Python example](../examples/time_correlations.py) reads an optional
JSON list of scalar/vector samples. With no file it uses a synthetic
three-component series:

```sh
PYTHONPATH=. python3 examples/time_correlations.py --max-lag 20 --demean
PYTHONPATH=. python3 examples/time_correlations.py --input currents.json \
  --max-lag 100 --sample-interval .01 --temperature .4 --volume 512
```

## Source references and numerical conventions

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [ave/correlate manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_ave_correlate.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_ave_correlate.cpp)
- [trapezoidal variable integration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/variable.cpp)
- [heat-flux and Green-Kubo definitions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_heat_flux.rst)

Native named-pair order follows the implementation and printed file
headers. The manual's displayed inequalities for auto/upper and auto/lower
are opposite to its prose/order; native uses the actual source loops.
Source accumulation forms raw products and sums, then multiplies by
prefactor and divides by count. Native dimensional products/counts and
an exact-rational fallback retain finite normalized results when those
earlier operations overflow or underflow. The same strategy preserves
scaled conductivity when an intermediate integral or temperature square
cannot fit. Final unrepresentable requested results raise ValueError.

The source constructor requires Nfreq>=Nrepeat*Nevery for both averaging
modes. Its manual describes a weaker one-mode condition and no matching
running-mode restriction. The archive retains an actual source rejection;
native batch analysis has no Nfreq parameter. Source binary restarts do
not store this fix's accumulation. Native demeaning, explicit pairs,
work limits and transport result objects are analysis extensions.

The [validation archive](../benchmarks/results/time-correlations/README.md)
retains full-precision source correlation arrays, counts, trapezoidal
integrals and conductivity scaling for all seven pair selections and both
window modes, plus raw files/screens. It also includes separate range/
scheduling audits, 100-digit formulas, closed constant/ramp cases and
twelve exact trajectory-prefix continuation checks using recomputed
physical heat currents. Source text correlation files use limited output
precision; comparisons use its full-precision global array through thermo.
