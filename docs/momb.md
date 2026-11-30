# MOMB Morse and damped dispersion pairs

`MOMB` / `momb` adds the radial Morse-plus-Grimme interaction used by the
Many-Body Metal-Organic force field. It supplies this pair contribution;
other force-field terms and electrostatics are composed separately.
Parameters use consistent native energy/length units, with no inferred
conversion.

```text
t = exp(-alpha*(r-length))
L = 1/(1+exp(-damping*(r/radius-1)))
U = depth*(t*t-2*t)-scale*dispersion*L/r^6
F_dispersion = scale*dispersion*L/r^7
               *(damping*r/radius*(1-L)-6)
```

Constructor order is depth, alpha, length, dispersion, radius, cutoff,
scale, damping. Defaults are .2, 2, 1.1, .1, 1.5, 3.5, .75 and 20.
Depth, alpha, dispersion, scale and damping are nonnegative. Radius and
cutoff are positive; length is any finite value. Dispersion has dimensions
energy times length to the sixth power, scale is dimensionless and damping
is dimensionless. `length` is the Morse minimum before dispersion is added.

The force differentiates both the inverse power and the logistic damping.
Damping zero gives L=1/2. Scale or dispersion zero bypasses the dispersion
term. Alpha zero gives constant Morse energy `-depth`; zero depth bypasses
it. An active dispersion term remains singular at overlap despite its
damping, because L has a nonzero contact limit. Other active radial cusps
also fail explicitly at overlap. Identically inactive interactions give
zero energy and force.

Native combines dispersion powers and damping in logarithms, retaining
representable results when an unscaled logistic exponential overflows or
an inverse power exceeds range before multiplication. It also handles
radius/length ratios whose unscaled division overflows while their damped
product is ordinary. The Morse force uses exponential remainders around
its stationary point.

## Inputs and dynamics

Start with the [runnable example](../examples/momb.json). Standalone JSON
`momb` accepts the constructor fields, plus `cutoff_mode`, `search` and
`special_bonds`. Explicit typed children use `RadialMixture` /
`radial_mixture`. For source imports set `lammps_coefficients:"momb"` on
the mixture, with `scale` and `damping` corresponding to the global source
pair-style arguments. Their native defaults are .75 and 20 if omitted.
Pair Coeffs and PairIJ Coeffs contain depth, alpha, length, dispersion,
radius and optional per-pair cutoff. All evaluated type pairs must be
explicit; there is no inferred mixing. The source accepts optional pair
cutoffs although the inspected manual lists the five model coefficients.

Native cutoff modes are `none`, `energy_shift` and `force_shift`. They
shift the complete native energy/force at each pair's cutoff. In the
pinned source, energy shifting subtracts only the Morse energy at cutoff,
leaving its damped dispersion offset. A separate source audit records that
constant difference. Matched source energy-shift controls disable
dispersion. Native force shifting is an explicit extension.

Molecular weights use the LJ channel, including fractional weights.
`PeriodicImages` sums complete finite real-space images and self-image
cell work, with image-specific molecular weights when needed. Point,
sphere and body NVE/NVT/NPT and Langevin integration supports exact native
continuation. Numeric scalar parameters normalize for calculation and
serialization, including NumPy inputs. Checkpoints embed all coefficients;
imported staged runs continue after their original data/run files are
deleted. Source accelerator implementations and adaptive parameter
schedules are outside this native feature.

## Validation and source conventions

The [benchmark](../benchmarks/momb.py) and
[archive](../benchmarks/results/momb/README.md) retain 71 matched LAMMPS
cases, 323 frames and 57 exact continuations. Controls include Morse-only,
dispersion-only, constant-Morse and half-damping limits, broad damping,
pair-specific coefficients/cutoffs, fractional molecular weights,
NVE/NVT/NPT and primitive periodic images. No source correction is applied.
Maximum energy and force differences are `2.56e-15` and `3.17e-15`.

Sixty-four independent 100-digit energy/derivative controls include strong
damping and extreme radius ratios; maximum relative error is `1.15e-13`.
Tests check Cartesian gradients, all nine affine cell changes, inactive
limits, source imports, NumPy parameters, both JSON forms and continued
protocols. Thirty-six additional native particle/bath/mode controls all
continue exactly. Three NVE refinement series have energy-drift ratios
between `3.99993` and `3.99998`.

In the energy-shift audit, the predicted source-minus-native offset is
the dispersion energy at cutoff, `-5.55023491924e-5`. The independent
prediction matches within `3.21e-17`; forces agree. In a separate strong
damping audit, source reports energy zero and NaN forces. Native energy
`-1.42834191022e-101` and outward force `8.21183237910e-99` agree with
100-digit calculus within `2.46e-14` relatively. Audit source values and
unchanged raw dumps are retained separately from matched controls;
nonfinite values are strings in valid JSON.

Conventions were checked against the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_momb.rst)
and [serial implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_momb.cpp) at LAMMPS
revision `06428256f980b63d014d81b9ad973a6141976a1b`. Matching OPENMP and
KOKKOS expressions and inherited offset initialization were inspected.
Numerical comparisons use the serial base style with Verlet integration.
Source files are unchanged.
