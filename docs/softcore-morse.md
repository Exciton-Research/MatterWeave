# Soft-core Morse interactions

`SoftCoreMorse` implements source `morse/soft`, including its two activation
branches and analytic activation derivative.

```python
from matterweave import SoftCoreMorse

pair = SoftCoreMorse(depth=.2, alpha=1.3, length=1.1, activation=.3,
                     exponent=4, transition_activation=.9, cutoff=3.5)
energy, force = pair.radial(.7)
derivative = pair.activation_derivative(.7)
```

Write `D=depth`, `a=alpha`, `r0=length`, `l=activation`, and
`f=transition_activation`. With

```text
V(r) = D*(exp(-2*a*(r-r0)) - 2*exp(-a*(r-r0)))
B(r) = -(2*D/3)*(exp(2*a*r0-3*a*r) - exp(a*r0-3*a*r))
```

the raw potential is

```text
U(r) = (V(r)+B(r))*(l/f)^n,     l < f
U(r) = V(r)+B(r)*(1-l)/(1-f),  l >= f
```

Depth, alpha and length are nonnegative. Activation lies in `[0,1]`,
exponent is a positive integer, and the transition lies strictly between
zero and one. The ordinary Morse law is recovered at activation one;
activation zero disables the interaction. Alpha has inverse length units;
length is the ordinary potential's equilibrium separation.

Energy and radial force are continuous at `l=f`. The activation derivative
is generally discontinuous there. `activation_derivative` differentiates
raw energy before cutoff shifts and returns the right derivative at the
join, following the source branch selection:

```text
dU/dl = n*(V+B)*l^(n-1)/f^n, l < f
dU/dl = -B/(1-f),           l >= f
```

At zero activation the derivative is `(V+B)/f` for exponent one, and zero
for larger exponents. Below and at the join, the raw radial force at
coincidence is exactly zero and state evaluation accepts the finite core.
Above the join a nonzero radial force at overlap has no Cartesian direction
and state evaluation fails. Zero depth or zero molecular weight is skipped
before core evaluation. A force shift can introduce a nonzero overlap cusp
and is subject to the same direction check.

Cutoff modes `none`, `energy_shift`, and `force_shift` are conservative
native choices. Source comparisons cover the first two; source subtracts
the same piecewise law at cutoff when shifting energy. Tail corrections
are absent. Explicit typed `RadialMixture` rows, LJ molecular weights,
`PeriodicImages`, and physical `ImageSpecialBonds` exclusions are supported.
Cross coefficients and source coefficient import are not inferred. Default
owner and neighbor limits are one million; common image limits apply.

The implementation combines activation powers with exponential arguments
before rounding and factors the force through `1-exp(-a*r)`. A 400-digit
calculation and a small-argument exponential difference retain finite
small-core forces, tiny activation derivatives and values whose source
intermediate exponentials overflow. Nonrepresentable final requested values
fail. Derivative-only queries do not evaluate unused energy terms.

Run-file style `softcore_morse` accepts the constructor fields in either
potential-list or potential-mapping form. Checkpoints preserve all model
parameters, physical translation and rotation, cell, pressure, bath phase
and protocol progress. Examples cover [points](../examples/softcore_morse.json)
and [bodies](../examples/softcore_morse_body.json). With NumPy installed, run
[the example script](../examples/softcore_morse.py) with a new `--out` path.

## Source references and validation

The reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [FEP manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst)
and [pair_morse_soft.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_morse_soft.cpp).
The source's positive-integer exponent and its exact activation branch
selection were checked along with the manual equations.

Source divides the high-activation branch force by separation even at the
join, producing undefined forces at a zero-force overlap. Native retains
the exact zero there. Source also loses distances when squaring very small
separations, and its separated exponential factors can produce undefined
values even when the final energy and force are finite. Actual source
audits retain these cases. Source files and executables are unchanged.
Native restricts the transition to `(0,1)` to keep both activation branches
and their denominators well-defined.

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_morse \
  --lmp build/reference-fep/lmp --out /tmp/softcore-morse-results
```

The [saved benchmark](../benchmarks/results/softcore-morse/README.md) retains
matched typed and uniform source trajectories, molecular weights, distinct
orthogonal and tilted cells, primitive images versus source supercells,
independent high-precision kernels and activation derivatives, and exact
continuations. Cartesian and affine finite differences independently check
conservative forces and cell work.

## Range and execution cost

Radial underflow is handled before Cartesian and cell-work contractions,
so a rounded zero force does not discard representable virial or pressure.
Uniform evaluation uses a certified bounded cell-work sum with an exact
rational fallback. Typed tables and image compositions retain the same
range safeguard. These are reference kernels inside either execution backend;
see [measured costs and bounds](reference-performance.md).
