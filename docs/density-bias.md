# Collective density-mode bias

DensityModeBias adds a conservative umbrella on the amplitude of a
collective Fourier density mode, corresponding to source fix rhok:

```text
rho = sum(exp(-i*k dot r_j))/sqrt(N)
U = stiffness/2 * (abs(rho)-target)**2
```

Every selected particle contributes equally, independently of mass and
shape. It is a group observable, rather than a pair potential. For example:

```python
from matterweave import DensityModeBias, Cell

cell = Cell((8., 9., 10.))
bias = DensityModeBias.from_cell(cell, (1, -1, 2), stiffness=3., target=.7)
# Or prescribe a fixed Cartesian wavevector directly:
bias = DensityModeBias((.7, -.3, .2), stiffness=3., target=.7)
```

wavevector has units of inverse length, stiffness has energy units, and
target is dimensionless. Finite signed stiffness and target values are
accepted, matching the source. particles selects distinct persistent
particle IDs; None uses all owners. max_atoms defaults to one million.
An empty selected group contributes zero energy and force. Unknown IDs
and groups exceeding max_atoms raise ValueError.

mode(state_or_frame) returns DensityMode(real, imaginary, amplitude, count).
The real and imaginary parts use exp(-i*k.r); their amplitude determines
the bias. Uniform translation rotates the complex mode while leaving its
amplitude, energy and forces unchanged within one coordinate branch.
Single-particle groups have amplitude exactly one and zero force. The
zero wavevector has amplitude sqrt(N) and zero force.

## Cell and coordinate conventions

The Cartesian wavevector remains fixed when the simulation cell changes.
from_cell captures the reciprocal lattice vector at construction, including
tilts. It does not make a mode that follows subsequent box changes.
The source constructor captures Cartesian components 2*pi*n/L, ignoring
tilts; explicit wavevector can reproduce that convention in a tilted cell.

coordinates='wrapped' uses the current primary cell in periodic directions
at every evaluation, matching source atom coordinates when remapped.
coordinates='unwrapped' uses supplied owner positions directly. A reciprocal
wavevector of a fixed cell gives the same amplitude and forces for either
branch. With a noncommensurate fixed wavevector, a primary-cell crossing
can change the energy discontinuously. Cell changes can also make an
initially reciprocal wavevector noncommensurate.

LAMMPS may leave atom coordinates outside the box until a neighbor rebuild.
That schedule matters when the fixed wavevector no longer matches the
current cell. Matched winding controls explicitly rebuild/remap each step.
Native wrapped density evaluation has a defined per-evaluation remap and
does not reproduce arbitrary source neighbor-rebuild timing.

virial_mode='none' follows source exclusion of the bias from global
pressure. virial_mode='position' includes its full position-force moment,
including lower components, for affine work at fixed Cartesian k within
the current coordinate branch. The default omitted pressure moment does
not supply this cell work. No conserved NPT extended-energy claim is
made for pressure-excluded or discontinuously wrapped bias fields.

## Singular modes and finite arithmetic

At exactly zero computed mode amplitude, target=0 has a smooth quadratic
limit and returns zero force. A nonzero target has a nondifferentiable
amplitude cusp and raises ValueError unless stiffness is zero. No threshold
or regularization is applied to small nonzero modes. These branches avoid
the source division by zero at exact cancellation.

Dimensional energy and force products use rational intermediate values.
A finite result survives a bare squared displacement outside floating
range. Phase dot products also retain exact dimensional cancellation
before final rounding. A phase, final energy, force or requested virial
outside finite range is rejected.

## Runs and continuation

Style density_mode_bias accepts the constructor fields. Run files may
replace wavevector with three integer modes, captured against the loaded
initial cell. Supplying both is rejected. Serialized potentials and
checkpoints embed the resulting Cartesian wavevector. They do not recapture
it after a pressure stage or reopen the original input.

The [JSON example](../examples/density_bias.json) and
[Python runner](../examples/density_bias.py) show a selected density mode:

```sh
PYTHONPATH=. python3 examples/density_bias.py
PYTHONPATH=. python3 -m matterweave --input examples/density_bias.json \
  --backend numpy --pressure --checkpoint density.npz
```

Scalar and NumPy integration, minimization, finite-particle centers,
nuclear baths, pressure control and staged protocols use the same model.
The field does not act on body orientation or contribute spin torque.
There is no extra mutable phase or checkpoint format.

## References and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [fix rhok manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_rhok.rst) and
[source implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_rhok.cpp), including its
captured wavevector, normalized complex mode, force and omitted virial.
The source registers minimization force callbacks despite the manual's
sentence saying it is not invoked during minimization. Native minimization
is checked independently against the target amplitude.

The [archive](../benchmarks/results/density-bias/README.md) contains 653
matched source controls and 13713 frames, 60 independent analytic dimer
checks and 662 exact continuations. Source zero-amplitude snapshots retain
actual nonfinite forces; native returns the smooth zero-target limit or
rejects the nonzero-target cusp. These two audits do not increase matched
totals. Tests also check all nine affine work components, finite dimensional
scales, tilted reciprocal capture, energy refinement and deleted-input
protocol continuation.
