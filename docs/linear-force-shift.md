# Importing linearly force-shifted LJ and Morse pairs

Source coefficient imports recognize `lj/smooth/linear` and
`morse/smooth/linear`. Both use the existing native force-shifted models:

```text
U_shift(r) = U(r)-U(rc)+(r-rc)*F(rc)
F_shift(r) = F(r)-F(rc),       r < rc
```

Here `F=-dU/dr`. Energy and force vanish at the cutoff. This subtraction
changes forces throughout the interaction range. Reading these coefficients
as ordinary energy-shifted LJ or unshifted Morse would therefore produce a
different trajectory.

## Run files

For LJ, use `lennard_jones_mixture` and the explicit source style:

```json
"potentials": {
  "lennard_jones_mixture": {
    "lammps_coefficients": "lj/smooth/linear",
    "mix": "sixthpower"
  }
}
```

The importer sets `cutoff_mode="force_shift"`. It reads source epsilon,
sigma and optional pair cutoff, supports diagonal/PairIJ tables and retains
geometric/arithmetic/sixth-power mixing. Supply a global `cutoff` when source
rows omit it. Explicit cross coefficients override mixing. The
[runnable example](../examples/linear-force-shift-lj.json) imports a data file
without requiring a separate cutoff-mode setting.

For Morse, use `radial_mixture`:

```json
"potentials": {
  "radial_mixture": {
    "lammps_coefficients": "morse/smooth/linear"
  }
}
```

Source rows contain depth, inverse decay length, equilibrium length and an
optional cutoff. Every type pair must be explicit; Morse has no automatic
mixing. The importer sets `force_shift` on every child. See the
[Morse example](../examples/linear-force-shift-morse.json). Both formats reject
an explicitly conflicting cutoff mode. Ordinary `lj/cut` and `morse` imports
retain their existing defaults. No units or parameter scaling are inferred.

## Python interface and continuation

Uniform models already support these laws directly as
`LennardJones(..., cutoff_mode="force_shift")` and
`Morse(..., cutoff_mode="force_shift")`. For typed source files:

```python
from matterweave import read_lammps_data, LennardJonesMixture, RadialMixture

data = read_lammps_data('lj.data')
lj = LennardJonesMixture(data.pair_coefficients('lj/smooth/linear'),
                        cutoff_mode='force_shift')
data = read_lammps_data('morse.data')
morse = RadialMixture(data.radial_pairs('morse/smooth/linear'))
```

`pair_coefficients` returns numeric rows, so Python callers still choose the
LJ model's cutoff convention explicitly. `radial_pairs` returns complete child
specifications and chooses the Morse cutoff convention automatically. Its
optional `cutoff_mode=None` selects the source default: `force_shift` for this
Morse variant, `none` for ordinary radial imports. A numeric global cutoff is
the second argument to either method when needed.

The imported native models support molecular LJ weights, periodic images,
point/sphere/body dynamics, Python/NumPy execution and embedded checkpoints.
Run files expand source coefficients before saving protocol state; neither
the original JSON nor the coefficient file is needed for continuation.

## Validation and source references

The [benchmark](../benchmarks/linear_force_shift.py) and
[archived results](../benchmarks/results/linear-force-shift/README.md) retain
32 source controls, 248 frames and 18 exact continuations. They compare
actual imported models against unchanged source output under NVE/NVT/NPT,
all LJ mixing rules, explicit cross coefficients, molecular weights,
cutoff edges and primitive self-images. Thirty-six independent 80-digit
energy/force calculations verify the linear subtraction for every explicit
type pair. Tests add global cutoff fallback, conflict rejection, unchanged
ordinary Morse defaults, direct energy gradients and deleted-input protocol
continuation for both models in both JSON forms.

The consulted manuals are [LJ smooth/linear](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_smooth_linear.rst)
and [Morse](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_morse.rst),
with [LJ source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_smooth_linear.cpp)
and [Morse source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_morse_smooth_linear.cpp),
all pinned to revision `06428256f980b63d014d81b9ad973a6141976a1b`.
These imports use the existing native kernels; no source force or energy
correction is applied.
