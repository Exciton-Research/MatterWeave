# Restrain bonds to their initial lengths

`InitialLengthBonds` / `initial_length_bonds` implements the intended
source `bond_style harmonic/restrain` law:

```text
U_ij = K_type*(r_ij-r_initial,ij)^2
```

Bond rows are `(i,j,type)` and coefficients are `(type,K)`. The source half
factor is included in K; native applies no extra half. Each bond has its
own initial length, even when several bonds share a coefficient type.
Signed finite stiffnesses are accepted.

Python callers capture references explicitly:

```python
from matterweave import InitialLengthBonds
potential = InitialLengthBonds.from_state(
    state, bonds=((0, 1, 1), (1, 2, 1)), coefficients=((1, .4),))
```

The resulting immutable `reference_lengths` rows are `(i,j,length)`, with
canonical endpoint order. They can also be supplied explicitly to the
constructor. References must match the complete topology. Native uses
fixed lengths captured with the initial cell's minimum images. Reordering
particles and subsequent cell changes preserve them.

## Inputs and continuation

The [runnable example](../examples/initial-length-bonds.json) imports
topology and source `harmonic/restrain` stiffnesses. Native run files
capture omitted `reference_lengths` from the loaded initial state, before
minimization or the first protocol stage. Explicit reference rows suppress
automatic capture. Both JSON forms support this behavior.

Checkpoints embed all references and coefficients. Continuation retains
the original lengths rather than recapturing the checkpoint geometry.
Original data and JSON files may be removed after loading. Bond topology
provides automatic molecular pair exclusions. Analytic center forces and
cell work support point, sphere and body NVE/NVT/NPT/Langevin dynamics.
Zero initial lengths give smooth harmonic bonds; overlaps with a nonzero
reference and nonzero stiffness are Cartesian cusps and fail explicitly.

## Validation and source convention

The [benchmark](../benchmarks/initial_bonds.py) and
[archived results](../benchmarks/results/initial-bonds/README.md) retain
32 matched source controls, 272 frames and 32 exact native continuations.
Three profiles cover ordinary, signed and separately typed stiffnesses.
Source decks first capture the undeformed geometry, then deform it before
matched static or NVE/NVT/NPT controls. Wound initial coordinates, two
different lengths of the same type and twelve additional finite-particle
ensembles are included. Independent force/energy sums check 18 states;
NVE drift ratios approach four. Tests verify all Cartesian/affine
derivatives, stable IDs, zero references, source imports and deleted-input
protocols.

Source stores initial positions and recomputes their minimum image using
the current cell at every force evaluation. For a bond crossing a periodic
face, a later cell change can therefore alter its reference length. Native
holds the captured length fixed. A separate unchanged source deck captures
a length-one boundary bond and shrinks the cell by 10 percent: source
reference becomes zero and its energy is `.324`; native keeps reference
one and energy `.004`, agreeing with the fixed-reference law. Matched
controls apply no force/energy/pressure correction. Parent sources are
unchanged.

Both the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_harmonic_restrain.rst)
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/bond_harmonic_restrain.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
