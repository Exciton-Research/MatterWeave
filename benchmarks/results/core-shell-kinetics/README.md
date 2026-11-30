# Core/shell kinetic observation validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.core_shell_kinetics \
  --lmp /path/to/lmp --out benchmarks/results/core-shell-kinetics
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. The reference executable was built from this unchanged revision
with CORESHELL, MOLECULE and KSPACE enabled. See
[definitions and references](../../../docs/core-shell-kinetics.md).

[results.json](results.json) retains 1224 matched controls and 3120 source
frames, six separate audits, forty-three independent checks and twelve
exact native ensemble continuations. Largest error divided by
max(1,abs(native)) is 3.650e-15 across temperatures, source laboratory
tensors, positions and rescaled/current velocities. Raw source decks,
full-style data, screens, owner dumps and evaluations are retained.

Static observations hold two snapshots; rescaling compares before/after
snapshots, and interacting LJ NVE controls compare nine frames. The
matrix covers zero/one/two pairs, swapped core/shell roles, mixed unpaired
ions, complete selected groups and empty groups, two mass sets, laboratory
boosts and internal counter-motion, default/zero extra DOF, two dimensions
and orthogonal/tilted/unwrapped cells. Planar native trajectories use a
three-dimensional cell of height 8 and remain at z=vz=0, avoiding the
three-dimensional pair engine's half-cell guard; source dimension=2 uses
z bounds [-.5,.5]. Pair forces and kinetic observations agree; no pressure
comparison between these cell heights is claimed.

Thirty-six 100-digit checks have largest absolute error 7.106e-15.
The closed masses (1,3), velocities (1,-1) pair has thermal energy .5,
internal energy 1.5, thermal xx=1 and laboratory xx=4. Six target-rescaling
checks reach temperatures 0, .2 and .8 within 2.221e-16 while changing
internal energy by at most 1.735e-18. Residual zero-target temperatures
are below 9e-36 from rounded pair-center cancellation.

Separate audits retain the source laboratory vector despite its manual's
pair-center tensor description; subtraction of globally declared shells
outside the selected compute group; recovery of thermal velocities by
internal subtraction (source T=4/3 versus native 2/3 for velocities
1e16+2 and -1e16); and pair-mass-sum overflow with finite kinetic moments.
Two validation audits preserve source acceptance of incomplete selected
pairs and ambiguous multiple cross-group bonds, both rejected by native
explicit disjoint-pair selection. Audit outputs remain separate from
matched statistics; nonfinite source JSON entries are strings.

The first paired rescaling directory also retains without-bias files
from an initial velocity scale command. Source requires bias yes to
preserve pair internal motion; the final matched commands include it.
The earlier operation scales all particle velocities and is excluded
from matched statistics. A preliminary native planar cutoff guard was
resolved by the explicitly documented height-8 embedding above; source
planar forces were unchanged.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations reproduce
pair-center observations and rescaled snapshot velocities exactly.
Finite shape/spin independence is also checked directly. These routines
observe or correct snapshots; they do not install an integrator thermostat.
Unit tests cover complete/disjoint pairing, input bounds, mass ranges
spanning 600 decimal orders, current constraint counts, iterator inputs,
internal-motion preservation and inactive/unselected velocities.
