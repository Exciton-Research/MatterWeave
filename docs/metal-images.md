# Periodic EAM and ADP environments

`PeriodicImages` (`periodic_images`) now accepts `EAM` and `ADP`. Every
periodic copy strictly inside the table cutoff contributes to the local
environment, including copies of the same physical particle. This permits
primitive metal cells with cutoffs larger than half a periodic face height.

```json
"potentials": [{"style": "periodic_images", "pair": {
  "style": "eam", "file": "CuNi.eam.alloy", "format": "setfl",
  "type_elements": [[1,"Cu"], [2,"Ni"], [3,"Cu"], [4,null]]
}}]
```

Use `format: "fs"` for receiver-dependent Finnis-Sinclair densities, or
`format: "funcfl"` for a single-element funcfl file. ADP uses
`{"style":"adp", "file":"AlCu.adp"}` inside the wrapper. Paths are
relative to the run file. Inline tables work as well; the
[one-particle example](../examples/metal-images.json) needs no external file.

[Multiple funcfl files](funcfl-alloy.md) use `format: "funcfl_alloy"` and
named `files` rows inside the same wrapper.

EAM now accepts explicit `null`/`"NULL"` mappings with or without the wrapper.
As in ADP, an excluded particle contributes no density, angular moment,
energy, force or cell work. Unknown types remain errors. Aliases may map
multiple types to the same element. At least one included mapping is required;
a state containing only excluded types has exactly zero contribution.

## Counting and derivatives

The image enumerator retains one edge from each pair of opposite lattice
edges. Each edge adds density to both endpoints, including twice when the
endpoints are copies of one particle. Finnis-Sinclair tables retain their
emitter/receiver ordering. Embedding energy is evaluated once per primary
particle, and pair energy once per retained edge.

ADP also accumulates opposite dipole contributions and equal quadrupole
contributions at the endpoints. A self-image edge has exactly zero net
dipole contribution and twice its quadrupole contribution. The squared
dipole and traceless-quadrupole energies belong to primary particles.
Excluded-site filtering preserves image enumeration for all remaining sites.

Analytic forces differentiate the full embedding and angular environments.
Self-image edges have exactly zero translation force, while retaining their
affine cell work. A one-particle system can therefore have nonzero energy
and pressure despite an exactly zero force. All six cell-work components
include these terms. The ordinary nearest-image calculation is unchanged.

The [image geometry and cost rules](periodic-images.md) apply, including
partly periodic cells, skewed cells, unwrapped positions and `max_images`.
Molecular exclusions and weighted environment graphs are rejected for EAM
and ADP. Table interpolation, extrapolation, cutoff behavior and file units
retain the [existing metal conventions](angular-metals.md). The wrapper
does not add a cutoff shift or change a fitted force field.

Point, sphere and body dynamics, minimization, thermal and pressure controls,
protocols and exact checkpoint continuation use the same native model.
Checkpoints embed all tables, mappings and image settings; the original
coefficient file is unnecessary after restart.

## Independent and source validation

For a simple cubic one-particle EAM cell of side `r=1.2`, use cutoff `1.6`,
`f(r)=(2-r)^2`, `F(rho)=rho^2` and `phi(r)=0.3*(2-r)^2`.
The six axial neighbors give `rho=6*(2-r)^2` and
`E=rho^2+0.9*(2-r)^2=15.3216`. Each diagonal cell work is
`-r*dE/dr/3=30.0672`. The implementation agrees within `3.91e-14`.

For an ADP cell of dimensions `(1.2,4,4)`, zero EAM tables and constant
`u=0.7`, `w=0.2`, the two axial images cancel their dipoles. Their
quadrupoles give `E=4*w^2*r^4/3=0.110592` and
`Wxx=-16*w^2*r^4/3=-0.442368`, with zero other components and force.
The implementation agrees within `5.56e-17`.

The [reproducible benchmark](../benchmarks/results/metal-images/README.md)
compares 24 source controls and 216 frames, including synthetic emitter
and receiver-dependent densities, angular moments, partly periodic and
triclinic cells, one-particle NVE/NVT/NPT, and five unchanged published
force fields with aliases and excluded overlaps. Maximum differences are
`2.85e-14` in energy, `3.90e-14` in force and `1.43e-14` in pressure.
Three replicated 54-particle controls agree within `9.44e-16`; three
timestep refinements reduce energy drift by factors `3.999994..4.000006`.
All 60 archived checkpoint continuations are exact. Four pre-change
nearest-image controls retain identical energies, forces and cell work.
Unit tests additionally check particle derivatives, all nine affine
derivatives, 45 finite-particle/ensemble continuations and a protocol
restart after deleting its imported coefficient file.

Manual and source references at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:

- [EAM manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_eam.rst) and
  [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_eam.cpp), including
  [alloy mappings](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_eam_alloy.cpp) and
  [FS densities](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_eam_fs.cpp).
- [ADP manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_adp.rst) and
  [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_adp.cpp).

LAMMPS sums environments over local and ghost image neighbors and returns
their forces to physical owners. The native half-edge sum gives the same
primary-cell energy and work while canceling opposite self-image forces
and dipoles explicitly. Native table extrapolation conventions remain as
documented; these controls stay within the matched interpolation ranges.
