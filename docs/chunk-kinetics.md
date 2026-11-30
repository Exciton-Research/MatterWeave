# Chunk temperatures and kinetic energy decomposition

`chunk_kinetics` measures translational moments for arbitrary supplied
particle-to-chunk assignments. It reports global temperature/tensor and
per-chunk temperature, COM energy and internal energy. Finite-particle
intrinsic spin is excluded. This is an immutable snapshot observation.

```python
from matterweave import chunk_kinetics

result = chunk_kinetics(state, (1, 1, 2, 2), remove_com=True)
for chunk in result.chunks:
    print(chunk.label, chunk.temperature, chunk.com_energy, chunk.internal_energy)
```

Assignments require one nonnegative integer label per owner. Zero excludes
an owner. The default chunk list is the sorted set of all positive labels,
including assignments outside the selected ID group. Thus filtering a
group can leave empty chunks. An explicit chunks sequence preserves its
order and may retain additional unoccupied positive labels. It must include
every positive supplied assignment. Wide/gapped labels do not allocate
intervening chunks automatically. To reproduce source compress=no with
gaps, explicitly supply every chunk label in that range.

IDs default to all owners. Each chunk retains selected IDs, count, mass,
center_velocity, lab_energy, com_energy, internal_energy, energy, DOF,
temperature and tensor. Lab energy uses velocities after explicit bias
and axis selection. COM energy is M*VCM**2/2. Internal energy uses each
owner's velocity relative to its chunk's mass center velocity. energy and
tensor use internal velocities when remove_com=True and lab velocities
otherwise. Lab energy equals COM plus internal energy within roundoff.
The global result additionally retains full-owner assignments and thermal
rows, with zeros for excluded owners.

Bias fields have one Cartesian row per owner. Partial axes and dimension
follow [kinetic analysis](kinetic-analysis.md); two dimensions exclude z.
COM removal follows bias removal. Native permits their explicit composition;
the source compute rejects simultaneous com=yes and bias options. Source
comparison controls exercise them separately.

## Degrees of freedom

Global DOF = atom_dof*N + chunk_dof*Nchunks. Per-chunk DOF = atom_dof*n +
chunk_dof. Defaults are atom_dof=dimension and chunk_dof=0. These counts
do not automatically subtract constraints, COM motion or excluded axes.
For example, axes=(1,0,0) still uses the default three degrees per owner
unless atom_dof=1 is supplied. Empty chunks participate in Nchunks and can
therefore change the global denominator when chunk_dof is nonzero.

Temperature is twice selected energy divided by DOF and boltzmann. A
nonpositive per-chunk DOF gives zero temperature while retaining moments.
Negative global DOF with contributing owners is rejected; a completely
empty selection retains its raw denominator and temperature zero.
All tensor orders are xx,yy,zz,xy,xz,yz, without the energy factor 1/2.

Default max_atoms=1000000 bounds the candidate ID group; max_chunks=1000000
bounds explicit or inferred chunks. Assignment and explicit-chunk iterators
are stopped as soon as their permitted lengths are exceeded. Unknown,
duplicate, noninteger or invalid labels/options raise ValueError. All
reported masses, moments and DOF must be finite and representable. Factored
binary products preserve finite mass/velocity combinations whose raw
squares overflow or underflow. Anchored centering retains small fluctuations
about a common boost. Internal moments are accumulated directly instead
of subtracting rounded lab and COM energies.

## Source conventions and validation

Definitions follow pinned
[temp/chunk manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_chunk.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_chunk.cpp)
and [chunk assignment manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_chunk_atom.rst).
The manual's per-chunk DOF paragraph repeats cdof where adof is intended;
native follows the actual adof=dimension, cdof=0 source defaults. No separate
accelerator variant of temp/chunk exists.

```sh
PYTHONPATH=. python3 -m benchmarks.chunk_kinetics --lmp /path/to/lmp \
  --out benchmarks/results/chunk-kinetics
python3 examples/chunk_kinetics.py --remove-com
```

The [benchmark](../benchmarks/chunk_kinetics.py) retains raw decks, data,
screens and [results](../benchmarks/results/chunk-kinetics/results.json).
Matched controls compare the global scalar/vector and every per-chunk
temperature, COM energy and internal energy together. Cases include label
zero, gaps, explicit empty chunks, selected/empty groups, COM/partial/ramp
bias, DOF choices, finite particles and two dimensions. Independent checks
use 100-digit internal energies for twenty deterministic configurations
and reciprocal extreme mass/velocity units. A separate source audit
retains overflow in raw scalar and COM squares while native reported
moments remain finite; source's ordered tensor entries match native.
