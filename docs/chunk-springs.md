# Springs tethering captured chunk mass centers

`ChunkSprings` adds conservative forces that tether each fixed chunk to
its captured unwrapped mass center. It works in the serial engine and
array trajectories, including finite particles, thermostat/barostat runs,
minimization and saved-reference continuation.

```python
from matterweave import ChunkSprings, evaluate

model = ChunkSprings.from_state(initial, (1, 1, 2, 2), stiffness=.4)
result = evaluate(current, (model,), virial=True)
print(result.energy, result.forces)
```

For each captured chunk, with initial center C0 and current center C,

    displacement = C - C0
    energy = stiffness * displacement.displacement / 2
    force_i = -stiffness * displacement * mass_i / chunk_mass

Stiffness is the spring constant of the whole chunk, in force/distance
units. Positive values restore the center; finite zero or negative values
are accepted, following source conventions. Internal mass-center-preserving
motion adds no spring energy. Owner accelerations from a given spring are
equal, even for unequal masses. Intrinsic sphere/body spin and orientation
do not enter this potential, and it supplies no own-particle torque.

Capture takes the assignment/group rules of
[fixed chunk references](chunk-correlations.md), including label zero and
explicit empty rows. Assignments can come from any of the
[spatial](spatial-chunks.md), [spherical](spherical-chunks.md),
[cylindrical](cylindrical-chunks.md) or [property](property-chunks.md)
functions. Membership is fixed at capture time; later spatial bin crossings
do not silently change a spring's owners. Current coordinates stay unwrapped,
with no nearest-image folding of center displacement. The same image
convention must therefore be preserved throughout a trajectory.

Captured IDs and masses remain fixed. Owner storage order can change, and
extra owners receive zero spring force. Missing captured owners or changed
masses raise ValueError. Creating a new model explicitly captures a new
reference. Empty reference chunks add no force or energy. Default
max_atoms=1000000 and max_chunks=1000000 bound capture and reference loading;
custom positive limits are stored with the model and survive serialization.

## Run files, references and cell work

The native run-file style is chunk_springs. Omitting reference captures from
the loaded initial State, before the first integration/minimization step:

```json
{
  "style": "chunk_springs",
  "stiffness": 0.4,
  "assignments": [1, 1, 2, 2],
  "virial_mode": "position"
}
```

Optional chunks and ids select capture rows/owners. Run-file normalization
replaces these capture arguments with the complete reference. Both list
and dictionary potential forms are supported. The
[complete example](../examples/chunk_springs.json) can be run directly:

```sh
python3 -m matterweave --input examples/chunk_springs.json --backend numpy \
  --pressure --checkpoint spring.npz > spring.csv
python3 examples/chunk_springs.py --shift .1
```

Official potential_spec/potential_from_spec conversion saves the tagged
ChunkReference, including separate center anchor and offset, owner IDs,
masses and capture step. An MD checkpoint embeds this data automatically.
It remains usable after deleting the input JSON and across protocol stages;
the reference is restored instead of recaptured. Initial velocity metadata
in that shared reference does not enter the spring law.

Default virial_mode='none' excludes external spring moments, matching source
spring/chunk. virial_mode='position' includes all affine work about the
fixed world origin. Its upper tensor order is xx,yy,zz,xy,xz,yz; the other
three components appear in Evaluation.virial_lower. This external moment
can be nonsymmetric. Reference coordinates remain fixed in physical space
when the cell changes. Use position when that work should contribute to
pressure and cell response. Native spring energy always contributes to
the potential energy; matched source inputs enable fix_modify energy yes.

Centers and displacements use local anchored mass means, retaining small
collective shifts about a large origin. Binary factored force/energy terms
avoid premature component-square or spring-prefactor range loss. Position
virials use compensated sums with an exact-fraction fallback. Requested
displacements, forces, energy and optional virials must be representable;
otherwise evaluation raises ValueError. No total dimensional chunk mass
needs to fit in a float.

## Source and independent validation

Definitions follow the pinned
[spring/chunk manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_spring_chunk.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_spring_chunk.cpp),
[COM implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_com_chunk.cpp)
and [chunk lifecycle](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_chunk_atom.cpp).
No accelerator variant of this fix exists in the pinned tree.

Matched source inputs use the same owners for chunk assignment and COM,
with nchunk once and ids once to match fixed native membership. The source
fix's own group does not filter force recipients; its chunk and COM computes
determine them. Dedicated matched controls preserve that behavior with an
empty fix group. Native selection is explicit at reference capture.

Six separate audits preserve source numerical/lifecycle differences. Source
rounded world-COM subtraction loses a collective displacement 1/512 near
origin 2**45. Component squaring loses finite spring energies at reciprocal
length/stiffness scales 1e-200/1e200. A large stiffness times displacement
overflows before division by chunk mass, even when both native owner forces
and energy are finite. A dimensional total mass overflow also produces
nonfinite source observables. Finally, default-every variable chunks can be
locked before setup, leaving source Nchunk=0 and an inactive spring. Native
capture always establishes its reference directly. These audits are excluded
from matching errors.

```sh
PYTHONPATH=. python3 -m benchmarks.chunk_springs --lmp /path/to/lmp \
  --out benchmarks/results/chunk-springs
```

The [benchmark](../benchmarks/chunk_springs.py) retains raw decks, data,
screens, owner positions/forces, serialized models and
[results](../benchmarks/results/chunk-springs/results.json). Matched controls
cover selected/empty groups, zero/gapped labels, signed stiffness, chunk/owner
displacements, finite representations, two dimensions and tilted/unwrapped
cells. Source point-center NVE trajectories compare COM positions, forces
and spring energy; they do not establish rotational trajectory agreement.
Independent 100-digit moments and force formulas supplement source checks.
Closed COM oscillations show second-order timestep convergence. Unit tests
check every Cartesian force derivative and all nine affine work components.
Twelve native point/sphere/body ensemble continuations preserve trajectories,
thermodynamics and the original reference exactly after restart.
