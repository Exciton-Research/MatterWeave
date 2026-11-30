# Test-area perturbations and interfacial tension

`test_area_perturbation` measures the potential-energy change under a
volume-preserving cell-face area change. The reference `State` is unchanged;
`TestAreaObservation.state` contains the perturbed copy.

```python
from matterweave import test_area_perturbation, test_area_tension

observation = test_area_perturbation(state, potentials, temperature=.7,
                                     plane='xy', scale_factor=1.0005)
print(observation.delta_energy, observation.delta_area)
tension = test_area_tension(sampled_energy_changes, temperature=.7,
                            delta_area=observation.delta_area, interfaces=2)
```

The plane selects lattice vectors: `xy` selects the first and second,
`xz` the first and third, and `yz` the second and third. Each selected vector
is multiplied by `sqrt(scale_factor)`; the other vector is divided by
`scale_factor`. Fractional owner coordinates remain fixed, so positions
are remapped affinely. Cell volume is preserved to float roundoff and the
selected lattice-face area changes by the requested factor. Whole vectors,
including tilt components, are scaled. For an orthogonal cell this is the
usual two-axis tangential stretch and complementary normal compression.

The original physical fields, including velocities, masses, charges,
orientations, shape, angular momenta, charge velocities and step, are held.
Bodies retain their shape and orientation while their centers are remapped.
No dynamics, random draw, constraint solve or force-phase update occurs.
All supplied potential energy terms, including bonded and reciprocal terms,
are reevaluated on fresh geometry. Tail corrections are not added implicitly.
The transformation does not enforce molecular constraints.

A fully periodic `State` is required. Temperature, `boltzmann` and
`scale_factor` must be positive; the Boltzmann constant defaults to one in
consistent reduced units. `max_atoms` defaults to one million. Both
reference and perturbed configurations must satisfy the chosen models'
geometry limits. For a cutoff too large for the perturbed minimum-image
cell, use an appropriate complete `PeriodicImages` model.

The observation contains reference and perturbed energies, their difference,
temperature, Boltzmann constant, plane, scale factor, original physical face
area, signed area change and `log_factor=-delta_energy/kT`. Its
`boltzmann_factor` property returns the exponential on request, reporting
factor overflow while retaining the logarithm. The face area is computed
from the norm of the selected lattice-vector cross product. Component
energy differences are accumulated before total rounding, retaining small
changed terms beneath a large common background.

`test_area_tension` evaluates

```text
gamma = -kT*log(mean(exp(-delta_energy/kT))) / (interfaces*delta_area)
```

It uses stable [exponential averaging](free-energy.md), with optional
nonnegative sample `weights`. The signed `delta_area` is common to all
samples and must be nonzero. `interfaces` is an explicit positive integer,
defaulting to one; the number of physical interfaces is not inferred.
The estimate requires representative reference-ensemble sampling. Finite
area changes introduce a finite-difference bias; sufficiently small changes
must also remain resolvable in the physical float geometry and energies.
No equilibrium, uncertainty or convergence assessment is inferred.

For an orthogonal cell with central conservative interactions, the
single-snapshot small-area work obeys

```text
dU/dA = (W_normal,normal - (W_tangent1,tangent1+W_tangent2,tangent2)/2)/A
```

This virial identity is checked independently. The helper adds no checkpoint
state; save and resume the original physical trajectory normally.
An [executable harmonic example](../examples/test_area.py) works without
optional packages.

## Source references and validation

The source reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[compute fep/ta manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_fep_ta.rst)
and [compute_fep_ta.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/compute_fep_ta.cpp).
The scale convention, fixed volume, potential-energy terms, Boltzmann factor
and area normalization were checked against both references.

Source changes the diagonal box lengths while retaining tilt factors,
and reports the product of the selected diagonal lengths as area.
Native scales the whole selected lattice vectors and measures their
physical cross-product area. Actual tilted-cell audits reproduce the source
result on its fixed-tilt geometry separately, documenting this intentional
geometric difference. Ordinary matched controls use orthogonal cells.

Source also retains the original neighbor candidates during a perturbation.
A large compression can bring a previously absent pair into cutoff without
including its source energy. Native reevaluates neighbors for the perturbed
configuration; a separate actual source audit retains this difference.
Source files and executables are unchanged.

```sh
PYTHONPATH=. python3 -m benchmarks.test_area \
  --lmp build/reference-fep/lmp --out /tmp/test-area-results
```

The [saved benchmark](../benchmarks/results/test-area/README.md) covers LJ,
Morse, charged and bonded systems, all three planes, both area-change signs,
two temperatures and supported energy shifts. It retains source trajectories,
physical continuations, tilted-geometry and neighbor audits, independent
harmonic work and interfacial-tension identities. Tests additionally cover
typed mixtures, complete images, extreme finite cell transformations and
exact point/body random continuation after observations.
