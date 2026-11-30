# Zero bonded topology validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.zero_bonded --lmp /path/to/lmp \
  --out /tmp/zero-bonded-reproduction
```

results.json records the parent revision and reference executable hash.
The reference used the unmodified MC/MOLECULE build; all four zero styles
are core styles. Source inputs, data files, full-precision dumps and screen
output remain beside native inputs and complete checkpoints.

Eighty matched source trajectories (1040 frames) cross zero bonds, angles,
dihedrals and impropers separately and together, two cells, two timesteps,
ordinary/nocoeff coefficient modes and free/interacting Morse motion. Every
interacting control retains a nonzero pair energy. With bonds present,
1-2 and 1-3 pairs are excluded and 1-4 pairs are half weighted. The pair
cutoff includes the retained 1-4 pair, ensuring the exclusion case actually
exercises a nonzero remaining force. Source and native positions, velocities,
forces, potential/kinetic energies and complete pressure tensors agree
within the recorded floating-point differences.

Eight independent 100-digit free-particle controls compare the closed
ballistic trajectory with unchanged velocities and identically zero forces
and potential energy. Their largest position error is 6.218e-15. Two more
analytic zero controls use coincident coordinates and finite coordinates
whose differences would overflow; no unused geometry is formed.

Two import controls read all four topology/coefficient sections, using
ordinary optional references or nocoeff fields containing arbitrary text.
Original input/data paths are removed before running. Complete checkpoints
retain all topology, references and the special-bond exclusion graph.
All ninety native complete physical checkpoint continuations are exact.

CLI verification compares source and installed-wheel CSV/extended XYZ bytes
within each scalar and NumPy backend. Scalar/NumPy numeric CSV columns agree
within 4e-14 absolute. NumPy iteration 13 resumes through iteration 16 with
exact complete physical state, all four topologies and pair exclusions.
See cli/verification.json and validation.json for final validation results.

Largest matched absolute errors are 1.333e-15 position, 2.082e-17 velocity,
1.249e-16 force, 2.776e-17 potential energy, 1.735e-18 kinetic energy and
1.898e-19 pressure. All 2166 source tests passed in 393.374 seconds and all
2166 installed-wheel tests passed in 396.426 seconds. The standard-library
suite passed in 68.872 seconds with 695 NumPy-dependent skips. All 185
focused tests, eleven historical checkpoint cases, example execution,
scoped style and parent whitespace checks passed.
