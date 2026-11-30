# CHARMM CMAP backbone corrections

`CMAP` / `cmap` adds a coupled correction for two overlapping dihedrals
on an ordered five-particle chain. It reads unchanged CHARMM/LAMMPS map
files and retains their complete energy surfaces in native specifications
and checkpoints. It can accompany ordinary CHARMM bonds, angles, proper
torsions and nonbonded interactions.

```python
from matterweave import CMAP

correction = CMAP.from_file(
    "charmm36.cmap", crossterms=((0,1,2,3,4,1),)
)
```

Each cross-term row contains five particle IDs followed by a map type.
The first four particles define `phi`; the last four define `psi`.
The angles follow the VMD/GROMACS convention used by LAMMPS CMAP and
native proper torsions. Reversing the complete chain interchanges the
two map coordinates. An asymmetric map therefore requires the intended
chain order; native validation preserves that order.

The [complete run file](../examples/cmap.json) uses an archived unchanged
CHARMM36 coefficient file. A JSON interaction can also use embedded maps:

```text
{"style":"cmap", "crossterms":[[0,1,2,3,4,1]],
 "file":"charmm36.cmap", "energy_scale":1.0}
```

`file` paths are relative to the JSON file. With explicit parameters,
`maps` contains `[type, energy_grid]` entries instead of `file`.
Grid rows index `phi`, columns index `psi`; both axes start at `-pi`
and have 24 samples separated by `pi/12`. Imported files contain one
to six complete grids, numbered consecutively from one. Explicit native
maps may use other positive integer labels. Type zero disables a term.
Each term needs five distinct particle IDs, and duplicate ordered chains
within a model are rejected. Native storage has no per-particle limit
on the number of distinct correction terms.

Grid values are energies in the caller's consistent units. No unit
conversion is inferred from the coefficient-file comment. Unchanged
CHARMM files normally contain kcal/mol values with coordinates in
Angstrom. `energy_scale` multiplies the entire energy, forces and virial;
it may be any finite value. A zero scale disables the response.
The [system import unit table](system-import.md) gives the matching
time, velocity, temperature and pressure conversions for `real` units.

## Surface and force conventions

CMAP interpolates the two-angle energy with tensor bicubic Hermite
polynomials. Nodal first and mixed derivatives are constructed from the
source's natural cubic splines on a 48-point periodic expansion. The
middle 24 points supply the nodal derivatives; the boundary conditions
lie outside the sampled period. The expansion, table orientation and
periodic corners match the source. These derivatives are embedded in
each bicubic panel, so Cartesian forces differentiate the actual
interpolated energy, including the coupling between angles.

`correction.surface(type, phi, psi)` returns energy and both derivatives
with angles in radians. Each angle wraps periodically. Panel edges and
the `-pi/pi` seam share values and first derivatives. Native forces use
the analytic derivatives of both dihedrals. Sequential minimum-image
bond vectors provide a coherent chain across periodic boundaries.
The same unwrapped chain gives the complete Cartesian virial, including
all nine affine cell derivatives.

Exactly collinear bond planes raise an error, consistent with native
proper torsions. LAMMPS skips a term when any squared plane normal is
below `0.0001`; native evaluation does not apply that absolute,
unit-dependent cutoff to a defined plane. Disabled terms and a zero
energy scale do not require a defined torsion. Other models should
provide the intended physical bond and angle restraints.

## Import and continuation

LAMMPS data import recognizes a `CMAP` section with rows
`term_id map_type atom1 atom2 atom3 atom4 atom5`. The header may use
`N crossterms` or `N cmap crossterms`. The coefficient maps remain a
separate file. `read_lammps_data(...).rows("CMAP")` converts original
atom IDs to native rows, including optional numeric type selection.

```text
"system": {"file":"protein.data", "atom_style":"full"},
"potentials": [{"style":"cmap", "file":"charmm36.cmap",
                "topology":"system"}]
```

Use `"topology":{"types":[1,5]}` to select imported map types.
After loading, run files and checkpoints embed the selected topology
and all supplied energy grids. Continued protocols do not need the
original JSON, molecular data or coefficient file. Scalar dynamics,
NumPy frames and point/sphere/ellipsoid NVE, NVT, NPT and Langevin runs
use the same force law. Existing checkpoint format versions suffice.

## Reproducible validation

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.cmap --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/cmap-results
python3 -m unittest tests.test_cmap -v
```

The [archived benchmark](../benchmarks/results/cmap/README.md) checks all
six map types in each unchanged CHARMM22/CHARMM36 file. Ninety-one source
controls cover matched NVE/NVT/NPT trajectories, map corners and seams,
reversed chains, overlapping corrections, periodic chains and disabled
terms. Sixty-seven checkpoints continue exactly.

An independent analytic trigonometric map checks every grid node,
nodal derivatives and 576 interior samples. The finite-grid interpolation
error is reported separately from agreement with LAMMPS. Timestep
refinement gives second-order energy convergence for both a synthetic
surface and the actual CHARMM36 map. Tests additionally check Cartesian
and all nine cell derivatives, momentum/torque balance, particle-ID
permutations, malformed tables/topology and deleted-file staged restart.

## Manual and source references

Conventions use LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`:

- [CMAP manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_cmap.rst).
- `src/MOLECULE/fix_cmap.cpp`: `read_grid_map`, `set_map_derivatives`,
  `bc_coeff`, `bc_interpol`, `dihedral_angle_atan2`, `post_force`,
  `read_data_header` and `read_data_section`.
- `potentials/charmm22.cmap` and `potentials/charmm36.cmap` for the
  unchanged source coefficient maps and their attribution.
