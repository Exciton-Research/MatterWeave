# Fourier dihedral validation

## LAMMPS reference

The LAMMPS manual defines the sum of Fourier terms and the coefficient order.
In the inspected source, `DihedralFourier::coeff` converts phase from degrees
to radians. `DihedralFourier::compute` uses the orientation of the middle
bond and both plane normals to compute the sine and cosine of the twist,
sums the energy and angular derivative over terms, and distributes the
resulting forces among the four atoms. The checks below use a nonzero phase
so a sign error changes both energy and torque. [LAMMPS manual at 06428256f9](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_fourier.rst)
and [C++ implementation at the same revision](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/dihedral_fourier.cpp)

MatterWeave evaluates the signed twist with `atan2` and takes phases in
radians. There is one deliberate difference at singular geometries. LAMMPS
sets inverse factors for vanished plane normals to zero. MatterWeave reports
an undefined plane for an angle-dependent torsion. The comparisons use
well-defined planes throughout.

## Rotating four beads

The isolated torsion has energy `1.2 * (1 + cos(3*phi - pi/6))`. The fourth
bead moves in a circle of radius 1.3 around the middle bond. Bond lengths
and bond angles stay fixed. At 73 orientations from 0 through 360 degrees,
the benchmark checks both energy and the torque on bead four about the bond
axis against the analytic energy and its negative angular derivative. Across
Python and NumPy the largest discrepancies were 2.45e-15 in energy and
6.67e-15 in torque (rounded up, reduced units).
[Rotation measurements](../benchmarks/results/torsion/rotation.csv)

## Matched trajectories and speed

The external LAMMPS executable and the NumPy engine integrated identical
coordinates and velocities for 100 steps at timestep 0.002. Both used unit
masses, periodic boundaries, shifted Lennard-Jones interactions with cutoff
2.5, harmonic bonds, harmonic angles and Fourier dihedrals. Bonded neighbors
retained their full pair interaction. The threefold cases replicate four-bead
chains on an 8-unit lattice. The five-bead case has two overlapping quartets
and three Fourier terms, including a negative amplitude and a constant.

| Particles | Dihedrals | Max force-component difference | Max total-energy difference per particle |
| ---: | ---: | ---: | ---: |
| 4 | 1 | 4.88e-15 | 3.89e-16 |
| 256 | 64 | 9.59e-14 | 2.44e-15 |
| 2,048 | 512 | 7.73e-13 | 4.88e-15 |
| 5 | 2 | 1.68e-14 | 2.22e-16 |

All 44 sampled frames passed the 1e-8 absolute threshold on position,
velocity, force and each energy per particle. Independent unit tests also
differentiate the energy along every Cartesian coordinate of a five-bead
chain crossing a periodic boundary. [Full trajectory results](../benchmarks/results/torsion/accuracy.csv)

| Particles | MatterWeave steps/s | LAMMPS steps/s |
| ---: | ---: | ---: |
| 4 | 5,708 | 2,156,427 |
| 256 | 3,123 | 118,740 |
| 2,048 | 856 | 15,290 |

Timings are for the whole integration loop on one pinned Intel Core
i9-12900K logical CPU. Each value uses the median of three 100-step runs
after 10 warm-up steps. Timed runs omit trajectory dumps. MatterWeave
computes frame energies every step. LAMMPS uses sparse thermodynamic output.
Python was 3.14.4, NumPy 2.5.5, and the LAMMPS wheel 2025.7.22.4.0.
[Individual timings](../benchmarks/results/torsion/timing.csv)

## Reproduce

From the MatterWeave repository root, install the arrays extra. Supply a
LAMMPS executable built with MOLECULE and EXTRA-MOLECULE. On Linux, choose
an available CPU for the single-core run.

```sh
python3 -m pip install '.[arrays]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0 \
    python3 -m benchmarks.torsion --lmp /absolute/path/to/lmp --out /tmp/torsion-results
```
