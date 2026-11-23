# Single-node simulations with NumPy

The array backend integrates a three-dimensional, single-species Lennard-Jones
system in a fixed rectangular periodic box. It uses float64 positions, velocities
and forces. CPU workers evaluate disjoint blocks of particles, accumulating
each particle's force locally. A Verlet neighbor list stores candidate indices
and rebuilds when a particle moves more than half the skin from its build
position. At fixed density and cutoff, the number of stored neighbors per
particle typically stays bounded as system size grows.

## Run a fixed-density benchmark

Install from the repository root with `python3 -m pip install '.[arrays]'`.
Use `--side 48` for 110,592 particles or `--side 100` for 1,000,000. The
lattice spacing is 1.3, the cutoff is 2.5, and the skin is 0.3 in reduced units.
Use the same side, timestep, and number of steps to compare worker counts.
On Linux, this command measures process wall time and peak resident memory:

```sh
/usr/bin/time -f 'elapsed_s=%e peak_rss_kib=%M' python3 -m matterweave fluid \
    --backend numpy --side 100 --workers 4 --steps 10
```

## Use your own initial state

```python
from matterweave import LennardJones
from matterweave.array_md import periodic_lj

frames = periodic_lj(
    positions=[(0.0, 0.0, 0.0), (1.2, 0.0, 0.0)],
    velocities=[(0.1, 0.0, 0.0), (-0.1, 0.0, 0.0)],
    box=(8.0, 8.0, 8.0),
    masses=[1.0, 2.0],
    model=LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, skin=0.3),
    dt=0.002, steps=100, workers=2,
)
for frame in frames:
    if frame.step % 25 == 0:
        print(frame.step, frame.potential_energy + frame.kinetic_energy)
```

The iterator yields the initial frame and then one per completed timestep.
Rows retain their input order. Positions are unwrapped and frame arrays are
read-only. Consume frames as they arrive to keep trajectory storage bounded.
The backend supports scalar mass or one mass per particle. The reference
backend provides bonded interactions, open boundaries, and user-defined
potentials. Multi-node MPI and GPU execution are outside this release's scope.

## Measured runs

On an Intel Core i9-12900K with Python 3.14.4 and NumPy 2.5.5, one run at
each size gave the following results. Times include startup, initialization,
neighbor-list construction, and 10 integration steps with four worker threads.

| Particles | Wall time | Peak resident memory |
| ---: | ---: | ---: |
| 110,592 | 1.12 s | 143 MiB |
| 1,000,000 | 8.93 s | 876 MiB |

These short runs exercise capacity and throughput for this specific fluid.
To assess a production trajectory, measure at the intended density, timestep,
cutoff, and output frequency over enough steps to include repeated neighbor
rebuilds. For a numerical check, the test suite compares small periodic
trajectories with the direct all-pairs engine, including unequal masses,
periodic crossings, and Verlet rebuilds.
