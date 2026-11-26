"""MPI masses, types, cached neighbors, and restart across rank counts.

Run write with two ranks, then read with three, using the same scratch path.
"""

import json
from pathlib import Path
import sys

from mpi4py import MPI
import numpy as np

from matterweave import LennardJonesMixture
from matterweave.array_md import periodic_md
from matterweave.mpi_md import periodic_mpi
from matterweave.mpi_checkpoint import restart, save_checkpoint

comm = MPI.COMM_WORLD
mode, filename = sys.argv[1:]
ids = np.arange(8, dtype=np.int64)+2**53+100
x = np.array([(5.99, 1, 1), (7.15, 1, 1), (11.99, 3, 1), (1.16, 3, 1),
              (3.99, 5, 1), (5.16, 5, 1), (8.4, 5, 3), (10.2, 5, 3)])
v = np.array([(.8, 0, 0), (.1, 0, 0), (.7, 0, 0), (0, 0, 0), (.9, 0, 0),
              (0, 0, 0), (.2, .1, 0), (-.1, 0, 0)])
labels = np.array([1, 7, 7, 1, 1, 7, 1, 7])
mass = np.array([1., 2., 1.5, .7, 2., 1., .9, 1.8])
box = (12., 8., 7.)
model = LennardJonesMixture([(1, 1, .85, .94, 2.5), (7, 7, .5, 1., 2.4)],
                           skin=.3, cutoff_mode='force_shift')
if comm.rank == 0:
    baseline = list(periodic_md(x, v, box, model=model, masses=mass, types=labels,
                                steps=40, pressure=True))
if mode == 'write':
    part = np.arange(len(ids)) if comm.rank == 0 else np.array([], dtype=int)
    frames = periodic_mpi(ids[part], x[part], v[part], box, model=model,
                          masses=mass[part], types=labels[part], steps=40, pressure=True)
elif mode == 'read':
    frames = restart(filename, steps=23, pressure=True)
else:
    raise ValueError('expected write or read')
maximum = 0.
rebuilds = 0
count = 0
for frame in frames:
    rebuilds += comm.allreduce(int(frame.neighbors_rebuilt))
    count += 1
    arrays = (frame.ids, frame.positions, frame.velocities, frame.forces, frame.masses, frame.types)
    parts = comm.gather(arrays, root=0)
    if comm.rank == 0:
        keys, pos, vel, forces, actual_mass, types = (np.concatenate(column) for column in zip(*parts))
        order = np.argsort(keys)
        expected = baseline[frame.step]
        np.testing.assert_array_equal(keys[order], ids)
        np.testing.assert_array_equal(actual_mass[order], mass)
        np.testing.assert_array_equal(types[order], labels)
        for actual, target in ((pos[order], expected.positions), (vel[order], expected.velocities),
                               (forces[order], expected.forces), (frame.pressure_tensor, expected.pressure_tensor),
                               ([frame.potential_energy, frame.kinetic_energy],
                                [expected.potential_energy, expected.kinetic_energy])):
            maximum = max(maximum, float(np.max(abs(np.asarray(actual)-target))))
            np.testing.assert_allclose(actual, target, rtol=1e-12, atol=1e-12)
    if mode == 'write' and frame.step == 17:
        save_checkpoint(filename, frame)
assert rebuilds < count*comm.size, 'neighbors were not reused'
if comm.rank == 0:
    print(json.dumps(dict(case=mode, ranks=comm.size, frames=count,
                         neighbor_builds=rebuilds, max_absolute_difference=maximum)))

# Invalid masses must fail collectively, including on initially empty ranks.
try:
    next(periodic_mpi([comm.rank], [[comm.rank, 0., 0.]], [[0., 0., 0.]], box,
                       masses=-1. if comm.rank == 1 else 1.))
except ValueError as exc:
    assert 'mass' in str(exc)
else:
    raise AssertionError('invalid mass was accepted')
