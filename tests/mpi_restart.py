"""Run write on two ranks and read on three ranks, using the same scratch path."""

import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from mpi4py import MPI

from matterweave import LennardJones
from matterweave.array_md import periodic_lj
from matterweave.mpi_checkpoint import restart, save_checkpoint
from matterweave.mpi_md import periodic_mpi

mode, filename = sys.argv[1:]
path = Path(filename)
comm = MPI.COMM_WORLD
ids = np.arange(6, dtype=np.int64) + 2**53 + 100
x = np.array([(3.99, 1, 1), (5.15, 1, 1), (11.99, 3, 1),
              (1.16, 3, 1), (5.99, 5, 1), (7.2, 5, 1)])
v = np.array([(.8, 0, 0), (.1, 0, 0), (.7, 0, 0), (0, 0, 0), (.9, 0, 0), (0, 0, 0)])
box = (12., 8., 7.)
model = LennardJones(epsilon=.85, sigma=.94, cutoff=2.65)
dt = .003
if mode == "write":
    assert comm.size == 2
    part = slice(comm.rank, None, comm.size)
    for frame in periodic_mpi(ids[part], x[part], v[part], box, model=model, dt=dt, steps=12):
        if frame.step == 11:
            save_checkpoint(path, frame)
    failure = patch("os.fsync", side_effect=OSError("injected shard failure"))
    with failure if comm.rank == 1 else nullcontext():
        try:
            save_checkpoint(path, frame)
        except ValueError as exc:
            assert "injected shard failure" in str(exc)
        else:
            raise AssertionError("failure was not reported")
elif mode == "read":
    assert comm.size == 3
    if comm.rank == 0:
        baseline = list(periodic_lj(x, v, box, model=model, dt=dt, steps=40))
    for offset, frame in enumerate(restart(path, steps=29)):
        assert frame.step == 11 + offset
        parts = comm.gather((frame.ids, frame.positions, frame.velocities, frame.forces))
        if comm.rank == 0:
            reference = baseline[frame.step]
            keys, pos, vel, forces = (np.concatenate(column) for column in zip(*parts))
            order = np.argsort(keys)
            np.testing.assert_array_equal(keys[order], ids)
            for actual, expected in ((pos, reference.positions), (vel, reference.velocities),
                                     (forces, reference.forces)):
                np.testing.assert_allclose(actual[order], expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose((frame.potential_energy, frame.kinetic_energy),
                                       (reference.potential_energy, reference.kinetic_energy),
                                       rtol=1e-12, atol=1e-12)
else:
    raise ValueError("expected write or read")
if comm.rank == 0:
    print(mode, "passed")
