"""Launcher integration checks: mpiexec -n 2 python -m tests.mpi_fluid."""

from mpi4py import MPI
import numpy as np

from matterweave import LennardJones
from matterweave.array_md import periodic_lj
from matterweave.mpi_md import periodic_mpi

comm = MPI.COMM_WORLD
rank = comm.rank
assert comm.size in (2, 3)
length = 4. * comm.size
box = (length, 6., 6.)
# Both internal and end-to-start crossings, with empty initial ranks.
x = np.array([(3.99, 1., 1.), (5.2, 1., 1.), (length-.01, 3., 1.),
              (1.15, 3., 1.), (2.5, 1., 1.)])
v = np.array([(0.8,0,0), (0.1,0,0), (0.7,0,0), (0.,0,0), (0.,0,0)])
idx = np.arange(len(x)) if rank == 0 else np.empty(0, dtype=int)
model = LennardJones(epsilon=.85, sigma=.95)
frames = periodic_mpi(idx, x[idx], v[idx], box, model=model, steps=40, pressure=True)
if rank == 0:
    baseline = periodic_lj(x, v, box, model=model, steps=40, pressure=True)
for frame in frames:
    owners = ((frame.positions[:, 0] % length) / length * comm.size).astype(int)
    assert comm.allreduce(bool(np.all(owners == rank)), op=MPI.LAND)
    parts = comm.gather((frame.ids, frame.positions, frame.velocities, frame.forces), root=0)
    if rank == 0:
        reference = next(baseline)
        ids, pos, vel, forces = (np.concatenate(column) for column in zip(*parts))
        order = np.argsort(ids)
        np.testing.assert_array_equal(ids[order], np.arange(len(x)))
        for actual, expected in ((pos, reference.positions), (vel, reference.velocities),
                                 (forces, reference.forces)):
            np.testing.assert_allclose(actual[order], expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(frame.pressure_tensor, reference.pressure_tensor, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose((frame.potential_energy, frame.kinetic_energy),
                                   (reference.potential_energy, reference.kinetic_energy))
if rank == 0:
    assert pos[order][0, 0] > 4. and pos[order][2, 0] > length

# A particle may traverse multiple slabs within one timestep.
idx = np.array([27], dtype=int) if rank == 0 else np.empty(0, dtype=int)
for frame in periodic_mpi(idx, np.zeros((len(idx), 3)), np.tile((9.,0.,0.), (len(idx), 1)),
                          box, dt=1., steps=1):
    pass
assert list(frame.ids) == ([27] if rank == int(9. % length / 4.) else [])

# All ranks must receive errors, including ranks with no offending particles.
for ids, coordinates, error in ((np.array([0]), [(rank, 0., 0.)], "duplicate"),
                                (np.array([rank]), [(0., 0., 0.)], "overlap")):
    try:
        next(periodic_mpi(ids, coordinates, np.zeros((1,3)), box))
    except ValueError as exc:
        assert error in str(exc)
    else:
        raise AssertionError(error)
if rank == 0:
    print(f"verified {comm.size} ranks, both crossings, global energies and collective errors")
