"""Time cached and fresh neighbors on the same distributed fluid."""

import csv
import sys
from time import perf_counter

from mpi4py import MPI
import numpy as np

from matterweave import LennardJones
from matterweave.mpi_md import lattice, periodic_mpi


def main():
    comm = MPI.COMM_WORLD
    initial = lattice((12, 12, 12), comm)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    if comm.rank == 0:
        writer.writerow(['ranks', 'particles', 'skin', 'trial', 'steps', 'seconds', 'steps_per_second', 'neighbor_builds'])
    for trial in range(3):
        expected = None
        for skin in ((0., .3) if trial % 2 == 0 else (.3, 0.)):
            frames = periodic_mpi(*initial, (15.6,)*3, model=LennardJones(skin=skin), steps=100)
            next(frames)
            comm.Barrier()
            start = perf_counter()
            rebuilds = 0
            for frame in frames:
                rebuilds += frame.neighbors_rebuilt
            seconds = comm.allreduce(perf_counter()-start, op=MPI.MAX)
            rebuilds = comm.allreduce(rebuilds)
            parts = comm.gather((frame.ids, frame.positions, frame.velocities, frame.forces), root=0)
            if comm.rank == 0:
                ids, x, v, f = (np.concatenate(column) for column in zip(*parts))
                order = np.argsort(ids)
                actual = [x[order], v[order], f[order], np.array([frame.potential_energy, frame.kinetic_energy])]
                if expected is not None:
                    for a, b in zip(actual, expected):
                        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-11)
                expected = actual
                writer.writerow([comm.size, 1728, skin, trial, 100, seconds, 100/seconds, rebuilds])


if __name__ == '__main__':
    main()
