"""Time a collective checkpoint write or restart. Use the same path for both runs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from mpi4py import MPI

from matterweave.mpi_checkpoint import restart, save_checkpoint
from matterweave.mpi_md import lattice, periodic_mpi

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("write", "read"))
parser.add_argument("path", type=Path)
parser.add_argument("--side", type=int, default=48)
args = parser.parse_args()
comm = MPI.COMM_WORLD
if args.mode == "write":
    shape = (args.side,)*3
    frames = periodic_mpi(*lattice(shape, comm), 1.3*np.array(shape), steps=1)
    for frame in frames:
        pass
comm.Barrier()
start = perf_counter()
if args.mode == "write":
    save_checkpoint(args.path, frame)
else:
    frame = next(restart(args.path, steps=0))
elapsed = comm.reduce(perf_counter() - start, op=MPI.MAX)
count = comm.reduce(len(frame.ids))
if comm.rank == 0:
    print(f"{args.mode}: ranks={comm.size} particles={count} bytes={args.path.stat().st_size} "
          f"elapsed={elapsed:.4f}s")
