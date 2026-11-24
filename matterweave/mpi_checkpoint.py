"""Collective, single-file checkpoints on a shared POSIX filesystem."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
from mpi4py import MPI

from .mpi_md import _collective_error, periodic_mpi
from .potentials import LennardJones

_MAGIC = b"MatterWeave-MPI-v1\n"
_RECORD = np.dtype([("id", "<i8"), ("x", "<f8", (3,)), ("v", "<f8", (3,))])


def save_checkpoint(path, frame, *, comm=MPI.COMM_WORLD):
    """Write owned rows at disjoint offsets and publish after every rank succeeds."""
    box, dt, model = frame.settings
    settings = (frame.step, box, dt, model.epsilon, model.sigma, model.cutoff, model.search)
    if any(other != settings for other in comm.allgather(settings)):
        raise ValueError("checkpoint settings and step must match on all ranks")
    count = len(frame.ids)
    offset = comm.exscan(count, op=MPI.SUM) or 0
    total = comm.allreduce(count, op=MPI.SUM)
    temp = None
    header_size = 0
    error = None
    try:
        if comm.rank == 0:
            try:
                path = Path(path)
                metadata = dict(generation=uuid4().hex, particles=total, step=frame.step,
                                box=box, dt=float(dt), model=dict(epsilon=float(model.epsilon),
                                sigma=float(model.sigma), cutoff=float(model.cutoff), search=model.search))
                with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
                    temp = f.name
                    f.write(_MAGIC + json.dumps(metadata).encode("ascii") + b"\n")
                    header_size = f.tell()
                    f.truncate(header_size + total * _RECORD.itemsize)
            except Exception as exc:
                error = str(exc)
        _collective_error(comm, error)
        temp, header_size = comm.bcast((temp, header_size), root=0)
        try:
            rows = np.empty(count, dtype=_RECORD)
            rows["id"], rows["x"], rows["v"] = frame.ids, frame.positions, frame.velocities
            with open(temp, "r+b") as f:
                f.seek(header_size + offset * _RECORD.itemsize)
                rows.tofile(f)
                f.flush()
                os.fsync(f.fileno())
        except Exception as exc:
            error = str(exc)
        _collective_error(comm, error)
        if comm.rank == 0:
            try:
                os.replace(temp, path)
            except OSError as exc:
                error = str(exc)
        _collective_error(comm, error)
    finally:
        if comm.rank == 0 and temp is not None:
            Path(temp).unlink(missing_ok=True)


def restart(path, *, steps, comm=MPI.COMM_WORLD, pressure=False):
    """Read a balanced slice per current rank, then redistribute by position."""
    error = None
    try:
        with open(path, "rb") as f:
            if f.readline(64) != _MAGIC:
                raise ValueError("unsupported MPI checkpoint format")
            metadata = json.loads(f.readline(8192))
            count = metadata["particles"]
            header_size = f.tell()
            if type(count) is not int or count < 1 or (
                os.fstat(f.fileno()).st_size != header_size + count * _RECORD.itemsize
            ):
                raise ValueError("invalid MPI checkpoint length")
            start = count * comm.rank // comm.size
            stop = count * (comm.rank + 1) // comm.size
            f.seek(header_size + start * _RECORD.itemsize)
            rows = np.fromfile(f, dtype=_RECORD, count=stop-start)
            if len(rows) != stop-start:
                raise ValueError("incomplete MPI checkpoint")
            model = LennardJones(**metadata["model"])
            generation = metadata["generation"]
            box, dt, step = metadata["box"], metadata["dt"], metadata["step"]
    except Exception as exc:
        error = str(exc)
    _collective_error(comm, error)
    if len(set(comm.allgather(generation))) != 1:
        raise ValueError("checkpoint replaced during open; retry restart")
    return periodic_mpi(rows["id"], rows["x"], rows["v"], box, model=model, dt=dt,
                        start_step=step, steps=steps, comm=comm, pressure=pressure)
