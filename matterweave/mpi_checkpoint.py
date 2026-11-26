"""Collective, single-file checkpoints on a shared POSIX filesystem."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
from mpi4py import MPI

from .mpi_md import _collective_error, _model_spec, periodic_mpi
from .potentials import LennardJones, LennardJonesMixture

_MAGIC_V1 = b"MatterWeave-MPI-v1\n"
_MAGIC = b"MatterWeave-MPI-v2\n"
_RECORD_V1 = np.dtype([("id", "<i8"), ("x", "<f8", (3,)), ("v", "<f8", (3,))])
_RECORD = np.dtype(_RECORD_V1.descr + [("mass", "<f8"), ("type", "<i8")])


def save_checkpoint(path, frame, *, comm=MPI.COMM_WORLD):
    """Write owned rows at disjoint offsets and publish after every rank succeeds."""
    box, dt, model = frame.settings
    settings = (frame.step, box, dt, _model_spec(model))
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
                                box=box, dt=float(dt), model=_model_spec(model))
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
            rows["mass"] = frame.masses if frame.masses is not None else 1.
            rows["type"] = frame.types if frame.types is not None else 1
            if (not np.isfinite(rows["x"]).all() or not np.isfinite(rows["v"]).all()
                    or not np.isfinite(rows["mass"]).all() or np.any(rows["mass"] <= 0)
                    or np.any(rows["type"] <= 0)):
                raise ValueError("checkpoint particle data must be finite with positive masses and types")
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
            magic = f.readline(64)
            if magic not in (_MAGIC, _MAGIC_V1):
                raise ValueError("unsupported MPI checkpoint format")
            record = _RECORD if magic == _MAGIC else _RECORD_V1
            header = f.readline(16*1024*1024)
            if not header.endswith(b"\n"):
                raise ValueError("MPI checkpoint header is too long or incomplete")
            metadata = json.loads(header)
            count = metadata["particles"]
            header_size = f.tell()
            if type(count) is not int or count < 1 or (
                os.fstat(f.fileno()).st_size != header_size + count * record.itemsize
            ):
                raise ValueError("invalid MPI checkpoint length")
            start = count * comm.rank // comm.size
            stop = count * (comm.rank + 1) // comm.size
            f.seek(header_size + start * record.itemsize)
            rows = np.fromfile(f, dtype=record, count=stop-start)
            if len(rows) != stop-start:
                raise ValueError("incomplete MPI checkpoint")
            params = dict(metadata["model"])
            style = params.pop("style", "lennard_jones")
            if style not in ("lennard_jones", "lennard_jones_mixture"):
                raise ValueError("unsupported MPI checkpoint pair model")
            model = (LennardJonesMixture if style == "lennard_jones_mixture" else LennardJones)(**params)
            generation = metadata["generation"]
            if not isinstance(generation, str) or not generation:
                raise ValueError("invalid MPI checkpoint generation")
            box, dt, step = metadata["box"], metadata["dt"], metadata["step"]
    except Exception as exc:
        error = str(exc)
    _collective_error(comm, error)
    if len(set(comm.allgather(generation))) != 1:
        raise ValueError("checkpoint replaced during open; retry restart")
    return periodic_mpi(rows["id"], rows["x"], rows["v"], box, model=model, dt=dt,
                        start_step=step, steps=steps, comm=comm, pressure=pressure,
                        masses=rows["mass"] if magic == _MAGIC else 1.,
                        types=rows["type"] if magic == _MAGIC else None)
