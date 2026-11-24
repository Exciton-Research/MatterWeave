"""Distributed periodic, unit-mass Lennard-Jones dynamics with x-slab ownership."""

import argparse
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
from mpi4py import MPI

from .array_md import _Bins, _block_force, _outer_sum, _pair_kernel
from .pressure import PressureTensor, _from_moments
from .potentials import LennardJones


@dataclass(frozen=True)
class LocalFrame:
    step: int
    ids: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    forces: np.ndarray
    potential_energy: float  # global
    kinetic_energy: float    # global
    halo_count: int
    communication_seconds: float  # local, this step, includes collective waiting
    force_seconds: float
    settings: tuple  # box lengths, dt, model
    pressure_tensor: PressureTensor | None = None


def _migrate(comm, ids, x, v, box_length):
    owners = np.minimum(((x[:, 0] % box_length) / box_length * comm.size).astype(int),
                        comm.size - 1)
    staying = owners == comm.rank
    sends = [None] * comm.size
    for dest in np.unique(owners[~staying]):
        selected = owners == dest
        sends[dest] = (ids[selected], x[selected], v[selected])
    parts = [(ids[staying], x[staying], v[staying])]
    parts.extend(packet for packet in comm.alltoall(sends) if packet is not None)
    return tuple(np.concatenate(column) for column in zip(*parts))


def _halo(comm, x, length, cutoff):
    if comm.size == 1:
        return x
    left = (comm.rank - 1) % comm.size
    right = (comm.rank + 1) % comm.size
    width = length / comm.size
    dx = x[:, 0] % length - width * comm.rank
    near_left = dx <= cutoff
    near_right = dx >= width - cutoff
    if left == right:
        ghost = comm.sendrecv(x[near_left | near_right], dest=left, source=right)
        return np.concatenate((x, ghost))
    from_right = comm.sendrecv(x[near_left], dest=left, source=right)
    from_left = comm.sendrecv(x[near_right], dest=right, source=left)
    return np.concatenate((x, from_left, from_right))


def _collective_error(comm, message):
    messages = comm.allgather(message)
    for rank, error in enumerate(messages):
        if error:
            raise ValueError(f"rank {rank}: {error}")


def periodic_mpi(ids, positions, velocities, box, *, model=None, dt=0.002, steps=20,
                 comm=MPI.COMM_WORLD, start_step=0, pressure=False):
    """Collectively yield local snapshots; all ranks must advance in lockstep.

    Input particles may start on any rank. IDs are globally unique int64 values.
    Unit masses, orthorhombic periodic boundaries and a slab width >= cutoff
    are required. Energies are reduced globally. Positions remain unwrapped.
    """
    model = LennardJones() if model is None else model
    error = None
    try:
        if not isinstance(model, LennardJones):
            raise ValueError("MPI requires a Lennard-Jones pair model")
        if model.special_bonds is not None:
            raise ValueError("special bond weights require a single-node backend")
        ids = np.array(ids, copy=True)
        if ids.size and ids.dtype.kind not in "iu":
            raise ValueError("expected integer particle IDs")
        if ids.dtype.kind == "u" and ids.size and ids.max() > np.iinfo(np.int64).max:
            raise ValueError("IDs must fit in a signed 64-bit integer")
        ids = ids.astype(np.int64)
        x = np.array(positions, dtype=float, copy=True)
        v = np.array(velocities, dtype=float, copy=True)
        box = np.asarray(box, dtype=float).copy()
        if ids.ndim != 1 or x.shape != (len(ids), 3) or v.shape != x.shape:
            raise ValueError("expected one ID and two Cartesian vectors per particle")
        if not np.isfinite(x).all() or not np.isfinite(v).all():
            raise ValueError("particle state must be finite")
        if box.shape != (3,) or not np.isfinite(box).all() or min(box) < 2 * model.cutoff:
            raise ValueError("expected periodic side lengths at least twice the cutoff")
        if box[0] / comm.size < model.cutoff:
            raise ValueError("slab width must be at least the cutoff")
        if not isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 0:
            raise ValueError("invalid timestep or step count")
        if type(start_step) is not int or start_step < 0:
            raise ValueError("invalid starting step")
        if model.skin or model.search not in ("auto", "cell"):
            raise ValueError("MPI uses fresh cell searches with zero skin")
    except (ValueError, TypeError, OverflowError) as exc:
        error = str(exc)
    _collective_error(comm, error)
    settings = (tuple(box), dt, steps, start_step, model.epsilon, model.sigma, model.cutoff, pressure)
    if any(other != settings for other in comm.allgather(settings)):
        raise ValueError("simulation settings must match on all ranks")
    if comm.allreduce(len(ids), op=MPI.SUM) == 0:
        raise ValueError("at least one particle is required")
    # Distribute ID validation without gathering the full particle set.
    buckets = ids % comm.size
    shard = np.concatenate(comm.alltoall([ids[buckets == r] for r in range(comm.size)]))
    _collective_error(comm, "duplicate particle IDs" if len(np.unique(shard)) != len(shard) else None)
    del buckets, shard
    kernel = _pair_kernel(model)
    for step in range(steps + 1):
        if step:
            v = v + 0.5 * dt * forces
            x = x + dt * v
        start = perf_counter()
        ids, x, v = _migrate(comm, ids, x, v, box[0])
        local = _halo(comm, x, box[0], model.cutoff)
        exchange = perf_counter() - start
        start = perf_counter()
        forces = np.empty_like(x)
        potential = 0.
        tally = np.zeros(6) if pressure else None
        error = None
        try:
            if len(x):
                bins = _Bins(local, box, model.cutoff)
                for offset in range(0, len(x), 1024):
                    owners = np.arange(offset, min(offset + 1024, len(x)))
                    pairs = bins.neighbors(local, owners, model.cutoff)
                    forces[owners], energy, block_tally = _block_force(local, owners, pairs, box, model, kernel, pressure)
                    if pressure:
                        tally += block_tally
                    potential += energy
        except ValueError as exc:
            error = str(exc)
        force_seconds = perf_counter() - start
        start = perf_counter()
        _collective_error(comm, error)
        exchange += perf_counter() - start
        if step:
            v += 0.5 * dt * forces
        totals = np.array([potential, 0.5 * np.sum(v*v)])
        if pressure:
            totals = np.concatenate((totals, tally + _outer_sum(v, v)))
        start = perf_counter()
        comm.Allreduce(MPI.IN_PLACE, totals, op=MPI.SUM)
        if not np.isfinite(totals).all():
            raise ValueError("global energy or pressure moment exceeds the finite range")
        exchange += perf_counter() - start
        for array in (ids, x, v, forces):
            array.flags.writeable = False
        tensor = _from_moments(totals[2:], box) if pressure else None
        yield LocalFrame(start_step + step, ids, x, v, forces, totals[0], totals[1], len(local)-len(x),
                         exchange, force_seconds, (tuple(box), dt, model), tensor)


def lattice(shape, comm):
    """Generate rank-local planes with identical initial conditions across rank counts."""
    nx, ny, nz = shape
    yz = np.indices((ny, nz)).reshape(2, -1).T
    parts = []
    for i in range(nx):
        if i * comm.size // nx == comm.rank:
            x = 1.3 * np.column_stack((np.full(len(yz), i), yz))
            rng = np.random.default_rng([42, i])
            parts.append((i*ny*nz + np.arange(len(yz)), x, rng.normal(0., .8, x.shape)))
    if not parts:
        return np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3))
    return tuple(np.concatenate(column) for column in zip(*parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--shape", type=int, nargs=3)
    source.add_argument("--resume", metavar="FILE")
    parser.add_argument("--checkpoint", metavar="FILE")
    parser.add_argument("--checkpoint-every", type=int, metavar="N")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--pressure", action="store_true", help="also report scalar and tensor pressure")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    from .mpi_checkpoint import restart, save_checkpoint
    if args.checkpoint_every is not None and (not args.checkpoint or args.checkpoint_every < 1):
        parser.error("--checkpoint-every requires a positive interval and --checkpoint FILE")
    shape = args.shape or (16, 16, 16)
    if min(shape) < 4 or args.steps < 0:
        parser.error("each dimension must be at least four and steps nonnegative")
    if args.resume:
        frames = restart(args.resume, steps=args.steps, comm=comm, pressure=args.pressure)
    else:
        frames = periodic_mpi(*lattice(shape, comm), 1.3*np.array(shape),
                              steps=args.steps, comm=comm, pressure=args.pressure)
    communication = force = 0.
    if comm.rank == 0 and not args.benchmark:
        print("step,potential,kinetic,total" + (",pressure,pxx,pyy,pzz,pxy,pxz,pyz" if args.pressure else ""))
    for offset, frame in enumerate(frames):
        if args.checkpoint and (offset == args.steps or
                                (offset and args.checkpoint_every and
                                 frame.step % args.checkpoint_every == 0)):
            save_checkpoint(args.checkpoint, frame, comm=comm)
        if offset == 0:
            particles = comm.allreduce(len(frame.ids), op=MPI.SUM)
            comm.Barrier()
            start = perf_counter()
        else:
            communication += frame.communication_seconds
            force += frame.force_seconds
        if comm.rank == 0 and not args.benchmark:
            u, k = frame.potential_energy, frame.kinetic_energy
            row = f"{frame.step},{u:.12g},{k:.12g},{u+k:.12g}"
            if args.pressure:
                tensor = frame.pressure_tensor
                row += "".join(f",{p:.12g}" for p in (tensor.scalar, *tensor))
            print(row)
    if args.benchmark:
        from resource import RUSAGE_SELF, getrusage
        values = np.array([perf_counter()-start, communication, force,
                           getrusage(RUSAGE_SELF).ru_maxrss/1024])
        comm.Allreduce(MPI.IN_PLACE, values, op=MPI.MAX)
        hosts = comm.gather(MPI.Get_processor_name(), root=0)
        if comm.rank == 0:
            elapsed, communication, force, memory = values
            print(f"particles={particles} ranks={comm.size} hosts={len(set(hosts))} "
                  f"steps/s={args.steps/elapsed:.3f} communication_s={communication:.3f} "
                  f"force_s={force:.3f} max_rank_MiB={memory:.1f}")


if __name__ == "__main__":
    main()
