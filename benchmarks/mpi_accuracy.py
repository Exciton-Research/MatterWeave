"""Run with four MPI ranks from a shared working directory."""

import csv
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from mpi4py import MPI
import numpy as np

from matterweave.array_md import Frame, periodic_lj
from matterweave.mpi_checkpoint import restart, save_checkpoint
from matterweave.mpi_md import periodic_mpi
from .lammps_compare import DT, MODEL, system


def collect(comm, local, ids, box, step, crossing):
    """Check local ownership, then assemble an ID-ordered frame on rank zero."""
    if local.step != step:
        raise AssertionError(f"Expected step {step}, received {local.step}")
    edges = np.linspace(0., box[0], comm.size + 1)
    wrapped = local.positions[:, 0] % box[0]
    if np.any((wrapped < edges[comm.rank]) | (wrapped >= edges[comm.rank + 1])):
        raise AssertionError(f"Incorrect ownership on rank {comm.rank} at step {step}")
    if crossing and step in (0, 1) and comm.size > 1:
        # The first particle crosses the center plane, the third the periodic seam.
        before = (comm.size // 2 - 1, comm.size - 1)
        after = (comm.size // 2, 0)
        for index, owner in zip((0, 2), before if step == 0 else after):
            if comm.rank == owner:
                found = np.flatnonzero(local.ids == ids[index])
                if len(found) != 1 or abs(local.forces[found[0], 0]) < 0.1:
                    raise AssertionError(f"Missing interacting particle {ids[index]} at step {step}")
    pieces = comm.gather((local.ids, local.positions, local.velocities, local.forces))
    if comm.rank == 0:
        keys, x, v, f = (np.concatenate(column) for column in zip(*pieces))
        order = np.argsort(keys)
        np.testing.assert_array_equal(keys[order], ids)
        return Frame(step, x[order], v[order], f[order], local.potential_energy,
                     local.kinetic_energy)


def differences(actual, reference):
    if actual.step != reference.step:
        raise AssertionError(f"Frame mismatch: {actual.step} vs {reference.step}")
    components = [np.max(np.abs(a - b)) for a, b in
                  ((actual.positions, reference.positions), (actual.velocities, reference.velocities),
                   (actual.forces, reference.forces))]
    a, b = actual, reference
    energies = np.array([a.potential_energy - b.potential_energy,
                         a.kinetic_energy - b.kinetic_energy,
                         (a.potential_energy + a.kinetic_energy)
                         - (b.potential_energy + b.kinetic_energy)])
    errors = np.concatenate((components, np.abs(energies) / len(a.positions)))
    if not np.all(errors < 1e-8):
        raise AssertionError(f"Absolute differences at step {a.step}: {errors}")
    return errors


def run_case(comm, checkpoint, crossing, writer):
    if crossing:
        box = np.array([12., 8., 8.])
        x = np.array([[5.999, 1., 1.], [7.2, 1., 1.], [11.999, 5., 1.], [1.2, 5., 1.]])
        v = np.zeros_like(x)
        v[[0, 2], 0] = 1.
        steps = 20
    else:
        x, v, box, _ = system("fluid", 8, 42)
        steps = 100
    ids = np.arange(len(x), dtype=np.int64) + 2**53 + 1
    part = slice(comm.rank, None, comm.size)
    frames = periodic_mpi(ids[part], x[part], v[part], box, steps=steps, dt=DT, comm=comm)
    if comm.rank == 0:
        reference = periodic_lj(x, v, box, model=MODEL, steps=steps, dt=DT)
    midpoint = steps // 2
    maximum = np.zeros(6)
    restart_maximum = np.zeros(6)
    resumed = None
    for step in range(steps + 1):
        local = next(frames)
        full = collect(comm, local, ids, box, step, crossing)
        if comm.rank == 0:
            maximum = np.maximum(maximum, differences(full, next(reference)))
        if not crossing and step == midpoint:
            if comm.size == 2:
                save_checkpoint(checkpoint, local, comm=comm)
            elif comm.size == 4:
                resumed = restart(checkpoint, steps=steps - midpoint, comm=comm)
        if resumed is not None:
            restored = collect(comm, next(resumed), ids, box, step, crossing)
            if comm.rank == 0:
                restart_maximum = np.maximum(restart_maximum, differences(restored, full))
    if comm.rank == 0:
        writer.writerow(("crossings" if crossing else "fluid", comm.size, len(ids),
                         0, steps, steps + 1, *maximum))
        if resumed is not None:
            writer.writerow(("restart_2_to_4", comm.size, len(ids), midpoint, steps,
                             steps - midpoint + 1, *restart_maximum))


def main():
    world = MPI.COMM_WORLD
    if world.size != 4:
        raise ValueError("Launch with mpiexec -n 4")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if world.rank == 0:
        writer.writerow(("case", "ranks", "particles", "first_step", "last_step", "frames",
                         "position", "velocity", "force", "pe_per_atom", "ke_per_atom",
                         "total_per_atom"))
    # One launch exercises three communicator sizes and a shared checkpoint.
    with TemporaryDirectory(dir=".") if world.rank == 0 else nullcontext() as tmp:
        checkpoint = Path(world.bcast(tmp)) / "fluid.mwmpi"
        for size in (1, 2, 4):
            comm = world.Split(0 if world.rank < size else MPI.UNDEFINED, world.rank)
            if world.rank < size:
                run_case(comm, checkpoint, False, writer)
                run_case(comm, checkpoint, True, writer)
                comm.Free()


if __name__ == "__main__":
    main()
