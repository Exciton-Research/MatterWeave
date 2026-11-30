"""Run a molecular dynamics simulation in reduced units."""

import argparse
import csv
import json
from dataclasses import replace
import sys
from contextlib import closing, ExitStack
from itertools import product
from math import cos, isfinite, prod, radians, sin
from pathlib import Path
from random import Random
from zipfile import BadZipFile

from . import Cell, FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones, State, velocity_verlet
from .potentials import LennardJonesMixture, TabulatedPair
from .core import kinetic_temperature
from .pressure import pressure_tensor


def torsion_positions(phi):
    """Rotate bead four about the middle bond, preserving all bond lengths and angles."""
    arm = 1.3
    return ((2., 2.+arm, 2.), (2., 2., 2.), (2.+arm, 2., 2.),
            (2.+arm, 2.+arm*cos(phi), 2.+arm*sin(phi)))


def example(name, side=4):
    rng = Random(42)
    if name == "fluid":
        cell = Cell((1.3 * side,)*3)
        positions = tuple(tuple(1.3*x for x in site)
                          for site in product(range(side), repeat=3))
        terms = [LennardJones(skin=0.3)]
    elif name == "torsion":
        cell = Cell((8.,)*3)
        positions = torsion_positions(radians(45))
        terms = [HarmonicBonds(((0, 1), (1, 2), (2, 3)), 30., 1.3), LennardJones(skin=.3),
                 HarmonicAngles(((0, 1, 2), (1, 2, 3)), 8., radians(90)),
                 FourierDihedrals(((0, 1, 2, 3),), ((1.2, 3, radians(30)),))]
    else:
        cell = None
        positions = tuple((1.12*i, 0., 0.) for i in range(8))
        bonds = tuple((i, i+1) for i in range(7))
        terms = [HarmonicBonds(bonds, 30., 1.12), LennardJones()]
        if name == "bent-chain":
            cell = Cell((14., 8., 8.))
            positions = tuple((1.12*i*cos(radians(30)), 1.12*(i % 2)*sin(radians(30)), 0.)
                              for i in range(8))
            terms.append(HarmonicAngles(tuple((i, i+1, i+2) for i in range(6)),
                                        stiffness=8., theta0=radians(110)))
    n = len(positions)
    velocities = tuple(tuple(rng.gauss(0., 0.8) for _ in range(3)) for _ in range(n))
    return State(tuple(range(n)), (1.,)*n, positions, velocities, cell), terms


def _frames(args, run):
    thermostat = run.thermostat if run else None
    if args.backend == "python":
        state, terms = (run.state, run.potentials) if run else example(args.example, args.side)
        box = state.cell.lengths if state.cell else None
        for state, result in velocity_verlet(state, terms, args.dt, args.steps, thermostat=thermostat,
                                             virial=args.pressure, constraints=run.constraints if run else None):
            box=state.cell.lengths if state.cell else None
            yield state, result.forces, result.energy, box, pressure_tensor(state, result) if args.pressure else None
        return

    try:
        import numpy as np
        from .array_md import periodic_lj, periodic_md
        from .checkpoint import restart
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        raise ValueError("install the arrays extra to use the NumPy backend") from exc

    if run and run.protocol:
        from .protocol import run_protocol
        frames = run_protocol(run, steps=args.steps, workers=args.workers, pressure=args.pressure)
    elif args.resume:
        try:
            frames = restart(args.resume, steps=args.steps, workers=args.workers, pressure=args.pressure)
        except (ValueError, KeyError, TypeError, AttributeError, EOFError, BadZipFile) as exc:
            raise ValueError(f"cannot read checkpoint {args.resume}: {exc}") from exc
    elif args.example == "fluid":
        side = args.side
        positions = 1.3 * np.indices((side,)*3).reshape(3, -1).T
        rng = Random(42)
        velocities = np.fromiter((rng.gauss(0., 0.8) for _ in range(positions.size)),
                                 dtype=float, count=positions.size).reshape(-1, 3)
        frames = periodic_lj(positions, velocities, (1.3 * side,)*3,
                             dt=args.dt, steps=args.steps, workers=args.workers, pressure=args.pressure)
    else:
        state, terms = (run.state, run.potentials) if run else example(args.example)
        from .native import split_potentials
        models = split_potentials(terms)
        if state.cell is None:
            raise ValueError('the NumPy backend requires a box')
        frames = periodic_md(state.positions, state.velocities, state.cell, **models,
                             masses=state.masses, types=state.types, charges=state.charges,charge_velocities=state.charge_velocities,
                             dt=args.dt, steps=args.steps, workers=args.workers,
                             radii=state.radii,angular_velocities=state.angular_velocities,
                             semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
                             thermostat=thermostat, pressure=args.pressure, npt=run.npt if run else None,
                             nvt=run.nvt if run else None, constraints=run.constraints if run else None,
                             integrator=run.integrator if run else None)
    with closing(frames):
        for frame in frames:
            yield frame, frame.forces, frame.potential_energy, frame.settings.box, frame.pressure_tensor


def _run(args):
    from .runfile import read_run

    if sum(x is not None for x in (args.example, args.input, args.resume)) != 1:
        raise ValueError("choose one example, --input FILE, or --resume FILE")
    if args.side is not None and args.example != "fluid":
        raise ValueError("--side applies to the fluid example")
    if args.resume and args.dt is not None:
        raise ValueError("a restart uses the saved timestep")
    run = read_run(args.input) if args.input else None
    if args.backend is None:
        args.backend = "numpy" if args.resume or (run and (run.npt or run.nvt or run.protocol or run.integrator)) else "python"
    if run and (run.npt or run.nvt or run.protocol or run.integrator) and args.backend != "numpy":
        raise ValueError("NPT, NVT, built-in integrators and staged protocols require the NumPy backend")
    if (args.resume or args.checkpoint) and args.backend != "numpy":
        raise ValueError("checkpoints require --backend numpy")
    if args.checkpoint_every is not None and (not args.checkpoint or args.checkpoint_every < 1):
        raise ValueError("--checkpoint-every requires a positive interval and --checkpoint FILE")
    if args.dump_every is not None and (not args.dump or args.dump_every < 1):
        raise ValueError("--dump-every requires a positive interval and --dump FILE")
    if args.dump_format != 'lammps' and not args.dump:
        raise ValueError('--dump-format requires --dump FILE')
    if getattr(args,'dump_elements',None) and (not args.dump or args.dump_format not in ('xyz','extxyz','pdb','gro','cfg')):
        raise ValueError('--dump-elements requires an xyz, extxyz, pdb, gro or cfg trajectory')
    if args.dump_format=='cfg' and (not args.dump or args.dump.name.count('*')!=1 or '*' in str(args.dump.parent)):
        raise ValueError('CFG trajectories require one filename wildcard for separate snapshots')
    if args.workers < 1 or (args.backend == "python" and args.workers != 1):
        raise ValueError("use a positive worker count and --backend numpy for multiple workers")
    if args.checkpoint:
        for source in run.source_paths if run else ():
            if source.resolve() == args.checkpoint.resolve() or (
                    source.exists() and args.checkpoint.exists() and source.samefile(args.checkpoint)):
                raise ValueError('--checkpoint must be separate from imported system and potential files')
        for source in (args.input, args.dump):
            if source and (source.resolve() == args.checkpoint.resolve() or
                           (source.exists() and args.checkpoint.exists() and
                            source.samefile(args.checkpoint))):
                raise ValueError("--checkpoint must be separate from the input and trajectory")
    if run and run.protocol and args.dt is not None:
        raise ValueError("set timesteps inside the protocol stages")
    if run and run.protocol and args.extended_energy:
        raise ValueError("--extended-energy applies to a single constant-target NVT or NPT run")
    if args.stop_file:
        for source in (args.input, args.resume, args.dump, args.checkpoint):
            if source and (source.resolve() == args.stop_file.resolve() or
                           (source.exists() and args.stop_file.exists() and source.samefile(args.stop_file))):
                raise ValueError("--stop-file must be separate from input and output files")
    if args.steps is None:
        if run and run.protocol:
            from .protocol import parse_stages
            args.steps = sum(stage.steps for _, stage in parse_stages(run.protocol))
        else:
            args.steps = run.steps if run else 20
    if args.dt is None:
        args.dt = run.dt if run else 0.002
    if args.steps < 0 or args.dt <= 0 or not isfinite(args.dt):
        raise ValueError("use nonnegative steps and a positive finite timestep")
    args.side = 4 if args.side is None else args.side
    if args.side < 4:
        raise ValueError("the fluid lattice needs at least 4 sites per axis")

    if run and run.minimize is not None:
        from .minimization import minimize
        result = minimize(run.state, run.potentials, run.minimize,constraints=run.constraints)
        print(f"Minimization stopped at {result.reason}. Iterations={result.iterations} "
              f"evaluations={result.evaluations} energy={result.evaluation.energy:.15g} "
              f"force_norm={result.force_norm:.8g}", file=sys.stderr)
        run = replace(run, state=result.state)
    _write_run(args, run)


def _write_run(args, run):
    from .trajectory import write_dump_frame

    dump_labels=tuple(enumerate(getattr(args,'dump_elements',None) or (),1))
    last_step = saved_step = None
    dumped_state = None
    try:
        with ExitStack() as outputs, closing(_frames(args, run)) as frames:
            for offset, (state, forces, potential, box, tensor) in enumerate(frames):
                extended=getattr(state,'extended_energy',None)
                if (args.extended_energy and isinstance(state,State) and state.charge_velocities is not None and
                        run is not None and run.thermostat is None and
                        not any(getattr(p,'velocity_dependent',False) for p in run.potentials)):
                    from .charge_dynamics import charge_propagator
                    motion=charge_propagator(run.potentials,state)
                    extended=potential+state.kinetic_energy+motion.kinetic_energy(state)
                if offset == 0:
                    if args.extended_energy and getattr(state, "protocol_state", None) is not None:
                        raise ValueError("--extended-energy applies to a single constant-target NVT or NPT run")
                    if args.extended_energy and extended is None:
                        raise ValueError("--extended-energy requires constant-target NVT/NPT or extended charge dynamics")
                    if args.dump:
                        if args.dump_format == 'dcd':
                            from .dcd import DCDWriter
                            staged = (run and run.protocol) or getattr(state,'protocol_state',None) is not None
                            timestep = 0. if staged else getattr(getattr(state,'settings',None),'dt',args.dt)
                            dump = outputs.enter_context(DCDWriter(args.dump,dt=timestep,interval=args.dump_every or 1))
                            first_dump_step = state.step
                        elif args.dump_format == 'yaml':
                            from .yaml_writer import YAMLWriter
                            dump=outputs.enter_context(YAMLWriter(args.dump,units='lj'))
                        elif args.dump_format == 'cfg':
                            from .cfg_writer import CFGWriter
                            dump=outputs.enter_context(CFGWriter(args.dump,type_elements=dump_labels))
                        elif args.dump_format == 'pdb':
                            from .pdb_writer import PDBWriter
                            dump=outputs.enter_context(PDBWriter(args.dump,type_elements=dump_labels))
                        elif args.dump_format == 'gro':
                            from .gro import GROWriter
                            dump=outputs.enter_context(GROWriter(args.dump,type_names=dump_labels))
                        elif args.dump_format == 'xyz':
                            from .xyz_writer import XYZWriter
                            dump=outputs.enter_context(XYZWriter(args.dump,type_labels=dump_labels))
                        elif args.dump_format == 'extxyz':
                            from .extended_xyz_writer import ExtendedXYZWriter
                            dump=outputs.enter_context(ExtendedXYZWriter(args.dump,type_elements=dump_labels))
                        elif args.dump_format == 'binary':
                            from .binary_dump_writer import BinaryDumpWriter
                            dump=outputs.enter_context(BinaryDumpWriter(args.dump))
                        else:
                            if box is None:
                                raise ValueError("--dump requires a periodic box")
                            dump = outputs.enter_context(args.dump.open("x", encoding="ascii", newline="\n"))
                    varying_box = (getattr(state, "npt_rates", None) is not None or
                                   getattr(state, "protocol_state", None) is not None or
                                   any(getattr(p,'updates_cell_at_end',False) for p in (run.potentials if run else getattr(getattr(state,'settings',None),'potentials',()))))
                    if varying_box:
                        if isinstance(state,State):total_mass=sum(state.masses)
                        else:
                            masses = state.settings.masses
                            total_mass = float(masses.sum()) if masses.ndim else float(masses)*len(state.positions)
                    print("step,potential,kinetic,total" + (",rotational_kinetic" if getattr(state,'radii',None) is not None or getattr(state,'semiaxes',None) is not None else '')
                          + (",temperature" if args.temperature else "")
                          + (",body_temperature" if args.body_temperature else "")
                          + (",pressure,pxx,pyy,pzz,pxy,pxz,pyz" if args.pressure else "")
                          + (",volume,density" if varying_box else "")
                          + (",extended_energy" if args.extended_energy else "")
                          + (",stage,stage_step" if getattr(state, "protocol_state", None) is not None else ""))
                if args.dump and (offset == 0 or ((state.step-first_dump_step if args.dump_format == 'dcd' else state.step)
                                  % (args.dump_every or 1) == 0 and
                                  (args.dump_format != 'dcd' or state.step != dumped_state.step))):
                    if args.dump_format == 'dcd':
                        dump.write(state)
                    elif args.dump_format in ('xyz','pdb','gro','cfg'):
                        dump.write(state)
                    elif args.dump_format in ('extxyz','yaml'):
                        dump.write(state,forces=forces,box=box,potential_energy=potential,pressure=tensor)
                    elif args.dump_format == 'binary':
                        dump.write(state,forces=forces,box=box)
                    else:
                        write_dump_frame(dump, state, forces, box)
                    dumped_state = state
                if args.checkpoint and (offset and args.checkpoint_every and
                                        state.step % args.checkpoint_every == 0):
                    from .checkpoint import save_checkpoint
                    save_checkpoint(args.checkpoint, state)
                    saved_step = state.step
                kinetic = state.kinetic_energy
                row = f"{state.step},{potential:.12g},{kinetic:.12g},{potential+kinetic:.12g}"
                if getattr(state,'radii',None) is not None or getattr(state,'semiaxes',None) is not None:
                    row += f',{state.rotational_kinetic_energy:.12g}'
                if args.temperature:
                    row += f",{kinetic_temperature(state):.12g}"
                if args.body_temperature:
                    row += f",{kinetic_temperature(state,include_rotation=True):.12g}"
                if tensor is not None:
                    row += "".join(f",{p:.12g}" for p in (tensor.scalar, *tensor))
                if varying_box:
                    volume = prod(box)
                    row += f",{volume:.12g},{total_mass/volume:.12g}"
                if args.extended_energy:
                    row += f",{extended:.12g}"
                if getattr(state, "protocol_state", None) is not None:
                    progress = json.loads(state.protocol_state)
                    name = progress["spec"]["stages"][progress["stage"]]["name"]
                    csv.writer(sys.stdout, lineterminator="\n").writerow(
                        row.split(",") + [name, progress["stage_step"]])
                else:
                    print(row)
                last_step = state.step
                if args.stop_file and args.stop_file.exists():
                    break
            if last_step is not None:
                if args.dump and args.dump_format in ('lammps','binary','extxyz','xyz','pdb','gro','cfg','yaml') and dumped_state is not state:
                    if args.dump_format in ('extxyz','yaml'):dump.write(state,forces=forces,box=box,potential_energy=potential,pressure=tensor)
                    elif args.dump_format=='binary':dump.write(state,forces=forces,box=box)
                    elif args.dump_format in ('xyz','pdb','gro','cfg'):dump.write(state)
                    else:write_dump_frame(dump, state, forces, box)
                if args.checkpoint:
                    from .checkpoint import save_checkpoint
                    save_checkpoint(args.checkpoint, state)
    except (OSError, ValueError, OverflowError) as exc:
        if last_step is None:
            raise
        message = f"{exc}. Last completed step was {last_step}."
        if saved_step is not None:
            message += f" Checkpoint {args.checkpoint} contains step {saved_step}."
        raise ValueError(message) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", nargs="?", choices=("fluid", "chain", "bent-chain", "torsion"))
    parser.add_argument("--input", metavar="FILE", type=Path, help="read a JSON simulation file")
    parser.add_argument("--resume", metavar="FILE", type=Path, help="continue a NumPy checkpoint")
    parser.add_argument("--checkpoint", metavar="FILE", type=Path, help="write the final NumPy frame")
    parser.add_argument("--checkpoint-every", type=int, metavar="N",
                        help="also save completed steps divisible by N")
    parser.add_argument("--stop-file", metavar="FILE", type=Path,
                        help="stop after a completed frame when this file exists")
    parser.add_argument("--dump", metavar="FILE", type=Path, help="create a trajectory")
    parser.add_argument("--dump-format", choices=('lammps','dcd','binary','extxyz','xyz','pdb','gro','cfg','yaml'), default='lammps', help="trajectory format (default lammps)")
    parser.add_argument("--dump-elements", nargs="+", metavar="NAME", help="XYZ/extxyz/PDB/GRO/CFG names for types 1,2,...")
    parser.add_argument("--dump-every", type=int, metavar="N", help="trajectory interval (default 1)")
    parser.add_argument("--steps", type=int, help="steps to advance (overrides the input file)")
    parser.add_argument("--dt", type=float, help="timestep in reduced units (overrides the input file)")
    parser.add_argument("--pressure", action="store_true", help="report scalar and tensor pressure for a periodic cell")
    parser.add_argument("--temperature", action="store_true",
                        help="also report kinetic temperature with constraint degrees of freedom removed")
    parser.add_argument("--body-temperature", action="store_true",
                        help="also report kinetic temperature including extended-particle rotation")
    parser.add_argument("--extended-energy", action="store_true",
                        help="report extended energy for constant-target NVT/NPT or charge dynamics")
    parser.add_argument("--side", type=int, help="fluid lattice sites per axis")
    parser.add_argument("--backend", choices=("python", "numpy"))
    parser.add_argument("--workers", type=int, default=1, help="NumPy force worker threads")
    args = parser.parse_args()
    try:
        _run(args)
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
