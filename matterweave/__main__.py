"""Run the bundled small-system examples."""

import argparse
from itertools import product
from math import cos, radians, sin
from random import Random

from . import Cell, FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones, State, velocity_verlet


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", nargs="?", choices=("fluid", "chain", "bent-chain", "torsion"))
    parser.add_argument("--resume", metavar="FILE", help="continue a NumPy checkpoint")
    parser.add_argument("--checkpoint", metavar="FILE", help="write the final NumPy frame")
    parser.add_argument("--checkpoint-every", type=int, metavar="N",
                        help="also save completed steps divisible by N")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--side", type=int, help="fluid lattice sites per axis")
    parser.add_argument("--backend", choices=("python", "numpy"))
    parser.add_argument("--workers", type=int, default=1, help="NumPy force worker threads")
    args = parser.parse_args()
    if (args.example is None) == (args.resume is None):
        parser.error("choose an example or --resume FILE")
    if args.resume and (args.side is not None or args.dt is not None):
        parser.error("a restart uses the saved timestep and box")
    if args.backend is None:
        args.backend = "numpy" if args.resume else "python"
    if (args.resume or args.checkpoint) and args.backend != "numpy":
        parser.error("checkpoints require --backend numpy")
    if args.checkpoint_every is not None and (not args.checkpoint or args.checkpoint_every < 1):
        parser.error("--checkpoint-every requires a positive interval and --checkpoint FILE")
    if args.dt is None:
        args.dt = 0.002
    if args.side is None:
        args.side = 4
    if args.side < 4 or (args.example != "fluid" and args.side != 4):
        parser.error("--side requires a fluid lattice with at least 4 sites per axis")
    if args.workers < 1 or (args.backend == "python" and args.workers != 1):
        parser.error("multiple workers require --backend numpy")
    if args.backend == "numpy":
        if args.example == "chain":
            parser.error("choose fluid, bent-chain, or torsion for the periodic NumPy backend")
        try:
            import numpy as np
            from .array_md import periodic_lj
            from .checkpoint import restart, save_checkpoint
        except ModuleNotFoundError as error:
            if error.name != "numpy":
                raise
            parser.error("install the arrays extra with python3 -m pip install '.[arrays]'")
        if args.resume:
            frames = restart(args.resume, steps=args.steps, workers=args.workers)
        elif args.example in ("bent-chain", "torsion"):
            state, terms = example(args.example)
            bonds, model, angles = terms[:3]
            dihedrals = terms[3] if args.example == "torsion" else None
            frames = periodic_lj(state.positions, state.velocities, state.cell.lengths,
                                 model=model, bonds=bonds, angles=angles, dihedrals=dihedrals,
                                 dt=args.dt, steps=args.steps, workers=args.workers)
        else:
            side = args.side
            positions = 1.3 * np.indices((side,)*3).reshape(3, -1).T
            rng = Random(42)
            velocities = np.fromiter((rng.gauss(0., 0.8) for _ in range(positions.size)),
                                     dtype=float, count=positions.size).reshape(-1, 3)
            frames = periodic_lj(positions, velocities, (1.3 * side,)*3,
                                 dt=args.dt, steps=args.steps, workers=args.workers)
        print("step,potential,kinetic,total")
        for offset, frame in enumerate(frames):
            if args.checkpoint and (offset == args.steps or
                                    (offset and args.checkpoint_every and
                                     frame.step % args.checkpoint_every == 0)):
                save_checkpoint(args.checkpoint, frame)
            u, k = frame.potential_energy, frame.kinetic_energy
            print(f"{frame.step},{u:.12g},{k:.12g},{u+k:.12g}")
        return
    state, terms = example(args.example, args.side)
    print("step,potential,kinetic,total")
    for state, result in velocity_verlet(state, terms, args.dt, args.steps):
        kinetic = state.kinetic_energy
        print(f"{state.step},{result.energy:.12g},{kinetic:.12g},{result.energy+kinetic:.12g}")


if __name__ == "__main__":
    main()
