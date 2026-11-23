"""Run the bundled small-system examples."""

import argparse
from itertools import product
from random import Random

from . import Cell, HarmonicBonds, LennardJones, State, velocity_verlet


def example(name, side=4):
    rng = Random(42)
    if name == "fluid":
        cell = Cell((1.3 * side,)*3)
        positions = tuple(tuple(1.3*x for x in site)
                          for site in product(range(side), repeat=3))
        terms = [LennardJones(skin=0.3)]
    else:
        cell = None
        positions = tuple((1.12*i, 0., 0.) for i in range(8))
        bonds = tuple((i, i+1) for i in range(7))
        terms = [HarmonicBonds(bonds, 30., 1.12), LennardJones()]
    n = len(positions)
    velocities = tuple(tuple(rng.gauss(0., 0.8) for _ in range(3)) for _ in range(n))
    return State(tuple(range(n)), (1.,)*n, positions, velocities, cell), terms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("fluid", "chain"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--side", type=int, default=4, help="fluid lattice sites per axis")
    parser.add_argument("--backend", choices=("python", "numpy"), default="python")
    parser.add_argument("--workers", type=int, default=1, help="NumPy force worker threads")
    args = parser.parse_args()
    if args.side < 4 or (args.example == "chain" and args.side != 4):
        parser.error("--side requires a fluid lattice with at least 4 sites per axis")
    if args.workers < 1 or (args.backend == "python" and args.workers != 1):
        parser.error("multiple workers require --backend numpy")
    if args.backend == "numpy":
        if args.example != "fluid":
            parser.error("the NumPy backend supports the periodic fluid")
        try:
            import numpy as np
            from .array_md import periodic_lj
        except ModuleNotFoundError as error:
            if error.name != "numpy":
                raise
            parser.error("install the arrays extra with python3 -m pip install '.[arrays]'")
        side = args.side
        positions = 1.3 * np.indices((side,)*3).reshape(3, -1).T
        rng = Random(42)
        velocities = np.fromiter((rng.gauss(0., 0.8) for _ in range(positions.size)),
                                 dtype=float, count=positions.size).reshape(-1, 3)
        print("step,potential,kinetic,total")
        for frame in periodic_lj(positions, velocities, (1.3 * side,)*3,
                                 dt=args.dt, steps=args.steps, workers=args.workers):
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
