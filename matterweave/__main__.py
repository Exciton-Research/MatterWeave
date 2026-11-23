"""Run the bundled small-system examples."""

import argparse
from itertools import product
from random import Random

from . import Cell, HarmonicBonds, LennardJones, State, velocity_verlet


def example(name):
    rng = Random(42)
    if name == "fluid":
        cell = Cell((5.2, 5.2, 5.2))
        positions = tuple(tuple(1.3*x for x in site)
                          for site in product(range(4), repeat=3))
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
    args = parser.parse_args()
    state, terms = example(args.example)
    print("step,potential,kinetic,total")
    for state, result in velocity_verlet(state, terms, args.dt, args.steps):
        kinetic = state.kinetic_energy
        print(f"{state.step},{result.energy:.12g},{kinetic:.12g},{result.energy+kinetic:.12g}")


if __name__ == "__main__":
    main()
