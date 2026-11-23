"""Independent energy and force terms for the serial reference engine."""

from dataclasses import dataclass, field
from math import isfinite, sqrt

from .core import Evaluation
from .neighbors import Search, VerletList, neighbor_pairs


def _pair_sum(state, pairs, interaction):
    forces = [[0., 0., 0.] for _ in state.ids]
    energy = 0.
    for i, j, delta, squared in pairs:
        if squared == 0:
            raise ValueError("interacting particles overlap")
        term, scale = interaction(squared)
        energy += term
        for axis, d in enumerate(delta):
            component = scale * d
            forces[i][axis] += component
            forces[j][axis] -= component
    return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class LennardJones:
    """Energy-shifted at the cutoff. The force is discontinuous there."""

    epsilon: float = 1.
    sigma: float = 1.
    cutoff: float = 2.5
    search: Search = "auto"
    skin: float = 0.0
    _neighbors: VerletList | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.epsilon, self.sigma, self.cutoff)):
            raise ValueError("Lennard-Jones parameters must be positive and finite")

        if self.skin != 0:
            neighbors = VerletList(self.cutoff, self.skin, self.search)
            object.__setattr__(self, "_neighbors", neighbors)

    def evaluate(self, state):
        c6 = (self.sigma / self.cutoff)**6
        shift = 4 * self.epsilon * c6 * (c6 - 1)

        def interaction(squared):
            r6 = (self.sigma**2 / squared)**3
            return (4 * self.epsilon * r6 * (r6 - 1) - shift,
                    24 * self.epsilon * r6 * (2*r6 - 1) / squared)

        if self._neighbors is None:
            pairs = neighbor_pairs(state, self.cutoff, self.search)
        else:
            pairs = self._neighbors.pairs(state)
        return _pair_sum(state, pairs, interaction)


@dataclass(frozen=True)
class HarmonicBonds:
    """Each pair uses stable particle IDs and the minimum-image distance."""

    bonds: tuple[tuple[int, int], ...]
    stiffness: float
    length: float

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.stiffness, self.length)):
            raise ValueError("bond stiffness and length must be positive and finite")
        bonds = tuple(tuple(sorted(pair)) for pair in self.bonds)
        if len(set(bonds)) != len(bonds) or any(len(b) != 2 or b[0] == b[1] for b in bonds):
            raise ValueError("expected unique bonds between distinct particles")
        object.__setattr__(self, "bonds", bonds)

    def evaluate(self, state):
        indices = {pid: i for i, pid in enumerate(state.ids)}
        def pairs():
            for a, b in self.bonds:
                i, j = indices[a], indices[b]
                delta = state.displacement(i, j)
                yield i, j, delta, sum(d*d for d in delta)

        def interaction(squared):
            r = sqrt(squared)
            extension = r - self.length
            return 0.5*self.stiffness*extension**2, -self.stiffness*extension/r

        return _pair_sum(state, pairs(), interaction)
