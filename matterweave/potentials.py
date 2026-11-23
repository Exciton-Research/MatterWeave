"""Independent energy and force terms for the serial reference engine."""

from dataclasses import dataclass, field
from math import atan2, hypot, isfinite, pi, sqrt
from operator import index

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


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


@dataclass(frozen=True)
class HarmonicAngles:
    """Harmonic bending of i-j-k triplets about vertex j, with angles in radians."""

    angles: tuple[tuple[int, int, int], ...]
    stiffness: float
    theta0: float

    def __post_init__(self):
        if not isfinite(self.stiffness) or self.stiffness <= 0:
            raise ValueError("angle stiffness must be positive and finite")
        if not 0 <= self.theta0 <= pi:
            raise ValueError("equilibrium angle must be between zero and pi radians")
        angles = []
        for triplet in self.angles:
            try:
                i, j, k = map(index, triplet)
            except (ValueError, TypeError) as exc:
                raise ValueError("each angle requires three integer particle IDs") from exc
            if len({i, j, k}) != 3:
                raise ValueError("an angle requires three distinct particles")
            angles.append((min(i, k), j, max(i, k)))
        if len(set(angles)) != len(angles):
            raise ValueError("duplicate angle")
        object.__setattr__(self, "angles", tuple(angles))

    def evaluate(self, state):
        indices = {pid: row for row, pid in enumerate(state.ids)}
        forces = [[0., 0., 0.] for _ in state.ids]
        energy = 0.
        for triplet in self.angles:
            try:
                i, j, k = (indices[pid] for pid in triplet)
            except KeyError as exc:
                raise ValueError(f"unknown angle particle ID {exc.args[0]}") from exc
            a, b = state.displacement(i, j), state.displacement(k, j)
            ra, rb = hypot(*a), hypot(*b)
            if ra == 0 or rb == 0:
                raise ValueError("angle has a zero-length arm")
            normal = _cross(a, b)
            area = hypot(*normal)
            theta = atan2(area, sum(x*y for x, y in zip(a, b)))
            deviation = theta - self.theta0
            if area == 0:
                if deviation != 0:
                    raise ValueError("bending force is undefined for a collinear angle away from equilibrium")
                continue
            energy += 0.5 * self.stiffness * deviation**2
            normal = tuple(x / area for x in normal)
            tangent_i = _cross(normal, tuple(x / ra for x in a))
            tangent_k = _cross(tuple(x / rb for x in b), normal)
            torque = self.stiffness * deviation
            for axis in range(3):
                fi = torque * tangent_i[axis] / ra
                fk = torque * tangent_k[axis] / rb
                forces[i][axis] += fi
                forces[k][axis] += fk
                forces[j][axis] -= fi + fk
        return Evaluation(energy, tuple(map(tuple, forces)))
