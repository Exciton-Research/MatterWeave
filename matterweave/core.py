"""Serial dynamics in consistent reduced units. Positions are unwrapped."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Protocol, Sequence

Vector = tuple[float, float, float]


def vector(values):
    values = tuple(values)
    if len(values) != 3 or not all(map(isfinite, values)):
        raise ValueError("expected three finite coordinates")
    return values


@dataclass(frozen=True)
class Cell:
    """Orthorhombic periodic cell."""

    lengths: Vector

    def __post_init__(self):
        object.__setattr__(self, "lengths", vector(self.lengths))
        if min(self.lengths) <= 0:
            raise ValueError("cell lengths must be positive")

    def minimum_image(self, delta):
        return tuple(d - length * round(d / length)
                     for d, length in zip(delta, self.lengths))


@dataclass(frozen=True)
class State:
    ids: tuple[int, ...]
    masses: tuple[float, ...]
    positions: tuple[Vector, ...]
    velocities: tuple[Vector, ...]
    cell: Cell | None = None
    step: int = 0

    def __post_init__(self):
        for name in ("ids", "masses"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("positions", "velocities"):
            object.__setattr__(self, name, tuple(map(vector, getattr(self, name))))
        n = len(self.ids)
        if not n or len(set(self.ids)) != n or not all(isinstance(i, int) for i in self.ids):
            raise ValueError("particle IDs must be unique integers")
        if any(len(a) != n for a in (self.positions, self.velocities, self.masses)):
            raise ValueError("each particle needs a mass, position and velocity")
        if not all(isfinite(m) and m > 0 for m in self.masses):
            raise ValueError("masses must be finite and positive")

    def displacement(self, i, j):
        delta = tuple(a - b for a, b in zip(self.positions[i], self.positions[j]))
        return self.cell.minimum_image(delta) if self.cell else delta

    @property
    def kinetic_energy(self):
        return sum(0.5 * m * sum(x*x for x in v)
                   for m, v in zip(self.masses, self.velocities))


@dataclass(frozen=True)
class Evaluation:
    energy: float
    forces: tuple[Vector, ...]


class Potential(Protocol):
    def evaluate(self, state: State) -> Evaluation: ...


def evaluate(state: State, potentials: Sequence[Potential]) -> Evaluation:
    """Sum contributions in particle storage order."""
    forces = [[0., 0., 0.] for _ in state.ids]
    energy = 0.
    for potential in potentials:
        term = potential.evaluate(state)
        if len(term.forces) != len(forces) or not isfinite(term.energy):
            raise ValueError("invalid potential evaluation")
        energy += term.energy
        for total, addition in zip(forces, term.forces):
            for axis, value in enumerate(vector(addition)):
                total[axis] += value
    return Evaluation(energy, tuple(map(tuple, forces)))


def _advance(values, rates, dt):
    return tuple(tuple(x + dt*y for x, y in zip(row, rate))
                 for row, rate in zip(values, rates))


def _kick(state, forces, dt):
    accelerations = (tuple(f / m for f in row) for row, m in zip(forces, state.masses))
    return _advance(state.velocities, accelerations, dt)


def velocity_verlet(state: State, potentials: Sequence[Potential], dt: float, steps: int):
    """Yield (state, evaluation) at step zero and each complete timestep.

    Position-dependent conservative forces only. An observer can consume these
    immutable snapshots or a different integrator can call evaluate directly.
    """
    if not isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 0:
        raise ValueError("expected a positive finite timestep and nonnegative integer steps")
    potentials = tuple(potentials)
    result = evaluate(state, potentials)
    yield state, result
    for _ in range(steps):
        half = _kick(state, result.forces, dt / 2)
        state = replace(state, positions=_advance(state.positions, half, dt),
                        velocities=half, step=state.step + 1)
        result = evaluate(state, potentials)
        state = replace(state, velocities=_kick(state, result.forces, dt / 2))
        yield state, result
