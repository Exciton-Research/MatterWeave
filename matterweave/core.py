"""Serial dynamics in consistent reduced units. Positions are unwrapped."""

from dataclasses import dataclass, replace
from math import isfinite
from numbers import Integral
from typing import Protocol, Sequence

from .thermostat import Langevin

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


def particle_type(value):
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or not 0 < int(value) < 2**63):
        raise ValueError("particle types must be positive signed 64-bit integers")
    return int(value)


@dataclass(frozen=True)
class State:
    ids: tuple[int, ...]
    masses: tuple[float, ...]
    positions: tuple[Vector, ...]
    velocities: tuple[Vector, ...]
    cell: Cell | None = None
    step: int = 0
    types: tuple[int, ...] | None = None

    def __post_init__(self):
        for name in ("ids", "masses"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("positions", "velocities"):
            object.__setattr__(self, name, tuple(map(vector, getattr(self, name))))
        n = len(self.ids)
        types = (1,) * n if self.types is None else tuple(map(particle_type, self.types))
        if len(types) != n:
            raise ValueError("expected one type per particle")
        object.__setattr__(self, "types", types)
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
    virial: tuple[float, ...] | None = None


def kinetic_temperature(frame, *, extra_dof=0):
    """Translational temperature from a State or array Frame, in reduced units.

    extra_dof subtracts degrees of freedom from 3N. Velocities include bulk motion.
    """
    dof = 3 * len(frame.velocities)
    if type(extra_dof) is not int or not 0 <= extra_dof <= dof:
        raise ValueError("removed degrees of freedom must be an integer between 0 and 3N")
    dof -= extra_dof
    return frame.kinetic_energy / (0.5*dof) if dof else 0.


class Potential(Protocol):
    def evaluate(self, state: State) -> Evaluation: ...


def evaluate(state: State, potentials: Sequence[Potential], *, virial=False) -> Evaluation:
    """Sum contributions in particle storage order."""
    forces = [[0., 0., 0.] for _ in state.ids]
    energy = 0.
    tally = [0.]*6 if virial else None
    for potential in potentials:
        if virial and hasattr(potential, "evaluate_with_virial"):
            term = potential.evaluate_with_virial(state)
        else:
            term = potential.evaluate(state)
        if virial:
            values = getattr(term, "virial", None)
            if values is None or len(values) != 6 or not all(map(isfinite, values)):
                raise ValueError(f"{type(potential).__name__} must supply six finite virial components")
            for k, value in enumerate(values):
                tally[k] += value
        if len(term.forces) != len(forces) or not isfinite(term.energy):
            raise ValueError("invalid potential evaluation")
        energy += term.energy
        for total, addition in zip(forces, term.forces):
            for axis, value in enumerate(vector(addition)):
                total[axis] += value
    return Evaluation(energy, tuple(map(tuple, forces)), tuple(tally) if virial else None)


def _advance(values, rates, dt):
    return tuple(tuple(x + dt*y for x, y in zip(row, rate))
                 for row, rate in zip(values, rates))


def _kick(state, forces, dt):
    accelerations = (tuple(f / m for f in row) for row, m in zip(forces, state.masses))
    return _advance(state.velocities, accelerations, dt)


def velocity_verlet(state: State, potentials: Sequence[Potential], dt: float, steps: int, *,
                    thermostat: Langevin | None = None, virial=False):
    """Yield (state, evaluation) at step zero and each complete timestep.

    Potentials supply conservative forces. With a Langevin bath the evaluation
    contains the total integration force and the conservative potential energy.
    """
    if not isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 0:
        raise ValueError("expected a positive finite timestep and nonnegative integer steps")
    potentials = tuple(potentials)
    if thermostat is not None and not isinstance(thermostat, Langevin):
        raise ValueError("expected a Langevin thermostat")
    if thermostat is not None and (type(state.step) is not int or state.step < 0):
        raise ValueError("Langevin requires a nonnegative integer starting step")
    rows = thermostat._rows(state.ids) if thermostat is not None else ()

    def evaluate_step(current):
        result = evaluate(current, potentials, virial=virial)
        if thermostat is not None:
            return Evaluation(result.energy, thermostat._forces(current, result.forces, dt, rows),
                              result.virial)
        return result

    result = evaluate_step(state)
    yield state, result
    for _ in range(steps):
        half = _kick(state, result.forces, dt / 2)
        state = replace(state, positions=_advance(state.positions, half, dt),
                        velocities=half, step=state.step + 1)
        result = evaluate_step(state)
        state = replace(state, velocities=_kick(state, result.forces, dt / 2))
        yield state, result
