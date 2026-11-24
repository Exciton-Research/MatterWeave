"""Translational Langevin heat bath in reduced units (Boltzmann constant 1)."""

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real
from random import Random
from struct import iter_unpack


@dataclass(frozen=True)
class Langevin:
    """Temperature, velocity damping time, and random seed for a heat bath.

    An optional linear ramp runs from absolute step zero to ramp_steps.
    particles selects IDs in a State or zero-based rows in the array engine.
    zero removes the group's mean random force at every force evaluation.
    """

    temperature: float
    damp: float
    seed: int
    final_temperature: float | None = None
    ramp_steps: int | None = None
    particles: tuple[int, ...] | None = None
    zero: bool = False

    def __post_init__(self):
        for name in ("temperature", "damp", "final_temperature"):
            value = getattr(self, name)
            if name == "final_temperature" and value is None:
                continue
            if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(f"Langevin {name} must be nonnegative and finite")
            object.__setattr__(self, name, float(value))
        if self.damp == 0 or type(self.seed) is not int or self.seed <= 0:
            raise ValueError("Langevin requires a positive damping time and positive integer seed")
        if (self.final_temperature is None) != (self.ramp_steps is None) or (
                self.ramp_steps is not None and (type(self.ramp_steps) is not int or self.ramp_steps < 1)):
            raise ValueError("a temperature ramp requires final_temperature and a positive integer ramp_steps")
        if type(self.zero) is not bool:
            raise ValueError("Langevin zero must be a boolean")
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
                raise ValueError("Langevin particles must be a nonempty list of distinct integer IDs")
            object.__setattr__(self, "particles", ids)

    def target(self, step):
        if self.ramp_steps is None:
            return self.temperature
        if step >= self.ramp_steps:
            return self.final_temperature
        return self.temperature + step / self.ramp_steps * (self.final_temperature - self.temperature)

    def _rows(self, ids):
        if self.particles is None:
            return range(len(ids))
        indices = {pid: row for row, pid in enumerate(ids)}
        try:
            return tuple(indices[pid] for pid in self.particles)
        except KeyError as exc:
            raise ValueError(f"unknown Langevin particle ID {exc.args[0]}") from exc

    def _noise_bytes(self, step, count):
        # Disjoint seeds per absolute timestep allow a saved run to resume
        # without replaying earlier draws. Both backends decode little endian.
        return Random(f"matterweave-langevin/{self.seed}/{step}").randbytes(12 * count)

    def _noise_scale(self, step, dt):
        return sqrt(self.target(step)) / sqrt(self.damp) / sqrt(dt) * sqrt(24.)

    def _forces(self, state, conservative, dt, rows):
        scale = self._noise_scale(state.step, dt)
        noise = []
        if scale:
            draws = iter_unpack("<III", self._noise_bytes(state.step, len(rows)))
            for row, values in zip(rows, draws):
                amplitude = sqrt(state.masses[row]) * scale
                noise.append(tuple(amplitude * (u / 2**32 - .5) for u in values))
        else:
            noise = [(0., 0., 0.)] * len(rows)
        mean = (0., 0., 0.)
        if self.zero:
            mean = tuple(sum(axis)/len(rows) for axis in zip(*noise))
        forces = list(conservative)
        for row, random_force in zip(rows, noise):
            drag = -state.masses[row] / self.damp
            forces[row] = tuple(f + (drag*v + kick) - correction for f, v, kick, correction in
                                zip(forces[row], state.velocities[row], random_force, mean))
            if not all(map(isfinite, forces[row])):
                raise ValueError("Langevin force exceeds the finite range")
        return tuple(forces)
