"""Translational, sphere and ellipsoid Langevin heat baths in reduced units."""

from dataclasses import dataclass, field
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
    angmom additionally thermostats ellipsoid spin with a positive damping
    multiplier; omission leaves rotations coupled only to physical torques.
    omega thermostats sphere angular velocity with the physical 10/3 factor.
    """

    temperature: float
    damp: float
    seed: int
    final_temperature: float | None = None
    ramp_steps: int | None = None
    particles: tuple[int, ...] | None = None
    zero: bool = False
    angmom: float | None = None
    omega: bool = False
    extra_dof: int = field(default=0, kw_only=True)

    def __post_init__(self):
        if type(self.extra_dof) is not int or self.extra_dof < 0:
            raise ValueError('extra_dof must be a nonnegative integer')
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
        if type(self.omega) is not bool:
            raise ValueError('Langevin omega must be a boolean')
        if self.omega and self.angmom is not None:
            raise ValueError('choose sphere omega or ellipsoid angmom Langevin control')
        if self.angmom is not None:
            if (isinstance(self.angmom,bool) or not isinstance(self.angmom,Real)
                    or not isfinite(self.angmom) or self.angmom <= 0):
                raise ValueError('Langevin angmom must be a positive finite rotational damping factor')
            object.__setattr__(self,'angmom',float(self.angmom))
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

    def _torques(self,state,conservative,dt,rows):
        if self.omega:
            return self._sphere_torques(state,conservative,dt,rows)
        if self.angmom is None:
            return conservative
        if state.semiaxes is None:
            raise ValueError('Langevin angmom requires ellipsoid angular momenta')
        from .rotation import to_space
        # Body-axis noise covariance 2*T*gamma*I/dt, rotated to space.
        # Keep the original translational stream unchanged and independent.
        data = Random(f'matterweave-langevin-rotation/{self.seed}/{state.step}').randbytes(12*len(rows))
        draws = iter_unpack('<III',data)
        scale = self._noise_scale(state.step,dt)*sqrt(self.angmom)
        drag = -self.angmom/self.damp
        inertias = state.principal_moments_of_inertia
        torques = list(conservative)
        for row,values in zip(rows,draws):
            body = tuple(sqrt(i)*scale*(u/2**32-.5) for i,u in zip(inertias[row],values))
            noise = to_space(state.quaternions[row],body)
            torques[row] = tuple(t+drag*l+n for t,l,n in zip(torques[row],state.angular_momenta[row],noise))
            if not all(map(isfinite,torques[row])):
                raise ValueError('Langevin torque exceeds the finite range')
        return tuple(torques)

    def _sphere_torques(self,state,conservative,dt,rows):
        if state.radii is None:
            raise ValueError('Langevin omega requires sphere radii and angular velocities')
        # The 10/3 factor gives D_rot/D_trans=3/(4*r^2) for a solid sphere.
        data = Random(f'matterweave-langevin-sphere-rotation/{self.seed}/{state.step}').randbytes(12*len(rows))
        scale = self._noise_scale(state.step,dt)*sqrt(10/3)
        drag = -(10/3)/self.damp
        inertia = state.moments_of_inertia
        torques = list(conservative)
        for row,values in zip(rows,iter_unpack('<III',data)):
            amplitude = sqrt(inertia[row])*scale
            torques[row] = tuple(t+drag*inertia[row]*w+amplitude*(u/2**32-.5)
                for t,w,u in zip(torques[row],state.angular_velocities[row],values))
            if not all(map(isfinite,torques[row])):
                raise ValueError('Langevin sphere torque exceeds the finite range')
        return tuple(torques)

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
