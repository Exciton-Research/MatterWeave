"""Serial dynamics in consistent reduced units. Positions are unwrapped."""

from dataclasses import dataclass, replace
from math import ceil, floor, hypot, isfinite, pi, sqrt
from numbers import Integral,Real
from sys import float_info
from typing import Protocol, Sequence

from .thermostat import Langevin

Vector = tuple[float, float, float]
_MDR_MEMORY = -3141592653589793.


def vector(values):
    values = tuple(values)
    if len(values) != 3 or not all(map(isfinite, values)):
        raise ValueError("expected three finite coordinates")
    return values


@dataclass(frozen=True)
class Cell:
    """Restricted triclinic cell with independently periodic lattice axes.

    Lattice vectors are (lx,0,0), (xy,ly,0), (xz,yz,lz). Coordinates remain
    Cartesian and unwrapped. The origin is zero.
    """

    lengths: Vector
    tilts: Vector = (0., 0., 0.)
    periodic: tuple[bool, bool, bool] = (True, True, True)

    def __post_init__(self):
        object.__setattr__(self, "lengths", vector(self.lengths))
        if min(self.lengths) <= 0:
            raise ValueError("cell lengths must be positive")
        object.__setattr__(self, "tilts", vector(self.tilts))
        periodic = tuple(self.periodic)
        if len(periodic) != 3 or any(type(p) is not bool for p in periodic):
            raise ValueError("periodic requires three booleans")
        object.__setattr__(self, "periodic", periodic)

    @property
    def volume(self):
        lx, ly, lz = self.lengths
        return lx*ly*lz

    @property
    def vectors(self):
        lx, ly, lz = self.lengths
        xy, xz, yz = self.tilts
        return ((lx, 0., 0.), (xy, ly, 0.), (xz, yz, lz))

    def fractional(self, position):
        lx, ly, lz = self.lengths
        xy, xz, yz = self.tilts
        z = position[2]/lz
        y = (position[1]-yz*z)/ly
        return ((position[0]-xy*y-xz*z)/lx, y, z)

    def cartesian(self, fractional):
        return tuple(sum(fractional[j]*self.vectors[j][i] for j in range(3)) for i in range(3))

    def reciprocal(self, indices):
        lx, ly, lz = self.lengths
        xy, xz, yz = self.tilts
        x = indices[0]/lx
        y = (indices[1]-xy*x)/ly
        z = (indices[2]-xz*x-yz*y)/lz
        return tuple(2*pi*p for p in (x, y, z))

    @property
    def face_heights(self):
        if not any(self.tilts):
            return self.lengths
        heights = []
        for axis in ((1,0,0), (0,1,0), (0,0,1)):
            reciprocal = self.reciprocal(axis)
            squared = sum(v*v for v in reciprocal)
            norm = sqrt(squared) if float_info.min <= squared < float('inf') else hypot(*reciprocal)
            heights.append(2*pi/norm)
        return tuple(heights)

    def minimum_image(self, delta):
        if not any(self.tilts):
            return tuple(d - length*round(d/length) if p else d
                         for d, length, p in zip(delta, self.lengths, self.periodic))
        # Exact closest-lattice-vector search in three dimensions. Fractional
        # component rounding alone is incorrect for skewed cells. Start with a
        # Babai candidate, then enumerate all candidates inside its sphere.
        lx, ly, lz = self.lengths
        xy, xz, yz = self.tilts
        dx, dy, dz = delta
        nz = round(dz/lz) if self.periodic[2] else 0
        ny = round((dy-yz*nz)/ly) if self.periodic[1] else 0
        nx = round((dx-xy*ny-xz*nz)/lx) if self.periodic[0] else 0
        best = (dx-lx*nx-xy*ny-xz*nz, dy-ly*ny-yz*nz, dz-lz*nz)
        norm = sum(v*v for v in best)
        if not isfinite(norm) or norm < float_info.min and any(best):
            scale = max((*self.lengths, *map(abs, self.tilts), *map(abs, delta)))
            scaled = Cell(tuple(v/scale for v in self.lengths),
                          tuple(v/scale for v in self.tilts), self.periodic)
            return tuple(v*scale for v in scaled.minimum_image(tuple(v/scale for v in delta)))
        def candidates(center, length, bound, periodic):
            if not periodic:
                return (0,)
            radius = sqrt(max(0., bound))/length
            return range(ceil(center-radius), floor(center+radius)+1)
        for k in candidates(dz/lz, lz, norm, self.periodic[2]):
            z = dz-lz*k
            for j in candidates((dy-yz*k)/ly, ly, norm-z*z, self.periodic[1]):
                y = dy-ly*j-yz*k
                i = round((dx-xy*j-xz*k)/lx) if self.periodic[0] else 0
                x = dx-lx*i-xy*j-xz*k
                squared = x*x+y*y+z*z
                if squared < norm:
                    best, norm = (x,y,z), squared
        return best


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
    charges: tuple[float, ...] | None = None
    removed_dof: int = 0
    radii: tuple[float, ...] | None = None
    angular_velocities: tuple[Vector, ...] | None = None
    contact_history: tuple = ()
    semiaxes: tuple[Vector, ...] | None = None
    quaternions: tuple | None = None
    angular_momenta: tuple[Vector, ...] | None = None
    charge_velocities: tuple = None

    def __post_init__(self):
        for name in ("ids", "masses"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("positions", "velocities"):
            object.__setattr__(self, name, tuple(map(vector, getattr(self, name))))
        n = len(self.ids)
        id_set = set(self.ids)
        types = (1,) * n if self.types is None else tuple(map(particle_type, self.types))
        if len(types) != n:
            raise ValueError("expected one type per particle")
        object.__setattr__(self, "types", types)
        charges = (0.,)*n if self.charges is None else tuple(self.charges)
        if len(charges) != n or any(isinstance(q, bool) or not isfinite(q) for q in charges):
            raise ValueError("expected one finite charge per particle")
        object.__setattr__(self, "charges", tuple(map(float, charges)))
        if self.charge_velocities is not None:
            rates=tuple(self.charge_velocities)
            if len(rates)!=n or any(isinstance(v,bool) or not isinstance(v,Real) or not isfinite(v) for v in rates):
                raise ValueError('charge velocities require one finite number per particle')
            object.__setattr__(self,'charge_velocities',tuple(map(float,rates)))
        if self.semiaxes is None:
            if self.quaternions is not None or self.angular_momenta is not None:
                raise ValueError('quaternions and angular momenta require ellipsoid semiaxes')
        else:
            from .rotation import quaternion
            if self.radii is not None or self.angular_velocities is not None:
                raise ValueError('choose ellipsoid semiaxes and angular momenta or sphere radii and angular velocities')
            shape = tuple(map(vector,self.semiaxes))
            if len(shape) != n or any(not (all(v > 0 for v in row) or not any(row)) for row in shape):
                raise ValueError('semiaxes must be three positive values for an ellipsoid or three zeros for a point')
            orientations = ((1.,0.,0.,0.),)*n if self.quaternions is None else tuple(map(quaternion,self.quaternions))
            momentum = ((0.,0.,0.),)*n if self.angular_momenta is None else tuple(map(vector,self.angular_momenta))
            if len(orientations) != n or len(momentum) != n or any(isinstance(v,bool) for row in momentum for v in row):
                raise ValueError('each ellipsoid requires one quaternion and one angular momentum')
            if any(any(l) and not any(axes) for axes,l in zip(shape,momentum)):
                raise ValueError('point particles cannot carry spin angular momentum')
            object.__setattr__(self,'semiaxes',shape)
            object.__setattr__(self,'quaternions',orientations)
            object.__setattr__(self,'angular_momenta',momentum)
        if self.radii is None:
            if self.angular_velocities is not None:
                raise ValueError('angular velocities require finite-size sphere radii')
        else:
            radii = tuple(self.radii)
            if len(radii) != n or any(isinstance(r,bool) or not isfinite(r) or r <= 0 for r in radii):
                raise ValueError('sphere radii must be finite and positive with one value per particle')
            omega = ((0.,0.,0.),)*n if self.angular_velocities is None else tuple(map(vector,self.angular_velocities))
            if len(omega) != n:
                raise ValueError('expected one angular velocity per sphere')
            object.__setattr__(self,'radii',tuple(map(float,radii)))
            object.__setattr__(self,'angular_velocities',omega)
        history,seen = [],set()
        for row in self.contact_history:
            row = tuple(row)
            mdr_memory = len(row) >= 38 and row[-1] == _MDR_MEMORY
            if (self.radii is None or (len(row) not in (6,10,11) and not mdr_memory) or any(type(v) is not int for v in row[:3])
                    or row[0] < 0 or row[1] > row[2] or row[1] not in id_set or row[2] not in id_set
                    or row[:3] in seen):
                raise ValueError('contact history needs distinct model index, ordered particle IDs and finite spring values')
            seen.add(row[:3])
            if any(isinstance(v,bool) or not isfinite(v) for v in row[3:]):
                raise ValueError('contact spring values must be finite numbers')
            history.append(row[:3]+tuple(map(float,row[3:])))
        object.__setattr__(self,'contact_history',tuple(sorted(history)))
        if type(self.removed_dof) is not int or not 0 <= self.removed_dof <= 3*n:
            raise ValueError('removed_dof must be an integer between zero and 3N')
        if not n or len(id_set) != n or not all(isinstance(i, int) for i in self.ids):
            raise ValueError("particle IDs must be unique integers")
        if any(len(a) != n for a in (self.positions, self.velocities, self.masses)):
            raise ValueError("each particle needs a mass, position and velocity")
        if not all(isfinite(m) and m > 0 for m in self.masses):
            raise ValueError("masses must be finite and positive")
        if self.radii is not None and any(not isfinite(i) or i <= 0 for i in self.moments_of_inertia):
            raise ValueError('sphere moments of inertia must be finite and positive')
        if self.semiaxes is not None and any(not isfinite(i) or i <= 0
                for axes,row in zip(self.semiaxes,self.principal_moments_of_inertia) if any(axes) for i in row):
            raise ValueError('ellipsoid principal moments of inertia must be finite and positive')

    def displacement(self, i, j):
        delta = tuple(a - b for a, b in zip(self.positions[i], self.positions[j]))
        return self.cell.minimum_image(delta) if self.cell else delta

    @property
    def translational_kinetic_energy(self):
        return sum(0.5 * m * sum(x*x for x in v)
                   for m, v in zip(self.masses, self.velocities))

    @property
    def moments_of_inertia(self):
        return None if self.radii is None else tuple(.4*m*r*r for m,r in zip(self.masses,self.radii))

    @property
    def rotational_kinetic_energy(self):
        if self.semiaxes is not None:
            from .rotation import to_body
            return sum(.5*sum(l*l/i for l,i in zip(to_body(q,momentum),inertia))
                       for q,momentum,inertia in zip(self.quaternions,self.angular_momenta,self.principal_moments_of_inertia)
                       if any(inertia))
        return 0. if self.radii is None else sum(.5*i*sum(w*w for w in omega)
            for i,omega in zip(self.moments_of_inertia,self.angular_velocities))

    @property
    def principal_moments_of_inertia(self):
        return None if self.semiaxes is None else tuple(
            (.2*m*(b*b+c*c),.2*m*(a*a+c*c),.2*m*(a*a+b*b)) for m,(a,b,c) in zip(self.masses,self.semiaxes))

    @property
    def spin_angular_velocities(self):
        if self.semiaxes is None:
            return self.angular_velocities
        from .rotation import angular_velocity
        return tuple(angular_velocity(q,l,i) for q,l,i in zip(
            self.quaternions,self.angular_momenta,self.principal_moments_of_inertia))

    @property
    def kinetic_energy(self):
        trans = self.translational_kinetic_energy
        return trans if self.radii is None and self.semiaxes is None else trans+self.rotational_kinetic_energy


@dataclass(frozen=True)
class Evaluation:
    energy: float
    forces: tuple[Vector, ...]
    virial: tuple[float, ...] | None = None
    charges: tuple[float, ...] | None = None
    torques: tuple[Vector, ...] | None = None
    contact_history: tuple | None = None
    virial_lower: tuple[float, ...] | None = None
    updated_radii: tuple = None


def _rotational_dof(state):
    if getattr(state,'semiaxes',None) is not None:
        return 3*sum(any(row) for row in state.semiaxes)
    return 3*len(state.positions) if getattr(state,'radii',None) is not None else 0


def kinetic_temperature(frame, *, extra_dof=0,include_rotation=False):
    """Translational temperature from a State or array Frame, in reduced units.

    Constraint degrees of freedom are removed automatically. extra_dof removes
    additional degrees of freedom. Velocities include bulk motion. With
    include_rotation=True, extended particles contribute 3N additional spin
    degrees of freedom and their rotational kinetic energy.
    """
    dof = 3 * len(frame.velocities)-getattr(frame, 'removed_dof', 0)
    if type(include_rotation) is not bool:
        raise ValueError('include_rotation must be true or false')
    if include_rotation and (getattr(frame,'radii',None) is not None or getattr(frame,'semiaxes',None) is not None):
        dof += _rotational_dof(frame)
    if type(extra_dof) is not int or not 0 <= extra_dof <= dof:
        raise ValueError("removed degrees of freedom must be an integer within the available degrees of freedom" if include_rotation
                         else "removed degrees of freedom must be an integer between 0 and 3N")
    dof -= extra_dof
    kinetic = frame.kinetic_energy if include_rotation else getattr(frame,'translational_kinetic_energy',frame.kinetic_energy)
    return kinetic / (0.5*dof) if dof else 0.


class Potential(Protocol):
    def evaluate(self, state: State) -> Evaluation: ...


def _history_models(state,potentials):
    models = [p for p in potentials if getattr(p,'history',False)]
    for row in state.contact_history:
        if row[0] >= len(models):
            raise ValueError('contact history requires the original ordered history contact models')
        if not getattr(models[row[0]],'particle_memory',False) and (row[1] == row[2]) != bool(getattr(models[row[0]],'wall_contact',False)):
            raise ValueError('wall contact history and particle-pair contact history must use their original model')
        if len(row)-3 != getattr(models[row[0]],'contact_history_size',3):
            raise ValueError('contact spring memory must match its original contact model')
        if getattr(models[row[0]],'particle_memory',False) and row[-1] != _MDR_MEMORY:
            raise ValueError('MDR particle and contact memory must retain its original format')
    return models


def evaluate(state: State, potentials: Sequence[Potential], *, virial=False, contact_dt=0.) -> Evaluation:
    """Accumulate terms and ordered force corrections in particle storage order."""
    potentials = tuple(potentials)
    if isinstance(contact_dt,bool) or not isfinite(contact_dt) or contact_dt < 0:
        raise ValueError('contact history time increment must be finite and nonnegative')
    histories = _history_models(state,potentials)
    updated_radii = None
    for index,model in enumerate(histories):
        if hasattr(model,'prepare_contact'):
            from .granular import GranularContact
            if len(histories) != 1 or any(isinstance(p,GranularContact) for p in potentials):
                raise ValueError('MDR requires one homogeneous contact model including its walls')
            state = model.prepare_contact(state,dt=contact_dt,index=index)
            updated_radii = state.radii
    contact_history = [] if histories else None
    contact_index = 0
    providers = [p for p in potentials if getattr(p, 'equilibrates_charges', False)]
    if len(providers) > 1:
        raise ValueError('only one charge equilibration model may be used')
    provider = providers[0] if providers else None
    charges = None
    if provider is not None:
        provider.validate_companions(potentials)
        state = replace(state, charges=provider.equilibrate(state))
        charges = state.charges
    for model in potentials:
        if getattr(model,'equilibrates_dipoles',False) or getattr(model,'propagates_charges',False):
            model.validate_companions(potentials)
    forces = [[0., 0., 0.] for _ in state.ids]
    torques = [[0.,0.,0.] for _ in state.ids] if state.radii is not None or state.semiaxes is not None else None
    energy = 0.
    tally = [0.]*6 if virial else None
    lower,has_lower = [0.]*3,False
    for potential in potentials:
        if getattr(potential,'force_modifier',False):
            changed_force,changed_torque=potential._modify_forces(state,forces,torques)
            forces=list(map(list,changed_force));torques=list(map(list,changed_torque)) if changed_torque is not None else None
            continue
        if getattr(potential,'history',False):
            term = potential.evaluate_contact(state,dt=contact_dt,index=contact_index,virial=virial)
            contact_history.extend(term.contact_history)
            contact_index += 1
        elif potential is provider:
            term = provider.evaluate_equilibrated(state, virial=virial)
        elif virial and hasattr(potential, "evaluate_with_virial"):
            term = potential.evaluate_with_virial(state)
        else:
            term = potential.evaluate(state)
        if virial:
            values = getattr(term, "virial", None)
            if values is None or len(values) != 6 or not all(map(isfinite, values)):
                raise ValueError(f"{type(potential).__name__} must supply six finite virial components")
            for k, value in enumerate(values):
                tally[k] += value
            extra = getattr(term,'virial_lower',None)
            has_lower = has_lower or extra is not None
            extra = values[3:] if extra is None else extra
            if len(extra) != 3 or not all(map(isfinite,extra)):
                raise ValueError('lower virial requires finite yx, zx and zy components')
            for k,value in enumerate(extra):
                lower[k] += value
        if len(term.forces) != len(forces) or not isfinite(term.energy):
            raise ValueError("invalid potential evaluation")
        energy += term.energy
        if term.torques is not None:
            if torques is None or len(term.torques) != len(torques):
                raise ValueError('torques require finite-size particles with one torque per particle')
            for total,addition in zip(torques,term.torques):
                for axis,value in enumerate(vector(addition)):
                    total[axis] += value
        for total, addition in zip(forces, term.forces):
            for axis, value in enumerate(vector(addition)):
                total[axis] += value
    if (not isfinite(energy) or (tally is not None and not all(map(isfinite,tally)))
            or (virial and has_lower and not all(map(isfinite,lower)))):
        raise ValueError("total energy or virial exceeds the finite range")
    if state.semiaxes is not None and any(any(t) and not any(axes) for axes,t in zip(state.semiaxes,torques)):
        raise ValueError('point particles cannot receive a body torque')
    return Evaluation(energy, tuple(map(vector, forces)), tuple(tally) if virial else None, charges,
                      tuple(map(vector,torques)) if torques is not None else None,
                      tuple(sorted(contact_history)) if contact_history is not None else None,
                      tuple(lower) if virial and has_lower else None,updated_radii)


def _advance(values, rates, dt):
    return tuple(tuple(x + dt*y for x, y in zip(row, rate))
                 for row, rate in zip(values, rates))


def _kick(state, forces, dt):
    accelerations = (tuple(f / m for f in row) for row, m in zip(forces, state.masses))
    return _advance(state.velocities, accelerations, dt)


def _spin_kick(state, torques, dt):
    if state.radii is None:
        return None
    inertias = state.moments_of_inertia
    if any(not isfinite(i) or i <= 0 for i in inertias):
        raise ValueError('sphere moment of inertia exceeds the finite positive range')
    return _advance(state.angular_velocities,(tuple(t/i for t in row) for row,i in zip(torques,inertias)),dt)


def velocity_verlet(state: State, potentials: Sequence[Potential], dt: float, steps: int, *,
                    thermostat: Langevin | None = None, virial=False, constraints=None,
                    _restart_evaluation=None,_report_constraints=True,_apply_end_steps=True):
    """Yield (state, evaluation) at step zero and each complete timestep.

    Potentials supply conservative forces. With a Langevin bath the evaluation
    contains the total integration force and the conservative potential energy.
    """
    if not isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 0:
        raise ValueError("expected a positive finite timestep and nonnegative integer steps")
    potentials = tuple(potentials)
    reflecting = any(getattr(p,'reflects_particles',False) for p in potentials)
    coordinate_ops=any(getattr(p,'moves_positions_before_force',False) for p in potentials)
    if constraints is not None and coordinate_ops:raise ValueError('coordinate controls do not support RATTLE constraints')
    end_steps=tuple(p for p in potentials if getattr(p,'updates_velocities_at_end',False) or getattr(p,'updates_cell_at_end',False))
    cell_controls=tuple(p for p in potentials if getattr(p,'updates_cell_at_end',False))
    if len(cell_controls)>1:raise ValueError('choose one end-of-step cell control')
    if cell_controls and constraints is not None:raise ValueError('cell relaxation does not support RATTLE constraints')
    virial=virial or bool(cell_controls)
    if constraints is not None and end_steps:raise ValueError('end-of-step velocity operations do not support RATTLE constraints')
    from .charge_dynamics import charge_propagator
    charge_motion=charge_propagator(potentials,state)
    if charge_motion is not None:state=charge_motion.initialize(state)
    if constraints is not None and reflecting:
        raise ValueError('hard reflections do not support RATTLE constraints')
    if constraints is not None:
        from .constraints import Rattle
        if not isinstance(constraints, Rattle):
            raise ValueError('RATTLE requires fixed-distance constraint settings')
        x, _ = constraints.positions(state.positions, state.positions, state.velocities,
                                    state.masses, state.cell, dt, state.ids)
        v = constraints.velocities(x, state.velocities, state.masses, state.cell, dt, state.ids)
        state = replace(state, positions=x, velocities=v, removed_dof=len(constraints.bonds))
    if thermostat is not None and not isinstance(thermostat, Langevin):
        raise ValueError("expected a Langevin thermostat")
    if thermostat is not None and thermostat.extra_dof:
        # Use the declared count, not a repeated increment when continuing
        # from a previously yielded State with this same thermostat.
        excluded = (len(constraints.bonds) if constraints is not None else 0)+thermostat.extra_dof
        if excluded >= 3*len(state.ids)+_rotational_dof(state):
            raise ValueError('Langevin requires positive thermal degrees of freedom')
        state = replace(state, removed_dof=excluded)
    if thermostat is not None and thermostat.angmom is not None and state.semiaxes is None:
        raise ValueError('Langevin angmom requires ellipsoid angular momenta')
    if thermostat is not None and thermostat.omega and state.radii is None:
        raise ValueError('Langevin omega requires sphere radii and angular velocities')
    if thermostat is not None and (type(state.step) is not int or state.step < 0):
        raise ValueError("Langevin requires a nonnegative integer starting step")
    rows = thermostat._rows(state.ids) if thermostat is not None else ()

    def evaluate_step(current,contact_dt=0.):
        if not isfinite(current.kinetic_energy):
            raise ValueError("kinetic energy exceeds the finite range")
        result = evaluate(current, potentials, virial=virial,contact_dt=contact_dt)
        if thermostat is not None:
            if result.updated_radii is not None:
                current = replace(current,radii=result.updated_radii)
            return Evaluation(result.energy, thermostat._forces(current, result.forces, dt, rows),
                              result.virial, result.charges,thermostat._torques(current,result.torques,dt,rows),
                              result.contact_history,result.virial_lower,result.updated_radii)
        return result

    result = evaluate_step(state) if _restart_evaluation is None else _restart_evaluation
    if _restart_evaluation is not None:
        if (not isinstance(result,Evaluation) or not isfinite(result.energy)
                or len(result.forces) != len(state.ids)
                or ((state.radii is not None or state.semiaxes is not None) and
                    (result.torques is None or len(result.torques) != len(state.ids)))
                or (virial and (result.virial is None or len(result.virial) != 6 or not all(map(isfinite,result.virial))))):
            raise ValueError('invalid saved integration evaluation')
        for vectors in (result.forces,result.torques or ()):
            for row in vectors:
                vector(row)
        if result.virial_lower is not None and (len(result.virial_lower) != 3 or not all(map(isfinite,result.virial_lower))):
            raise ValueError('invalid saved lower virial')
    if result.charges is not None:
        state = replace(state, charges=result.charges)
    if result.contact_history is not None:
        state = replace(state,contact_history=result.contact_history)
    if result.updated_radii is not None:
        state = replace(state,radii=result.updated_radii)
    def reported(current, result):
        if charge_motion is not None and not isfinite(result.energy+current.kinetic_energy+charge_motion.kinetic_energy(current)):
            raise ValueError('extended charge energy exceeds the finite range')
        if constraints is None or not _report_constraints:
            return result
        _, tally = constraints.forces(current.positions, current.velocities, result.forces,
                                      current.masses, current.cell, current.ids)
        return Evaluation(result.energy, result.forces,
                          tuple(a+b for a,b in zip(result.virial,tally)) if virial else None,
                          result.charges, result.torques,result.contact_history,
                          tuple(a+b for a,b in zip(result.virial_lower,tally[3:])) if result.virial_lower is not None else None)
    if not isfinite(result.energy+state.kinetic_energy):
        raise ValueError("total energy exceeds the finite range")
    yield state, reported(state, result)
    for _ in range(steps):
        previous = state.positions
        if charge_motion is not None:state=charge_motion.drift(charge_motion.kick(state,dt/2),dt)
        half = _kick(state, result.forces, dt / 2)
        rotation = {}
        if state.semiaxes is not None:
            from .rotation import drift
            momentum = _advance(state.angular_momenta,result.torques,dt/2)
            rotation = dict(angular_momenta=momentum,quaternions=tuple(drift(q,l,i,dt) for q,l,i in
                zip(state.quaternions,momentum,state.principal_moments_of_inertia)))
        state = replace(state, positions=_advance(state.positions, half, dt),
                        velocities=half, step=state.step + 1,
                        angular_velocities=_spin_kick(state,result.torques,dt/2),**rotation)
        if reflecting or coordinate_ops:
            from .coordinate_steps import post_drift_state
            state = post_drift_state(state,potentials)
        if constraints is not None:
            x,v = constraints.positions(previous,state.positions,state.velocities,state.masses,state.cell,dt,state.ids)
            state = replace(state, positions=x, velocities=v)
        result = evaluate_step(state,contact_dt=dt)
        if result.charges is not None:
            state = replace(state, charges=result.charges)
        if result.contact_history is not None:
            state = replace(state,contact_history=result.contact_history)
        if result.updated_radii is not None:
            state = replace(state,radii=result.updated_radii)
        rotation = (dict(angular_momenta=_advance(state.angular_momenta,result.torques,dt/2))
                    if state.semiaxes is not None else {})
        state = replace(state, velocities=_kick(state, result.forces, dt / 2),
                        angular_velocities=_spin_kick(state,result.torques,dt/2),**rotation)
        if charge_motion is not None:state=charge_motion.kick(state,dt/2,phase=1)
        if constraints is not None:
            state = replace(state, velocities=constraints.velocities(state.positions,state.velocities,
                            state.masses,state.cell,dt,state.ids))
        if end_steps and _apply_end_steps:
            from .one_way import end_step_state
            state=end_step_state(state,end_steps,dt=dt,evaluation=result)
        if not isfinite(state.kinetic_energy) or not isfinite(result.energy+state.kinetic_energy):
            raise ValueError("kinetic or total energy exceeds the finite range")
        yield state, reported(state, result)
