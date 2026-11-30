"""Native finite-size sphere contacts with normal damping and sliding friction."""

from dataclasses import dataclass
from math import isfinite, sqrt

from .core import Evaluation
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_bonds import SpecialBonds


def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


@dataclass(frozen=True)
class GranularContact(_VirialPotential):
    """Hooke/Hertz elastic contacts with mass-weighted dashpots and Coulomb slip.

    Normal energy is stored elastic energy; dissipation is not potential energy.
    radius lever arms match the classic LAMMPS gran/hooke convention. overlap
    shortens arms proportionally so they sum to the actual center separation.
    """

    normal_stiffness: float = 1e4
    normal_damping: float = 0.
    tangential_damping: float = 0.
    friction: float = 0.
    method: str = 'hooke'
    limit_damping: bool = False
    lever_arm: str = 'radius'
    special_bonds: SpecialBonds = None
    history: bool = False
    tangential_stiffness: float = None
    velocity_dependent = True
    requires_spheres = True

    def __post_init__(self):
        _number(self.normal_stiffness,'normal_stiffness',positive=True)
        for name in ('normal_damping','tangential_damping','friction'):
            _number(getattr(self,name),name,nonnegative=True)
        if self.method not in ('hooke','hertz'):
            raise ValueError('granular method must be hooke or hertz')
        if type(self.limit_damping) is not bool:
            raise ValueError('limit_damping must be a boolean')
        if type(self.history) is not bool:
            raise ValueError('contact history must be a boolean')
        stiffness = self.normal_stiffness*2/7 if self.tangential_stiffness is None else self.tangential_stiffness
        _number(stiffness,'tangential_stiffness',nonnegative=True)
        object.__setattr__(self,'tangential_stiffness',float(stiffness))
        if self.lever_arm not in ('radius','overlap'):
            raise ValueError('contact lever_arm must be radius or overlap')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('contact special_bonds requires a SpecialBonds topology')

    def _evaluate(self,state,tally):
        return self._contacts(state,tally,0.,0)

    def evaluate_contact(self,state,*,dt,index,virial=False):
        tally = [0.]*6 if virial else None
        result = self._contacts(state,tally,dt,index)
        return Evaluation(result.energy,result.forces,tuple(tally) if virial else None,
                          torques=result.torques,contact_history=result.contact_history,virial_lower=result.virial_lower)

    def _tangent(self,normal,slip,factor,mass,fn,shear,dt):
        damping = mass*self.tangential_damping
        limit = self.friction*abs(fn)
        if not self.history:
            speed = sqrt(sum(v*v for v in slip))
            drag = factor*damping
            if speed:
                drag = min(drag,limit/speed)
            return tuple(-drag*v for v in slip),None,0.
        shear = list(shear)
        if dt:
            shear = [s+dt*v for s,v in zip(shear,slip)]
        magnitude_before = sqrt(sum(s*s for s in shear))
        if dt:
            projection = sum(a*b for a,b in zip(shear,normal))
            shear = [s-projection*n for s,n in zip(shear,normal)]
        kt = self.tangential_stiffness
        tangent = tuple(-factor*(kt*s+damping*v) for s,v in zip(shear,slip))
        magnitude = sqrt(sum(v*v for v in tangent))
        if magnitude > limit:
            if magnitude_before != 0 and kt > 0:
                scale = limit/magnitude
                shear = [scale*(s+damping*v/kt)-damping*v/kt for s,v in zip(shear,slip)]
                tangent = tuple(scale*v for v in tangent)
            elif kt == 0:
                tangent = tuple(v*limit/magnitude for v in tangent)
            else:
                tangent = (0.,0.,0.)
        return tangent,tuple(shear),.5*factor*kt*sum(s*s for s in shear)

    def _contacts(self,state,tally,dt,index):
        if state.radii is None:
            raise ValueError('granular contacts require finite-size sphere radii')
        radii,omega = state.radii,state.angular_velocities
        forces,torques = ([[0.,0.,0.] for _ in state.ids] for _ in range(2))
        energy = 0.
        lower = [0.,0.,0.] if tally is not None else None
        previous = {(row[1],row[2]):row[3:] for row in state.contact_history if row[0] == index}
        updated = []
        special = self.special_bonds
        if special is not None:
            special._validate_ids(state.ids)
        cutoff = sum(sorted(radii,reverse=True)[:2])
        pairs = neighbor_pairs(state,cutoff) if len(radii) > 1 else ()
        for i,j,delta,squared in pairs:
            distance_sum = radii[i]+radii[j]
            if squared >= distance_sum*distance_sum:
                continue
            weight = special._weights.get((state.ids[i],state.ids[j]),1.) if special else 1.
            if weight == 0:
                continue
            if squared == 0:
                raise ValueError('sphere centers coincide; contact normal is undefined')
            r = sqrt(squared)
            normal = tuple(d/r for d in delta)
            overlap = distance_sum-r
            low,high = sorted((state.masses[i],state.masses[j]))
            reduced_mass = low/(1+low/high)
            relative = tuple(a-b for a,b in zip(state.velocities[i],state.velocities[j]))
            speed = sum(a*b for a,b in zip(relative,normal))
            arm_scale = r/distance_sum if self.lever_arm == 'overlap' else 1.
            ai,aj = radii[i]*arm_scale,radii[j]*arm_scale
            spin = tuple(ai*a+aj*b for a,b in zip(omega[i],omega[j]))
            surface_spin = _cross(normal,spin)
            slip = tuple(v-speed*n+s for v,n,s in zip(relative,normal,surface_spin))
            factor = sqrt(overlap*radii[i]*radii[j]/distance_sum) if self.method == 'hertz' else 1.
            fn = factor*(self.normal_stiffness*overlap-reduced_mass*self.normal_damping*speed)
            if self.limit_damping:
                fn = max(0.,fn)
            shear = (0.,0.,0.)
            if self.history:
                first,second = sorted((state.ids[i],state.ids[j]))
                sign = 1 if state.ids[i] == first else -1
                shear = tuple(sign*v for v in previous.get((first,second),(0.,0.,0.)))
            tangent,shear,spring_energy = self._tangent(normal,slip,factor,reduced_mass,fn,shear,dt)
            if self.history:
                updated.append((index,first,second)+tuple(sign*s for s in shear))
            energy += weight*spring_energy
            addition = tuple(weight*(fn*n+t) for n,t in zip(normal,tangent))
            couple = _cross(normal,tangent)
            for axis,value in enumerate(addition):
                forces[i][axis] += value
                forces[j][axis] -= value
                torques[i][axis] -= weight*ai*couple[axis]
                torques[j][axis] -= weight*aj*couple[axis]
            energy += weight*self.normal_stiffness*overlap*overlap*factor*(.4 if self.method == 'hertz' else .5)
            if tally is not None:
                _add_outer(tally,delta,addition)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += delta[a]*addition[b]
        if not isfinite(energy) or not all(isfinite(v) for rows in (forces,torques) for row in rows for v in row):
            raise ValueError('contact energy, force or torque exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)),torques=tuple(map(tuple,torques)),
                          contact_history=tuple(sorted(updated)) if self.history else None,
                          virial_lower=tuple(lower) if lower is not None else None)


@dataclass(frozen=True)
class GranularPlane(GranularContact):
    """One-sided Cartesian plane with the infinite-mass sphere contact law.

    side lower confines centers above position; upper confines them below it.
    wall_velocity is tangential. Each wall/history model owns a separate ledger.
    """

    axis: str = 'z'
    position: float = 0.
    side: str = 'lower'
    wall_velocity: tuple = (0.,0.,0.)
    particles: tuple = None
    wall_contact = True

    def __post_init__(self):
        super().__post_init__()
        if self.axis not in ('x','y','z') or self.side not in ('lower','upper'):
            raise ValueError('wall needs Cartesian axis x/y/z and side lower/upper')
        _number(self.position,'wall position')
        velocity = tuple(self.wall_velocity)
        if len(velocity) != 3:
            raise ValueError('wall_velocity requires three components')
        for value in velocity:
            _number(value,'wall velocity')
        if velocity['xyz'.index(self.axis)] != 0:
            raise ValueError('a fixed plane may have only tangential wall velocity')
        object.__setattr__(self,'wall_velocity',tuple(map(float,velocity)))
        if self.special_bonds is not None:
            raise ValueError('plane walls use particle selection rather than special_bonds')
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('wall particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)

    def _contacts(self,state,tally,dt,index):
        if state.radii is None:
            raise ValueError('granular plane contacts require finite-size sphere radii')
        axis = 'xyz'.index(self.axis)
        if state.cell is not None and any(p and state.cell.vectors[a][axis] != 0
                                         for a,p in enumerate(state.cell.periodic)):
            raise ValueError('periodic lattice translations must be tangent to the fixed wall plane')
        selected = set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):
            raise ValueError('wall selection contains unknown particle IDs')
        normal = tuple((1. if self.side == 'lower' else -1.) if a == axis else 0. for a in range(3))
        previous = {row[1]:row[3:] for row in state.contact_history if row[0] == index and row[1] == row[2]}
        forces,torques = ([[0.,0.,0.] for _ in state.ids] for _ in range(2))
        history,energy = [],0.
        for i,(pid,radius) in enumerate(zip(state.ids,state.radii)):
            if pid not in selected:
                continue
            distance = (state.positions[i][axis]-self.position)*normal[axis]
            overlap = radius-distance
            if overlap <= 0:
                continue
            relative = tuple(a-b for a,b in zip(state.velocities[i],self.wall_velocity))
            speed = relative[axis]*normal[axis]
            arm = radius if self.lever_arm == 'radius' else max(0.,distance)
            spin = _cross(normal,tuple(arm*w for w in state.angular_velocities[i]))
            slip = tuple(v-speed*n+s for v,n,s in zip(relative,normal,spin))
            factor = sqrt(overlap*radius) if self.method == 'hertz' else 1.
            fn = factor*(self.normal_stiffness*overlap-state.masses[i]*self.normal_damping*speed)
            if self.limit_damping:
                fn = max(0.,fn)
            tangent,shear,spring = self._tangent(normal,slip,factor,state.masses[i],fn,
                                               previous.get(pid,(0.,0.,0.)),dt)
            forces[i] = [fn*n+t for n,t in zip(normal,tangent)]
            torques[i] = [-arm*v for v in _cross(normal,tangent)]
            energy += self.normal_stiffness*overlap*overlap*factor*(.4 if self.method == 'hertz' else .5)+spring
            if self.history:
                history.append((index,pid,pid)+shear)
            # Wall loading is external. Its virial is excluded, matching
            # fix wall/gran; contact forces and torques are still reported.
        if not isfinite(energy) or not all(isfinite(v) for rows in (forces,torques) for row in rows for v in row):
            raise ValueError('wall energy, force or torque exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)),torques=tuple(map(tuple,torques)),
                          contact_history=tuple(sorted(history)) if self.history else None)
