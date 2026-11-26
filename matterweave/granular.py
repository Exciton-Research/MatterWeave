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
                          torques=result.torques,contact_history=result.contact_history)

    def _contacts(self,state,tally,dt,index):
        if state.radii is None:
            raise ValueError('granular contacts require finite-size sphere radii')
        radii,omega = state.radii,state.angular_velocities
        forces,torques = ([[0.,0.,0.] for _ in state.ids] for _ in range(2))
        energy = 0.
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
            slip_speed = sqrt(sum(v*v for v in slip))
            factor = sqrt(overlap*radii[i]*radii[j]/distance_sum) if self.method == 'hertz' else 1.
            fn = factor*(self.normal_stiffness*overlap-reduced_mass*self.normal_damping*speed)
            if self.limit_damping:
                fn = max(0.,fn)
            damping = reduced_mass*self.tangential_damping
            limit = self.friction*abs(fn)
            if self.history:
                first,second = sorted((state.ids[i],state.ids[j]))
                sign = 1 if state.ids[i] == first else -1
                shear = [sign*v for v in previous.get((first,second),(0.,0.,0.))]
                if dt:
                    shear = [s+dt*v for s,v in zip(shear,slip)]
                shear_magnitude = sqrt(sum(s*s for s in shear))
                if dt:
                    projection = sum(a*b for a,b in zip(shear,normal))
                    shear = [s-projection*n for s,n in zip(shear,normal)]
                kt = self.tangential_stiffness
                tangent = tuple(-factor*(kt*s+damping*v) for s,v in zip(shear,slip))
                magnitude = sqrt(sum(v*v for v in tangent))
                if magnitude > limit:
                    if shear_magnitude != 0 and kt > 0:
                        scale = limit/magnitude
                        shear = [scale*(s+damping*v/kt)-damping*v/kt for s,v in zip(shear,slip)]
                        tangent = tuple(scale*v for v in tangent)
                    elif kt == 0:
                        tangent = tuple(v*limit/magnitude for v in tangent)
                    else:
                        # Classic LAMMPS history contacts suppress a capped
                        # dashpot force when the shear displacement is zero.
                        tangent = (0.,0.,0.)
                updated.append((index,first,second)+tuple(sign*s for s in shear))
                energy += weight*.5*factor*kt*sum(s*s for s in shear)
            else:
                drag = factor*damping
                if slip_speed:
                    drag = min(drag,limit/slip_speed)
                tangent = tuple(-drag*v for v in slip)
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
        if not isfinite(energy) or not all(isfinite(v) for rows in (forces,torques) for row in rows for v in row):
            raise ValueError('contact energy, force or torque exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)),torques=tuple(map(tuple,torques)),
                          contact_history=tuple(sorted(updated)) if self.history else None)
