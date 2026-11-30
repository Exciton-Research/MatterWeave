"""Conservative shifted-force charge, charge-dipole and dipole pair terms."""

from dataclasses import dataclass
from math import fsum,sqrt

from .dipoles import DipoleCut,_cross,_dot,_result
from .core import particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _mix_distance
from .pressure import _add_outer
from .special_bonds import _pair_weight


def _switches(inverse,cutoff):
    """Energy coefficients for charge, mixed and dipole response."""
    t = 1./(inverse*cutoff)
    gap = 1.-t
    charge = gap*gap
    return charge,charge*(1.+2.*t),charge*(1.+2.*t+3.*t*t)


@dataclass(frozen=True)
class DipoleShiftedForce(DipoleCut):
    """Dipolar pair terms with zero energy and force at the center cutoff.

    Charge, mixed and dipolar energies have their distinct prescribed
    switching polynomials. Compose quadratic-shift LJ separately when
    matching the complete lj/sf/dipole/sf reference model.
    """

    coefficients: tuple = ()
    mix: str = 'geometric'

    def __post_init__(self):
        super().__post_init__()
        if self.mix not in ('geometric','arithmetic','sixthpower'):
            raise ValueError('dipole mix must be geometric, arithmetic or sixthpower')
        labels = sorted(row[0] for row in self.dipoles)
        explicit = {}
        try:
            coefficients = tuple(tuple(row) for row in self.coefficients)
        except TypeError as exc:
            raise ValueError('shifted dipole coefficients require rows of numbers') from exc
        for row in coefficients:
            if len(row) != 4:
                raise ValueError('shifted dipole coefficients require type,type,cutoff,scale rows')
            a,b = map(particle_type,row[:2])
            key = tuple(sorted((a,b)))
            if a not in labels or b not in labels or key in explicit:
                raise ValueError('shifted dipole coefficients require distinct mapped type pairs')
            _number(row[2],'pair dipole cutoff',positive=True)
            _number(row[3],'pair dipole scale')
            explicit[key] = float(row[2]),float(row[3])
        parameters,rows = {},[]
        for i,a in enumerate(labels):
            for b in labels[i:]:
                first = explicit.get((a,a),(self.cutoff,1.))[0]
                second = explicit.get((b,b),(self.cutoff,1.))[0]
                mixed = first if first == second else _mix_distance(first,second,self.mix)
                cutoff,scale = explicit.get((a,b),(mixed,1.))
                if not 0. < cutoff*cutoff < float('inf'):
                    raise ValueError('pair dipole cutoff squared exceeds the finite range')
                parameters[a,b] = parameters[b,a] = cutoff,scale
                rows.append((a,b,cutoff,scale))
        # Store the complete table, so the largest search radius cannot
        # replace an implicit smaller pair cutoff during serialization.
        object.__setattr__(self,'coefficients',tuple(rows))
        object.__setattr__(self,'_parameters',parameters)
        object.__setattr__(self,'cutoff',max(row[2] for row in rows))

    def _evaluate(self,state,tally):
        moments = self.space_dipoles(state)
        forces,torques = ([[0.,0.,0.] for _ in state.ids] for _ in range(2))
        lower = [0.,0.,0.] if tally is not None else None
        terms = []
        special = self.special_bonds
        if special is not None:
            special._validate_ids(state.ids)
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            cutoff,scale = self._parameters[state.types[i],state.types[j]]
            if squared >= cutoff*cutoff:
                continue
            weight = _pair_weight(state,special,i,j,delta,coul=True)
            weight *= scale
            if weight == 0.:
                continue
            qi,qj = state.charges[i],state.charges[j]
            first,second = moments[i],moments[j]
            if not ((self.include_charge_charge and qi and qj) or (any(first) and any(second))
                    or (qi and any(second)) or (qj and any(first))):
                continue
            delta = tuple(map(float,delta))
            squared = _dot(delta,delta)
            if squared == 0.:
                raise ValueError('active electrostatic centers overlap')
            inverse = 1./sqrt(squared)
            r3,r5,r7 = inverse**3,inverse**5,inverse**7
            t = 1./(inverse*cutoff)
            gap = 1.-t
            charge_switch = gap*gap
            mixed_switch = charge_switch*(1.+2.*t)
            dipole_switch = charge_switch*(1.+2.*t+3.*t*t)
            pp,ir,jr = _dot(first,second),_dot(first,delta),_dot(second,delta)
            qq = qi*qj if self.include_charge_charge else 0.
            mixed = qi*jr-qj*ir
            energy = qq*inverse*charge_switch+mixed*r3*mixed_switch+(pp*r3-3.*ir*jr*r5)*dipole_switch
            radial = qq*gap*(1.+t)*r3+3.*mixed*gap*(1.+t)*r5
            radial += 3.*pp*gap*(1.+t+t*t+t**3)*r5-3.*ir*jr*gap*(5.+5.*t+5.*t*t-3.*t**3)*r7
            weight /= self.dielectric
            force = tuple(weight*(radial*d-(qi*b-qj*a)*r3*mixed_switch+
                                  3.*(jr*a+ir*b)*r5*dipole_switch) for d,a,b in zip(delta,first,second))
            cross = _cross(first,second)
            torque_i = tuple(weight*(-r3*dipole_switch*c+(3.*jr*r5*dipole_switch+qj*r3*mixed_switch)*v)
                             for c,v in zip(cross,_cross(first,delta)))
            torque_j = tuple(weight*(r3*dipole_switch*c+(3.*ir*r5*dipole_switch-qi*r3*mixed_switch)*v)
                             for c,v in zip(cross,_cross(second,delta)))
            terms.append(weight*energy)
            for axis in range(3):
                if i != j:
                    forces[i][axis] += force[axis]
                    forces[j][axis] -= force[axis]
                torques[i][axis] += torque_i[axis]
                torques[j][axis] += torque_j[axis]
            if tally is not None:
                _add_outer(tally,delta,force)
                for index,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[index] += delta[a]*force[b]
        return _result(fsum(terms),forces,torques,lower)
