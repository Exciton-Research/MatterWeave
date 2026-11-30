"""Truncated electrostatic multipoles attached to native rigid-body axes."""

from dataclasses import dataclass
from math import isfinite,sqrt

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .rotation import to_space
from .special_bonds import SpecialBonds,_pair_weight


def _dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def _moments(rows):
    try:
        rows = tuple(tuple(row) for row in rows)
    except TypeError as exc:
        raise ValueError('dipoles require type,mux,muy,muz rows') from exc
    values = []
    seen = set()
    for row in rows:
        row = tuple(row)
        if len(row) != 4:
            raise ValueError('dipoles require type,mux,muy,muz rows in body coordinates')
        label = particle_type(row[0])
        if label in seen:
            raise ValueError('dipoles require one moment per particle type')
        for value in row[1:]:
            _number(value,'body dipole moment')
        seen.add(label)
        values.append((label,*map(float,row[1:])))
    if not values:
        raise ValueError('dipoles require at least one particle type')
    return tuple(sorted(values))


def _space_dipoles(state,rows):
    if state.semiaxes is None:
        raise ValueError('body dipoles require ellipsoid semiaxes and quaternions; use equal semiaxes for spheres')
    moments = {row[0]:row[1:] for row in rows}
    if any(not any(axes) and any(moments.get(label,())) for axes,label in zip(state.semiaxes,state.types)):
        raise ValueError('permanent body dipoles require a finite-size particle')
    try:
        result = tuple(to_space(q,moments[label]) for q,label in zip(state.quaternions,state.types))
    except KeyError as exc:
        raise ValueError('missing dipole moment for a particle type') from exc
    if not all(isfinite(v) for row in result for v in row):
        raise ValueError('space dipole moment exceeds the finite range')
    return result


def _result(energy,forces,torques,lower):
    if (not isfinite(energy) or not all(isfinite(v) for rows in (forces,torques) for row in rows for v in row)
            or (lower is not None and not all(map(isfinite,lower)))):
        raise ValueError('dipolar energy, force, torque or virial exceeds the finite range')
    return Evaluation(energy,tuple(map(tuple,forces)),torques=tuple(map(tuple,torques)),
                      virial_lower=tuple(lower) if lower is not None else None)


@dataclass(frozen=True)
class DipoleCut(_VirialPotential):
    """Bare charge/moment interactions inside one unshifted center cutoff.

    dipoles rows are (type,mux,muy,muz) in body coordinates. The conversion
    constant is one; dielectric divides all pair energies/forces/torques.
    Set include_charge_charge=False when adding a separate charge solver;
    charge-dipole and dipole-dipole interactions remain active.
    """

    cutoff: float
    dipoles: tuple
    dielectric: float = 1.
    include_charge_charge: bool = True
    special_bonds: SpecialBonds = None
    uses_charges = True

    def __post_init__(self):
        for name in ('cutoff','dielectric'):
            _number(getattr(self,name),name,positive=True)
            object.__setattr__(self,name,float(getattr(self,name)))
        if not 0 < self.cutoff*self.cutoff < float('inf'):
            raise ValueError('dipole cutoff squared exceeds the finite range')
        if type(self.include_charge_charge) is not bool:
            raise ValueError('include_charge_charge must be a boolean')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('dipole special_bonds requires a SpecialBonds topology')
        object.__setattr__(self,'dipoles',_moments(self.dipoles))

    def space_dipoles(self,state):
        """Return laboratory-frame moments from a State or array Frame."""
        return _space_dipoles(state,self.dipoles)

    def _evaluate(self,state,tally):
        moments = self.space_dipoles(state)
        forces,torques = ([[0.,0.,0.] for _ in state.ids] for _ in range(2))
        lower = [0.,0.,0.] if tally is not None else None
        energy = 0.
        special = self.special_bonds
        if special is not None:
            special._validate_ids(state.ids)
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            weight = _pair_weight(state,special,i,j,delta,coul=True)
            if weight == 0:
                continue
            qi,qj = state.charges[i],state.charges[j]
            pi,pj = moments[i],moments[j]
            if not ((self.include_charge_charge and qi and qj) or (any(pi) and any(pj))
                    or (qi and any(pj)) or (qj and any(pi))):
                continue
            if squared == 0:
                raise ValueError('active electrostatic centers overlap')
            r2inv = 1/squared
            rinv = sqrt(r2inv)
            r3inv,r5inv = r2inv*rinv,r2inv*r2inv*rinv
            r7inv = r5inv*r2inv
            pp,ir,jr = _dot(pi,pj),_dot(pi,delta),_dot(pj,delta)
            qq = qi*qj if self.include_charge_charge else 0.
            mixed = qi*jr-qj*ir
            value = qq*rinv+(pp+mixed)*r3inv-3*ir*jr*r5inv
            radial = qq*r3inv+3*(pp+mixed)*r5inv-15*ir*jr*r7inv
            scale = weight/self.dielectric
            force = tuple(scale*(radial*r+3*r5inv*(jr*a+ir*b)-(qi*b-qj*a)*r3inv)
                          for r,a,b in zip(delta,pi,pj))
            cross = _cross(pi,pj)
            first = tuple(scale*(-r3inv*c+(3*jr*r5inv+qj*r3inv)*v)
                          for c,v in zip(cross,_cross(pi,delta)))
            second = tuple(scale*(r3inv*c+(3*ir*r5inv-qi*r3inv)*v)
                           for c,v in zip(cross,_cross(pj,delta)))
            energy += scale*value
            for axis in range(3):
                if i != j:
                    forces[i][axis] += force[axis]
                    forces[j][axis] -= force[axis]
                torques[i][axis] += first[axis]
                torques[j][axis] += second[axis]
            if tally is not None:
                _add_outer(tally,delta,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += delta[a]*force[b]
        return _result(energy,forces,torques,lower)


@dataclass(frozen=True)
class DipoleField(_VirialPotential):
    """Uniform electric field: force q*E, torque p cross E and energy -p.E-q*x.E."""

    field: tuple
    dipoles: tuple
    particles: tuple = None
    virial_mode: str = 'none'
    uses_charges = True

    def __post_init__(self):
        values = tuple(self.field)
        if len(values) != 3:
            raise ValueError('dipole field requires three finite components')
        for value in values:
            _number(value,'dipole field')
        object.__setattr__(self,'field',tuple(map(float,values)))
        object.__setattr__(self,'dipoles',_moments(self.dipoles))
        if self.virial_mode not in ('none','position'):
            raise ValueError('dipole field virial_mode must be none or position')
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('dipole field particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)

    def space_dipoles(self,state):
        return _space_dipoles(state,self.dipoles)

    def _evaluate(self,state,tally):
        moments = self.space_dipoles(state)
        selected = set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):
            raise ValueError('dipole field selection contains unknown particle IDs')
        forces,torques = [],[]
        energy = 0.
        lower = [0.,0.,0.] if tally is not None and self.virial_mode == 'position' else None
        for pid,x,q,moment in zip(state.ids,state.positions,state.charges,moments):
            active = pid in selected
            force = tuple(q*v for v in self.field) if active else (0.,0.,0.)
            torque = _cross(moment,self.field) if active else (0.,0.,0.)
            forces.append(force)
            torques.append(torque)
            if active:
                energy -= _dot(moment,self.field)+q*_dot(x,self.field)
            if lower is not None:
                _add_outer(tally,x,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += x[a]*force[b]
        return _result(energy,forces,torques,lower)
