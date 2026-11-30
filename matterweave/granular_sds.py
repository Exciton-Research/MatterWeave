"""Modular sphere contacts with sliding, rolling and twisting memory."""

from dataclasses import dataclass,field
from math import hypot,isfinite,log,pi,sqrt

from .core import Evaluation
from .granular import GranularContact,_cross
from .interactions import _number
from .neighbors import neighbor_pairs
from .pressure import _add_outer
from .region_geometry import _vector
from .special_bonds import SpecialBonds


def _triple(values,name):
    values = tuple(values)
    if len(values) != 3:
        raise ValueError(name+' requires stiffness, damping and friction')
    for value in values:
        _number(value,name,nonnegative=True)
    return tuple(map(float,values))


def _spring(normal,velocity,history,dt,k,damping,limit):
    """Rotate a vector spring, advance it, then apply its Coulomb slider."""
    if k == 0.:
        force = tuple(-damping*v for v in velocity)
        length = hypot(*force)
        if length > limit:
            force = tuple(v*(limit/length) for v in force)
        return force,(0.,)*3,0.
    history = tuple(history)
    if dt:
        projection = sum(a*b for a,b in zip(history,normal))
        if abs(projection)*k > 1e-10*limit:
            magnitude = hypot(*history)
            planar = tuple(h-projection*n for h,n in zip(history,normal))
            length = hypot(*planar)
            history = tuple(v*(magnitude/length) for v in planar) if length else (0.,)*3
        history = tuple(h+dt*v for h,v in zip(history,velocity))
    force = tuple(-k*h-damping*v for h,v in zip(history,velocity))
    length = hypot(*force)
    if length > limit:
        if hypot(*history):
            force = tuple(v*(limit/length) for v in force)
            history = tuple((-f-damping*v)/k for f,v in zip(force,velocity))
        else:
            # Reference history models suppress an over-limit initial
            # damping force until the spring has a nonzero displacement.
            force = (0.,)*3
    return force,history,.5*k*sum(v*v for v in history)


@dataclass(frozen=True)
class GranularSDS(GranularContact):
    """Modular Hooke/Hertz, linear/Mindlin sliding and SDS rotation.

    Tangential damping is a ratio of the normal dashpot prefactor.
    Pair sliding torque arms are R_i-overlap/2, as in pair granular.
    The inherited classic lever-arm setting must retain its default.
    """

    history: bool = field(default=True,init=False)
    damping: str = 'mass_velocity'
    tangential: str = 'linear_history'
    rolling: tuple = None
    twisting: object = None
    contact_history_size = 7

    def __post_init__(self):
        super().__post_init__()
        if self.lever_arm != 'radius':
            raise ValueError('modular contacts use their own overlap-dependent torque arms')
        if self.damping not in ('none','velocity','mass_velocity','viscoelastic','tsuji','coeff_restitution'):
            raise ValueError('unknown modular normal damping law')
        if self.damping in ('tsuji','coeff_restitution') and self.normal_damping > 1.:
            raise ValueError('restitution-derived damping needs a coefficient between zero and one')
        if self.tangential not in ('linear_history','mindlin'):
            raise ValueError('modular tangential law must be linear_history or mindlin')
        if self.rolling is not None:
            object.__setattr__(self,'rolling',_triple(self.rolling,'rolling SDS'))
        if self.twisting is not None and self.twisting != 'marshall':
            object.__setattr__(self,'twisting',_triple(self.twisting,'twisting SDS'))

    def _damping_prefactor(self,a,meff):
        factor = a if self.method == 'hertz' else 1.
        prefactor = self.normal_damping
        if self.damping == 'none':
            prefactor = 0.
        elif self.damping in ('mass_velocity','viscoelastic'):
            prefactor *= meff
            if self.damping == 'viscoelastic':
                prefactor *= a
        elif self.damping in ('tsuji','coeff_restitution'):
            e = self.normal_damping
            if self.damping == 'tsuji':
                alpha = sqrt(2.)*(1.2728-4.2783*e+11.087*e**2-22.348*e**3+27.467*e**4-18.022*e**5+4.8218*e**6)
            else:
                scale = 2. if self.method == 'hooke' else sqrt(5.)
                alpha = -scale*log(e)/hypot(pi,log(e)) if e else scale
            prefactor = alpha*sqrt(meff*self.normal_stiffness*factor)
        return prefactor

    def _normal_response(self,overlap,reff,meff,normal_speed):
        a = sqrt(overlap*reff)
        factor = a if self.method == 'hertz' else 1.
        prefactor = self._damping_prefactor(a,meff)
        fn = factor*self.normal_stiffness*overlap-prefactor*normal_speed
        if self.limit_damping:
            fn = max(0.,fn)
        energy = self.normal_stiffness*overlap*overlap*factor*(.4 if self.method == 'hertz' else .5)
        return a,fn,energy,abs(fn),prefactor

    def _contact_extension(self,reff):
        return 0.

    def _normal_contact(self,overlap,reff,meff,normal_speed,memory,dt):
        return self._normal_response(overlap,reff,meff,normal_speed),()

    def _touches(self,overlap,reff,remembered):
        return overlap > 0.

    def _geometry(self,state,*,remembered=()):
        radii = state.radii
        special = self.special_bonds
        if special is not None:
            special._validate_ids(state.ids)
        largest = sorted(radii,reverse=True)[:2]
        cutoff = sum(largest)
        if len(largest) == 2:
            reff = largest[1]/(1.+largest[1]/largest[0])
            cutoff += self._contact_extension(reff)
        for i,j,delta,squared in neighbor_pairs(state,cutoff) if len(radii) > 1 else ():
            distance_sum = radii[i]+radii[j]
            weight = special._weights.get((state.ids[i],state.ids[j]),1.) if special else 1.
            if not weight:
                continue
            r = sqrt(squared)
            if not r:
                raise ValueError('sphere centers coincide; contact normal is undefined')
            normal = tuple(d/r for d in delta)
            overlap = distance_sum-r
            reff = min(radii[i],radii[j])/(1.+min(radii[i],radii[j])/max(radii[i],radii[j]))
            ids = tuple(sorted((state.ids[i],state.ids[j])))
            if not self._touches(overlap,reff,ids in remembered):
                continue
            low,high = sorted((state.masses[i],state.masses[j]))
            meff = low/(1.+low/high)
            relative = tuple(a-b for a,b in zip(state.velocities[i],state.velocities[j]))
            spin = tuple(radii[i]*a+radii[j]*b for a,b in zip(state.angular_velocities[i],state.angular_velocities[j]))
            relrot = tuple(a-b for a,b in zip(state.angular_velocities[i],state.angular_velocities[j]))
            yield i,j,delta,normal,overlap,reff,meff,relative,spin,relrot,(radii[i]-.5*overlap,radii[j]-.5*overlap),weight

    def _contacts(self,state,tally,dt,index):
        if state.radii is None:
            raise ValueError('modular contacts require finite-size sphere radii')
        previous = {(row[1],row[2]):row[3:] for row in state.contact_history if row[0] == index}
        forces,torques = ([[0.,0.,0.] for _ in state.ids] for _ in range(2))
        updated,energy = [],0.
        lower = [0.,0.,0.] if tally is not None else None
        for i,j,delta,n,overlap,reff,meff,relative,spin,relrot,arms,weight in self._geometry(state,remembered=previous):
            pid,qid = state.ids[i],state.ids[i] if j is None else state.ids[j]
            first,second = sorted((pid,qid))
            sign = 1. if pid == first else -1.
            saved = previous.get((first,second),(0.,)*self.contact_history_size)
            if len(saved) != self.contact_history_size:
                raise ValueError('modular contacts require their original contact memory')
            shear,roll,twist = tuple(sign*v for v in saved[:3]),saved[3:6],saved[6]
            normal_speed = sum(v*b for v,b in zip(relative,n))
            response,normal_memory = self._normal_contact(overlap,reff,meff,normal_speed,saved[7:],dt)
            a,fn,normal_energy,critical,prefactor = response
            slip = tuple(v-normal_speed*b+s for v,b,s in zip(relative,n,_cross(n,spin)))
            kt = self.tangential_stiffness*(a if self.tangential == 'mindlin' else 1.)
            tdamp = self.tangential_damping*prefactor
            tangent,shear,spring_energy = _spring(n,slip,shear,dt,kt,tdamp,self.friction*critical)
            rotation,roll_energy,twist_energy = (0.,)*3,0.,0.
            if self.rolling is not None:
                k,damping,mu = self.rolling
                velocity = tuple(reff*v for v in _cross(relrot,n))
                pseudo,roll,roll_energy = _spring(n,velocity,roll,dt,k,damping,mu*critical)
                rotation = tuple(reff*v for v in _cross(n,pseudo))
            if self.twisting is not None:
                if self.twisting == 'marshall':
                    k,damping,mu = .5*self.tangential_stiffness*a*a,.5*tdamp*a*a,(2./3)*self.friction*a
                else:
                    k,damping,mu = self.twisting
                speed = sum(v*b for v,b in zip(relrot,n))
                twist += dt*speed
                torque = -k*twist-damping*speed
                limit = mu*critical
                if abs(torque) > limit:
                    direction = int(speed > 0.)-int(speed < 0.)
                    torque = -limit*direction
                    twist = (limit*direction-damping*speed)/k if k else 0.
                rotation = tuple(v+torque*b for v,b in zip(rotation,n))
                twist_energy = .5*k*twist*twist
            addition = tuple(weight*(fn*b+t) for b,t in zip(n,tangent))
            couple = _cross(n,tangent)
            for axis in range(3):
                forces[i][axis] += addition[axis]
                torques[i][axis] += weight*(-arms[0]*couple[axis]+rotation[axis])
                if j is not None:
                    forces[j][axis] -= addition[axis]
                    torques[j][axis] += weight*(-arms[1]*couple[axis]-rotation[axis])
            energy += weight*(normal_energy+spring_energy+roll_energy+twist_energy)
            updated.append((index,first,second)+tuple(sign*v for v in shear)+tuple(roll)+(twist,)+tuple(normal_memory))
            if tally is not None and j is not None:
                _add_outer(tally,delta,addition)
                for m,(aa,bb) in enumerate(((1,0),(2,0),(2,1))):
                    lower[m] += delta[aa]*addition[bb]
        if (not isfinite(energy) or not all(isfinite(v) for rows in (forces,torques) for row in rows for v in row)
                or not all(isfinite(v) for row in updated for v in row[3:])):
            raise ValueError('modular contact energy, force, torque or memory exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)),torques=tuple(map(tuple,torques)),
                          contact_history=tuple(sorted(updated)),virial_lower=tuple(lower) if lower is not None else None)


@dataclass(frozen=True)
class GranularSDSPlane(GranularSDS):
    """One-sided plane with modular sliding/rolling/twisting resistance."""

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
        velocity = _vector(self.wall_velocity,'wall velocity')
        if velocity['xyz'.index(self.axis)] != 0.:
            raise ValueError('a fixed plane may have only tangential wall velocity')
        object.__setattr__(self,'wall_velocity',velocity)
        if self.special_bonds is not None:
            raise ValueError('plane walls use particle selection rather than special_bonds')
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('wall particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)

    def _geometry(self,state,*,remembered=()):
        axis = 'xyz'.index(self.axis)
        if state.cell is not None and any(p and vector[axis] != 0. for p,vector in zip(state.cell.periodic,state.cell.vectors)):
            raise ValueError('periodic lattice translations must be tangent to the fixed wall plane')
        selected = set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):
            raise ValueError('wall selection contains unknown particle IDs')
        normal = tuple((1. if self.side == 'lower' else -1.) if i == axis else 0. for i in range(3))
        for i,pid in enumerate(state.ids):
            if pid not in selected:
                continue
            radius = state.radii[i]
            distance = (state.positions[i][axis]-self.position)*normal[axis]
            overlap = radius-distance
            if not self._touches(overlap,radius,(pid,pid) in remembered):
                continue
            relative = tuple(v-u for v,u in zip(state.velocities[i],self.wall_velocity))
            spin = tuple(radius*v for v in state.angular_velocities[i])
            yield i,None,None,normal,overlap,radius,state.masses[i],relative,spin,state.angular_velocities[i],(radius,0.),1.
