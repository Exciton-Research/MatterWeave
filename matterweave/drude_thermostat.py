"""Separate Langevin baths and kinetic measurements for explicit Drude pairs."""

from dataclasses import dataclass
from math import fsum,isfinite,sqrt
from numbers import Integral
from random import Random
from typing import NamedTuple

from .interactions import _number
from .special_bonds import _drude_pairs
from .thermostat import Langevin


class DrudeKinetics(NamedTuple):
    com_temperature: float
    internal_temperature: float
    com_dof: int
    internal_dof: int
    com_kinetic: float
    internal_kinetic: float


def _geometry(ids,masses,pairs,particles):
    index = {pid:i for i,pid in enumerate(ids)}
    if any(pid not in index for pair in pairs for pid in pair):
        raise ValueError('Drude bath pair contains an unknown particle ID')
    if particles is not None:
        particles = tuple(particles)
        if any(isinstance(v,bool) or not isinstance(v,Integral) for v in particles) or len(set(particles)) != len(particles):
            raise ValueError('Drude selection requires distinct integer particle IDs')
    selected = set(ids if particles is None else particles)
    if not selected.issubset(index):
        raise ValueError('Drude bath selection contains an unknown particle ID')
    partners = dict(pairs)
    drudes = {d for _,d in pairs}
    result = []
    for pid in ids:
        if pid not in selected or pid in drudes:
            continue
        i = index[pid]
        j = index[partners[pid]] if pid in partners else None
        m = float(masses[i])
        n = float(masses[j]) if j is not None else 0.
        total = m+n
        if not isfinite(total) or total <= 0.:
            raise ValueError('Drude total mass exceeds the finite range')
        fraction = m/total
        reduced = m*(n/total)
        result.append((i,j,total,reduced,fraction,n/total))
    return result


def drude_kinetics(state,pairs,*,particles=None,extra_com_dof=0):
    """Return COM/internal temperatures, DOF and kinetic energies.

    Select cores/nonpolar IDs; a selected core includes its Drude partner.
    No center-of-mass or constraint DOF are removed unless requested.
    Rotational kinetic energy is excluded.
    """
    pairs = _drude_pairs(pairs)
    ids = state.ids if hasattr(state,'ids') else tuple(range(len(state.positions)))
    masses = state.masses if hasattr(state,'masses') else state.settings.masses
    if getattr(masses,'ndim',None) == 0:
        masses = (float(masses),)*len(ids)
    elif len(masses) == 1:
        masses = (masses[0],)*len(ids)
    rows = _geometry(ids,masses,pairs,particles)
    com,internal = [],[]
    for i,j,total,reduced,first,second in rows:
        vi = state.velocities[i]
        vj = state.velocities[j] if j is not None else (0.,)*3
        com.append(.5*total*fsum((first*a+second*b)**2 for a,b in zip(vi,vj)))
        if j is not None:
            internal.append(.5*reduced*fsum((b-a)**2 for a,b in zip(vi,vj)))
    com_dof,internal_dof = 3*len(com),3*len(internal)
    if type(extra_com_dof) is not int or not 0 <= extra_com_dof <= com_dof:
        raise ValueError('removed COM degrees of freedom must be within the available count')
    com_dof -= extra_com_dof
    kc,ki = fsum(com),fsum(internal)
    if not isfinite(kc) or not isfinite(ki):
        raise ValueError('Drude kinetic energy exceeds the finite range')
    return DrudeKinetics(2*kc/com_dof if com_dof else 0.,2*ki/internal_dof if internal_dof else 0.,
        com_dof,internal_dof,kc,ki)


@dataclass(frozen=True)
class DrudeLangevin(Langevin):
    """Gaussian hot-COM/cold-internal force thermostat for explicit pairs.

    temperature,damp,seed specify the COM bath; the drude_* fields specify
    the internal bath. particles selects cores/nonpolar centers. zero
    removes the complete mean COM bath force, matching source DRUDE.
    """

    pairs: tuple = ()
    drude_temperature: float = .001
    drude_damp: float = .02
    drude_seed: int = 2
    final_drude_temperature: object = None

    def __post_init__(self):
        super().__post_init__()
        if self.angmom is not None or self.omega:
            raise ValueError('Drude Langevin controls translation and internal motion only')
        _number(self.drude_temperature,'Drude temperature',nonnegative=True)
        _number(self.drude_damp,'Drude damping time',positive=True)
        if type(self.drude_seed) is not int or self.drude_seed <= 0:
            raise ValueError('Drude bath requires a positive integer internal seed')
        if self.final_drude_temperature is not None:
            _number(self.final_drude_temperature,'final Drude temperature',nonnegative=True)
            if self.ramp_steps is None:
                raise ValueError('a Drude temperature ramp requires the COM ramp interval')
            object.__setattr__(self,'final_drude_temperature',float(self.final_drude_temperature))
        object.__setattr__(self,'pairs',_drude_pairs(self.pairs))
        object.__setattr__(self,'drude_temperature',float(self.drude_temperature))
        object.__setattr__(self,'drude_damp',float(self.drude_damp))

    def internal_target(self,step):
        if self.final_drude_temperature is None:
            return self.drude_temperature
        fraction = min(1.,step/self.ramp_steps)
        return self.drude_temperature+fraction*(self.final_drude_temperature-self.drude_temperature)

    def _rows(self,ids):
        available = set(ids)
        if any(v not in available for row in self.pairs for v in row):
            raise ValueError('Drude bath pair contains an unknown particle ID')
        return super()._rows(ids)

    def kinetics(self,state,*,extra_com_dof=0):
        return drude_kinetics(state,self.pairs,particles=self.particles,extra_com_dof=extra_com_dof)

    def _forces(self,state,conservative,dt,rows):
        selected = tuple(state.ids[i] for i in rows)
        groups = _geometry(state.ids,state.masses,self.pairs,selected)
        com_rng = Random(f'matterweave-drude-com/{self.seed}/{state.step}')
        internal_rng = Random(f'matterweave-drude-internal/{self.drude_seed}/{state.step}')
        com_scale = sqrt(2.)*sqrt(self.target(state.step))/sqrt(self.damp)/sqrt(dt)
        internal_scale = sqrt(2.)*sqrt(self.internal_target(state.step))/sqrt(self.drude_damp)/sqrt(dt)
        com_forces,internal_forces = [],[]
        for i,j,total,reduced,first,second in groups:
            vi = state.velocities[i]
            vj = state.velocities[j] if j is not None else (0.,)*3
            com_velocity = tuple(first*float(a)+second*float(b) for a,b in zip(vi,vj))
            com_forces.append(tuple(-total/self.damp*v+(sqrt(total)*com_scale*com_rng.gauss(0.,1.) if com_scale else 0.)
                for v in com_velocity))
            internal_forces.append(tuple(-reduced/self.drude_damp*(float(b)-float(a))+
                (sqrt(reduced)*internal_scale*internal_rng.gauss(0.,1.) if internal_scale and j is not None else 0.)
                for a,b in zip(vi,vj)))
        mean = (tuple(fsum(row[a] for row in com_forces)/len(groups) for a in range(3))
                if self.zero and groups else (0.,)*3)
        forces = [tuple(map(float,row)) for row in conservative]
        for (i,j,_,_,first,second),com,internal in zip(groups,com_forces,internal_forces):
            forces[i] = tuple(f+first*(a-m)-b for f,a,m,b in zip(forces[i],com,mean,internal))
            if j is not None:
                forces[j] = tuple(f+second*(a-m)+b for f,a,m,b in zip(forces[j],com,mean,internal))
        if not all(isfinite(v) for row in forces for v in row):
            raise ValueError('Drude Langevin force exceeds the finite range')
        return tuple(forces)
