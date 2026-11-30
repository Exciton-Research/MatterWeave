"""Seeded source velocity creation with explicit serial stream conventions."""

from dataclasses import dataclass,replace
from math import floor,fsum,isfinite,log,sqrt
from numbers import Integral
import struct

from .interactions import _number
from .kinetic_analysis import kinetic_analysis
from .momentum import momentum_correction
from .structure import _group,_positive_integer
from .temperature_scaling import temperature_rescaling


_MODULUS=2147483647


def _seed(value,geometry=False):
    maximum=_MODULUS if geometry else _MODULUS-1
    if isinstance(value,bool) or not isinstance(value,Integral) or not 0<value<=maximum:raise ValueError('velocity seed must be an integer from one through '+str(maximum))
    return int(value)


class _ParkMiller:
    def __init__(self,seed,budget):self.seed=seed;self.spare=None;self.budget=budget

    def uniform(self):
        if not self.budget[0]:raise ValueError('velocity random draws exceed max_draws')
        self.budget[0]-=1;self.seed=(16807*self.seed)%_MODULUS
        return (1./_MODULUS)*self.seed

    def gaussian(self):
        if self.spare is not None:value=self.spare;self.spare=None;return value
        while True:
            first=2.*self.uniform()-1.;second=2.*self.uniform()-1.;radius=first*first+second*second
            if radius and radius<1.:break
        factor=sqrt(-2.*log(radius)/radius);self.spare=first*factor
        return second*factor


def _geometry_seed(seed,position):
    """Source signed-byte Jenkins hash, native byte order, actual 27-bit mask."""
    data=struct.pack('=i3d',seed,*position);hashed=0
    for byte in data:
        signed=byte if byte<128 else byte-256;hashed=(hashed+signed)&0xffffffff;hashed=(hashed+(hashed<<10))&0xffffffff;hashed^=hashed>>6
    hashed=(hashed+(hashed<<3))&0xffffffff;hashed^=hashed>>11;hashed=(hashed+(hashed<<15))&0xffffffff
    return (hashed&0x7ffffff) or 1


def _position(state,index,wrapped):
    position=state.positions[index]
    if not wrapped or state.cell is None:return position
    fractional=state.cell.fractional(position)
    if not all(map(isfinite,fractional)):raise ValueError('velocity seed coordinates are not representable')
    if all(not periodic or 0<=value<1 for value,periodic in zip(fractional,state.cell.periodic)):return position
    fractional=tuple(value-floor(value) if periodic else value for value,periodic in zip(fractional,state.cell.periodic));position=state.cell.cartesian(fractional)
    if not all(map(isfinite,position)):raise ValueError('wrapped velocity seed coordinates are not finite')
    return position


@dataclass(frozen=True)
class VelocityInitialization:
    """Initialized state, raw selected samples and final normalization record."""
    state: object
    ids: tuple
    seed: int
    distribution: str
    loop: str
    raw_velocities: tuple
    uniform_draws: int
    removed_center_velocity: tuple
    removed_angular_velocity: tuple
    rescale_factor: float
    generated_kinetics: object
    final_kinetics: object


def velocity_initialization(state,temperature,seed,*,ids=None,distribution='uniform',loop='all',
                            remove_linear=True,remove_angular=False,add=False,dimension=3,
                            extra_dof=None,constraint_dof=None,boltzmann=1.,wrapped=True,
                            eigen_tolerance=1e-12,max_atoms=1000000,max_draws=10000000):
    """Create mass-scaled random velocities, remove momentum and normalize T.

    all consumes three draws for every owner in sorted-ID order, including
    unselected owners. local uses selected storage order after 100 warmup
    draws. geom hashes each selected primary coordinate and warms up five
    draws. Both distributions consume z draws even in two dimensions.
    Only selected translational velocities change; spin is preserved.
    """
    _number(temperature,'initial temperature',nonnegative=True);seed=_seed(seed,loop=='geom');limit=_positive_integer(max_atoms,'max_atoms');draw_limit=_positive_integer(max_draws,'max_draws')
    if len(state.ids)>limit:raise ValueError('velocity initialization population exceeds max_atoms')
    if distribution not in ('uniform','gaussian'):raise ValueError('velocity distribution must be uniform or gaussian')
    if loop not in ('all','local','geom'):raise ValueError('velocity loop must be all, local or geom')
    if any(type(value) is not bool for value in (remove_linear,remove_angular,add,wrapped)):raise ValueError('velocity initialization flags must be booleans')
    selected=_group(state,ids);chosen=tuple(pid for pid in state.ids if pid in selected);options=dict(ids=chosen,dimension=dimension,extra_dof=extra_dof,constraint_dof=constraint_dof,boltzmann=boltzmann,max_atoms=max_atoms);initial=kinetic_analysis(replace(state,velocities=((0.,)*3,)*len(state.ids)),**options)
    _number(eigen_tolerance,'velocity angular eigenvalue tolerance',nonnegative=True)
    if eigen_tolerance>=1:raise ValueError('velocity angular eigenvalue tolerance must be smaller than one')
    if dimension==2 and remove_angular and len({state.positions[i][2] for i,pid in enumerate(state.ids) if pid in selected})>1:raise ValueError('two-dimensional angular initialization requires a planar selected group')
    raw=[(0.,)*3 for pid in state.ids];velocities=list(state.velocities);budget=[draw_limit];rng=_ParkMiller(seed,budget)
    if not chosen:return VelocityInitialization(state,(),seed,distribution,loop,tuple(raw),0,(0.,)*3,(0.,)*3,1.,initial,initial)
    if loop=='local':
        for k in range(100):rng.uniform()
    order=sorted(range(len(state.ids)),key=state.ids.__getitem__) if loop=='all' else range(len(state.ids))
    for i in order:
        active=state.ids[i] in selected
        if not active and loop!='all':continue
        if loop=='geom':
            rng=_ParkMiller(_geometry_seed(seed,_position(state,i,wrapped)),budget)
            for k in range(5):rng.uniform()
        values=tuple(rng.uniform()-.5 for k in range(3)) if distribution=='uniform' else tuple(rng.gaussian() for k in range(3))
        if active:
            factor=1./sqrt(state.masses[i]);row=tuple(value*factor if k<dimension else 0. for k,value in enumerate(values));raw[i]=row;velocities[i]=row
    candidate=replace(state,velocities=tuple(velocities));correction=momentum_correction(candidate,ids=chosen,linear=(1,1,1) if remove_linear else (0,0,0),angular=remove_angular,eigen_tolerance=eigen_tolerance,max_atoms=max_atoms);scaled=temperature_rescaling(correction.state,temperature,**options);current=scaled.state
    if add:
        velocities=list(current.velocities)
        for i,pid in enumerate(state.ids):
            if pid in selected:
                try:velocities[i]=tuple(fsum((a,b)) for a,b in zip(velocities[i],state.velocities[i]))
                except OverflowError as exc:raise ValueError('added initialization velocity is not representable') from exc
        current=replace(current,velocities=tuple(velocities))
    final=kinetic_analysis(current,**options)
    return VelocityInitialization(current,chosen,seed,distribution,loop,tuple(raw),draw_limit-budget[0],correction.removed_center_velocity,correction.removed_angular_velocity,scaled.factor,scaled.after,final)


def initialize_velocities(state,temperature,seed,**options):
    """Return the initialized State; velocity_initialization retains diagnostics."""
    return velocity_initialization(state,temperature,seed,**options).state
