"""Momentum-preserving scalar heat addition/removal on selected snapshots."""

from dataclasses import dataclass,replace
from itertools import islice
from numbers import Integral
from math import isfinite

from .heat_flux import _contract
from .interactions import _number
from .mass_means import mass_mean
from .mass_rotation import _product,_sum
from .momentum import _sqrt_ratio
from .region_kinetics import region_particle_ids
from .structure import _group,_positive_integer


def _products(factory,quantity):
    try:return _contract(factory,())
    except ValueError as exc:raise ValueError('heat '+quantity+' is not representable') from exc


def _geometry(state,indices,dimension):
    if not indices:return (0.,)*3,(0.,)*3,(),0.
    masses=tuple(state.masses[i] for i in indices);anchor=state.velocities[max(indices,key=lambda i:(state.masses[i],-state.ids[i]))];offsets=tuple(tuple(v-a for v,a in zip(state.velocities[i],anchor)) for i in indices)
    if not all(isfinite(v) for row in offsets for v in row):anchor=(0.,)*3;offsets=tuple(state.velocities[i] for i in indices)
    center=mass_mean(offsets,masses);relative=tuple(tuple(_sum((v,-c)) if k<dimension else 0. for k,(v,c) in enumerate(zip(row,center))) for row in offsets)
    energy=_products(lambda:((.5,mass,v,v) for mass,row in zip(masses,relative) for v in row),'thermal energy')
    return anchor,center,relative,energy


@dataclass(frozen=True)
class HeatExchange:
    """Corrected State, source-style scale and measured non-COM energy change."""
    state: object
    ids: tuple
    requested_energy: float
    actual_energy: float
    factor: float
    thermal_before: float
    thermal_after: float
    center_before: tuple
    center_after: tuple
    momentum_change: tuple
    dimension: int


def heat_exchange(state,energy,*,ids=None,region=None,step=None,wrapped=True,
                   dimension=3,max_atoms=1000000):
    """Add a signed scalar amount of non-COM translational kinetic energy.

    Selected relative velocities scale by sqrt((K+energy)/K). Complete
    cooling is allowed. Zero heat is inactive, including empty or zero-K
    groups; nonzero heat requires existing thermal motion. Current region
    membership uses the established region-particle selection convention.
    This snapshot operation installs no integration schedule or thermostat.
    """
    _number(energy,'heat energy');energy=float(energy);limit=_positive_integer(max_atoms,'max_atoms')
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('heat dimension must be two or three')
    if type(wrapped) is not bool:raise ValueError('heat wrapped flag must be boolean')
    if step is not None and (isinstance(step,bool) or not isinstance(step,Integral) or step<0):raise ValueError('heat selection step must be a nonnegative integer')
    if ids is not None:
        try:ids=tuple(islice(iter(ids),limit+1))
        except TypeError as exc:raise ValueError('heat selection requires particle IDs') from exc
    selected=_group(state,ids)
    if len(selected)>limit:raise ValueError('heat selected group exceeds max_atoms')
    if region is not None:selected=frozenset(region_particle_ids(state,region,ids=selected,step=step,wrapped=wrapped,max_atoms=limit))
    indices=tuple(sorted((i for i,pid in enumerate(state.ids) if pid in selected),key=lambda i:state.ids[i]));chosen=tuple(pid for pid in state.ids if pid in selected);anchor,offset,relative,before=_geometry(state,indices,dimension);center=tuple(_sum((a,b)) for a,b in zip(anchor,offset))
    if not energy:return HeatExchange(state,chosen,0.,0.,1.,before,before,center,center,(0.,)*3,int(dimension))
    if not indices or not before:raise ValueError('nonzero heat requires a nonempty group with nonzero thermal motion')
    try:target=_sum((before,energy))
    except ValueError as exc:raise ValueError('target heat energy is not representable') from exc
    if target<0.:raise ValueError('heat removal would make thermal kinetic energy negative')
    factor=_sqrt_ratio(target,before) if target else 0.
    if factor==1.:return HeatExchange(state,chosen,energy,0.,1.,before,before,center,center,(0.,)*3,int(dimension))
    velocities=list(state.velocities)
    for i,row in zip(indices,relative):
        def component(k):return _products(lambda:iter(((anchor[k],),(offset[k],),(factor,row[k]))),'velocity') if k<dimension else state.velocities[i][k]
        velocities[i]=tuple(component(k) for k in range(3))
    current=replace(state,velocities=tuple(velocities));after_anchor,after_offset,after_relative,after=_geometry(current,indices,dimension);after_center=tuple(_sum((a,b)) for a,b in zip(after_anchor,after_offset));change=[]
    for k in range(3):
        def terms():
            for i in indices:
                yield (state.masses[i],current.velocities[i][k])
                yield (-state.masses[i],state.velocities[i][k])
        change.append(_products(terms,'momentum change'))
    return HeatExchange(current,chosen,energy,_sum((after,-before)),factor,before,after,center,after_center,tuple(change),int(dimension))


def apply_heat(state,energy,**options):
    """Return only the corrected State; heat_exchange retains diagnostics."""
    return heat_exchange(state,energy,**options).state


def heat_rate_exchange(state,rate,dt,*,every=1,**options):
    """Convert scalar energy/time to one event's rate*every*dt heat.

    All factors are combined dimensionally; this does not advance State
    time or decide whether an event is due. Source constant/equal flux is
    represented by the evaluated scalar rate, without atom-style fields.
    """
    _number(rate,'heat rate');_number(dt,'heat timestep',positive=True);every=_positive_integer(every,'heat interval')
    try:energy=_product(float(rate),float(every),float(dt))
    except (ValueError,OverflowError) as exc:raise ValueError('event heat is not representable') from exc
    return heat_exchange(state,energy,**options)
