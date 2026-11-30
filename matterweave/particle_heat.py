"""Source atom-style HEX fields with explicit measured heat diagnostics."""

from dataclasses import dataclass,replace

from .heat_exchange import heat_exchange,_geometry,_products
from .heat_flux import _field,_contract
from .interactions import _number
from .mass_means import mass_mean
from .mass_rotation import _product,_sum
from .momentum import _sqrt_ratio
from .structure import _positive_integer
from .thermal_swap import _measured


@dataclass(frozen=True)
class ParticleHeatExchange:
    """Per-owner scales and momentum-preserving atom-style HEX update."""
    state: object
    ids: tuple
    requested_energies: tuple
    requested_energy: float
    factors: tuple
    mean_factor: float
    actual_energy: float
    thermal_before: float
    thermal_after: float
    center_before: tuple
    center_after: tuple
    momentum_change: tuple
    dimension: int


def particle_heat_exchange(state,energies,**selection):
    """Apply source atom-style scales sqrt((K+q_i)/K), using group K.

    Full-State-order finite energies are evaluated per owner. The common
    mass-mean velocity increment is removed to retain group momentum.
    This source rule generally does not add sum(q_i) thermal energy and
    varying scales are not invariant under a common velocity boost.
    """
    fields=_field(energies,len(state.ids),'particle heat energy')
    if fields is None:raise ValueError('particle heat requires one energy per State particle')
    base=heat_exchange(state,0.,**selection);selected=frozenset(base.ids);indices=tuple(sorted((i for i,pid in enumerate(state.ids) if pid in selected),key=lambda i:state.ids[i]));requested=tuple(fields[i] for i,pid in enumerate(state.ids) if pid in selected);total=_products(lambda:((fields[i],) for i in indices),'requested particle energy');before=base.thermal_before
    if not any(requested):return ParticleHeatExchange(state,base.ids,requested,total,(1.,)*len(requested),1.,0.,before,before,base.center_before,base.center_before,(0.,)*3,base.dimension)
    if not before:raise ValueError('nonzero particle heat requires nonzero selected thermal motion')
    factors={}
    for i in indices:
        target=_sum((before,fields[i]))
        if target<0.:raise ValueError('particle heat removal would make a scale energy negative')
        factors[i]=_sqrt_ratio(target,before) if target else 0.
    ordered=tuple(factors[i] for i,pid in enumerate(state.ids) if pid in selected);mean=_contract(lambda:((factors[i],) for i in indices),(float(len(indices)),))
    if all(factors[i]==1. for i in indices):return ParticleHeatExchange(state,base.ids,requested,total,ordered,mean,0.,before,before,base.center_before,base.center_before,(0.,)*3,base.dimension)
    if all(fields[i]==fields[indices[0]] for i in indices):
        result=heat_exchange(state,fields[indices[0]],ids=base.ids,dimension=base.dimension,max_atoms=selection.get('max_atoms',1000000))
        return ParticleHeatExchange(result.state,base.ids,requested,total,ordered,mean,result.actual_energy,before,result.thermal_after,result.center_before,result.center_after,result.momentum_change,base.dimension)
    increments=tuple(tuple(_products(lambda:iter(((factors[i]-1.,v),)),'particle velocity increment') if k<base.dimension else 0. for k,v in enumerate(state.velocities[i])) for i in indices);bias=mass_mean(increments,tuple(state.masses[i] for i in indices));velocities=list(state.velocities)
    for i,increment in zip(indices,increments):velocities[i]=tuple(_sum((v,delta,-b)) if k<base.dimension else v for k,(v,delta,b) in enumerate(zip(state.velocities[i],increment,bias)))
    current=replace(state,velocities=tuple(velocities));anchor,offset,relative,after=_geometry(current,indices,base.dimension);center=tuple(_sum((a,b)) for a,b in zip(anchor,offset));momentum=[]
    for k in range(3):
        def terms():
            for i in indices:
                yield (state.masses[i],current.velocities[i][k])
                yield (-state.masses[i],state.velocities[i][k])
        momentum.append(_measured(terms,'particle heat momentum change'))
    return ParticleHeatExchange(current,base.ids,requested,total,ordered,mean,_sum((after,-before)),before,after,base.center_before,center,tuple(momentum),base.dimension)


def particle_heat_rate_exchange(state,rates,dt,*,every=1,**selection):
    """Convert full-State-order energy/time fields to one explicit event."""
    _number(dt,'particle heat timestep',positive=True);every=_positive_integer(every,'particle heat interval');rates=_field(rates,len(state.ids),'particle heat rate')
    if rates is None:raise ValueError('particle heat requires one rate per State particle')
    try:energies=tuple(_product(rate,float(every),float(dt)) for rate in rates)
    except (ValueError,OverflowError) as exc:raise ValueError('particle heat event energy is not representable') from exc
    return particle_heat_exchange(state,energies,**selection)
