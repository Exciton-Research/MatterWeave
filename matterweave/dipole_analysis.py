"""Origin-independent group dipoles with explicit permanent and TIP4P moments."""

from dataclasses import dataclass
from math import frexp,fsum,hypot,isfinite,ldexp

from .charge_sites import TIP4PCharges
from .force_moments import _rows
from .dipoles import _moments,_space_dipoles
from .mass_means import mass_mean
from .structure import _group,_positive_integer


def _product(*values):
    mantissa=1.;exponent=0
    for value in values:
        part,power=frexp(value);mantissa*=part;exponent+=power;mantissa,power=frexp(mantissa);exponent+=power
    try:result=ldexp(mantissa,exponent)
    except OverflowError as exc:raise ValueError('dipole contribution is not representable') from exc
    if not isfinite(result):raise ValueError('dipole contribution is not finite')
    return result


def _sum(values):
    try:result=fsum(values)
    except OverflowError as exc:raise ValueError('dipole sum is not representable') from exc
    if not isfinite(result):raise ValueError('dipole sum is not finite')
    return result


@dataclass(frozen=True)
class DipoleMoment:
    """Selected IDs, atomic correction center, net charge and lab-frame moment."""
    ids: tuple
    center: tuple
    charge: float
    vector: tuple
    magnitude: float


def _prepare(state,dipoles,body_dipoles,charge_sites):
    if dipoles is not None and body_dipoles is not None:raise ValueError('choose laboratory or body dipoles')
    moments=((0.,)*3,)*len(state.ids)
    if dipoles is not None:
        moments=_rows(dipoles,len(state.ids),'laboratory dipole')
    if body_dipoles is not None:moments=_space_dipoles(state,_moments(body_dipoles))
    shifts={}
    if charge_sites is not None:
        if not isinstance(charge_sites,TIP4PCharges):raise ValueError('dipole charge sites require TIP4PCharges')
        for oxygen,first,second in charge_sites._rows(state):
            a=state.displacement(first,oxygen);b=state.displacement(second,oxygen)
            shifts[oxygen]=tuple(_sum((_product(charge_sites.alpha,.5,v),_product(charge_sites.alpha,.5,w))) for v,w in zip(a,b))
    return moments,shifts


def _moment(state,indices,center,moments,shifts):
    if not indices:return DipoleMoment((),(0.,)*3,0.,(0.,)*3,0.)
    anchor_index=max(indices,key=lambda i:(state.masses[i] if center=='mass' else 1.,-state.ids[i]));anchor=state.positions[anchor_index];offsets=tuple(tuple(x-a for x,a in zip(state.positions[i],anchor)) for i in indices)
    if not all(isfinite(v) for row in offsets for v in row):anchor=(0.,)*3;offsets=tuple(state.positions[i] for i in indices)
    masses=tuple(state.masses[i] if center=='mass' else 1. for i in indices);offset=mass_mean(offsets,masses);origin=tuple(_sum((a,b)) for a,b in zip(anchor,offset));charge=_sum(state.charges[i] for i in indices)
    def relative(charge,value,center):
        delta=value-center
        return (_product(charge,delta),) if isfinite(delta) else (_product(charge,value),-_product(charge,center))
    result=tuple(_sum(value for index,row in zip(indices,offsets) for value in (*relative(state.charges[index],row[k],offset[k]),_product(state.charges[index],shifts.get(index,(0.,)*3)[k]),moments[index][k])) for k in range(3));magnitude=hypot(*result)
    if not isfinite(magnitude):raise ValueError('dipole magnitude is not representable')
    return DipoleMoment(tuple(state.ids[i] for i in indices),origin,charge,result,magnitude)


def dipole_moment(state,*,ids=None,center='mass',dipoles=None,body_dipoles=None,
                  charge_sites=None,max_atoms=1000000):
    """Sum q*(charge_position-atomic_center) and permanent laboratory moments.

    dipoles supplies laboratory vectors in particle order; body_dipoles
    supplies type,mux,muy,muz rows transformed by State quaternions. A
    TIP4PCharges model optionally moves oxygen charges to implicit sites.
    The charged-group correction always uses the original atomic center.
    """
    if center not in ('mass','geometry'):raise ValueError('dipole center must be mass or geometry')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('dipole group exceeds max_atoms')
    moments,shifts=_prepare(state,dipoles,body_dipoles,charge_sites)
    return _moment(state,indices,center,moments,shifts)
