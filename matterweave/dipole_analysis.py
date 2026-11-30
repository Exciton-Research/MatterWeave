"""Origin-independent group dipoles with explicit permanent and TIP4P moments."""

from dataclasses import dataclass
from math import frexp,fsum,hypot,isfinite,ldexp

from .charge_sites import TIP4PCharges
from .core import vector
from .dipoles import _moments,_space_dipoles
from .gyration import _mean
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
    if dipoles is not None and body_dipoles is not None:raise ValueError('choose laboratory or body dipoles')
    moments=((0.,)*3,)*len(state.ids)
    if dipoles is not None:
        moments=tuple(tuple(map(float,vector(row))) for row in dipoles)
        if len(moments)!=len(state.ids):raise ValueError('dipole analysis requires one laboratory moment per particle')
    if body_dipoles is not None:moments=_space_dipoles(state,_moments(body_dipoles))
    shifts={}
    if charge_sites is not None:
        if not isinstance(charge_sites,TIP4PCharges):raise ValueError('dipole charge sites require TIP4PCharges')
        for oxygen,first,second in charge_sites._rows(state):
            a=state.displacement(first,oxygen);b=state.displacement(second,oxygen)
            shifts[oxygen]=tuple(_sum((_product(charge_sites.alpha,.5,v),_product(charge_sites.alpha,.5,w))) for v,w in zip(a,b))
    if not indices:return DipoleMoment((),(0.,)*3,0.,(0.,)*3,0.)
    anchor=state.positions[indices[0]];offsets=tuple(tuple(x-a for x,a in zip(state.positions[i],anchor)) for i in indices)
    if not all(isfinite(v) for row in offsets for v in row):raise ValueError('dipole relative positions are not representable')
    masses=tuple(state.masses[i] if center=='mass' else 1. for i in indices);scale=max(masses);total=fsum(m/scale for m in masses);weights=tuple((m/scale)/total for m in masses);offset=_mean(offsets,weights);origin=tuple(_sum((a,b)) for a,b in zip(anchor,offset));charge=_sum(state.charges[i] for i in indices)
    result=tuple(_sum(value for index,row in zip(indices,offsets) for value in (_product(state.charges[index],row[k]-offset[k]),_product(state.charges[index],shifts.get(index,(0.,)*3)[k]),moments[index][k])) for k in range(3));magnitude=hypot(*result)
    if not isfinite(magnitude):raise ValueError('dipole magnitude is not representable')
    return DipoleMoment(tuple(state.ids[i] for i in indices),origin,charge,result,magnitude)
