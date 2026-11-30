"""Selected translational temperature and kinetic tensor with velocity biases."""

from dataclasses import dataclass
from math import frexp,fsum,isfinite,ldexp
from numbers import Integral

from .core import vector
from .gyration import _mean
from .interactions import _number
from .structure import _group,_positive_integer


def _sum(values):
    try:result=fsum(values)
    except OverflowError as exc:raise ValueError('kinetic moment is not representable') from exc
    if not isfinite(result):raise ValueError('kinetic moment is not finite')
    return result


def _moment(mass,first,second):
    m,p=frexp(mass);a,q=frexp(first);b,r=frexp(second)
    try:result=ldexp(m*a*b,p+q+r)
    except OverflowError as exc:raise ValueError('kinetic moment is not representable') from exc
    if not isfinite(result):raise ValueError('kinetic moment is not finite')
    return result


def _temperature(value,dof,boltzmann):
    first,p=frexp(value);second,q=frexp(dof);third,r=frexp(boltzmann)
    try:result=ldexp((first/second)/third,p-q-r)
    except OverflowError as exc:raise ValueError('kinetic temperature is not representable') from exc
    if not isfinite(result):raise ValueError('kinetic temperature is not finite')
    return result


@dataclass(frozen=True)
class KineticAnalysis:
    """Selected IDs, thermal velocities, degrees of freedom and kinetic moments."""
    ids: tuple
    axes: tuple
    center_velocity: tuple
    thermal_velocities: tuple
    degrees_of_freedom: float
    energy: float
    temperature: float
    tensor: tuple


def kinetic_analysis(state,*,ids=None,axes=None,remove_com=False,bias=None,
                     dimension=3,extra_dof=None,constraint_dof=None,boltzmann=1.,
                     max_atoms=1000000):
    """Source temp/partial/com conventions for a current group snapshot.

    Tensor order is xx,yy,zz,xy,xz,yz and excludes the energy's 1/2.
    Default extra_dof=dimension follows source compute temp. Constraints
    and extra removals are distributed across the selected dimensions.
    Explicit per-particle bias velocities are removed before optional COM.
    This observation does not change an integrator or thermostat.
    """
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('kinetic dimension must be two or three')
    if type(remove_com) is not bool:raise ValueError('remove_com must be a boolean')
    axes=tuple(k<dimension for k in range(3)) if axes is None else tuple(axes)
    if len(axes)!=3 or any(not isinstance(v,(bool,Integral)) or v not in (0,1) for v in axes):raise ValueError('kinetic axes require three zero/one flags')
    axes=tuple(map(bool,axes))
    if dimension==2 and axes[2]:raise ValueError('two-dimensional kinetic analysis excludes z velocity')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('kinetic group exceeds max_atoms')
    extra_dof=dimension if extra_dof is None else extra_dof;_number(extra_dof,'kinetic extra degrees of freedom');_number(boltzmann,'Boltzmann constant',positive=True)
    if constraint_dof is None:
        constraint_dof=state.removed_dof
        if constraint_dof and len(indices)!=len(state.ids):raise ValueError('a partial kinetic group requires its explicit constraint degrees of freedom')
    _number(constraint_dof,'kinetic constraint degrees of freedom',nonnegative=True)
    offsets=((0.,)*3,)*len(state.ids)
    if bias is not None:
        rows=[]
        for row in bias:
            if len(rows)>=len(state.ids):raise ValueError('kinetic bias count does not match particles')
            rows.append(tuple(map(float,vector(row))))
        if len(rows)!=len(state.ids):raise ValueError('kinetic bias count does not match particles')
        offsets=tuple(rows)
    velocities=tuple(tuple(v-b for v,b in zip(state.velocities[i],offsets[i])) for i in indices)
    if any(not isfinite(v) for row in velocities for v in row):raise ValueError('kinetic biased velocity is not representable')
    center=(0.,)*3;thermal=velocities
    if remove_com and indices:
        masses=tuple(state.masses[i] for i in indices);scale=max(masses);total=fsum(m/scale for m in masses);weights=tuple((m/scale)/total for m in masses);anchor=velocities[0];relative=tuple(tuple(v-a for v,a in zip(row,anchor)) for row in velocities)
        if any(not isfinite(v) for row in relative for v in row):raise ValueError('kinetic relative velocity is not representable')
        mean=_mean(relative,weights);center=tuple(_sum((a,b)) for a,b in zip(anchor,mean));thermal=tuple(tuple(v-m for v,m in zip(row,mean)) for row in relative)
    rows=[(0.,)*3 for pid in state.ids]
    for i,row in zip(indices,thermal):rows[i]=tuple(v if active else 0. for v,active in zip(row,axes))
    tensor=tuple(_sum(_moment(state.masses[i],rows[i][a],rows[i][b]) for i in indices) for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)));energy=_sum(.5*v for v in tensor[:3]);active=sum(axes);dof=active*len(indices)-(active/dimension)*(float(extra_dof)+float(constraint_dof)) if indices else 0.
    if not isfinite(dof) or dof<0:raise ValueError('kinetic degrees of freedom must be nonnegative')
    # Divide each diagonal separately so twice the total energy need not fit.
    temperature=_sum(_temperature(value,dof,boltzmann) for value in tensor[:3]) if dof else 0.
    return KineticAnalysis(tuple(state.ids[i] for i in indices),axes,center,tuple(rows),dof,energy,temperature,tensor)
