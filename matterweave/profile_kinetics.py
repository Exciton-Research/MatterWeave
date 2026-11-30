"""Mass-weighted spatial streaming profiles and source temperature bin counts."""

from dataclasses import dataclass,replace
from math import floor,fsum,isfinite,prod
from numbers import Integral

from .core import vector
from .gyration import _mean
from .interactions import _number
from .kinetic_analysis import kinetic_analysis,_moment,_sum,_temperature
from .structure import _group,_positive_integer
from .velocity_bias import _fractional


@dataclass(frozen=True)
class ProfileKinetics:
    """Spatial bin populations, mean fields and global/per-bin thermal moments."""
    bins: tuple
    streaming_axes: tuple
    assignments: tuple
    counts: tuple
    mean_velocities: tuple
    bias_velocities: tuple
    bin_energies: tuple
    bin_degrees_of_freedom: tuple
    bin_temperatures: tuple
    kinetics: object

    @property
    def temperature(self):return self.kinetics.temperature

    @property
    def energy(self):return self.kinetics.energy

    @property
    def tensor(self):return self.kinetics.tensor

    @property
    def degrees_of_freedom(self):return self.kinetics.degrees_of_freedom

    @property
    def array(self):return tuple(zip(self.counts,self.bin_temperatures))


def profile_kinetics(state,bins,*,streaming_axes=None,ids=None,bias=None,dimension=3,
                     extra_dof=None,constraint_dof=None,boltzmann=1.,max_bins=100000,
                     max_atoms=1000000):
    """Remove selected mass-weighted bin means before measuring kinetic motion.

    Bins follow the current cell fractions, x varying fastest. Streaming
    flags remove bin means in those directions and retain other velocities.
    Source DOF counts every configured bin, including empty ones. Default
    extra_dof=dimension-number_of_streaming_components. Optional bias is
    subtracted before forming the local flow profile.
    """
    if state.cell is None:raise ValueError('spatial kinetic profiles require a cell')
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('profile dimension must be two or three')
    bins=tuple(bins)
    if len(bins)!=3:raise ValueError('profile bins require nx,ny,nz')
    bins=tuple(_positive_integer(v,'profile bin count') for v in bins);size=prod(bins);limit=_positive_integer(max_bins,'max_bins')
    if size>limit:raise ValueError('profile bin count exceeds max_bins')
    flags=tuple(k<dimension for k in range(3)) if streaming_axes is None else tuple(streaming_axes)
    if len(flags)!=3 or any(not isinstance(v,(bool,Integral)) or v not in (0,1) for v in flags):raise ValueError('profile streaming axes require three zero/one flags')
    flags=tuple(map(bool,flags))
    if dimension==2 and (bins[2]!=1 or flags[2]):raise ValueError('two-dimensional profiles exclude z bins and z streaming')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('profile group exceeds max_atoms')
    extra_dof=dimension-sum(flags) if extra_dof is None else extra_dof;_number(extra_dof,'profile extra degrees of freedom');_number(boltzmann,'Boltzmann constant',positive=True)
    if constraint_dof is None:
        constraint_dof=state.removed_dof
        if constraint_dof and len(indices)!=len(state.ids):raise ValueError('a partial profile group requires its explicit constraint degrees of freedom')
    _number(constraint_dof,'profile constraint degrees of freedom',nonnegative=True)
    prefix=((0.,)*3,)*len(state.ids)
    if bias is not None:
        rows=[]
        for row in bias:
            if len(rows)>=len(state.ids):raise ValueError('profile bias count does not match particles')
            rows.append(tuple(map(float,vector(row))))
        if len(rows)!=len(state.ids):raise ValueError('profile bias count does not match particles')
        prefix=tuple(rows)
    assignments=[-1]*len(state.ids);members=[[] for k in range(size)];velocities=[(0.,)*3 for pid in state.ids]
    for i in indices:
        fractional=_fractional(state,i,True);slots=tuple(min(count-1,floor(max(0.,min(1.,value))*count)) for value,count in zip(fractional,bins));index=slots[0]+bins[0]*(slots[1]+bins[1]*slots[2]);assignments[i]=index;members[index].append(i);velocities[i]=tuple(v-b for v,b in zip(state.velocities[i],prefix[i]))
        if any(not isfinite(v) for v in velocities[i]):raise ValueError('profile biased velocity is not representable')
    means=[];applied=[(0.,)*3 for pid in state.ids];thermal=[(0.,)*3 for pid in state.ids];energies=[];temperatures=[];bin_dof=[];streaming=sum(flags);adjustment=_sum((float(extra_dof),float(constraint_dof)))
    for group in members:
        mass=tuple(state.masses[i] for i in group);scale=max(mass,default=1.);total=fsum(m/scale for m in mass);weights=tuple((m/scale)/total for m in mass);anchor=velocities[group[0]] if group else (0.,)*3;relative=tuple(tuple(v-a if active else 0. for v,a,active in zip(velocities[i],anchor,flags)) for i in group)
        if any(not isfinite(v) for row in relative for v in row):raise ValueError('profile relative velocity is not representable')
        offset=_mean(relative,weights);mean=tuple(_sum((a,b)) if active else 0. for a,b,active in zip(anchor,offset,flags));means.append(mean)
        for i,row in zip(group,relative):
            thermal[i]=tuple(v-c if active else original if k<dimension else 0. for k,(v,c,active,original) in enumerate(zip(row,offset,flags,velocities[i])));applied[i]=tuple(_sum((v,m)) for v,m in zip(prefix[i],mean))
        diagonal=tuple(_sum(_moment(state.masses[i],thermal[i][k],thermal[i][k]) for i in group) for k in range(3));energies.append(_sum(.5*v for v in diagonal));dof=(dimension-adjustment/len(indices))*len(group)-streaming if indices else -float(streaming);bin_dof.append(dof);temperatures.append(_sum(_temperature(v,dof,boltzmann) for v in diagonal) if group and dof>0 else 0.)
    current=replace(state,velocities=tuple(thermal),removed_dof=0);kinetics=kinetic_analysis(current,ids=tuple(state.ids[i] for i in indices),dimension=dimension,extra_dof=_sum((adjustment,float(streaming*size))),constraint_dof=0.,boltzmann=boltzmann,max_atoms=max_atoms)
    return ProfileKinetics(bins,flags,tuple(assignments),tuple(map(len,members)),tuple(means),tuple(applied),tuple(energies),tuple(bin_dof),tuple(temperatures),kinetics)
