"""Pair-center thermal observations and bias-preserving core/shell rescaling."""

from dataclasses import dataclass,replace
from itertools import islice
from numbers import Integral

from .interactions import _number
from .kinetic_analysis import kinetic_analysis
from .mass_means import mass_mean,_ratio
from .mass_rotation import _product,_sum
from .momentum import _sqrt_ratio
from .structure import _group,_positive_integer
from .temperature_scaling import TemperatureRescaling


def _pairs(state,pairs,limit):
    try:rows=tuple(islice(iter(pairs),limit+1))
    except TypeError as exc:raise ValueError('core/shell pairs require two particle IDs per row') from exc
    if len(rows)>limit:raise ValueError('core/shell pair count exceeds max_pairs')
    used=set();normalized=[];known=set(state.ids)
    for row in rows:
        try:row=tuple(islice(iter(row),3))
        except TypeError as exc:raise ValueError('core/shell pairs require two particle IDs per row') from exc
        if len(row)!=2 or any(isinstance(v,bool) or not isinstance(v,Integral) for v in row) or row[0]==row[1] or set(row)-known or used.intersection(row):raise ValueError('core/shell pairs require distinct known IDs used in only one pair')
        row=tuple(map(int,row));used.update(row);normalized.append(row)
    return tuple(normalized)


@dataclass(frozen=True)
class CoreShellKinetics:
    """Pair-center thermal analysis, internal energy and laboratory tensor.

    tensor follows the manual's pair-center definition. source_tensor is
    the raw laboratory tensor returned by the current source temp/cs.
    All velocity arrays use full State storage order and zero outside IDs.
    """
    thermal: object
    pairs: tuple
    bias_velocities: tuple
    internal_energy: float
    laboratory_tensor: tuple

    @property
    def ids(self):return self.thermal.ids
    @property
    def axes(self):return self.thermal.axes
    @property
    def thermal_velocities(self):return self.thermal.thermal_velocities
    @property
    def degrees_of_freedom(self):return self.thermal.degrees_of_freedom
    @property
    def energy(self):return self.thermal.energy
    @property
    def temperature(self):return self.thermal.temperature
    @property
    def tensor(self):return self.thermal.tensor
    @property
    def source_tensor(self):return self.laboratory_tensor


def core_shell_kinetics(state,pairs,*,ids=None,dimension=3,extra_dof=None,
                        constraint_dof=None,boltzmann=1.,max_atoms=1000000,max_pairs=1000000):
    """Measure complete core/shell pairs and selected unpaired ions.

    Explicit pairs replace source bond/group inference and must be
    disjoint. A selection must contain both owners of any included pair.
    Each included pair removes dimension internal degrees of freedom;
    source default extra_dof=dimension applies to the remaining centers.
    This snapshot observation does not install a trajectory thermostat.
    """
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('core/shell dimension must be two or three')
    atom_limit=_positive_integer(max_atoms,'max_atoms');pair_limit=_positive_integer(max_pairs,'max_pairs')
    if ids is not None:
        try:ids=tuple(islice(iter(ids),atom_limit+1))
        except TypeError as exc:raise ValueError('core/shell selection requires particle IDs') from exc
    chosen=_group(state,ids)
    if len(chosen)>atom_limit:raise ValueError('core/shell selected group exceeds max_atoms')
    pairs=_pairs(state,pairs,pair_limit);lookup={pid:i for i,pid in enumerate(state.ids)};active=[];velocities=list(state.velocities);bias=[(0.,)*3]*len(state.ids);internal=[]
    for first,second in pairs:
        if (first in chosen)!=(second in chosen):raise ValueError('core/shell selection must include both owners of each selected pair')
        if first not in chosen:continue
        i,j=lookup[first],lookup[second];masses=(state.masses[i],state.masses[j]);rows=(state.velocities[i],state.velocities[j]);center=mass_mean(rows,masses)
        for index in (i,j):velocities[index]=center;bias[index]=tuple(_sum((v,-c)) for v,c in zip(state.velocities[index],center))
        scale=max(masses)
        try:total=_sum(masses);denominator=(total,)
        except ValueError:denominator=(scale,_sum(m/scale for m in masses))
        # A reduced mass need not fit before multiplication by relative v^2.
        for k in range(3 if dimension==3 else 2):
            relative=_sum((rows[0][k],-rows[1][k]));internal.append(_ratio((.5,*masses,relative,relative),denominator))
        active.append((first,second))
    extra=dimension if extra_dof is None else extra_dof;_number(extra,'core/shell extra degrees of freedom');options=dict(ids=chosen,dimension=dimension,extra_dof=extra+dimension*len(active),constraint_dof=constraint_dof,boltzmann=boltzmann,max_atoms=atom_limit);thermal=kinetic_analysis(replace(state,velocities=velocities),**options);laboratory=kinetic_analysis(state,**options)
    return CoreShellKinetics(thermal,tuple(active),tuple(bias),_sum(internal),laboratory.tensor)


def core_shell_temperature_rescaling(state,pairs,target,**options):
    """Scale pair centers and unpaired ions, preserving internal pair motion."""
    _number(target,'core/shell target temperature',nonnegative=True);target=float(target);before=core_shell_kinetics(state,pairs,**options)
    if not before.ids or target and target==before.temperature:return TemperatureRescaling(state,target,1.,before,before)
    if target and not before.temperature:raise ValueError('a positive target requires nonzero pair-center temperature')
    factor=_sqrt_ratio(target,before.temperature) if target else 0.;paired={pid for row in before.pairs for pid in row};selected=set(before.ids);velocities=list(state.velocities)
    for i,pid in enumerate(state.ids):
        if pid not in selected:continue
        velocities[i]=tuple(_sum((v,_product(factor-1.,thermal))) if pid in paired and active else _product(factor,v) if active else v for v,thermal,active in zip(state.velocities[i],before.thermal_velocities[i],before.axes))
    current=replace(state,velocities=velocities);options=dict(options,ids=before.ids);after=core_shell_kinetics(current,tuple(before.pairs),**options)
    if target and not after.temperature:raise ValueError('target pair-center motion cannot be resolved within internal velocities')
    return TemperatureRescaling(current,target,factor,before,after)


def rescale_core_shell_temperature(state,pairs,target,**options):
    """Return only the corrected State; the longer form retains diagnostics."""
    return core_shell_temperature_rescaling(state,pairs,target,**options).state
