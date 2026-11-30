"""Bias-preserving snapshot rescaling of selected translational temperature."""

from dataclasses import dataclass,replace
from math import fsum,isfinite

from .force_moments import _rows
from .interactions import _number
from .kinetic_analysis import kinetic_analysis
from .momentum import _sqrt_ratio


@dataclass(frozen=True)
class TemperatureRescaling:
    """Corrected state, target, velocity factor and before/after kinetic data."""
    state: object
    target: float
    factor: float
    before: object
    after: object


def temperature_rescaling(state,target,*,ids=None,axes=None,remove_com=False,bias=None,
                          dimension=3,extra_dof=None,constraint_dof=None,boltzmann=1.,
                          max_atoms=1000000):
    """Rescale measured thermal velocities while retaining their streaming bias.

    Uses kinetic_analysis conventions, including source default extra DOF.
    A positive target requires nonzero current temperature. Target zero
    removes thermal motion; no velocities are generated from a zero field.
    Finite-particle spin and all other State metadata are preserved.
    """
    _number(target,'target temperature',nonnegative=True);target=float(target);bias=None if bias is None else _rows(bias,len(state.ids),'temperature bias');options=dict(ids=ids,axes=axes,remove_com=remove_com,bias=bias,dimension=dimension,extra_dof=extra_dof,constraint_dof=constraint_dof,boltzmann=boltzmann,max_atoms=max_atoms);before=kinetic_analysis(state,**options);options.update(ids=before.ids,axes=before.axes)
    if not before.ids or target and target==before.temperature:return TemperatureRescaling(state,target,1.,before,before)
    if target and not before.temperature:raise ValueError('a positive target requires a nonzero current temperature')
    try:factor=_sqrt_ratio(target,before.temperature) if target else 0.
    except ValueError as exc:raise ValueError('temperature velocity factor is not representable') from exc
    chosen=set(before.ids);velocities=list(state.velocities)
    for i,pid in enumerate(state.ids):
        if pid not in chosen:continue
        prescribed=bias[i] if bias is not None else (0.,)*3;center=before.center_velocity if remove_com else (0.,)*3
        try:row=tuple(fsum((b,c,factor*u)) if active else v for v,u,active,b,c in zip(state.velocities[i],before.thermal_velocities[i],before.axes,prescribed,center))
        except OverflowError as exc:raise ValueError('rescaled thermal velocity is not representable') from exc
        if not all(map(isfinite,row)):raise ValueError('rescaled thermal velocity is not finite')
        velocities[i]=row
    current=replace(state,velocities=tuple(velocities));after=kinetic_analysis(current,**options)
    if target and not after.temperature:raise ValueError('target thermal motion cannot be resolved at the streaming velocity')
    return TemperatureRescaling(current,target,factor,before,after)


def rescale_temperature(state,target,**options):
    """Return only the rescaled State; temperature_rescaling retains diagnostics."""
    return temperature_rescaling(state,target,**options).state
