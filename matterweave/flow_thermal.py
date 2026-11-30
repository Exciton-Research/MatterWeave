"""Constant-flow streaming fields, thermal observations and snapshot rescaling."""

from fractions import Fraction

from .cell_flow import CellFlow
from .core import Cell,vector
from .fast_forward_langevin import _finite
from .interactions import _number
from .kinetic_analysis import kinetic_analysis
from .temperature_scaling import temperature_rescaling
from .velocity_bias import _selection


def _ids(state,ids,wrapped,max_atoms):
    selected=_selection(state,ids,wrapped,max_atoms)
    return tuple(pid for pid in state.ids if pid in selected)


def flow_velocity_bias(state,flow,*,origin_velocity=None,ids=None,wrapped=True,
                       max_atoms=1000000):
    """Sample x*gradient plus the lower-origin velocity for a current cell.

    Default origin velocity is minus one half of each axial length rate,
    matching centered source cell deformation. Explicit origin_velocity
    overrides it. Selection is independent of the cell remapping group.
    """
    selected=_selection(state,ids,wrapped,max_atoms)
    if not isinstance(flow,CellFlow):raise ValueError('flow velocity bias requires a CellFlow model')
    if not isinstance(state.cell,Cell):raise ValueError('flow velocity bias requires a cell')
    _number(state.cell.volume,'flow streaming volume',positive=True)
    lengths=tuple(map(Fraction,state.cell.lengths));tilts=tuple(map(Fraction,state.cell.tilts));gradient=tuple(tuple(map(Fraction,row)) for row in flow.velocity_gradient)
    origin=tuple(-length*gradient[k][k]/2 for k,length in enumerate(lengths)) if origin_velocity is None else tuple(map(Fraction,vector(origin_velocity)));result=[]
    for pid,row in zip(state.ids,state.positions):
        if pid not in selected:result.append((0.,)*3);continue
        x,y,z=map(Fraction,row)
        if wrapped:
            fz=z/lengths[2];fy=(y-tilts[2]*fz)/lengths[1];fx=(x-tilts[0]*fy-tilts[1]*fz)/lengths[0];fractions=(fx,fy,fz);fractions=tuple(value-value.numerator//value.denominator if periodic else value for value,periodic in zip(fractions,state.cell.periodic));fx,fy,fz=fractions;x=fx*lengths[0]+fy*tilts[0]+fz*tilts[1];y=fy*lengths[1]+fz*tilts[2];z=fz*lengths[2]
        position=(x,y,z);bias=tuple(origin[k]+sum((position[j]*gradient[j][k] for j in range(k,3)),Fraction(0)) for k in range(3));result.append(tuple(_finite(value,'flow streaming velocity') for value in bias))
    return tuple(result)


def flow_kinetics(state,flow,*,ids=None,axes=None,remove_com=False,dimension=3,
                  extra_dof=None,constraint_dof=None,boltzmann=1.,wrapped=True,
                  origin_velocity=None,max_atoms=1000000):
    """Measure translational kinetic motion after removing the flow field.

    Returns KineticAnalysis with source temp/deform and temp/partial/com
    conventions. Other State fields and the original velocities are retained.
    """
    ids=_ids(state,ids,wrapped,max_atoms);bias=flow_velocity_bias(state,flow,ids=ids,wrapped=wrapped,origin_velocity=origin_velocity,max_atoms=max_atoms)
    return kinetic_analysis(state,ids=ids,axes=axes,remove_com=remove_com,bias=bias,dimension=dimension,extra_dof=extra_dof,constraint_dof=constraint_dof,boltzmann=boltzmann,max_atoms=max_atoms)


def flow_temperature_rescaling(state,flow,target,*,ids=None,axes=None,
                               remove_com=False,dimension=3,extra_dof=None,
                               constraint_dof=None,boltzmann=1.,wrapped=True,
                               origin_velocity=None,max_atoms=1000000):
    """Rescale selected thermal motion while retaining the sampled flow field.

    Returns TemperatureRescaling, including the immutable corrected State
    and before/after thermal observations. This does not install a thermostat.
    """
    ids=_ids(state,ids,wrapped,max_atoms);bias=flow_velocity_bias(state,flow,ids=ids,wrapped=wrapped,origin_velocity=origin_velocity,max_atoms=max_atoms)
    return temperature_rescaling(state,target,ids=ids,axes=axes,remove_com=remove_com,bias=bias,dimension=dimension,extra_dof=extra_dof,constraint_dof=constraint_dof,boltzmann=boltzmann,max_atoms=max_atoms)


def rescale_flow_temperature(state,flow,target,**options):
    """Return only the flow-preserving rescaled State."""
    return flow_temperature_rescaling(state,flow,target,**options).state
