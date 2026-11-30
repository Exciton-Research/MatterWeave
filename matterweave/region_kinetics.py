"""Dynamic region selections, kinetic observations and snapshot rescaling."""

from numbers import Integral
from .kinetic_analysis import kinetic_analysis
from .region_boolean import region_contains
from .regions import region_spec
from .structure import _group,_positive_integer
from .temperature_scaling import temperature_rescaling
from .velocity_initialization import _position


def region_particle_ids(state,region,*,ids=None,step=None,wrapped=True,max_atoms=1000000):
    """Return input-order group IDs currently in a supported region's volume.

    Side-in surfaces are included; side-out surfaces are excluded. Open
    faces change wall contacts, not membership. Images are not replicated.
    Default step uses State.step; primary coordinates are used by default.
    """
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');region_spec(region)
    if len(selected)>limit:raise ValueError('region selection group exceeds max_atoms')
    if type(wrapped) is not bool:raise ValueError('wrapped must be a boolean')
    step=state.step if step is None else step
    if isinstance(step,bool) or not isinstance(step,Integral) or step<0:raise ValueError('region selection step must be a nonnegative integer')
    step=int(step)
    return tuple(pid for i,pid in enumerate(state.ids) if pid in selected and region_contains(region,_position(state,i,wrapped),step=step))


def region_kinetics(state,region,*,ids=None,step=None,wrapped=True,max_atoms=1000000,**options):
    """Analyze current group/region intersection, ignoring inferred constraints.

    Source temp/region does not infer constrained DOF across its boundary.
    Explicit constraint_dof overrides the zero default. Other options follow
    kinetic_analysis, including source default extra_dof=dimension.
    """
    chosen=region_particle_ids(state,region,ids=ids,step=step,wrapped=wrapped,max_atoms=max_atoms);options.setdefault('constraint_dof',0.)
    return kinetic_analysis(state,ids=chosen,max_atoms=max_atoms,**options)


def rescale_region_temperature(state,region,target,*,ids=None,step=None,wrapped=True,max_atoms=1000000,**options):
    """Return a rescaling record for current region owners; other owners stay fixed."""
    chosen=region_particle_ids(state,region,ids=ids,step=step,wrapped=wrapped,max_atoms=max_atoms);options.setdefault('constraint_dof',0.)
    return temperature_rescaling(state,target,ids=chosen,max_atoms=max_atoms,**options)
