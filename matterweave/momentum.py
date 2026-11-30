"""Snapshot removal of selected linear and orbital angular momentum."""

from dataclasses import dataclass,replace
from math import frexp,fsum,isfinite,ldexp,sqrt
from numbers import Integral

from .core import State
from .gyration import _mean,_centered
from .group_rotation import group_rotation
from .interactions import _number
from .kinetic_analysis import kinetic_analysis
from .structure import _group,_positive_integer


def _sqrt_ratio(first,second):
    a,p=frexp(first);b,q=frexp(second);exponent=p-q;half,remainder=divmod(exponent,2)
    try:result=ldexp(sqrt((a/b)*(2. if remainder else 1.)),half)
    except OverflowError as exc:raise ValueError('momentum energy rescaling is not representable') from exc
    if not isfinite(result):raise ValueError('momentum energy rescaling is not finite')
    return result


@dataclass(frozen=True)
class MomentumCorrection:
    """Corrected state, removed collective velocities and kinetic energy record."""
    state: object
    ids: tuple
    removed_center_velocity: tuple
    removed_angular_velocity: tuple
    rescale_factor: float
    kinetic_before: float
    kinetic_after: float


def momentum_correction(state,*,ids=None,linear=(1,1,1),angular=False,rescale=False,
                        eigen_tolerance=1e-12,max_atoms=1000000):
    """Remove selected COM components and/or orbital rotation from velocities.

    Finite-particle spin and all other State fields are preserved. Optional
    rescaling restores selected translational energy when the corrected
    energy is nonzero. A zero remaining velocity field is left at zero.
    This is a single snapshot operation, without a periodic fix schedule.
    """
    flags=tuple(linear)
    if len(flags)!=3 or any(not isinstance(v,(bool,Integral)) or v not in (0,1) for v in flags):raise ValueError('linear momentum axes require three zero/one flags')
    if type(angular) is not bool or type(rescale) is not bool:raise ValueError('angular and rescale must be booleans')
    _number(eigen_tolerance,'momentum relative eigenvalue tolerance',nonnegative=True)
    if eigen_tolerance>=1:raise ValueError('momentum relative eigenvalue tolerance must be smaller than one')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('momentum group exceeds max_atoms')
    chosen=tuple(state.ids[i] for i in indices);zero=(0.,)*3
    if not indices:return MomentumCorrection(state,(),zero,zero,1.,0.,0.)
    before=kinetic_analysis(state,ids=chosen,extra_dof=0.,constraint_dof=0.,max_atoms=max_atoms).energy
    if not any(flags) and not angular:return MomentumCorrection(state,chosen,zero,zero,1.,before,before)
    masses=tuple(state.masses[i] for i in indices);scale=max(masses);total=fsum(m/scale for m in masses);weights=tuple((m/scale)/total for m in masses);mean,centered=_centered(tuple(state.velocities[i] for i in indices),weights);removed=tuple(v if active else 0. for v,active in zip(mean,flags));velocities=list(state.velocities)
    for i,row in zip(indices,centered):velocities[i]=tuple(value if active else original for value,active,original in zip(row,flags,state.velocities[i]))
    omega=zero
    if angular:
        anchor=state.positions[indices[0]];positions=tuple(tuple(v-a for v,a in zip(state.positions[i],anchor)) for i in indices)
        if any(not isfinite(v) for row in positions for v in row):raise ValueError('momentum relative position is not representable')
        center=_mean(positions,weights);view=State(chosen,masses,positions,centered);omega=group_rotation(view,intrinsic=False,eigen_tolerance=eigen_tolerance,max_atoms=max_atoms).angular_velocity
        for i,row in zip(indices,positions):
            x,y,z=(v-c for v,c in zip(row,center));wx,wy,wz=omega;rotation=(wy*z-wz*y,wz*x-wx*z,wx*y-wy*x);velocities[i]=tuple(v-w for v,w in zip(velocities[i],rotation))
    if any(not isfinite(v) for i in indices for v in velocities[i]):raise ValueError('corrected momentum velocity is not representable')
    current=replace(state,velocities=tuple(velocities));after=kinetic_analysis(current,ids=chosen,extra_dof=0.,constraint_dof=0.,max_atoms=max_atoms).energy;factor=1.
    if rescale and after:
        factor=_sqrt_ratio(before,after)
        for i in indices:velocities[i]=tuple(v*factor for v in velocities[i])
        if any(not isfinite(v) for i in indices for v in velocities[i]):raise ValueError('rescaled momentum velocity is not representable')
        current=replace(state,velocities=tuple(velocities));after=kinetic_analysis(current,ids=chosen,extra_dof=0.,constraint_dof=0.,max_atoms=max_atoms).energy
    return MomentumCorrection(current,chosen,removed,omega,factor,before,after)


def remove_momentum(state,**options):
    """Return only the corrected State; momentum_correction retains diagnostics."""
    return momentum_correction(state,**options).state
