"""Translational temperature after removing collective drift and rotation."""

from dataclasses import dataclass,replace
from math import fsum,isfinite
from numbers import Integral

from .core import State
from .force_moments import _rows
from .gyration import _mean,_centered
from .group_rotation import group_rotation
from .kinetic_analysis import kinetic_analysis
from .structure import _group,_positive_integer


@dataclass(frozen=True)
class RotationKinetics:
    """Resolved collective velocities and selected residual kinetic analysis."""
    kinetics: object
    center_velocity: tuple
    angular_velocity: tuple
    rotation_rank: int
    streaming_velocities: tuple

    @property
    def temperature(self):return self.kinetics.temperature

    @property
    def energy(self):return self.kinetics.energy

    @property
    def tensor(self):return self.kinetics.tensor

    @property
    def thermal_velocities(self):return self.kinetics.thermal_velocities


def rotation_kinetics(state,*,ids=None,bias=None,dimension=3,extra_dof=None,
                      constraint_dof=None,boltzmann=1.,eigen_tolerance=1e-12,max_atoms=1000000):
    """Remove selected COM drift and orbital rotation before kinetic analysis.

    Default extra_dof=dimension follows actual source temp/rotate, which
    does not automatically subtract further rotational DOF. Finite-body
    intrinsic spin does not enter the collective fit or residual energy.
    """
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('rotation kinetic dimension must be two or three')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected);chosen=tuple(state.ids[i] for i in indices)
    if len(indices)>limit:raise ValueError('rotation kinetic group exceeds max_atoms')
    offsets=((0.,)*3,)*len(state.ids) if bias is None else _rows(bias,len(state.ids),'rotation kinetic bias');zero=(0.,)*3;stream=[zero]*len(state.ids);thermal=[zero]*len(state.ids);omega=zero;mean=zero;rank=0
    if indices:
        if dimension==2 and any(state.positions[i][2]!=state.positions[indices[0]][2] for i in indices):raise ValueError('two-dimensional rotation kinetics requires a planar group')
        masses=tuple(state.masses[i] for i in indices);scale=max(masses);total=fsum(m/scale for m in masses);weights=tuple((m/scale)/total for m in masses);velocities=tuple(tuple(v-b if k<dimension else 0. for k,(v,b) in enumerate(zip(state.velocities[i],offsets[i]))) for i in indices);mean,centered=_centered(velocities,weights);anchor=state.positions[indices[0]];positions=tuple(tuple(v-a if k<dimension else 0. for k,(v,a) in enumerate(zip(state.positions[i],anchor))) for i in indices)
        if any(not isfinite(v) for row in positions for v in row):raise ValueError('rotation kinetic relative position is not representable')
        center=_mean(positions,weights);view=State(chosen,masses,positions,centered);rotation=group_rotation(view,eigen_tolerance=eigen_tolerance,max_atoms=max_atoms);omega=rotation.angular_velocity;rank=rotation.rank
        for i,position,velocity in zip(indices,positions,centered):
            x,y,z=(v-c for v,c in zip(position,center));wx,wy,wz=omega;flow=(wy*z-wz*y,wz*x-wx*z,wx*y-wy*x)
            try:thermal[i]=tuple(fsum((v,-r)) if k<dimension else 0. for k,(v,r) in enumerate(zip(velocity,flow)));stream[i]=tuple(fsum((offsets[i][k],mean[k],flow[k])) if k<dimension else 0. for k in range(3))
            except (OverflowError,ValueError) as exc:raise ValueError('rotation kinetic velocity is not representable') from exc
            if not all(map(isfinite,(*thermal[i],*stream[i]))):raise ValueError('rotation kinetic velocity is not finite')
    else:
        # Validate tolerance even when no inertia fit is required.
        from .interactions import _number
        _number(eigen_tolerance,'rotation kinetic eigenvalue tolerance',nonnegative=True)
        if eigen_tolerance>=1:raise ValueError('rotation kinetic eigenvalue tolerance must be smaller than one')
    result=kinetic_analysis(replace(state,velocities=tuple(thermal)),ids=chosen,dimension=dimension,extra_dof=extra_dof,constraint_dof=constraint_dof,boltzmann=boltzmann,max_atoms=max_atoms)
    return RotationKinetics(result,mean,omega,rank,tuple(stream))
