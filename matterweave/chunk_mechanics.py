"""Chunk mass centers, shape, inertia, angular momentum and force moments."""

from dataclasses import dataclass,replace
from math import floor,fsum,isfinite

from .chunk_kinetics import _partition
from .core import State
from .force_moments import ForceMoments,force_moments,_inputs
from .gyration import Gyration,gyration,_mean,_centered
from .group_rotation import GroupRotation,group_rotation
from .interactions import _number
from .mass_rotation import inertia_tensor,angular_momentum


@dataclass(frozen=True)
class ChunkMechanicalState:
    label: int
    ids: tuple
    count: int
    mass: float
    center: tuple
    center_velocity: tuple
    inertia: tuple
    angular_momentum: tuple
    gyration: object
    rotation: object
    force_moments: object

    @property
    def angular_velocity(self):return self.rotation.angular_velocity

    @property
    def force(self):return None if self.force_moments is None else self.force_moments.force

    @property
    def torque(self):return None if self.force_moments is None else self.force_moments.torque


@dataclass(frozen=True)
class ChunkMechanics:
    ids: tuple
    assignments: tuple
    chunks: tuple
    intrinsic: bool
    rotation_intrinsic: bool
    torque_intrinsic: bool


def _wrapped(center,cell):
    fractional=cell.fractional(center)
    if not all(map(isfinite,fractional)):raise ValueError('chunk center cell coordinates are not representable')
    if all(not periodic or 0<=v<1 for v,periodic in zip(fractional,cell.periodic)):return center
    result=cell.cartesian(tuple(v-floor(v) if periodic else v for v,periodic in zip(fractional,cell.periodic)))
    if not all(map(isfinite,result)):raise ValueError('wrapped chunk center is not representable')
    return result


def chunk_mechanics(state,assignments,forces=None,*,torques=None,chunks=None,ids=None,
                     intrinsic=True,rotation_intrinsic=False,torque_intrinsic=False,
                     wrap_center=False,eigen_tolerance=1e-12,max_atoms=1000000,max_chunks=1000000):
    """Unwrapped chunk mechanics with separate source spin conventions.

    Default inertia/angular momentum include shape/spin, matching current
    source chunk diagnostics. Angular velocity defaults to orbital-only,
    matching source omega/chunk; torque is orbital-only by default too.
    Flags explicitly enable intrinsic rotation or supplied own torque.
    """
    if any(type(value) is not bool for value in (intrinsic,rotation_intrinsic,torque_intrinsic,wrap_center)):raise ValueError('chunk mechanics flags must be booleans')
    _number(eigen_tolerance,'chunk rotation eigenvalue tolerance',nonnegative=True)
    if eigen_tolerance>=1:raise ValueError('chunk rotation eigenvalue tolerance must be smaller than one')
    if wrap_center and state.cell is None:raise ValueError('wrapped chunk centers require a cell')
    if torques is not None and forces is None:raise ValueError('chunk torque inputs require supplied forces')
    labels,chunk_labels,members,chosen=_partition(state,assignments,chunks,ids,max_atoms,max_chunks);inputs=None if forces is None else _inputs(state,forces,torques);records=[];zero=(0.,)*3;zeros=(0.,)*6
    for label in chunk_labels:
        indices=members[label]
        if not indices:
            shape=Gyration((),0.,zero,0.,zeros,zero,0.,0.,0.);rotation=GroupRotation((),zeros,zero,zero,0.,0,zero);moments=None if inputs is None else ForceMoments((),zero,zero,zero,zero,zero,0.);records.append(ChunkMechanicalState(label,(),0,0.,zero,zero,zeros,zero,shape,rotation,moments));continue
        ids_here=tuple(state.ids[i] for i in indices);masses=tuple(state.masses[i] for i in indices);scale=max(masses);total=fsum(m/scale for m in masses);weights=tuple((m/scale)/total for m in masses);anchor=state.positions[indices[0]];positions=tuple(tuple(v-a for v,a in zip(state.positions[i],anchor)) for i in indices)
        if any(not isfinite(v) for row in positions for v in row):raise ValueError('chunk relative positions are not representable')
        local_center=_mean(positions,weights)
        try:center=tuple(fsum((a,c)) for a,c in zip(anchor,local_center))
        except OverflowError as exc:raise ValueError('chunk mass center is not representable') from exc
        velocities=tuple(state.velocities[i] for i in indices);mean,centered=_centered(velocities,weights);geometry={name:None if getattr(state,name) is None else tuple(getattr(state,name)[i] for i in indices) for name in ('radii','angular_velocities','semiaxes','quaternions','angular_momenta')};view=State(ids_here,masses,positions,centered,**geometry);shape=gyration(view,max_atoms=max_atoms);shape=replace(shape,center=center);inertia=inertia_tensor(view,intrinsic=intrinsic,max_atoms=max_atoms);momentum=angular_momentum(view,intrinsic=intrinsic,max_atoms=max_atoms);rotation=group_rotation(view,intrinsic=rotation_intrinsic,eigen_tolerance=eigen_tolerance,max_atoms=max_atoms);moments=None
        if inputs is not None:
            force_rows,torque_rows=inputs;moments=force_moments(replace(view,velocities=velocities),tuple(force_rows[i] for i in indices),torques=tuple(torque_rows[i] for i in indices),intrinsic=torque_intrinsic,max_atoms=max_atoms);moments=replace(moments,origin=center)
        displayed=_wrapped(center,state.cell) if wrap_center else center;records.append(ChunkMechanicalState(label,ids_here,len(indices),shape.mass,displayed,mean,inertia,momentum,shape,rotation,moments))
    return ChunkMechanics(chosen,labels,tuple(records),intrinsic,rotation_intrinsic,torque_intrinsic)
