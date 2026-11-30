"""Independent snapshot momentum projections and energy restoration per chunk."""

from dataclasses import dataclass,replace

from .chunk_kinetics import _partition
from .core import State
from .momentum import momentum_correction


@dataclass(frozen=True)
class ChunkMomentumEntry:
    label: int
    ids: tuple
    removed_center_velocity: tuple
    removed_angular_velocity: tuple
    rescale_factor: float
    kinetic_before: float
    kinetic_after: float


@dataclass(frozen=True)
class ChunkMomentumCorrection:
    state: object
    ids: tuple
    assignments: tuple
    chunks: tuple


def chunk_momentum_correction(state,assignments,*,chunks=None,ids=None,linear=(1,1,1),
                                angular=False,rescale=False,eigen_tolerance=1e-12,
                                max_atoms=1000000,max_chunks=1000000):
    """Remove each chunk's selected COM components and/or orbital rotation.

    Optional rescaling restores that chunk's translational energy when its
    remaining energy is positive. A zero residual stays zero. Label zero,
    unselected owners, particle spin and all nonvelocity fields are retained.
    This is one correction of a snapshot, without an integration schedule.
    """
    flags=tuple(linear);options=dict(linear=flags,angular=angular,rescale=rescale,eigen_tolerance=eigen_tolerance,max_atoms=max_atoms)
    momentum_correction(state,ids=(),**options)
    labels,chunk_labels,members,chosen=_partition(state,assignments,chunks,ids,max_atoms,max_chunks);velocities=list(state.velocities);records=[];zero=(0.,)*3
    for label in chunk_labels:
        indices=members[label]
        if not indices:records.append(ChunkMomentumEntry(label,(),zero,zero,1.,0.,0.));continue
        owners=tuple(state.ids[i] for i in indices);view=State(owners,tuple(state.masses[i] for i in indices),tuple(state.positions[i] for i in indices),tuple(state.velocities[i] for i in indices));result=momentum_correction(view,**options)
        for i,row in zip(indices,result.state.velocities):velocities[i]=row
        records.append(ChunkMomentumEntry(label,owners,result.removed_center_velocity,result.removed_angular_velocity,result.rescale_factor,result.kinetic_before,result.kinetic_after))
    corrected=replace(state,velocities=tuple(velocities)) if chosen and (any(flags) or angular) else state
    return ChunkMomentumCorrection(corrected,chosen,labels,tuple(records))


def remove_chunk_momentum(state,assignments,**options):
    """Return the corrected State; chunk_momentum_correction also keeps diagnostics."""
    return chunk_momentum_correction(state,assignments,**options).state
