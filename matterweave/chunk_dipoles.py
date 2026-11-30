"""Charged, permanent and implicit-site dipole moments of labeled chunks."""

from dataclasses import dataclass

from .chunk_kinetics import _partition
from .dipole_analysis import DipoleMoment,_prepare,_moment


@dataclass(frozen=True)
class ChunkDipoleMoment(DipoleMoment):
    label: int


@dataclass(frozen=True)
class ChunkDipoles:
    ids: tuple
    assignments: tuple
    chunks: tuple


def chunk_dipoles(state,assignments,*,chunks=None,ids=None,center='mass',dipoles=None,
                   body_dipoles=None,charge_sites=None,max_atoms=1000000,max_chunks=1000000):
    """Chunk charge moments with atomic mass/geometric center correction.

    Permanent world/body moments and TIP4P charge shifts are resolved once
    for the whole snapshot. Hydrogens outside a selected chunk can define
    the implicit site of its selected oxygen. Empty chunks are zero.
    """
    if center not in ('mass','geometry'):raise ValueError('chunk dipole center must be mass or geometry')
    labels,chunk_labels,members,chosen=_partition(state,assignments,chunks,ids,max_atoms,max_chunks);moments,shifts=_prepare(state,dipoles,body_dipoles,charge_sites);result=[]
    for label in chunk_labels:
        moment=_moment(state,members[label],center,moments,shifts);result.append(ChunkDipoleMoment(moment.ids,moment.center,moment.charge,moment.vector,moment.magnitude,label))
    return ChunkDipoles(chosen,labels,tuple(result))
