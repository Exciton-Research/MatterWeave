"""Selected net forces, unwrapped torque moments and instantaneous power."""

from dataclasses import dataclass
from math import frexp,fsum,isfinite,ldexp

from .core import Evaluation,vector
from .gyration import _mean
from .structure import _group,_positive_integer


def _sum(values):
    try:result=fsum(values)
    except OverflowError as exc:raise ValueError('group force moment is not representable') from exc
    if not isfinite(result):raise ValueError('group force moment is not finite')
    return result


def _product(first,second):
    a,p=frexp(first);b,q=frexp(second)
    try:result=ldexp(a*b,p+q)
    except OverflowError as exc:raise ValueError('group force contribution is not representable') from exc
    if not isfinite(result):raise ValueError('group force contribution is not finite')
    return result


def _rows(values,count,name):
    rows=[]
    for row in values:
        if len(rows)>=count:raise ValueError(name+' count does not match particles')
        rows.append(tuple(map(float,vector(row))))
    if len(rows)!=count:raise ValueError(name+' count does not match particles')
    return tuple(rows)


def _selection(state,ids,max_atoms):
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('force analysis group exceeds max_atoms')
    return indices


def _inputs(state,forces,torques=None):
    if isinstance(forces,Evaluation):
        if torques is not None:raise ValueError('choose evaluation torques or explicit force and torque arrays')
        torques=forces.torques;forces=forces.forces
    forces=_rows(forces,len(state.ids),'force');torques=((0.,)*3,)*len(state.ids) if torques is None else _rows(torques,len(state.ids),'torque')
    return forces,torques


def _levers(state,indices,origin):
    positions=tuple(state.positions[i] for i in indices)
    if origin is not None:
        center=tuple(map(float,vector(origin)));levers=tuple(tuple(v-c for v,c in zip(row,center)) for row in positions)
    elif indices:
        anchor=positions[0];offsets=tuple(tuple(v-a for v,a in zip(row,anchor)) for row in positions)
        if any(not isfinite(v) for row in offsets for v in row):raise ValueError('force analysis relative positions are not representable')
        masses=tuple(state.masses[i] for i in indices);scale=max(masses);total=fsum(m/scale for m in masses);weights=tuple((m/scale)/total for m in masses);mean=_mean(offsets,weights);center=tuple(_sum((a,b)) for a,b in zip(anchor,mean));levers=tuple(tuple(v-c for v,c in zip(row,mean)) for row in offsets)
    else:center=(0.,)*3;levers=()
    if any(not isfinite(v) for row in levers for v in row):raise ValueError('force analysis lever arms are not representable')
    return center,levers


def _torque(indices,levers,forces,torques,intrinsic):
    orbital=tuple(_sum(value for i,row in zip(indices,levers) for value in (_product(row[a],forces[i][b]),-_product(row[b],forces[i][a]))) for a,b in ((1,2),(2,0),(0,1)));spin=tuple(_sum(torques[i][k] for i in indices) for k in range(3)) if intrinsic else (0.,)*3
    return orbital,spin,tuple(_sum((a,b)) for a,b in zip(orbital,spin))


@dataclass(frozen=True)
class ForceMoments:
    """Selected IDs, torque origin, net force, torque decomposition and power."""
    ids: tuple
    origin: tuple
    force: tuple
    orbital_torque: tuple
    intrinsic_torque: tuple
    torque: tuple
    power: float


def group_force(state,forces,*,ids=None,max_atoms=1000000):
    """Net selected force from particle rows or an Evaluation."""
    indices=_selection(state,ids,max_atoms);rows=forces.forces if isinstance(forces,Evaluation) else forces;rows=_rows(rows,len(state.ids),'force')
    return tuple(_sum(rows[i][k] for i in indices) for k in range(3))


def group_torque(state,forces,*,torques=None,ids=None,origin=None,intrinsic=False,max_atoms=1000000):
    """Torque about the selected mass center or explicit unwrapped origin.

    Default orbital torque follows source torque(group,axis). Set intrinsic
    true to add supplied finite-body torque vectors to the force lever arms.
    """
    if type(intrinsic) is not bool:raise ValueError('intrinsic torque must be a boolean')
    indices=_selection(state,ids,max_atoms);forces,torques=_inputs(state,forces,torques);center,levers=_levers(state,indices,origin)
    return _torque(indices,levers,forces,torques,intrinsic)[2]


def force_moments(state,forces,*,torques=None,ids=None,origin=None,intrinsic=False,max_atoms=1000000):
    """Net force, torque decomposition and instantaneous lab-frame force power.

    Forces and optional torques are in primary particle order, or supplied
    together as an Evaluation. Coordinates are unwrapped, with a stable
    local mass center. Power is sum(force.velocity), adding torque.omega
    when intrinsic=True. The calculation never evaluates a force model.
    """
    if type(intrinsic) is not bool:raise ValueError('intrinsic torque must be a boolean')
    indices=_selection(state,ids,max_atoms);forces,torques=_inputs(state,forces,torques);center,levers=_levers(state,indices,origin);net=tuple(_sum(forces[i][k] for i in indices) for k in range(3));orbital,spin,total=_torque(indices,levers,forces,torques,intrinsic);angular=state.spin_angular_velocities if intrinsic else None;angular=((0.,)*3,)*len(state.ids) if angular is None else angular;power=_sum(value for i in indices for k in range(3) for value in (_product(forces[i][k],state.velocities[i][k]),_product(torques[i][k],angular[i][k]) if intrinsic else 0.))
    return ForceMoments(tuple(state.ids[i] for i in indices),center,net,orbital,spin,total,power)
