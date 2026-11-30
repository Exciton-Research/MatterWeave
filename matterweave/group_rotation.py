"""Collective angular velocity and energy from a scaled inertia pseudoinverse."""

from dataclasses import dataclass
from math import copysign,frexp,fsum,hypot,isfinite,ldexp

from .gyration import _selection
from .interactions import _number
from .mass_rotation import inertia_tensor,angular_momentum,_product,_sum


def _coefficient(momentum,scale,eigenvalue):
    if not momentum:return 0.
    value,power=frexp(momentum);first,ep1=frexp(scale);second,ep2=frexp(eigenvalue)
    try:result=ldexp(value/(first*second),power-ep1-ep2)
    except OverflowError as exc:raise ValueError('group angular velocity is not representable') from exc
    if not isfinite(result):raise ValueError('group angular velocity is not representable')
    return result


def _principal_axes(tensor):
    scale=max(map(abs,tensor));identity=[[float(i==j) for j in range(3)] for i in range(3)]
    if not scale:return 0.,(0.,)*3,tuple(tuple(row) for row in identity)
    xx,yy,zz,xy,yz,xz=(v/scale for v in tensor);a=[[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]];vectors=identity
    for iteration in range(64):
        p,q=max(((0,1),(0,2),(1,2)),key=lambda pair:abs(a[pair[0]][pair[1]]));off=a[p][q]
        if abs(off)<=1e-16:break
        difference=a[q][q]-a[p][p];denominator=difference+copysign(hypot(difference,2*off),difference);t=2*off/denominator if denominator else copysign(1.,off);c=1/hypot(1.,t);s=t*c;a[p][p]-=t*off;a[q][q]+=t*off;a[p][q]=a[q][p]=0.
        for k in range(3):
            first,second=vectors[k][p],vectors[k][q];vectors[k][p]=c*first-s*second;vectors[k][q]=s*first+c*second
            if k in (p,q):continue
            first,second=a[k][p],a[k][q];a[k][p]=a[p][k]=c*first-s*second;a[k][q]=a[q][k]=s*first+c*second
    else:raise ValueError('group inertia principal axes did not converge')
    order=sorted(range(3),key=lambda k:a[k][k],reverse=True)
    return scale,tuple(max(0.,a[k][k]) for k in order),tuple(tuple(vectors[j][k] for j in range(3)) for k in order)


@dataclass(frozen=True)
class GroupRotation:
    """Collective motion from retained principal moments and their projections."""
    ids: tuple
    inertia: tuple
    angular_momentum: tuple
    angular_velocity: tuple
    kinetic_energy: float
    rank: int
    residual_angular_momentum: tuple


def group_rotation(state,*,ids=None,intrinsic=False,eigen_tolerance=1e-12,max_atoms=1000000):
    """Minimum-norm omega=I^+*L and collective rotational kinetic energy.

    intrinsic=False matches the source omega group variable, which uses
    point-center inertia and orbital momentum. intrinsic=True includes
    finite particle inertia and spin. Principal moments below the relative
    tolerance are discarded consistently at every choice of mass/length
    units. Residual momentum records discarded directions explicitly.
    """
    _number(eigen_tolerance,'group rotation eigenvalue tolerance',nonnegative=True)
    if eigen_tolerance>=1:raise ValueError('group rotation eigenvalue tolerance must be smaller than one')
    indices,mass,weights=_selection(state,ids,max_atoms);tensor=inertia_tensor(state,ids=ids,intrinsic=intrinsic,max_atoms=max_atoms);momentum=angular_momentum(state,ids=ids,intrinsic=intrinsic,max_atoms=max_atoms);scale,eigenvalues,axes=_principal_axes(tensor);largest=max(eigenvalues);omega=[[] for k in range(3)];retained=[[] for k in range(3)];energies=[];rank=0
    for eigenvalue,axis in zip(eigenvalues,axes):
        if not eigenvalue or eigenvalue<eigen_tolerance*largest:continue
        rank+=1;projection=_sum(a*b for a,b in zip(axis,momentum));coefficient=_coefficient(projection,scale,eigenvalue)
        energies.append(_product(.5,projection,coefficient))
        for k in range(3):omega[k].append(axis[k]*coefficient);retained[k].append(axis[k]*projection)
    velocity=tuple(_sum(row) for row in omega);residual=tuple(v-_sum(row) for v,row in zip(momentum,retained));energy=_sum(energies)
    if not all(map(isfinite,(*velocity,*residual,energy))):raise ValueError('collective group rotation is not representable')
    return GroupRotation(tuple(state.ids[i] for i in indices),tensor,momentum,velocity,max(0.,energy),rank,residual)


def group_angular_velocity(state,*,ids=None,intrinsic=False,eigen_tolerance=1e-12,max_atoms=1000000):
    """Collective minimum-norm angular velocity, including linear groups."""
    return group_rotation(state,ids=ids,intrinsic=intrinsic,eigen_tolerance=eigen_tolerance,max_atoms=max_atoms).angular_velocity


def group_rotation_energy(state,*,ids=None,intrinsic=False,eigen_tolerance=1e-12,max_atoms=1000000):
    """Energy L.I^+.L/2 in retained collective rotational modes."""
    return group_rotation(state,ids=ids,intrinsic=intrinsic,eigen_tolerance=eigen_tolerance,max_atoms=max_atoms).kinetic_energy
