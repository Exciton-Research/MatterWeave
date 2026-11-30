"""Selected finite-particle kinetic moments and rotational temperatures."""

from dataclasses import dataclass
from math import frexp,fsum,isfinite,ldexp
from numbers import Integral

from .interactions import _number
from .kinetic_analysis import kinetic_analysis,_moment,_sum,_temperature
from .rotation import matrix
from .structure import _group,_positive_integer


_COMPONENTS=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))


def _ratio(numerator,denominator=()):
    value=1.;exponent=0
    for number in numerator:
        mantissa,power=frexp(number);value*=mantissa;exponent+=power
    for number in denominator:
        mantissa,power=frexp(number);value/=mantissa;exponent-=power
    try:result=ldexp(value,exponent)
    except OverflowError as exc:raise ValueError('finite-particle kinetic moment is not representable') from exc
    if not isfinite(result):raise ValueError('finite-particle kinetic moment is not finite')
    return result


def _body_momentum(rotation,momentum):
    scale=max(map(abs,momentum))
    return tuple(scale*fsum(rotation[j][i]*(momentum[j]/scale) for j in range(3)) for i in range(3)) if scale else (0.,)*3


@dataclass(frozen=True)
class FiniteKinetics:
    """Physical world tensors and the separately retained source vector."""
    ids: tuple
    mode: str
    degrees_of_freedom: float
    translational_energy: float
    rotational_energy: float
    energy: float
    temperature: float
    translational_tensor: tuple
    rotational_tensor: tuple
    tensor: tuple
    source_tensor: tuple


def finite_kinetics(state,*,ids=None,mode='all',dimension=3,axes=None,remove_com=False,
                    bias=None,extra_dof=None,constraint_dof=None,boltzmann=1.,max_atoms=1000000):
    """Analyze selected translation and intrinsic spin, or spin alone.

    World rotational tensor is sym(L outer omega). source_tensor retains
    the actual temp/asphere principal-frame vector, whose off-diagonal
    convention differs from a world tensor. Tensor order: xx yy zz xy xz yz.
    Mixed point/body slots are supported. Two dimensions retain only world
    z spin and require planar body orientations and angular momenta.
    """
    if mode not in ('all','rotate'):raise ValueError('finite kinetic mode must be all or rotate')
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('finite kinetic dimension must be two or three')
    if state.radii is None and state.semiaxes is None:raise ValueError('finite kinetic analysis requires sphere or ellipsoid state')
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected);chosen=tuple(state.ids[i] for i in indices)
    if len(indices)>limit:raise ValueError('finite kinetic group exceeds max_atoms')
    extra_dof=(dimension if mode=='all' else 0.) if extra_dof is None else extra_dof;_number(extra_dof,'finite kinetic extra degrees of freedom');_number(boltzmann,'Boltzmann constant',positive=True)
    if constraint_dof is None:
        constraint_dof=state.removed_dof if indices else 0
        if constraint_dof and len(indices)!=len(state.ids):raise ValueError('a partial finite kinetic group requires explicit constraint degrees of freedom')
    _number(constraint_dof,'finite kinetic constraint degrees of freedom',nonnegative=True)
    # Rotation-only observations do not require the unused translational
    # kinetic energy to fit. Axes are still validated by the shared analysis.
    if axes is None:axes=tuple(k<dimension for k in range(3))
    else:axes=tuple(axes)
    validation=kinetic_analysis(state,ids=chosen,axes=(0,0,0) if mode=='rotate' else axes,remove_com=remove_com,bias=bias,dimension=dimension,extra_dof=0.,constraint_dof=0.,boltzmann=boltzmann,max_atoms=max_atoms)
    if mode=='rotate':
        if len(axes)!=3 or any(not isinstance(v,(bool,Integral)) or v not in (0,1) for v in axes) or (dimension==2 and axes[2]):raise ValueError('finite kinetic axes require valid dimensional zero/one flags')
    trans=validation.tensor;trans_energy=validation.energy;rot_rows=[];source_rows=[];rotating=0
    inertias=state.moments_of_inertia if state.radii is not None else state.principal_moments_of_inertia
    for i in indices:
        if state.radii is not None:
            omega=tuple(w if k==2 or dimension==3 else 0. for k,w in enumerate(state.angular_velocities[i]));row=tuple(_moment(inertias[i],omega[a],omega[b]) for a,b in _COMPONENTS);rot_rows.append(row);source_rows.append(row);rotating+=1
        elif any(state.semiaxes[i]):
            q=state.quaternions[i];momentum=state.angular_momenta[i]
            if dimension==2 and (q[1] or q[2] or momentum[0] or momentum[1]):raise ValueError('two-dimensional finite kinetic analysis requires planar bodies and z angular momentum')
            rotation=matrix(q);body=_body_momentum(rotation,momentum);inertia=inertias[i];rotating+=1
            if not all(map(isfinite,body)):raise ValueError('body angular momentum is not representable')
            diagonal=tuple(_ratio((l,l),(moment,)) for l,moment in zip(body,inertia));symmetric=tuple(_sum((_ratio((.5,body[a],body[b]),(inertia[a],)),_ratio((.5,body[a],body[b]),(inertia[b],)))) for a,b in _COMPONENTS[3:]);values=diagonal+symmetric;full=[[0.]*3 for j in range(3)]
            for (a,b),v in zip(_COMPONENTS,values):full[a][b]=full[b][a]=v
            rot_rows.append(tuple(_sum(rotation[a][j]*full[j][k]*rotation[b][k] for j in range(3) for k in range(3)) for a,b in _COMPONENTS))
            source_rows.append(diagonal+(_ratio((body[0],body[1]),(inertia[1],)),_ratio((inertia[1],body[0],body[2]),(inertia[0],inertia[2])),_ratio((body[1],body[2]),(inertia[1],))))
    rotational=tuple(_sum(row[k] for row in rot_rows) for k in range(6));source=tuple(_sum(row[k] for row in source_rows) for k in range(6));rot_energy=_sum(.5*v for v in source[:3]);energy=_sum((trans_energy,rot_energy));tensor=tuple(_sum((a,b)) for a,b in zip(trans,rotational));source_tensor=tuple(_sum((a,b)) for a,b in zip(trans,source));dof=(sum(axes)*len(indices) if mode=='all' else 0)+(3 if dimension==3 else 1)*rotating-float(extra_dof)-float(constraint_dof) if indices else 0.
    if not isfinite(dof) or dof<0:raise ValueError('finite kinetic degrees of freedom must be nonnegative')
    temperature=_sum(_temperature(v,dof,boltzmann) for v in source_tensor[:3]) if dof else 0.
    return FiniteKinetics(chosen,mode,dof,trans_energy,rot_energy,energy,temperature,trans,rotational,tensor,source_tensor)
