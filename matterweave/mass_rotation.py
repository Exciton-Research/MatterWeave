"""Unwrapped group inertia and angular momentum, including finite particle spin."""

from math import frexp,fsum,isfinite,ldexp

from .gyration import _selection,_mean
from .rotation import matrix


def _product(*values):
    mantissa=1.;exponent=0
    for value in values:
        if not value:return 0.
        part,power=frexp(value);mantissa*=part;exponent+=power;mantissa,power=frexp(mantissa);exponent+=power
    try:result=ldexp(mantissa,exponent)
    except OverflowError as exc:raise ValueError('group rotational moment is not representable') from exc
    if not isfinite(result):raise ValueError('group rotational moment is not finite')
    return result


def _sum(values):
    try:result=fsum(values)
    except OverflowError as exc:raise ValueError('group rotational moment is not representable') from exc
    if not isfinite(result):raise ValueError('group rotational moment is not finite')
    return result


def _coordinates(state,indices,weights):
    rows=tuple(state.positions[i] for i in indices);center=_mean(rows,weights);vectors=tuple(tuple(v-c for v,c in zip(row,center)) for row in rows)
    if any(not isfinite(v) for row in vectors for v in row):raise ValueError('group rotational displacements are not representable')
    scale=max((abs(v) for row in vectors for v in row),default=0.);normalized=tuple(tuple(v/scale for v in row) for row in vectors) if scale else vectors
    return normalized,scale


def inertia_tensor(state,*,ids=None,intrinsic=True,max_atoms=1000000):
    """Ixx,Iyy,Izz,Ixy,Iyz,Ixz about the selected mass center.

    Finite spheres and oriented ellipsoids add their own inertia by the
    parallel-axis theorem. intrinsic=False keeps only point-center work.
    Coordinates are unwrapped; no minimum image or extra copies apply.
    """
    if type(intrinsic) is not bool:raise ValueError('intrinsic rotation flag must be boolean')
    indices,mass,weights=_selection(state,ids,max_atoms);vectors,scale=_coordinates(state,indices,weights);axes=((0,0),(1,1),(2,2),(0,1),(1,2),(0,2));terms=[[] for pair in axes]
    for k,(a,b) in enumerate(axes):
        value=fsum(w*(fsum(row[j]*row[j] for j in range(3) if j!=a) if a==b else -row[a]*row[b]) for w,row in zip(weights,vectors));terms[k].append(_product(value,mass,scale,scale))
    if intrinsic:
        if state.semiaxes is not None:
            moments=state.principal_moments_of_inertia
            for i in indices:
                rotation=matrix(state.quaternions[i])
                for k,(a,b) in enumerate(axes):terms[k].append(fsum(_product(rotation[a][j],moments[i][j],rotation[b][j]) for j in range(3)))
        elif state.radii is not None:
            moments=state.moments_of_inertia
            for k in range(3):terms[k].extend(moments[i] for i in indices)
    return tuple(_sum(row) for row in terms)


def angular_momentum(state,*,ids=None,intrinsic=True,max_atoms=1000000):
    """Orbital angular momentum about the mass center plus optional spin.

    Center velocity is removed before the cross product, making the
    expression invariant under a common laboratory-frame velocity boost.
    """
    if type(intrinsic) is not bool:raise ValueError('intrinsic rotation flag must be boolean')
    indices,mass,weights=_selection(state,ids,max_atoms);positions,rscale=_coordinates(state,indices,weights);velocities=tuple(state.velocities[i] for i in indices);center=_mean(velocities,weights);relative=tuple(tuple(v-c for v,c in zip(row,center)) for row in velocities)
    if any(not isfinite(v) for row in relative for v in row):raise ValueError('group relative velocities are not representable')
    vscale=max((abs(v) for row in relative for v in row),default=0.);velocities=tuple(tuple(v/vscale for v in row) for row in relative) if vscale else relative;terms=[]
    for a,b in ((1,2),(2,0),(0,1)):
        component=fsum(w*(x[a]*v[b]-x[b]*v[a]) for w,x,v in zip(weights,positions,velocities));terms.append([_product(component,mass,rscale,vscale)])
    if intrinsic:
        if state.semiaxes is not None:
            for k in range(3):terms[k].extend(state.angular_momenta[i][k] for i in indices)
        elif state.radii is not None:
            moments=state.moments_of_inertia
            for k in range(3):terms[k].extend(_product(moments[i],state.angular_velocities[i][k]) for i in indices)
    return tuple(_sum(row) for row in terms)
