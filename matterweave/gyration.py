"""Unwrapped mass centers, gyration tensors and principal shape invariants."""

from dataclasses import dataclass
from math import copysign,frexp,fsum,hypot,isfinite,sqrt

from .interactions import _number
from .structure import _group,_positive_integer


def _selection(state,ids,max_atoms):
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('mass analysis group exceeds max_atoms')
    masses=tuple(float(state.masses[i]) for i in indices)
    try:mass=fsum(masses)
    except OverflowError as exc:raise ValueError('total analysis mass is not representable') from exc
    scale=max(masses,default=1.);total=fsum(m/scale for m in masses);weights=tuple((m/scale)/total for m in masses)
    return indices,mass,weights


def _mean(rows,weights):
    if not rows:return (0.,)*3
    anchor=rows[0];offsets=tuple(tuple(x-a for x,a in zip(row,anchor)) for row in rows)
    if all(isfinite(x) for row in offsets for x in row):
        return tuple(a+fsum(w*row[k] for w,row in zip(weights,offsets)) for k,a in enumerate(anchor))
    scales=tuple(max(abs(row[k]) for row in rows) for k in range(3))
    return tuple(scale*fsum(w*(row[k]/scale) for w,row in zip(weights,rows)) if scale else 0. for k,scale in enumerate(scales))


def _centered(rows,weights):
    """Mass mean and centered rows, preserving boosts and disparate magnitudes.

    Local differences retain fluctuations about a common large offset.
    Direct weighted sums retain tiny independently stored rows when the
    data span widely different magnitudes or local differences overflow.
    """
    if not rows:return (0.,)*3,()
    center=[];result=[[] for row in rows]
    for k in range(3):
        values=tuple(row[k] for row in rows);anchor=values[0];offsets=tuple(v-anchor for v in values);magnitudes=tuple(abs(v) for v in values if v);wide=bool(magnitudes) and frexp(max(magnitudes))[1]-frexp(min(magnitudes))[1]>26
        try:
            local=all(map(isfinite,offsets));direct=fsum(w*v for w,v in zip(weights,values)) if wide or not local else None
            if local and (direct is None or abs(direct)>=.25*max(magnitudes,default=0.)):
                mean=fsum(w*v for w,v in zip(weights,offsets));center.append(anchor+mean);column=tuple(v-mean for v in offsets)
            else:
                mean=direct;center.append(mean);column=tuple(v-mean for v in values)
        except OverflowError as exc:raise ValueError('mass-centered values are not representable') from exc
        if not isfinite(center[-1]) or not all(map(isfinite,column)):raise ValueError('mass-centered values are not finite')
        for row,value in zip(result,column):row.append(value)
    return tuple(center),tuple(map(tuple,result))


def center_of_mass(state,*,ids=None,max_atoms=1000000):
    """Mass-weighted unwrapped coordinates; an empty group returns zero."""
    indices,mass,weights=_selection(state,ids,max_atoms)
    return _mean(tuple(state.positions[i] for i in indices),weights)


def center_of_mass_velocity(state,*,ids=None,max_atoms=1000000):
    """Mass-weighted velocity in the laboratory frame; empty groups give zero."""
    indices,mass,weights=_selection(state,ids,max_atoms)
    return _mean(tuple(state.velocities[i] for i in indices),weights)


def _eigenvalues(tensor):
    scale=max(map(abs,tensor))
    if not scale:return (0.,)*3
    xx,yy,zz,xy,xz,yz=(v/scale for v in tensor);a=[[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]]
    for iteration in range(64):
        p,q=max(((0,1),(0,2),(1,2)),key=lambda pair:abs(a[pair[0]][pair[1]]));off=a[p][q]
        if abs(off)<=1e-16:break
        difference=a[q][q]-a[p][p];denominator=difference+copysign(hypot(difference,2*off),difference);t=2*off/denominator if denominator else copysign(1.,off);c=1/hypot(1.,t);s=t*c
        a[p][p]-=t*off;a[q][q]+=t*off;a[p][q]=a[q][p]=0.
        for k in range(3):
            if k in (p,q):continue
            first,second=a[k][p],a[k][q];a[k][p]=a[p][k]=c*first-s*second;a[k][q]=a[q][k]=s*first+c*second
    else:raise ValueError('gyration eigenvalues did not converge')
    return tuple(sorted((max(0.,a[k][k])*scale for k in range(3)),reverse=True))


@dataclass(frozen=True)
class Gyration:
    """Mass center, radius, Cartesian tensor and descending principal values."""
    ids: tuple
    mass: float
    center: tuple
    radius: float
    tensor: tuple
    eigenvalues: tuple
    asphericity: float
    acylindricity: float
    relative_anisotropy: float

    @property
    def shape(self):
        return self.eigenvalues+(self.asphericity,self.acylindricity,self.relative_anisotropy)


def gyration(state,*,ids=None,eigen_tolerance=1e-12,max_atoms=1000000):
    """Mass-weighted positional gyration using unwrapped primary coordinates.

    Tensor order is xx,yy,zz,xy,xz,yz. Principal values are descending,
    matching the source shape output. Values below eigen_tolerance times
    the largest are zeroed before shape calculation. Finite particle radii
    and orientations do not contribute to this positional descriptor.
    """
    _number(eigen_tolerance,'gyration relative eigenvalue tolerance',nonnegative=True)
    if eigen_tolerance>=1:raise ValueError('gyration eigenvalue tolerance must be smaller than one')
    indices,mass,weights=_selection(state,ids,max_atoms);rows=tuple(state.positions[i] for i in indices);center=_mean(rows,weights);vectors=tuple(tuple(x-c for x,c in zip(row,center)) for row in rows);scale=max((abs(v) for row in vectors for v in row),default=0.)
    if not isfinite(scale):raise ValueError('gyration displacements are not representable')
    pairs=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));normalized=tuple(tuple(v/scale for v in row) for row in vectors) if scale else vectors;tensor=tuple(fsum((w*row[a])*row[b] for w,row in zip(weights,normalized)) for a,b in pairs);eigenvalues=_eigenvalues(tensor);largest=eigenvalues[0];eigenvalues=tuple(v if v>=eigen_tolerance*largest else 0. for v in eigenvalues);total=fsum(eigenvalues)
    anisotropy=1.5*fsum((v/total-1/3)**2 for v in eigenvalues) if total else 0.;anisotropy=min(1.,max(0.,anisotropy));asphericity=eigenvalues[0]-.5*(eigenvalues[1]+eigenvalues[2]);acylindricity=eigenvalues[1]-eigenvalues[2];radius=scale*sqrt(fsum(tensor[:3]));dimensional=tuple((v*scale)*scale for v in (*tensor,*eigenvalues,asphericity,acylindricity))
    if not all(map(isfinite,(*center,radius,*dimensional))):raise ValueError('gyration moments are not representable')
    return Gyration(tuple(state.ids[i] for i in indices),mass,center,radius,dimensional[:6],dimensional[6:9],dimensional[9],dimensional[10],anisotropy)
