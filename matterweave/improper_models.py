"""Typed CVFF torsions and umbrella/Fourier inversion energies."""

from dataclasses import dataclass
from math import cos,fsum,hypot,isfinite,pi,sin
from numbers import Integral

from .core import Evaluation,particle_type
from .interactions import _number
from .potentials import _VirialPotential,_torsion
from .pressure import _add_outer


def _dot(a,b):return fsum(x*y for x,y in zip(a,b))


def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def _inversion(a,b,c):
    ra,rb,rc=hypot(*a),hypot(*b),hypot(*c)
    if not min(ra,rb,rc)>0 or not all(map(isfinite,(ra,rb,rc))):
        raise ValueError('inversion arms require positive finite lengths')
    ua,ub,uc=(tuple(x/r for x in arm) for arm,r in zip((a,b,c),(ra,rb,rc)))
    normal=_cross(ua,ub);length=hypot(*normal)
    if not length:raise ValueError('inversion requires a defined plane')
    normal=tuple(x/length for x in normal)
    t=max(-1.,min(1.,_dot(normal,uc)))
    transverse=hypot(*_cross(normal,uc))
    projection=_dot(uc,tuple(x+y for x,y in zip(ua,ub)))
    sign=-1. if projection>0 else 1.
    gn=tuple(x-t*y for x,y in zip(uc,normal))
    ga=tuple(x/(ra*length) for x in _cross(ub,gn))
    gb=tuple(x/(rb*length) for x in _cross(gn,ua))
    gc=tuple((x-t*y)/rc for x,y in zip(normal,uc))
    return t,transverse,sign,projection,(ga,gb,gc)


class _Impropers(_VirialPotential):
    def __post_init__(self):
        params,normalized={},[]
        for row in self.coefficients:
            if not row:raise ValueError('improper coefficients require a type and parameters')
            label=particle_type(row[0])
            if label in params:raise ValueError('duplicate improper coefficient type')
            values=tuple(row[1:])
            for value in values:_number(value,'improper coefficient')
            if self.form=='cvff':
                if (len(values)!=3 or not isinstance(values[1],Integral) or values[1] not in (-1,1)
                        or not isinstance(values[2],Integral) or not 0<=values[2]<=6):
                    raise ValueError('CVFF requires K, integer sign -1/+1 and integer multiplicity 0 through 6')
                values=(float(values[0]),int(values[1]),int(values[2]))
            elif self.form=='umbrella':
                if len(values)!=2 or not 0<=values[1]<pi:
                    raise ValueError('umbrella requires K and omega0 in radians from zero up to pi, excluding pi')
                values=tuple(map(float,values))
                if values[1] and not isfinite((values[0]/sin(values[1]))/sin(values[1])):
                    raise ValueError('umbrella stiffness divided by sin(omega0)^2 exceeds the finite range')
            else:
                if len(values)==4:values+= (1,)
                if len(values)!=5 or not isinstance(values[-1],Integral) or values[-1] not in (0,1):
                    raise ValueError('Fourier inversion requires K, C0, C1, C2 and optional integer all=0/1')
                values=tuple(map(float,values[:-1]))+(int(values[-1]),)
            _number(values[0],'improper stiffness',nonnegative=True)
            params[label]=values;normalized.append((label,*values))
        topology,seen=[],set()
        for row in self.impropers:
            if len(row)!=5:raise ValueError('typed impropers require four particle IDs followed by a type')
            group=tuple(row[:4]);label=particle_type(row[-1])
            if any(isinstance(i,bool) or not isinstance(i,Integral) for i in group) or len(set(group))!=4:
                raise ValueError('improper topology requires four distinct integer particle IDs')
            group=tuple(map(int,group))
            if label not in params:raise ValueError('missing coefficients for improper type '+str(label))
            # Reversing a CVFF dihedral preserves its cosine. Inversion
            # retains its first center and fourth axis: only plane atoms
            # two/three can be exchanged without changing the geometry.
            equivalent=group[::-1] if self.form=='cvff' else (group[0],group[2],group[1],group[3])
            key=min(group,equivalent)
            if key in seen:raise ValueError('duplicate improper topology')
            seen.add(key);topology.append((*group,label))
        object.__setattr__(self,'impropers',tuple(topology))
        object.__setattr__(self,'coefficients',tuple(normalized))
        object.__setattr__(self,'_params',params)

    def _law(self,values,t,s,sign,projection):
        k=values[0]
        if self.form=='umbrella':
            target=values[1];center=0. if target==pi/2 else cos(target)
            scale=(k/sin(target))/sin(target) if target else 0.
            linear=-k if not target else -scale*center
            if not linear:return (.5*scale*s)*s,-scale*t
        else:
            _,c0,c1,c2,_=values
            linear=k*c1
            if not linear:return k*(c0+c2*(2*s*s-1)),-4*k*c2*t
        # Terms even in cos(omega) have a smooth polynomial limit at a
        # perpendicular axis and do not need an arbitrary hemisphere.
        if not projection:
            raise ValueError('inversion energy has an undefined force on its hemisphere boundary')
        if not s:
            raise ValueError('inversion force is undefined at a perpendicular-axis cusp')
        value=sign*s
        dsdt=-sign*t/s
        if self.form=='umbrella':
            if not target:
                return k*(t*t/(1+s) if sign>0 else 1+s),-k*dsdt
            difference=value-center
            return (.5*scale*difference)*difference,scale*difference*dsdt
        return k*(c0+c1*value+c2*(2*s*s-1)),linear*dsdt-4*k*c2*t

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)}
        forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        for row in self.impropers:
            try:i,j,k,l=(index[pid] for pid in row[:4])
            except KeyError as exc:raise ValueError('unknown improper particle ID') from exc
            values=self._params[row[-1]]
            if self.form=='cvff':
                stiffness,sign,multiplicity=values
                left,axis,right=state.displacement(i,j),state.displacement(k,j),state.displacement(l,k)
                energy,additions=_torsion(left,axis,right,((stiffness,multiplicity,0. if sign==1 else pi),))
                energies.append(energy)
                for particle,force in zip((i,j,k,l),additions):
                    for a,f in enumerate(force):forces[particle][a]+=f
                if tally is not None:
                    _add_outer(tally,left,additions[0]);_add_outer(tally,axis,additions[2])
                    _add_outer(tally,tuple(a+b for a,b in zip(axis,right)),additions[3])
                continue
            if not values[0]:continue
            if self.form=='fourier' and values[2]==values[3]==0.:
                energies.append(values[0]*values[1]*(3 if values[-1] else 1));continue
            groups=((j,k,l),)
            if self.form=='fourier' and values[-1]:groups+=((l,j,k),(k,l,j))
            for neighbors in groups:
                arms=tuple(state.displacement(n,i) for n in neighbors)
                t,s,sign,projection,gradients=_inversion(*arms)
                energy,derivative=self._law(values,t,s,sign,projection);energies.append(energy)
                for neighbor,arm,gradient in zip(neighbors,arms,gradients):
                    force=tuple(-derivative*g for g in gradient)
                    for a,f in enumerate(force):forces[neighbor][a]+=f;forces[i][a]-=f
                    if tally is not None:_add_outer(tally,arm,force)
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('improper energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class CVFFImpropers(_Impropers):
    """Typed plane torsions: coefficients (type,K,d,n), E=K*(1+d*cos(n*phi))."""
    impropers: tuple
    coefficients: tuple
    form='cvff'


@dataclass(frozen=True)
class UmbrellaImpropers(_Impropers):
    """First atom is the center; fourth is the axis. Coefficients (type,K,omega0)."""
    impropers: tuple
    coefficients: tuple
    form='umbrella'


@dataclass(frozen=True)
class FourierImpropers(_Impropers):
    """Inversion coefficients (type,K,C0,C1,C2[,all]); default all=1 sums three axes."""
    impropers: tuple
    coefficients: tuple
    form='fourier'
