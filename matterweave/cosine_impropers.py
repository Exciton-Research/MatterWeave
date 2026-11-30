"""Source cossq pair-vector and ring three-angle improper interactions."""

from dataclasses import dataclass
from itertools import combinations
from math import cos,fsum,hypot,isfinite,pi,sin
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number,_Typed
from .pressure import _add_outer


def _unit(vector):
    length=hypot(*vector)
    if not length:raise ValueError('cosine improper has a zero-length arm')
    return tuple(v/length for v in vector),length


class _CosineImpropers(_Typed):
    def __post_init__(self):
        parameters={};coefficients=[]
        for row in self.coefficients:
            if len(row)!=3:raise ValueError('cosine improper coefficients require type, stiffness and reference radians')
            label=particle_type(row[0])
            if label in parameters:raise ValueError('duplicate cosine improper type')
            for value in row[1:]:_number(value,'cosine improper coefficient')
            parameters[label]=tuple(map(float,row[1:]));coefficients.append((label,*parameters[label]))
        topology=[];seen=set()
        for row in self.impropers:
            if len(row)!=5:raise ValueError('cosine impropers require four particle IDs and a type')
            ids=row[:4];label=particle_type(row[-1])
            if any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=4:
                raise ValueError('cosine impropers require four distinct integer particle IDs')
            ids=tuple(map(int,ids));i,j,k,l=ids
            key=(j,*sorted((i,k,l))) if self.form=='ring' else min(ids,ids[::-1],(k,l,i,j),(j,i,l,k))
            if key in seen:raise ValueError('duplicate equivalent cosine improper')
            if label not in parameters:raise ValueError('missing cosine improper type coefficients')
            seen.add(key);topology.append((*ids,label))
        object.__setattr__(self,'impropers',tuple(topology));object.__setattr__(self,'coefficients',tuple(coefficients))
        object.__setattr__(self,'_params',MappingProxyType(parameters))

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)};forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        for first,second,third,fourth,label in self.impropers:
            if any(pid not in index for pid in (first,second,third,fourth)):raise ValueError('unknown cosine improper particle ID')
            k,target=self._params[label]
            if not k:continue
            i,j,m,l=(index[pid] for pid in (first,second,third,fourth))
            if self.form=='ring':
                outer=(i,m,l);arms=[state.displacement(pid,j) for pid in outer];normalized=[_unit(arm) for arm in arms]
                pairs=[]
                for a,b in combinations(range(3),2):
                    u,ra=normalized[a];v,rb=normalized[b];c=max(-1.,min(1.,fsum(x*y for x,y in zip(u,v))))
                    pairs.append((a,b,u,v,ra,rb,c))
                # Source uses one incoming and one outgoing vector for each
                # angle: its cosine is the negative of the central-arm cosine.
                delta=-fsum(pair[-1] for pair in pairs)-3*cos(target)
                energies.append(k*delta**6/6);derivative=k*delta**5;local=[[0.,0.,0.] for _ in outer]
                for a,b,u,v,ra,rb,c in pairs:
                    for axis in range(3):
                        local[a][axis]+=derivative*((v[axis]-c*u[axis])/ra)
                        local[b][axis]+=derivative*((u[axis]-c*v[axis])/rb)
                for pid,arm,force in zip(outer,arms,local):
                    for axis in range(3):forces[pid][axis]+=force[axis];forces[j][axis]-=force[axis]
                    if tally is not None:_add_outer(tally,arm,force)
            else:
                a,b=state.displacement(j,i),state.displacement(l,m);u,ra=_unit(a);v,rb=_unit(b)
                c=max(-1.,min(1.,fsum(x*y for x,y in zip(u,v))))
                s=hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
                phase=target%pi
                if abs(target)<=4*pi and phase==0.:energy=.5*k*c*c;derivative=k*c
                elif abs(target)<=4*pi and phase==pi/2:energy=.5*k*s*s;derivative=-k*c
                else:
                    shifted_cosine=c*cos(target)+s*sin(target);shifted_sine=s*cos(target)-c*sin(target)
                    if not s:raise ValueError('cossq improper force is undefined for a nonstationary collinear pair')
                    energy=.5*k*shifted_cosine**2;derivative=k*shifted_cosine*shifted_sine/s
                energies.append(energy)
                fi=tuple(derivative*((y-c*x)/ra) for x,y in zip(u,v));fm=tuple(derivative*((x-c*y)/rb) for x,y in zip(u,v))
                for axis in range(3):
                    forces[i][axis]+=fi[axis];forces[j][axis]-=fi[axis];forces[m][axis]+=fm[axis];forces[l][axis]-=fm[axis]
                if tally is not None:_add_outer(tally,a,tuple(-v for v in fi));_add_outer(tally,b,tuple(-v for v in fm))
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):raise ValueError('cosine improper energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class CosineSquaredImpropers(_CosineImpropers):
    """Source cossq: .5*K*cos(angle(xj-xi,xl-xk)-chi0)^2."""
    impropers: tuple
    coefficients: tuple
    form='cossq'


@dataclass(frozen=True)
class RingImpropers(_CosineImpropers):
    """Source ring, central second atom; incoming/outgoing cosine sum to sixth power."""
    impropers: tuple
    coefficients: tuple
    form='ring'
