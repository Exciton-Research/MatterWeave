"""Coupled torsion/bend expansions, including smooth sine-weighted limits."""

from dataclasses import dataclass
from math import atan2,cos,fsum,hypot,isfinite,pi,sin
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number,_Typed
from .pressure import _add_outer


def _dot(a,b):return fsum(x*y for x,y in zip(a,b))
def _cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def _factor(q,n,shift,offset):
    if not n:return offset-1.,0.
    argument=n*(q-shift);c=cos(argument);s=sin(argument)
    if abs(q)<=2*pi and abs(shift)<=4*pi:
        units=(q-shift)/(pi/2);turns=n*units/2
        if units.is_integer() and isfinite(turns) and turns.is_integer():
            return offset-(1. if int(turns)%2==0 else -1.),0.
    value=(offset-1.)+2*sin(argument/2)**2 if c>=0. else (offset+1.)-2*cos(argument/2)**2
    return value,n*s


def _regularized(row):
    _,n,_,_,l,b,v,m,c,w=row
    return abs(n)==1. and abs(l)==1. and abs(m)==1. and b in (-pi/2,pi/2) and c in (-pi/2,pi/2) and not v and not w


def _single_regularized(row,s1,s2,theta1,theta2):
    amplitude,n,a,offset,l,b,v,m,c,w=row
    if abs(n)!=1. or offset:return None
    if not s1 and s2 and abs(l)==1. and b in (-pi/2,pi/2) and not v:
        return (-amplitude,n,a,0.,l,b,0.,1.,pi/2,0.),_factor(theta2,m,c,w)[0]/s2
    if not s2 and s1 and abs(m)==1. and c in (-pi/2,pi/2) and not w:
        return (-amplitude,n,a,0.,1.,pi/2,0.,m,c,0.),_factor(theta1,l,b,v)[0]/s1
    return None


def _regularized_law(row,u,v,w,lengths,n1,n2,s1,s2,phi):
    amplitude,_,shift,offset,_,b,_,_,c,_=row;amplitude*=sin(b)*sin(c)
    ca,sa=cos(shift),sin(shift);uv,wv=_dot(u,v),_dot(w,v)
    correlation=_dot(n1,n2);triple=_dot(n1,w);product=s1*s2
    energy=amplitude*(offset*product-ca*correlation-sa*triple)
    if phi is not None:energy=amplitude*product*_factor(phi,1.,shift,offset)[0]
    # Derivatives with respect to the three unit bond vectors.
    gu=[-amplitude*(ca*(z-wv*y)+sa*t) for y,z,t in zip(v,w,_cross(w,v))]
    gv=[amplitude*(ca*(wv*x+uv*z)-sa*t) for x,z,t in zip(u,w,_cross(u,w))]
    gw=[-amplitude*(ca*(x-uv*y)+sa*t) for x,y,t in zip(u,v,n1)]
    if offset:
        if not s1 or not s2:
            if s1 or s2:raise ValueError('spherical sine-weighted constant term has a collinear cusp')
        else:
            scale=amplitude*offset
            for axis in range(3):
                gu[axis]+=scale*s2/s1*(u[axis]-uv*v[axis])
                gw[axis]+=scale*s1/s2*(w[axis]-wv*v[axis])
                gv[axis]+=scale*(s2/s1*(v[axis]-uv*u[axis])+s1/s2*(v[axis]-wv*w[axis]))
    gradients=[]
    for vector,gradient,length in zip((u,v,w),(gu,gv,gw),lengths):
        projection=_dot(vector,gradient);gradients.append(tuple((g-projection*x)/length for g,x in zip(gradient,vector)))
    return energy,gradients


@dataclass(frozen=True)
class SphericalDihedrals(_Typed):
    """Coefficients (type,terms), ten values per term: C,K,a,u,L,b,v,M,c,w.

    E=sum C*[u-cos(K*(phi-a))]*[v-cos(L*(theta1-b))]*
          [w-cos(M*(theta2-c))]. Angles use radians; phi is in [0,2*pi).
    """
    dihedrals: tuple
    coefficients: tuple

    def __post_init__(self):
        parameters={};coefficients=[]
        for row in self.coefficients:
            if len(row)!=2:raise ValueError('spherical coefficients require type and a list of terms')
            label=particle_type(row[0])
            if label in parameters:raise ValueError('duplicate spherical dihedral coefficient type')
            terms=[]
            for term in row[1]:
                if len(term)!=10:raise ValueError('spherical dihedral terms require ten coefficients')
                for value in term:_number(value,'spherical dihedral coefficient')
                terms.append(tuple(map(float,term)))
            if not terms:raise ValueError('spherical dihedrals require at least one term')
            parameters[label]=tuple(terms);coefficients.append((label,tuple(terms)))
        topology=[];seen=set()
        for row in self.dihedrals:
            if len(row)!=5:raise ValueError('spherical topology requires four particle IDs and a type')
            group=row[:4];label=particle_type(row[-1])
            if any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in group) or len(set(group))!=4:
                raise ValueError('spherical dihedrals require four distinct integer particle IDs')
            group=tuple(map(int,group))
            if group in seen:raise ValueError('duplicate ordered spherical dihedral')
            if label not in parameters:raise ValueError('missing spherical dihedral coefficients')
            seen.add(group);topology.append((*group,label))
        object.__setattr__(self,'dihedrals',tuple(topology));object.__setattr__(self,'coefficients',tuple(coefficients))
        object.__setattr__(self,'_params',MappingProxyType(parameters))

    def _evaluate(self,state,tally):
        indices={pid:i for i,pid in enumerate(state.ids)};forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        for first,second,third,fourth,label in self.dihedrals:
            if any(pid not in indices for pid in (first,second,third,fourth)):raise ValueError('unknown spherical dihedral particle ID')
            i,j,k,l=(indices[pid] for pid in (first,second,third,fourth));rows=self._params[label]
            active=[]
            for row in rows:
                if not row[0] or any(not row[a] and row[a+2]==1. for a in (1,4,7)):continue
                if not any(row[a] for a in (1,4,7)):
                    energies.append(row[0]*(row[3]-1)*(row[6]-1)*(row[9]-1));continue
                active.append(row)
            if not active:continue
            arms=(state.displacement(i,j),state.displacement(k,j),state.displacement(l,k));lengths=tuple(hypot(*a) for a in arms)
            if not min(lengths):raise ValueError('active spherical dihedrals require nonzero bond lengths')
            u,v,w=(tuple(x/r for x in arm) for arm,r in zip(arms,lengths));ra,rb,rc=lengths
            n1,n2=_cross(v,u),_cross(v,w);s1,s2=hypot(*n1),hypot(*n2)
            c1,cw=max(-1.,min(1.,_dot(u,v))),max(-1.,min(1.,_dot(w,v)))
            theta1,theta2=atan2(s1,c1),atan2(s2,-cw);phi=None
            if s1 and s2:
                normal1,normal2=tuple(x/s1 for x in n1),tuple(x/s2 for x in n2)
                phi=atan2(_dot(normal1,w)/s2,_dot(normal1,normal2))%(2*pi)
            gradients=[[0.,0.,0.] for _ in arms]
            for row in active:
                single=_single_regularized(row,s1,s2,theta1,theta2) if phi is None else None
                if _regularized(row) or single is not None:
                    regular,scale=single if single is not None else (row,1.)
                    energy,addition=_regularized_law(regular,u,v,w,lengths,n1,n2,s1,s2,phi)
                    energies.append(scale*energy)
                    for target,values in zip(gradients,addition):
                        for axis,value in enumerate(values):target[axis]+=scale*value
                    continue
                amplitude,n,a,offset,l1,b,v1,m,c,w1=row
                q1,d1=_factor(theta1,l1,b,v1);q2,d2=_factor(theta2,m,c,w1)
                if phi is None and ((not q1 and not d1) or (not q2 and not d2) or (not q1 and not q2)):continue
                if n and phi is None:raise ValueError('spherical torsion requires defined planes unless its coupled limit is smooth')
                if n and not n.is_integer() and phi==0.:raise ValueError('fractional spherical torsion has an undefined force at its periodic branch')
                qp,dp=_factor(phi or 0.,n,a,offset);energies.append(amplitude*qp*q1*q2)
                p,t1,t2=amplitude*dp*q1*q2,amplitude*qp*d1*q2,amplitude*qp*q1*d2
                if t1 and not s1:raise ValueError('spherical first bend has a nonstationary collinear cusp')
                if t2 and not s2:raise ValueError('spherical second bend has a nonstationary collinear cusp')
                for axis in range(3):
                    if p:
                        gradients[0][axis]-=(p/ra/s1)*normal1[axis]
                        gradients[2][axis]+=(p/rc/s2)*normal2[axis]
                        gradients[1][axis]+=(p/rb/s1)*c1*normal1[axis]-(p/rb/s2)*cw*normal2[axis]
                    if t1:
                        gradients[0][axis]-=(t1/ra)*((v[axis]-c1*u[axis])/s1)
                        gradients[1][axis]-=(t1/rb)*((u[axis]-c1*v[axis])/s1)
                    if t2:
                        gradients[1][axis]+=(t2/rb)*((w[axis]-cw*v[axis])/s2)
                        gradients[2][axis]+=(t2/rc)*((v[axis]-cw*w[axis])/s2)
            ga,gb,gc=gradients
            for axis in range(3):
                forces[i][axis]-=ga[axis];forces[j][axis]+=ga[axis]+gb[axis]
                forces[k][axis]+=gc[axis]-gb[axis];forces[l][axis]-=gc[axis]
            if tally is not None:
                for arm,gradient in zip(arms,gradients):_add_outer(tally,arm,tuple(-x for x in gradient))
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):raise ValueError('spherical dihedral energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))
