"""Complete COMB energy graph with analytic charge and Cartesian derivatives."""

from math import cos,erfc,exp as real_exp,fsum,log,pi,sin,sqrt as real_sqrt

from .differentiation import Scalar,compose,dot,exp,sqrt,value
from .neighbors import neighbor_pairs
from .streitz import erf_over_r,slater_integral


def total(terms):
    return compose(fsum(value(x) for x in terms),terms,(1.,)*len(terms))


def sine(x):
    return compose(sin(value(x)),(x,),(cos(value(x)),))


def absolute_power(x,n):
    if not value(x):return 0.
    return (x if value(x)>0 else -x)**n


def cutoff(r,p):
    if value(r)<=p.bigr-p.bigd:return 1.
    if value(r)>=p.short:return 0.
    return .5*(1-sine(pi*(r-p.bigr)/(2*p.bigd)))


def cosine_switch(r,low,high,before,after):
    if value(r)<low:return before
    if value(r)>high:return after
    # Both source oxide windows use this decreasing cosine inside the interval.
    x=pi*(r-low)/(high-low)
    return compose(.5*(1+cos(value(x))),(x,),(-.5*sin(value(x)),))


def amplitudes(p,qi,qj):
    def atomic(side,q):
        D=getattr(p,'DU'+side)+absolute_power(getattr(p,'bD'+side)*(getattr(p,'QU'+side)-q),getattr(p,'nD'+side))
        A=getattr(p,'biga'+side)*exp(getattr(p,'lam1'+side)*D)
        B=getattr(p,'bigb'+side)*exp(getattr(p,'lam2'+side)*D)*(getattr(p,'aB'+side)-
            (getattr(p,'bB'+side)*(q-getattr(p,'Qo'+side)))**10)
        return A,B
    Ai,Bi=atomic('1',qi);Aj,Bj=atomic('2',qj)
    A=sqrt(Ai*Aj)*p.romiga if value(Ai)>0 and value(Aj)>0 else 0.
    B=sqrt(Bi*Bj)*p.romigb if value(Bi)>0 and value(Bj)>0 else 0.
    return A,B


def bond_order(zeta,p):
    x=p.beta*zeta
    if value(x)<=0:return 1.
    logarithm=log(value(x))
    if logarithm>p.lc1:return x**-.5
    if logarithm>p.lc2:return (1-x**(-p.powern)/(2*p.powern))*x**-.5
    if logarithm < -p.lc1:return 1.
    if logarithm < -p.lc2:return 1-x**p.powern/(2*p.powern)
    return (1+x**p.powern)**(-1/(2*p.powern))


def long_kernel(model,first,second,r):
    radius=value(r)
    v,d=slater_integral(first,second,radius)
    e,de=erf_over_r(model.alpha,radius)
    edge,dedge=model._slater_edges[tuple(sorted((first,second)))]
    value_=v-e-model._point_edge-edge-(radius-model._overlap_cutoff)*dedge
    derivative=d-de-dedge
    if model.coulomb_mode=='force_shift':
        value_+=.5*model._point_force*(radius*radius-model._coulomb_cutoff**2)
        derivative+=model._point_force*radius
    return compose(value_,(r,),(derivative,))


class Environment:
    def __init__(self,model,state,geometry=False):
        self.model,self.state=model,state
        try:self.labels=tuple(model._labels[t] for t in state.types)
        except KeyError as exc:raise ValueError('particle type has no COMB element mapping') from exc
        self.tape,self.leaves,self.short,self.long,self.constants=[],[],[],[],[]
        self.radii,self.vectors={},{}
        neighbors=[[] for _ in state.ids]
        for i,j,delta,squared in neighbor_pairs(state,model.cutoff):
            a,b=self.labels[i],self.labels[j]
            if a is None or b is None:continue
            if not squared:raise ValueError('COMB does not allow overlapping included atomic centers')
            if geometry:
                vector=tuple(Scalar(float(x),self.tape) for x in delta)
                radius=compose(real_sqrt(squared),vector,tuple(x/real_sqrt(squared) for x in delta))
                self.leaves.append((i,j,delta,vector))
            else:vector,radius=delta,real_sqrt(squared)
            self.vectors[i,j],self.vectors[j,i]=vector,tuple(-x for x in vector)
            self.radii[i,j]=self.radii[j,i]=radius
            if value(radius)<=model._short_cutoff:
                neighbors[i].append(j);neighbors[j].append(i)
            p,q=model._params[a,b,b],model._params[b,a,a]
            factor=.5*(int(value(radius)<=p.coulcut)+int(value(radius)<=q.coulcut))
            if factor:
                kernel=factor*model.coupling*long_kernel(model,p.esm1,q.esm1,radius)
                self.long.append((i,j,kernel,0.,None))
            for first,second,param in ((i,j,p),(j,i,q)):
                if value(radius)<=param.coulcut:
                    rc=param.coulcut
                    rf=.5*(radius**-5-rc**-5+5*(radius-rc)/rc**6)
                    self.long.append((first,second,0.,rf,param))
        self.atomic={i:model._params[a,a,a] for i,a in enumerate(self.labels) if a is not None}
        for i,a in enumerate(self.labels):
            if a is None:continue
            coordination=0
            if model._coordination_correction:
                coordination=sum(model._params[a,self.labels[j],self.labels[j]].hfocor>0 and
                    value(self.radii[i,j])<=model._params[a,self.labels[j],self.labels[j]].bound for j in neighbors[i])
            for j in neighbors[i]:
                b=self.labels[j];p=model._params[a,b,b];r=self.radii[i,j]
                if value(r)>p.bound:continue
                fc=cutoff(r,p)
                additional=0.
                if p.addrep>0:
                    if not model._coordination_correction:additional=p.addrep*(1-r/p.short)**2
                    else:
                        first=cosine_switch(r,1.89350,1.94350,0.,1.)
                        second=cosine_switch(r,2.51350,2.56350,1.,0.)
                        x=(2.22850-r)/(2.22850-1.89350)
                        additional=first*second*p.addrep*(50*x**4-30*x*x+4.5)/8
                zeta=0.
                for k in neighbors[i]:
                    if k==j:continue
                    c=self.labels[k];triple=model._params[a,b,c];rk=self.radii[i,k]
                    if value(rk)>triple.bound or value(r)>triple.short:continue
                    cosine=dot(self.vectors[j,i],self.vectors[k,i])/(r*rk)
                    angular=(1+triple.c**2/triple.d**2-triple.c**2/(triple.d**2+(triple.h-cosine)**2)
                             if triple.c else 1.)
                    argument=(triple.rlm2*(r-rk))**int(triple.powerm)
                    weight=1e30 if value(argument)>69.0776 else 0. if value(argument)<-69.0776 else exp(argument)
                    zeta+=cutoff(rk,triple)*angular*weight
                    if triple.aconf>1e-6 or triple.plp1>1e-6 or triple.plp3>1e-6 or triple.plp6>1e-6:
                        angular_energy=0.
                        if triple.plp1>1e-6 or triple.plp3>1e-6 or triple.plp6>1e-6:
                            c2=cosine*cosine
                            angular_energy=triple.plp1*cosine+.5*triple.plp3*(5*c2*cosine-3*cosine)+\
                                triple.plp6*(231*c2**3-315*c2*c2+105*c2-5)/16
                        if triple.aconf>1e-4:
                            difference=cosine-cos(triple.a123*pi/180)
                            angular_energy+=triple.aconf*(difference*difference if triple.hfocor>=0 else 4-difference*difference)
                        self.constants.append(.5*cutoff(r,triple)*cutoff(rk,triple)*angular_energy)
                repulsion=.5*fc*exp(-p.rlm1*r)*(1+additional)
                attraction=-.5*fc*exp(-p.rlm2*r)*bond_order(zeta,p)
                A0,B0=amplitudes(p,0.,0.)
                self.short.append((i,j,p,repulsion,attraction,A0,B0))
                if model._coordination_correction and coordination>=8:
                    n=coordination-7
                    self.constants.append(fc*p.hfocor*n/(1+real_exp(.1*n)))

    def energy(self,charges,anchored=False):
        terms=[] if anchored else list(self.constants)
        for i,p in self.atomic.items():
            q=charges[i]
            terms.append(q*(p.chi+q*(p.dj+self.model._self_correction+q*(p.dk+q*(p.dl+q*q*p.dm)))))
            terms.append(-q*dot(self.model.field,self.state.positions[i]))
            low,high=.9*p.QL1,.9*p.QU1
            if value(q)<low:terms.append(1000*(q-low)**4)
            if value(q)>high:terms.append(1000*(q-high)**4)
        for i,j,p,repulsion,attraction,A0,B0 in self.short:
            A,B=amplitudes(p,charges[i],charges[j])
            terms.append(repulsion*(A-A0 if anchored else A))
            terms.append(attraction*(B-B0 if anchored else B))
        for i,j,kernel,radial,p in self.long:
            if p is None:terms.append(kernel*charges[i]*charges[j])
            else:
                qi,qj=charges[i],charges[j]
                terms.append(radial*(qj*(p.cmn1+qj*p.cmn2)+qi*(p.cml1+qi*p.cml2)))
        return total(terms)
