"""Conservative third-generation COMB energy graph and image-free environments."""

from math import comb,exp as real_exp,expm1,log1p,sqrt as real_sqrt

from .comb_energy import absolute_power,total
from .differentiation import Scalar,clamp,compose,cross,dot,exp,sqrt,switch,value
from .neighbors import neighbor_pairs
from .streitz import erf_over_r,point_density,slater_integral


def cutoff(r,p):
    return switch(r,p.bigr-p.bigd,p.short) if p.bigd else (1. if value(r)<p.bigr else 0.)


def power(x,n):
    if value(x)<0 and n!=int(n):
        raise ValueError('COMB3 fractional bond powers require a nonnegative environment sum')
    return x if n==1 else 0. if value(x)==0 else x**n


def polynomial(coefficients,x):
    result=0.
    for c in reversed(coefficients):result=result*x+c
    return result


def factors(p,q,qi,qj):
    di=p.DU+absolute_power(p.bD*(p.QU-qi),p.nD)
    dj=q.DU+absolute_power(q.bD*(q.QU-qj),q.nD)
    rep=exp(.5*(p.lami*di+q.lami*dj))
    yi=p.aB-(p.bB*(qi-p.Qo))**10;yj=q.aB-(q.bB*(qj-q.Qo))**10
    product=yi*yj
    att=sqrt(product)*exp(.5*(p.alfi*di+q.alfi*dj)) if value(product)>0 else 0.
    return rep,att


def factor_differences(p,q,qi,qj):
    # Compute changes from neutral amplitudes before adding their large
    # constants. This keeps line-search energy differences resolved after
    # chemical potentials have converged to nearly the same value.
    def shape(param,charge):
        v=value(charge);base=abs(param.bD*param.QU)**param.nD
        if v<param.QU:
            logarithm=log1p(-v/param.QU)
            difference=base*expm1(param.nD*logarithm)
            derivative=-base*param.nD/param.QU*real_exp((param.nD-1)*logarithm)
            d=compose(difference,(charge,),(derivative,))
        else:d=absolute_power(param.bD*(param.QU-charge),param.nD)-base
        y0=param.aB-(-param.bB*param.Qo)**10
        dy=-param.bB**10*sum(comb(10,k)*charge**k*(-param.Qo)**(10-k) for k in range(1,11))
        return param.DU+base,d,y0,dy
    di,ddi,yi,dyi=shape(p,qi);dj,ddj,yj,dyj=shape(q,qj)
    delta=.5*(p.lami*ddi+q.lami*ddj)
    rep0=real_exp(.5*(p.lami*di+q.lami*dj))
    rep=rep0*compose(expm1(value(delta)),(delta,),(real_exp(value(delta)),))
    product0=yi*yj;change=yi*dyj+yj*dyi+dyi*dyj
    product=product0+change;exp0=real_exp(.5*(p.alfi*di+q.alfi*dj));root0=real_sqrt(product0)
    if value(product)<=0:return rep,-exp0*root0
    root=sqrt(product);delta_root=change/(root+root0)
    delta=.5*(p.alfi*ddi+q.alfi*ddj)
    em1=compose(expm1(value(delta)),(delta,),(real_exp(value(delta)),))
    return rep,exp0*(root0*em1+delta_root*exp(delta))


def electrostatic_kernels(model,p,q,zi,zj,r):
    rv=value(r);rc=model._coulomb_cutoff
    v,d=slater_integral(p.esm,q.esm,rv)
    edge,de=model._slater_edges[tuple(sorted((p.esm,q.esm)))]
    smooth,dsmooth=erf_over_r(model.alpha,rv)
    energy=v-smooth-model._point_edge-edge-(rv-rc)*de
    derivative=d-dsmooth-de
    if model.coulomb_mode=='force_shift':
        energy+=.5*model._point_force*(rv*rv-rc*rc);derivative+=model._point_force*rv
    pair=compose(energy,(r,),(derivative,))
    cores=[]
    for z in (zi,zj):
        core,dcore=point_density(z,rv);e=real_exp(-2*z*rc)
        shift=-e*(z+1/rc);ds=e*(2*z*z+2*z/rc+1/rc**2)
        cores.append(compose(core-v-shift+edge-(rv-rc)*(ds-de),(r,),(dcore-d-ds+de,)))
    return pair,*cores


def field_kernels(p,r):
    kernels=[]
    for n,soft in ((3,p.pcmn1),(5,p.pcmn2)):
        rc=p.coulcut;edge=rc**n/(rc**(2*n)+soft**n)
        slope=n*edge/rc-2*n*rc**(n-1)*edge*edge
        kernels.append(r**n/(r**(2*n)+soft**n)-edge-(r-rc)*slope)
    return tuple(kernels)


def dispersion(p,r,rc):
    if not p.vdwflag:return 0.
    inner=p.short if p.vdwflag==1 else p.bigr-p.bigd
    outer=.95*p.vsig
    if value(r)<=inner:return 0.
    def tail(x):
        return p.veps*(p.vsig**12*(x**-12-rc**-12+12*(x-rc)/rc**13)-
            p.vsig**6*(x**-6-rc**-6+6*(x-rc)/rc**7))
    if value(r)>=outer:return tail(r)
    edge=tail(outer)
    slope=p.veps*(p.vsig**12*(-12*outer**-13+12*rc**-13)-p.vsig**6*(-6*outer**-7+6*rc**-7))
    width=outer-inner;c2=(3*edge/width-slope)/width;c3=(edge/width**2-c2)/width
    distance=r-inner
    return distance*distance*(c2+c3*distance)


class Environment:
    def __init__(self,model,state,geometry=False):
        self.model,self.state=model,state
        try:self.labels=tuple(model._labels[t] for t in state.types)
        except KeyError as exc:raise ValueError('particle type has no COMB3 element mapping') from exc
        self.tape,self.leaves,self.constants,self.short,self.long=[],[],[],[],[]
        self.radii,self.vectors={},{};neighbors=[[] for _ in state.ids];pairs=[]
        for i,j,delta,squared in neighbor_pairs(state,model.cutoff):
            a,b=self.labels[i],self.labels[j]
            if a is None or b is None:continue
            if not squared:raise ValueError('COMB3 does not allow overlapping included centers')
            if geometry:
                vector=tuple(Scalar(float(x),self.tape) for x in delta)
                rv=real_sqrt(squared);r=compose(rv,vector,tuple(x/rv for x in delta))
                self.leaves.append((i,j,delta,vector))
            else:vector,r=delta,real_sqrt(squared)
            self.radii[i,j]=self.radii[j,i]=r
            self.vectors[i,j]=vector;self.vectors[j,i]=tuple(-x for x in vector)
            p,q=model._params[a,b,b],model._params[b,a,a]
            if value(r)<=model._short_cutoff:
                neighbors[i].append(j);neighbors[j].append(i)
            pairs.append((i,j,p,q,r))
        self.neighbors=tuple(tuple(row) for row in neighbors)
        self.atomic={i:model._params[a,a,a] for i,a in enumerate(self.labels) if a is not None}
        groups=[];coord=[]
        for i,a in enumerate(self.labels):
            sums=[0.,0.,0.]
            if a is not None:
                for j in neighbors[i]:
                    p=model._params[a,self.labels[j],self.labels[j]]
                    sums[int(p.jelementgp)-1]+=p.pcross*cutoff(self.radii[i,j],p)
            groups.append(tuple(sums));coord.append(sum(sums))
        self.groups,self.coordination=tuple(groups),tuple(coord)
        directed={}
        for i,a in enumerate(self.labels):
            if a is None:continue
            for j in neighbors[i]:
                b=self.labels[j];p=model._params[a,b,b];r=self.radii[i,j]
                if value(r)>p.short:continue
                zeta=0.;conjugate=0.
                for k in neighbors[i]:
                    if k==j:continue
                    c=self.labels[k];triple=model._params[a,b,c];pk=model._params[a,c,c];rk=self.radii[i,k]
                    if value(rk)>pk.short:continue
                    cosine=clamp(dot(self.vectors[j,i],self.vectors[k,i])/(r*rk),-1.,1.)
                    if value(r)<=triple.short:
                        argument=(triple.beta*(r-rk))**int(triple.powerm)
                        weight=1e30 if value(argument)>69.0776 else 0. if value(argument)<-69.0776 else exp(argument)
                        zeta+=cutoff(rk,pk)*self.angular(triple,cosine,coord[i])*weight
                    if p.rad_flag>0 and pk.ielementgp==pk.jelementgp==1:
                        reverse=model._params[c,a,a]
                        remainder=coord[k]-reverse.pcross*cutoff(rk,reverse)
                        lo,hi=model._library.cutoffs[2:4]
                        conjugate+=reverse.pcross*cutoff(rk,reverse)*switch(remainder,lo,hi)
                    swapped=model._params[a,c,b]
                    self.constants.append(.5*cutoff(r,triple)*cutoff(rk,swapped)*
                        polynomial(tuple(getattr(triple,'p6p'+str(n)) for n in range(7)),cosine))
                correction=self.coordination_correction(i,p,r)
                bond=power(clamp(1+power(zeta,p.powern)+correction,.1,float('inf')),-.5/p.powern)
                directed[i,j]=(bond,conjugate)
                self.constants.append(.5*cutoff(r,p)*sum(getattr(p,'p6p'+str(n)) for n in range(7)))
        for i,j,p,q,r in pairs:
            factor=.5*(int(value(r)<=p.coulcut)+int(value(r)<=q.coulcut))
            if factor:
                combined,core_i,core_j=electrostatic_kernels(model,p,q,self.atomic[i].esm,self.atomic[j].esm,r)
                kernel=factor*model.coupling*combined
                ci=self.curl(i,p);cj=self.curl(j,q)
                li=factor*model.coupling*cj*core_i
                lj=factor*model.coupling*ci*core_j
                fields=[]
                for first,second,pp,qq in ((i,j,p,q),(j,i,q,p)):
                    if value(r)<=pp.coulcut:
                        f3,f5=field_kernels(pp,r)
                        fields.append((first,second,.5*f3,.5*f5,pp,qq))
                self.long.append((i,j,kernel,li,lj,tuple(fields)))
                self.constants.append(.5*factor*(dispersion(p,r,model._coulomb_cutoff)+dispersion(q,r,model._coulomb_cutoff)))
            if value(r)>max(p.short,q.short):continue
            bp,cp=directed.get((i,j),(1.,0.));bq,cq=directed.get((j,i),(1.,0.))
            base=.5*(bp+bq)
            bij=base+self.radical(p,q,r,i,j,cp,cq)+self.torsion(p,q,r,i,j,cp,cq)
            bji=base+self.radical(q,p,r,j,i,cq,cp)+self.torsion(q,p,r,j,i,cq,cp)
            rep=0.;att=0.
            for pp,bond in ((p,bij),(q,bji)):
                extra=pp.addrep*(1-r/pp.addrepr)**2 if pp.addrep and value(r)<pp.addrepr else 0.
                rep+=.5*pp.bigA*exp(-getattr(pp,'lambda')*r)*cutoff(r,pp)*(1+extra)
                radial=sum(getattr(pp,'bigB'+str(n))*exp(-getattr(pp,'alpha'+str(n))*r) for n in (1,2,3))
                att-=.5*bond*cutoff(r,pp)*radial
            a0,b0=factors(p,q,0.,0.)
            self.short.append((i,j,p,q,rep,att,a0,b0))

    def angular(self,p,cosine,coordination):
        coefficients=tuple(getattr(p,'pcos'+str(n)) for n in range(7))
        ordinary=polynomial(coefficients,cosine)
        if p.ang_flag:
            lib=self.model._library
            alternate=lib.angle(cosine) if p.ang_flag==1 else polynomial(lib.ch,cosine)
            lo,hi=lib.cutoffs[:2] if p.ang_flag==1 else lib.cutoffs[4:6]
            ordinary=alternate+switch(coordination,lo,hi)*(ordinary-alternate)
        return p.pcross*ordinary

    def coordination_correction(self,i,p,r):
        total_coord=clamp(self.coordination[i]-p.pcross*cutoff(r,p),0.,float('inf'))
        if not p.pcn_flag:return p.pcna*total_coord+p.pcnb*exp(p.pcnc*total_coord)+p.pcnd
        lib=self.model._library;groups=list(self.groups[i]);groups[int(p.jelementgp)-1]-=p.pcross*cutoff(r,p)
        groups=[clamp(x,0.,4.) for x in groups]
        limit,v,d=lib.limits[int(p.pcn_flag)-1]
        if value(sum(groups))>limit:return v+(total_coord-limit)*d
        return lib.cubic('coord',int(p.pcn_flag),*groups)

    def curl(self,i,p):
        if p.ielementgp==2 and p.curl>p.curl0:
            return p.curl+(p.curl0-p.curl)*switch(self.groups[i][2],p.curlcut1,p.curlcut2)
        return p.curl

    def radical(self,p,q,r,i,j,ci,cj):
        if not p.rad_flag:return 0.
        x=clamp(self.coordination[i]-p.pcross*cutoff(r,p),0.,4.)
        y=clamp(self.coordination[j]-q.pcross*cutoff(r,q),0.,4.)
        z=clamp(1+ci*ci+cj*cj,1.,11.)
        return self.model._library.cubic('radical',int(p.rad_flag),x,y,z)

    def torsion(self,p,q,r,i,j,ci,cj):
        if not p.tor_flag:return 0.
        prefactor=1.
        if p.tor_flag>0:
            x=clamp(self.coordination[i]-p.pcross*cutoff(r,p),0.,4.)
            y=clamp(self.coordination[j]-q.pcross*cutoff(r,q),0.,4.)
            z=clamp(1+ci*ci+cj*cj,1.,11.)
            prefactor=self.model._library.cubic('torsion',int(p.tor_flag),x,y,z)
        axis=self.vectors[j,i];total_torsion=0.;a,b=self.labels[i],self.labels[j]
        for k in self.neighbors[i]:
            if k==j:continue
            left=self.vectors[k,i];rk=self.radii[i,k];pk=self.model._params[a,self.labels[k],self.labels[k]]
            if value(rk)>pk.short:continue
            cosine=dot(axis,left)/(r*rk)
            if value(1-cosine*cosine)<=.01:continue
            first=cross(left,axis);first_sq=dot(first,first)
            for l in self.neighbors[j]:
                if l in (i,j,k):continue
                right=self.vectors[l,j];rl=self.radii[j,l];pl=self.model._params[b,self.labels[l],self.labels[l]]
                if value(rl)>pl.short:continue
                cosine=-dot(axis,right)/(r*rl)
                if value(1-cosine*cosine)<=.01:continue
                last=cross(axis,right);cosine=clamp(dot(first,last)/sqrt(first_sq*dot(last,last)),-1.,1.)
                triple=self.model._params[a,self.labels[k],self.labels[l]]
                shape=1-cosine*cosine if p.tor_flag>0 else triple.ptork2*(triple.ptork1-cosine)**2
                total_torsion+=shape*cutoff(rk,triple)*cutoff(rl,pl)
        return prefactor*total_torsion

    def energy(self,charges,anchored=False):
        terms=[] if anchored else list(self.constants)
        for i,p in self.atomic.items():
            qi=charges[i]
            terms.append(qi*(p.chi+qi*(p.dj+qi*(p.dk+qi*p.dl))))
            if value(qi)<p.qmin:terms.append(100*(qi-p.qmin)**4)
            if value(qi)>p.qmax:terms.append(100*(qi-p.qmax)**4)
            terms.append(-qi*dot(self.model.field,self.state.positions[i]))
        for i,j,kernel,li,lj,fields in self.long:
            qi,qj=charges[i],charges[j]
            terms.extend((kernel*qi*qj,li*qi,lj*qj))
            for first,second,f3,f5,p,q in fields:
                qa,qb=charges[first],charges[second]
                terms.append(qb*(p.cmn1*f3+qb*p.cmn2*f5)+qa*(q.cmn1*f3+qa*q.cmn2*f5))
        for i,j,p,q,rep,att,a0,b0 in self.short:
            a,b=(factor_differences(p,q,charges[i],charges[j]) if anchored else factors(p,q,charges[i],charges[j]))
            terms.append(rep*a);terms.append(att*b)
        return total(terms)
