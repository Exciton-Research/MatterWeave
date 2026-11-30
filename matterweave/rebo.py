"""Native second-generation hydrocarbon REBO with analytic many-body forces."""

from dataclasses import dataclass
from math import isfinite,sqrt as real_sqrt
from pathlib import Path

from .core import Evaluation,particle_type
from .differentiation import Scalar,clamp,compose,cross,dot,exp,reverse,sqrt,switch,value
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .rebo_splines import presets


_NAMES = tuple(name+'_'+pair for name in ('rcmin','rcmax','rcmaxp') for pair in ('CC','CH','HH'))
_NAMES += ('smin','Nmin','Nmax','NCmin','NCmax')
_NAMES += tuple(name+'_'+pair for name in ('Q','alpha','A') for pair in ('CC','CH','HH'))
_NAMES += tuple(name+'_'+pair+str(i) for name in ('BIJc','Beta') for pair in ('CC','CH','HH') for i in (1,2,3))
_NAMES += tuple(name+'_'+pair for name in ('rho','rcLJmin','rcLJmax','bLJmin','bLJmax','epsilon','sigma') for pair in ('CC','CH','HH'))
_NAMES += ('epsilonT_CCCC','epsilonT_CCCH','epsilonT_HCCH')
_DOMAINS = (((0.,4.),(0.,4.)),)*2+(((0.,4.),(0.,4.),(0.,9.)),)*4


def _finite(x):
    if isinstance(x,bool):
        raise ValueError('hydrocarbon coefficients must be finite numbers')
    try:
        result = float(x)
    except (TypeError,ValueError) as exc:
        raise ValueError('hydrocarbon coefficients must be finite numbers') from exc
    if not isfinite(result):
        raise ValueError('hydrocarbon coefficients must be finite numbers')
    return result


def _nested(x):
    return tuple(_nested(v) for v in x) if isinstance(x,(tuple,list)) else _finite(x)


def _read_file(path,header,extra_parameters=0):
    lines = Path(path).read_text(encoding='ascii').splitlines()
    if not any(line.startswith(header) for line in lines[:6]):
        raise ValueError('hydrocarbon potential file does not match the requested model')
    records = iter(line.split('#',1)[0].strip() for line in lines)
    records = iter(line for line in records if line)
    try:
        parameters = tuple([_finite(next(records).split()[0]) for _ in range(len(_NAMES)+extra_parameters)])
        tokens = iter(' '.join(records).split())
        def read(count):
            try:
                return tuple([_finite(next(tokens)) for _ in range(count)])
            except StopIteration as exc:
                raise ValueError('incomplete hydrocarbon potential file') from exc
        def integer():
            number = read(1)[0]
            if number != int(number):
                raise ValueError('hydrocarbon spline dimensions must be integers')
            return int(number)
        if integer() != 5:
            raise ValueError('carbon angular spline requires five domain knots')
        carbon = read(5)
        first,second = tuple(read(6) for _ in range(4)),tuple(read(6) for _ in range(4))
        if integer() != 4:
            raise ValueError('hydrogen angular spline requires four domain knots')
        hydrogen = read(4)
        third = tuple(read(6) for _ in range(3))
        domains = []
        # These coefficient sections are read and validated but replaced by
        # the prescribed knot-based fit, as in the reference implementation.
        for dimension in (2,2,3,3,3,3):
            if integer() != dimension*2:
                raise ValueError('incorrect hydrocarbon coordination-spline domain dimensions')
            domain = tuple(read(2) for _ in range(dimension))
            maximum = (4,4) if dimension == 2 else (4,4,9)
            if any(lo != 0. or hi != int(hi) or not 1. <= hi <= limit for (lo,hi),limit in zip(domain,maximum)):
                raise ValueError('hydrocarbon spline domains must start at zero and fit the prescribed grid')
            count = 4**dimension
            for _,hi in domain:
                count *= int(hi)
            read(count)
            domains.append(domain)
        remaining = tuple(tokens)
    except StopIteration as exc:
        raise ValueError('incomplete hydrocarbon potential file') from exc
    return parameters,(carbon,first,second,hydrogen,third),tuple(domains),remaining


class _Parameters:
    def __init__(self,parameters,angular,domains,rebo,extra_names=()):
        names = _NAMES+extra_names
        if len(parameters) != len(names):
            raise ValueError(f'hydrocarbon model requires all {len(names)} scalar coefficients')
        self.data = dict(zip(names,parameters))
        self.angular = angular
        self.domains = domains
        self.splines = presets(rebo)
        self.bond_spline = None
        if len(angular) != 5:
            raise ValueError('hydrocarbon angular data requires carbon/hydrogen domains and polynomial fits')
        c,g1,g2,h,gh = angular
        if (len(c) != 5 or len(h) != 4 or len(g1) != 4 or len(g2) != 4 or len(gh) != 3
                or any(len(row) != 6 for table in (g1,g2,gh) for row in table)):
            raise ValueError('hydrocarbon angular polynomials require six coefficients per interval')
        if c[0] != -1. or c[-1] != 1. or h[0] != -1. or h[-1] != 1. or any(b <= a for row in (c,h) for a,b in zip(row,row[1:])):
            raise ValueError('hydrocarbon angular domains must increase strictly from -1 to 1')
        if len(domains) != 6 or any(len(d) != len(template) for d,template in zip(domains,_DOMAINS)):
            raise ValueError('hydrocarbon models require six coordination-spline domains')
        for domain,template in zip(domains,_DOMAINS):
            if any(len(bounds) != 2 or bounds[0] != 0. or not 1. <= bounds[1] <= limit[1]
                   or bounds[1] != int(bounds[1]) for bounds,limit in zip(domain,template)):
                raise ValueError('hydrocarbon coordination domains must fit the prescribed unit grid')
        for a,b in ((0,0),(0,1),(1,1)):
            for name in ('rcmin','rcmax','rcmaxp','alpha','A','sigma'):
                if self.p(name,a,b) <= 0.:
                    raise ValueError('hydrocarbon radii, alpha, A and sigma must be positive')
            if self.p('rcmax',a,b) <= self.p('rcmin',a,b) or self.p('rcmaxp',a,b) <= self.p('rcmin',a,b):
                raise ValueError('hydrocarbon cutoff intervals must have positive width')
            if any(self.p(name,a,b) < 0. for name in ('Q','epsilon','BIJc1','BIJc2','BIJc3','Beta1','Beta2','Beta3')):
                raise ValueError('hydrocarbon repulsion, attraction and decay coefficients must be nonnegative')
        if self.data['Nmax'] <= self.data['Nmin'] or self.data['NCmax'] <= self.data['NCmin']:
            raise ValueError('hydrocarbon coordination switching intervals must have positive width')

    def p(self,name,a,b):
        pair = 'CC' if a == b == 0 else 'HH' if a == b == 1 else 'CH'
        if name.startswith('BIJc') or name.startswith('Beta'):
            name = name[:-1]+'_'+pair+name[-1]
        else:
            name += '_'+pair
        return self.data[name]

    def polynomial(self,x,coefficients):
        v = value(x)
        result,derivative = coefficients[-1],0.
        for coefficient in reversed(coefficients[:-1]):
            derivative = derivative*v+result
            result = result*v+coefficient
        return compose(result,(x,),(derivative,))

    def g(self,cosine,coordination,element):
        c,g1,g2,h,gh = self.angular
        domain = c if element == 0 else h
        cosine = clamp(cosine,domain[0],domain[-1])
        interval = next((i for i in range(len(domain)-2) if value(cosine) < domain[i+1]),len(domain)-2)
        if element == 1:
            return self.polynomial(cosine,gh[interval])
        lo,hi = self.data['NCmin'],self.data['NCmax']
        if value(coordination) <= lo:
            return self.polynomial(cosine,g1[interval])
        if value(coordination) >= hi:
            return self.polynomial(cosine,g2[interval])
        first,second = self.polynomial(cosine,g1[interval]),self.polynomial(cosine,g2[interval])
        return second+switch(coordination,lo,hi)*(first-second)

    def correction(self,carbon,hydrogen,center,neighbor,other_carbon=0.,other_hydrogen=0.):
        if center == 1:
            return 0.
        if neighbor == 0 and self.bond_spline is not None:
            return self.bond_spline.at((carbon+other_carbon,hydrogen+other_hydrogen),((0.,6.),(0.,6.)))
        index = neighbor
        return self.splines[index].at((carbon,hydrogen),self.domains[index])

    def conjugation(self,first,second,conjugation,a,b):
        index = 2+a+b
        return self.splines[index].at((first,second,conjugation),self.domains[index])

    def dihedral(self,first,second,conjugation):
        return self.splines[5].at((first,second,conjugation),self.domains[5])


class _Environment:
    def __init__(self,state,labels,parameters,cutoff):
        self.state,self.labels,self.p = state,labels,parameters
        self.tape,self.leaves,self.pairs = [],[],[]
        self.neighbors = [[] for _ in state.ids]
        self.vectors,self.radii,self.weights = {},{},{}
        self.counts = [[0.,0.] for _ in state.ids]
        for i,j,delta,squared in neighbor_pairs(state,cutoff):
            a,b = labels[i],labels[j]
            if a is None or b is None:
                continue
            if squared == 0.:
                raise ValueError('hydrocarbon models do not allow overlapping included atoms')
            if squared >= parameters.p('rcmax',a,b)**2:
                continue
            vector = tuple(Scalar(x,self.tape) for x in delta)
            r = sqrt(dot(vector,vector))
            w = switch(r,parameters.p('rcmin',a,b),parameters.p('rcmax',a,b))
            self.leaves.append((i,j,delta,vector))
            self.pairs.append((i,j))
            self.vectors[i,j],self.vectors[j,i] = vector,tuple(-x for x in vector)
            self.radii[i,j] = self.radii[j,i] = r
            self.weights[i,j] = self.weights[j,i] = w
            self.neighbors[i].append(j)
            self.neighbors[j].append(i)
            self.counts[i][b] += w
            self.counts[j][a] += w

    def side(self,i,j,modified_length=None):
        p,a,b = self.p,self.labels[i],self.labels[j]
        w,r,vector = self.weights[i,j],self.radii[i,j],self.vectors[i,j]
        carbon = self.counts[i][0]-(w if b == 0 else 0.)
        hydrogen = self.counts[i][1]-(w if b == 1 else 0.)
        coordination = carbon+hydrogen
        angular,conjugation = 0.,0.
        for k in self.neighbors[i]:
            if k == j:
                continue
            c = self.labels[k]
            rk,wk,vk = self.radii[i,k],self.weights[i,k],self.vectors[i,k]
            cosine = clamp(dot(vector,vk)/(r*rk),-1.,1.)
            length = r if modified_length is None else modified_length
            angular += wk*p.g(cosine,coordination,a)*(exp(4.*(p.p('rho',c,1)-rk-p.p('rho',b,1)+length)) if a == 1 else 1.)
            if c == 0:
                neighbor_count = sum(self.counts[k])-wk
                conjugation += wk*switch(neighbor_count,p.data['Nmin'],p.data['Nmax'])
        return carbon,hydrogen,angular,conjugation

    def dihedral_sum(self,i,j):
        p = self.p
        a,b = self.labels[i],self.labels[j]
        vector,r = self.vectors[i,j],self.radii[i,j]
        total = 0.
        for k in self.neighbors[i]:
            if k == j:
                continue
            vk,rk = self.vectors[i,k],self.radii[i,k]
            ci = clamp(dot(vector,vk)/(r*rk),-1.,1.)
            if 1.-value(ci)**2 <= 1e-18:
                continue
            wi = switch(rk,p.p('rcmin',a,self.labels[k]),p.p('rcmaxp',a,self.labels[k]))
            wi *= 1.-switch(ci,-1.,-.995,cubic=True)
            if value(wi) == 0.:
                continue
            normal_i = cross(vector,vk)
            for l in self.neighbors[j]:
                if l == i or l == k:
                    continue
                vl,rl = self.vectors[j,l],self.radii[j,l]
                cj = clamp(-dot(vector,vl)/(r*rl),-1.,1.)
                if 1.-value(cj)**2 <= 1e-18:
                    continue
                wj = switch(rl,p.p('rcmin',b,self.labels[l]),p.p('rcmaxp',b,self.labels[l]))
                wj *= 1.-switch(cj,-1.,-.995,cubic=True)
                if value(wj) == 0.:
                    continue
                normal_j = cross(vector,vl)
                cosine_squared = dot(normal_i,normal_j)**2/(dot(normal_i,normal_i)*dot(normal_j,normal_j))
                total += wi*wj*(1.-cosine_squared)
        return total

    def bond_order(self,i,j,modified_length=None):
        a,b = self.labels[i],self.labels[j]
        ci,hi,ai,ni = self.side(i,j,modified_length)
        cj,hj,aj,nj = self.side(j,i,modified_length)
        pi = (1.+ai+self.p.correction(ci,hi,a,b,cj,hj))**-.5
        pj = (1.+aj+self.p.correction(cj,hj,b,a,ci,hi))**-.5
        conjugation = 1.+ni*ni+nj*nj
        result = .5*(pi+pj)+self.p.conjugation(ci+hi,cj+hj,conjugation,a,b)
        if a == b == 0:
            coefficient = self.p.dihedral(ci+hi,cj+hj,conjugation)
            if value(coefficient) != 0.:
                result += coefficient*self.dihedral_sum(i,j)
        return result

    def energy(self,pairs=None):
        energy = 0.
        p = self.p
        for i,j in self.pairs if pairs is None else pairs:
            a,b = self.labels[i],self.labels[j]
            r,w = self.radii[i,j],self.weights[i,j]
            repulsive = w*(1.+p.p('Q',a,b)/r)*p.p('A',a,b)*exp(-p.p('alpha',a,b)*r)
            attractive = -w*sum(p.p('BIJc'+str(k),a,b)*exp(-p.p('Beta'+str(k),a,b)*r) for k in (1,2,3))
            energy += repulsive+self.bond_order(i,j)*attractive
        return energy

    def add_direct(self,forces,tally):
        """Additional analytically evaluated force terms, if a model has them."""


@dataclass(frozen=True)
class REBO(_VirialPotential):
    """Second-generation Brenner REBO for carbon and hydrogen, including reactions."""

    parameters: tuple
    angular: tuple
    spline_domains: tuple = _DOMAINS
    type_elements: tuple = ()

    _header = '# REBO2 '
    _rebo_fit = True
    _extra_names = ()
    _environment = _Environment

    def __post_init__(self):
        parameters,angular,domains = _nested(self.parameters),_nested(self.angular),_nested(self.spline_domains)
        p = _Parameters(parameters,angular,domains,self._rebo_fit,self._extra_names)
        mapping = tuple(self.type_elements) or ((1,'C'),(2,'H'))
        labels,normalized = {},[]
        for label,element in mapping:
            label = particle_type(label)
            if element == 'NULL':
                element = None
            if label in labels or element not in ('C','H',None):
                raise ValueError('hydrocarbon types must map distinctly to C, H or NULL')
            labels[label] = ('C','H').index(element) if element is not None else None
            normalized.append((label,element))
        if not any(v is not None for v in labels.values()):
            raise ValueError('hydrocarbon models require at least one included element type')
        for name,item in (('parameters',parameters),('angular',angular),('spline_domains',domains),
            ('type_elements',tuple(normalized)),('_parameters',p),('_labels',labels),
            ('cutoff',max(p.p('rcmax',a,b) for a,b in ((0,0),(0,1),(1,1))))):
            object.__setattr__(self,name,item)

    @classmethod
    def from_file(cls,path,*,type_elements=()):
        parameters,angular,domains,remaining = _read_file(path,cls._header)
        if remaining:
            raise ValueError('unexpected values after REBO coefficient sections')
        return cls(parameters,angular,domains,type_elements)

    def _evaluate(self,state,tally):
        try:
            labels = [self._labels[t] for t in state.types]
        except KeyError as exc:
            raise ValueError('particle type has no hydrocarbon element mapping') from exc
        environment = self._environment(state,labels,self._parameters,self.cutoff)
        energy = environment.energy()
        reverse(energy)
        forces = [[0.,0.,0.] for _ in state.ids]
        for i,j,delta,vector in environment.leaves:
            gradient = tuple(x.gradient for x in vector)
            for axis in range(3):
                forces[i][axis] -= gradient[axis]
                forces[j][axis] += gradient[axis]
            if tally is not None:
                _add_outer(tally,delta,tuple(-x for x in gradient))
        environment.add_direct(forces,tally)
        if not isfinite(value(energy)) or not all(isfinite(x) for row in forces for x in row):
            raise ValueError('hydrocarbon energy or forces exceed the finite range')
        return Evaluation(value(energy),tuple(tuple(row) for row in forces))
