"""Native single-element Stillinger-Weber and Tersoff many-body interactions."""

from dataclasses import dataclass
from math import cos, exp, isfinite, log, log1p, pi, sin, sqrt

from .core import Evaluation, particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer


def _neighbors(state,cutoff,excluded_types=()):
    graph=getattr(state,'_covalent_neighbors',None)
    if graph is not None:
        neighbors=[]
        for i,entries in enumerate(graph):
            rows=[]
            for j,u,r in entries:
                if state.types[i] in excluded_types or state.types[j] in excluded_types or r>=cutoff:
                    continue
                if not r:raise ValueError('covalent particles overlap')
                rows.append((j,u,r))
            neighbors.append(rows)
        return neighbors
    neighbors = [[] for _ in state.ids]
    for i,j,d,squared in neighbor_pairs(state,cutoff):
        if state.types[i] in excluded_types or state.types[j] in excluded_types:
            continue
        if squared == 0:
            raise ValueError('covalent particles overlap')
        r = sqrt(squared)
        u = tuple(-a for a in d)  # vector from center i to neighbor j
        neighbors[i].append((j,u,r))
        neighbors[j].append((i,d,r))
    return neighbors


def _centers(state,neighbors):
    selected=getattr(state,'_covalent_centers',None)
    return enumerate(neighbors) if selected is None else ((i,neighbors[i]) for i in selected)


def _forces(state):
    owners=getattr(state,'_covalent_owners',None)
    if owners is None:return [[0.,0.,0.] for _ in state.ids]
    primary=[[0.,0.,0.] for _ in state._covalent_centers]
    return [primary[i] for i in owners]


def _apply(forces,tally,i,j,vector,gradient):
    # Image vertices retain distinct angular identities but share the
    # force of their physical owner. A self-image edge has cell work and
    # no translation force; avoid roundoff from adding then subtracting it.
    if forces[i] is not forces[j]:
        for axis in range(3):
            forces[i][axis] += gradient[axis]
            forces[j][axis] -= gradient[axis]
    if tally is not None:
        _add_outer(tally,vector,tuple(-g for g in gradient))


def _angle_grad(u,v,r,s,cosine,derivative):
    return (tuple(derivative*(b/(r*s)-cosine*a/(r*r)) for a,b in zip(u,v)),
            tuple(derivative*(a/(r*s)-cosine*b/(s*s)) for a,b in zip(u,v)))


def _record(path,element,size):
    with open(path,encoding='ascii') as stream:
        tokens = [word for line in stream for word in line.split('#')[0].split()]
    if len(tokens) % size:
        raise ValueError('incomplete many-body potential record')
    matches = [tokens[i+3:i+size] for i in range(0,len(tokens),size)
               if tokens[i:i+3] == [element]*3]
    if len(matches) != 1:
        raise ValueError('potential file must contain exactly one requested single-element record')
    try:
        return tuple(float(v.replace('D','e').replace('d','e')) for v in matches[0])
    except ValueError as exc:
        raise ValueError('invalid many-body potential coefficients') from exc


@dataclass(frozen=True)
class StillingerWeber(_VirialPotential):
    epsilon: float = 2.1683
    sigma: float = 2.0951
    a: float = 1.8
    lambda_: float = 21.
    gamma: float = 1.2
    costheta0: float = -1/3
    A: float = 7.049556277
    B: float = .6022245584
    p: float = 4.
    q: float = 0.

    def __post_init__(self):
        for name in ('epsilon','sigma','a','gamma'):
            _number(getattr(self,name),name,positive=True)
        for name in ('lambda_','A','B','p','q'):
            _number(getattr(self,name),name,nonnegative=True)
        _number(self.costheta0,'costheta0')
        if not -1 <= self.costheta0 <= 1:
            raise ValueError('costheta0 must lie between -1 and 1')

    @property
    def cutoff(self):
        return self.a*self.sigma

    @classmethod
    def from_file(cls,path,*,element):
        values = _record(path,element,14)
        # LAMMPS's optional tolerance shortens its force cutoff. Native SW
        # evaluates the stated analytic interaction all the way to a*sigma.
        return cls(*values[:10])

    def _parameters(self,i,j,k):
        return self

    def _evaluate(self,state,tally):
        if hasattr(self,"_labels") and any(t not in self._labels for t in state.types):
            raise ValueError("particle type has no covalent element mapping")
        neighbors = _neighbors(state,self.cutoff,getattr(self,'_excluded_types',()))
        forces,energy = _forces(state),0.
        images=getattr(state,'_covalent_centers',None) is not None
        for i,all_rows in _centers(state,neighbors):
            rows = [(j,u,r) for j,u,r in all_rows
                    if r < self._parameters(state.types[i],state.types[j],state.types[j]).cutoff]
            for j,u,r in rows:
                if not images and j <= i:
                    continue
                p = self._parameters(state.types[i],state.types[j],state.types[j])
                rc = p.cutoff
                shape = p.B*(p.sigma/r)**p.p-(p.sigma/r)**p.q
                factor = p.A*p.epsilon*exp(p.sigma/(r-rc))
                value=factor*shape
                derivative = factor*((-p.p*p.B*(p.sigma/r)**p.p+
                              p.q*(p.sigma/r)**p.q)/r-shape*p.sigma/(r-rc)**2)
                if images:value*=.5;derivative*=.5
                energy += value
                _apply(forces,tally,i,j,u,tuple(derivative*x/r for x in u))
            for first,(j,u,r) in enumerate(rows):
                ij = self._parameters(state.types[i],state.types[j],state.types[j])
                for k,v,s in rows[first+1:]:
                    ik = self._parameters(state.types[i],state.types[k],state.types[k])
                    p = self._parameters(state.types[i],state.types[j],state.types[k])
                    cosine = sum(x*y for x,y in zip(u,v))/(r*s)
                    delta = cosine-p.costheta0
                    prefactor = p.lambda_*p.epsilon*exp(ij.gamma*ij.sigma/(r-ij.cutoff)+ik.gamma*ik.sigma/(s-ik.cutoff))
                    value = prefactor*delta*delta
                    energy += value
                    gu,gv = _angle_grad(u,v,r,s,cosine,2*prefactor*delta)
                    dr,ds = -value*ij.gamma*ij.sigma/(r-ij.cutoff)**2,-value*ik.gamma*ik.sigma/(s-ik.cutoff)**2
                    _apply(forces,tally,i,j,u,tuple(g+dr*x/r for g,x in zip(gu,u)))
                    _apply(forces,tally,i,k,v,tuple(g+ds*x/s for g,x in zip(gv,v)))
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class Tersoff(_VirialPotential):
    m: int = 3
    gamma: float = 1.
    lambda3: float = 0.
    c: float = 100390.
    d: float = 16.217
    h: float = -.59825
    n: float = .78734
    beta: float = 1.1e-6
    lambda2: float = 1.7322
    B: float = 471.18
    R: float = 2.85
    D: float = .15
    lambda1: float = 2.4799
    A: float = 1830.8

    def __post_init__(self):
        if type(self.m) is not int or self.m not in (1,3):
            raise ValueError('Tersoff m must be 1 or 3')
        for name in ('d','n','R','D'):
            _number(getattr(self,name),name,positive=True)
        for name in ('gamma','lambda3','c','beta','lambda2','B','lambda1','A'):
            _number(getattr(self,name),name,nonnegative=True)
        _number(self.h,'h')
        if self.D > self.R:
            raise ValueError('Tersoff D must not exceed R')

    @property
    def cutoff(self):
        return self.R+self.D

    @classmethod
    def from_file(cls,path,*,element):
        values = _record(path,element,17)
        if values[0] not in (1.,3.):
            raise ValueError('Tersoff m must be 1 or 3')
        return cls(int(values[0]),*values[1:])

    def _cut(self,r):
        if r < self.R-self.D:
            return 1.,0.
        x = .5*pi*(r-self.R)/self.D
        return .5*(1-sin(x)),-.25*pi/self.D*cos(x)

    def _parameters(self,i,j,k):
        return self

    def _evaluate(self,state,tally,*,radial_shift=0.):
        if hasattr(self,"_labels") and any(t not in self._labels for t in state.types):
            raise ValueError("particle type has no covalent element mapping")
        neighbors = _neighbors(state,self.cutoff-radial_shift,getattr(self,'_excluded_types',()))
        forces,energy = _forces(state),0.
        for i,rows in _centers(state,neighbors):
            for j,u,actual_r in rows:
                r = actual_r+radial_shift
                if r <= 0:
                    raise ValueError('shifted Tersoff bond lengths must be positive')
                pair = self._parameters(state.types[i],state.types[j],state.types[j])
                if r >= pair.cutoff:
                    continue
                fc,dfc = pair._cut(r)
                environments,zeta = [],0.
                for k,v,actual_s in rows:
                    if k == j:
                        continue
                    s = actual_s+radial_shift
                    if s <= 0:
                        raise ValueError('shifted Tersoff bond lengths must be positive')
                    p = self._parameters(state.types[i],state.types[j],state.types[k])
                    if s >= p.cutoff:
                        continue
                    cosine = sum(x*y for x,y in zip(u,v))/(actual_r*actual_s)
                    if hasattr(p,'_angular'):
                        g,dg = p._angular(cosine)
                    else:
                        denominator = p.d**2+(p.h-cosine)**2
                        g = p.gamma*(1+p.c**2/p.d**2-p.c**2/denominator)
                        dg = -2*p.gamma*p.c**2*(p.h-cosine)/denominator**2
                    fck,dfck = p._cut(s)
                    argument = p.lambda3*(r-s)
                    exponential = exp(argument**p.m)
                    derivative = p.m*p.lambda3*argument**(p.m-1)
                    value = fck*g*exponential
                    zeta += value
                    environments.append((k,v,actual_s,cosine,value*derivative,
                        dfck*g*exponential-value*derivative,fck*dg*exponential))
                if hasattr(pair,'_bond'):
                    bond,db = pair._bond(zeta)
                elif zeta <= 0 or pair.beta == 0:
                    bond,db = 1.,0.
                else:
                    log_t = pair.n*(log(pair.beta)+log(zeta))
                    softplus = log_t+log1p(exp(-log_t)) if log_t > 0 else log1p(exp(log_t))
                    bond = exp(-softplus/(2*pair.n))
                    fraction = 1/(1+exp(-log_t)) if log_t >= 0 else exp(log_t)/(1+exp(log_t))
                    db = -.5*bond*fraction/zeta
                repulsion,attraction = pair.A*exp(-pair.lambda1*r),-pair.B*exp(-pair.lambda2*r)
                value = .5*fc*(repulsion+bond*attraction)
                direct = .5*(dfc*(repulsion+bond*attraction)+fc*(-pair.lambda1*repulsion-pair.lambda2*bond*attraction))
                coefficient = .5*fc*attraction*db
                if hasattr(pair,'_radial_terms'):
                    repulsive,attractive,drepulsive,dattractive = pair._radial_terms(r,fc,dfc)
                    value = .5*(repulsive+bond*attractive)
                    direct = .5*(drepulsive+bond*dattractive)
                    coefficient = .5*attractive*db
                energy += value
                direct += coefficient*sum(row[4] for row in environments)
                _apply(forces,tally,i,j,u,tuple(direct*x/actual_r for x in u))
                for k,v,s,cosine,_,ds,dc in environments:
                    gu,gv = _angle_grad(u,v,actual_r,s,cosine,coefficient*dc)
                    _apply(forces,tally,i,j,u,gu)
                    _apply(forces,tally,i,k,v,tuple(g+coefficient*ds*x/s for g,x in zip(gv,v)))
        return Evaluation(energy,tuple(map(tuple,forces)))


def _mixture_records(path,size):
    with open(path,encoding='ascii') as stream:
        tokens = [word for line in stream for word in line.split('#')[0].split()]
    if len(tokens) % size:
        raise ValueError('incomplete many-body potential record')
    return tuple(tuple(tokens[i:i+3])+tuple(float(v) for v in tokens[i+3:i+size])
                 for i in range(0,len(tokens),size))


def _initialize_mixture(potential,kind,size,parameter_factory=None):
    records = tuple(tuple(row) for row in potential.records)
    if not records or any(len(row) != size for row in records):
        raise ValueError('invalid covalent coefficient records')
    for row in records:
        for value in row[3:]:
            _number(value,'covalent coefficient')
        if kind == 'sw':
            _number(row[-1],'SW tolerance',nonnegative=True)
    elements = tuple(dict.fromkeys(e for row in records for e in row[:3]))
    if any(not isinstance(e,str) or not e for e in elements):
        raise ValueError('covalent records require element names')
    mapping = tuple(tuple(row) for row in potential.type_elements) or tuple(enumerate(elements,1))
    labels = {}
    for label,element in mapping:
        label = particle_type(label)
        if label in labels or (element is not None and element not in elements):
            raise ValueError('invalid covalent particle type mapping')
        labels[label] = element
    active = set(labels.values())-{None}
    if not active:
        raise ValueError('covalent mixture requires at least one active element')
    params = {}
    for row in records:
        key = tuple(row[:3])
        if not set(key) <= active:
            continue
        if key in params:
            raise ValueError('duplicate covalent triplet coefficients')
        if parameter_factory is not None:
            params[key] = parameter_factory(key,row)
        elif kind == 'sw':
            values = list(row[3:13])
            if key[1] != key[2]:
                # SW cross-triplet records commonly put zeros in unused
                # radial fields. Only epsilon/lambda/costheta0 are read here.
                for index,value in enumerate(values):
                    _number(value,'SW coefficient')
                values[1],values[2],values[4] = 1.,1.,1.
                values[6],values[7],values[8],values[9] = 0.,0.,0.,0.
            params[key] = StillingerWeber(*values)
        else:
            if row[3] not in (1.,3.):
                raise ValueError('Tersoff m must be 1 or 3')
            values = list(row[4:])
            if key[1] != key[2]:
                # n is a pair parameter, absent from a pure angular record.
                values[5] = 1.
            if kind == 'tersoff_zbl':
                params[key] = TersoffZBL(int(row[3]),*values,
                    bohr_radius=potential.bohr_radius,coulomb_constant=potential.coulomb_constant)
            else:
                params[key] = Tersoff(int(row[3]),*values)
    from itertools import product
    if any(key not in params for key in product(active,repeat=3)):
        raise ValueError('covalent mixture requires coefficients for every active element triplet')
    if kind == 'sw':
        # SW two-body parameters and j/k angular order must be symmetric.
        for i,j,k in product(active,repeat=3):
            p,q = params[i,j,j],params[j,i,i]
            if any(getattr(p,f) != getattr(q,f) for f in ('epsilon','sigma','a','A','B','p','q')):
                raise ValueError('SW unlike pair coefficients must be symmetric')
            p,q = params[i,j,k],params[i,k,j]
            if any(getattr(p,f) != getattr(q,f) for f in ('epsilon','lambda_','costheta0')):
                raise ValueError('SW angular coefficients must be symmetric under neighbor exchange')
    object.__setattr__(potential,'records',records)
    object.__setattr__(potential,'type_elements',mapping)
    object.__setattr__(potential,'_labels',labels)
    object.__setattr__(potential,'_excluded_types',tuple(label for label,e in labels.items() if e is None))
    object.__setattr__(potential,'_params',params)
    object.__setattr__(potential,'_cutoff',max(p.cutoff for key,p in params.items()
                                            if kind != 'sw' or key[1] == key[2]))


class _Mixture:
    @property
    def cutoff(self):
        return self._cutoff

    def _parameters(self,i,j,k):
        return self._params[self._labels[i],self._labels[j],self._labels[k]]


@dataclass(frozen=True)
class StillingerWeberMixture(_Mixture,_VirialPotential):
    """Explicit element-triplet SW records and (particle_type,element) mapping."""
    records: tuple
    type_elements: tuple = ()

    def __post_init__(self):
        _initialize_mixture(self,'sw',14)

    @classmethod
    def from_file(cls,path,*,type_elements=()):
        return cls(_mixture_records(path,14),type_elements)

    _evaluate = StillingerWeber._evaluate


@dataclass(frozen=True)
class TersoffMixture(_Mixture,_VirialPotential):
    """Explicit element-triplet Tersoff records and (particle_type,element) mapping."""
    records: tuple
    type_elements: tuple = ()

    def __post_init__(self):
        _initialize_mixture(self,'tersoff',17)

    @classmethod
    def from_file(cls,path,*,type_elements=()):
        return cls(_mixture_records(path,17),type_elements)

    _evaluate = Tersoff._evaluate


@dataclass(frozen=True)
class TersoffZBL(Tersoff):
    """Tersoff with Fermi blending to screened nuclear repulsion.

    Default electrostatic constants reproduce LAMMPS metal units. All
    coefficients use one explicit, consistent system of energy/length units.
    """

    z1: float = 14.
    z2: float = 14.
    switch_distance: float = .95
    switch_rate: float = 14.
    bohr_radius: float = .529
    coulomb_constant: float = 1/(4*pi*.00552635)

    def __post_init__(self):
        super().__post_init__()
        for name in ('z1','z2','bohr_radius','coulomb_constant'):
            _number(getattr(self,name),name,positive=True)
        if min(self.z1,self.z2) < 1:
            raise ValueError('Tersoff/ZBL nuclear charges must be at least one')
        for name in ('switch_distance','switch_rate'):
            _number(getattr(self,name),name,nonnegative=True)

    @classmethod
    def from_file(cls,path,*,element,bohr_radius=.529,coulomb_constant=1/(4*pi*.00552635)):
        values = _record(path,element,21)
        if values[0] not in (1.,3.):
            raise ValueError('Tersoff m must be 1 or 3')
        return cls(int(values[0]),*values[1:],bohr_radius=bohr_radius,coulomb_constant=coulomb_constant)

    def _radial_terms(self,r,fc,dfc):
        x = self.switch_rate*(r-self.switch_distance)
        fermi = 1/(1+exp(-x)) if x >= 0 else exp(x)/(1+exp(x))
        df = self.switch_rate*fermi*(1-fermi)
        screening = .8854*self.bohr_radius/(self.z1**.23+self.z2**.23)
        terms = tuple((c*exp(-b*r/screening),b/screening)
                      for c,b in ((.1818,3.2),(.5099,.9423),(.2802,.4029),(.02817,.2016)))
        phi = sum(v for v,_ in terms)
        dphi = -sum(v*b for v,b in terms)
        factor = self.coulomb_constant*self.z1*self.z2
        zbl,dzbl = factor*phi/r,factor*(dphi-phi/r)/r
        repulsion,attraction = self.A*exp(-self.lambda1*r),-self.B*exp(-self.lambda2*r)
        repulsive = (1-fermi)*zbl+fermi*fc*repulsion
        attractive = fermi*fc*attraction
        dr = (1-fermi)*dzbl-df*zbl+(df*fc+fermi*dfc-fermi*fc*self.lambda1)*repulsion
        da = (df*fc+fermi*dfc-fermi*fc*self.lambda2)*attraction
        return repulsive,attractive,dr,da


@dataclass(frozen=True)
class TersoffZBLMixture(_Mixture,_VirialPotential):
    """Element-triplet 21-column Tersoff/ZBL records and explicit type mapping."""

    records: tuple
    type_elements: tuple = ()
    bohr_radius: float = .529
    coulomb_constant: float = 1/(4*pi*.00552635)

    def __post_init__(self):
        _number(self.bohr_radius,'Bohr radius',positive=True)
        _number(self.coulomb_constant,'Coulomb constant',positive=True)
        _initialize_mixture(self,'tersoff_zbl',21)

    @classmethod
    def from_file(cls,path,*,type_elements=(),bohr_radius=.529,coulomb_constant=1/(4*pi*.00552635)):
        return cls(_mixture_records(path,21),type_elements,bohr_radius,coulomb_constant)

    _evaluate = Tersoff._evaluate
