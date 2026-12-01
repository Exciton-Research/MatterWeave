"""Native embedded-atom metals and alloy tables in DYNAMO formats."""

from dataclasses import dataclass, field
from collections import deque
from math import floor, isfinite, sqrt

from .core import Evaluation, State, particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer


def _metal_state(state, labels, name):
    if any(t not in labels for t in state.types):
        raise ValueError('particle type has no '+name+' element mapping; use an explicit NULL mapping to exclude it')
    included = [i for i,t in enumerate(state.types) if labels[t] is not None]
    if len(included) == len(state.ids) or not included:
        return state,included
    active = State(tuple(state.ids[i] for i in included),tuple(state.masses[i] for i in included),
        tuple(state.positions[i] for i in included),tuple(state.velocities[i] for i in included),
        cell=state.cell,step=state.step,types=tuple(state.types[i] for i in included))
    if getattr(state,'_sum_periodic_images',False):
        from .periodic_images import _ImageState
        active = _ImageState(active,state._image_limit)
    return active,included


def _funcfl_samples(path):
    with open(path,encoding='ascii') as stream:
        stream.readline()
        metadata,grid=stream.readline().split(),stream.readline().split()
        if len(metadata)<2 or len(grid)!=5:raise ValueError('invalid funcfl header')
        nrho,drho,nr,dr,cutoff=int(grid[0]),float(grid[1]),int(grid[2]),float(grid[3]),float(grid[4])
        if nrho<5 or nr<5:raise ValueError('funcfl grids require at least five samples')
        for name,v in (('density spacing',drho),('radial spacing',dr),('cutoff',cutoff)):
            _number(v,'funcfl '+name,positive=True)
        tokens=iter(token for line in stream for token in line.split())
        embedding,charge,density=_floats(tokens,nrho),_floats(tokens,nr),_floats(tokens,nr)
        if next(tokens,None) is not None:raise ValueError('unexpected data after funcfl tables')
    mass=float(metadata[1].replace('D','e').replace('d','e'))
    _number(mass,'funcfl reference mass',positive=True)
    if not all(isfinite(v) for row in (embedding,charge,density) for v in row):
        raise ValueError('funcfl tables require finite samples')
    return embedding,charge,density,drho,dr,cutoff,mass


def _funcfl_resample(values,spacing,count,step):
    """Pinned source four-point Lagrange sampling, including end clamping."""
    result=[]
    for m in range(count):
        p=m*step/spacing+1.
        k=max(2,min(int(p),len(values)-2));p=min(p-k,2.)
        cof1=-(1./6.)*p*(p-1.)*(p-2.)
        cof2=.5*(p*p-1.)*(p-2.)
        cof3=-.5*p*(p+1.)*(p-2.)
        cof4=(1./6.)*p*(p*p-1.)
        result.append(cof1*values[k-2]+cof2*values[k-1]+cof3*values[k]+cof4*values[k+1])
    return tuple(result)


class _Table:
    """Cubic Hermite interpolation with five-point interior nodal slopes."""
    def __init__(self, values, spacing):
        self.values, self.spacing = tuple(values), spacing
        n = len(values)
        if n < 5 or not all(map(isfinite,values)):
            raise ValueError('EAM tables require at least five finite samples')
        slopes = [0.]*n
        slopes[0],slopes[1] = values[1]-values[0], .5*(values[2]-values[0])
        slopes[-2],slopes[-1] = .5*(values[-1]-values[-3]), values[-1]-values[-2]
        for i in range(2,n-2):
            slopes[i] = (values[i-2]-values[i+2]+8*(values[i+1]-values[i-1]))/12
        self.slopes = tuple(slopes)

    def at(self, x):
        values,slopes,h = self.values,self.slopes,self.spacing
        maximum = h*(len(values)-1)
        if x < 0:
            return values[0]+slopes[0]*x/h, slopes[0]/h
        if x > maximum:
            return values[-1]+slopes[-1]*(x-maximum)/h, slopes[-1]/h
        i = min(len(values)-2,max(0,floor(x/h)))
        t = x/h-i
        b = slopes[i]
        c = 3*(values[i+1]-values[i])-2*b-slopes[i+1]
        d = b+slopes[i+1]-2*(values[i+1]-values[i])
        return values[i]+t*(b+t*(c+t*d)), (b+t*(2*c+3*t*d))/h


def _floats(tokens,count):
    try:
        values = []
        for _ in range(count):
            values.append(float(next(tokens).replace('D','e').replace('d','e')))
        return tuple(values)
    except (StopIteration,ValueError) as exc:
        raise ValueError('EAM file contains an incomplete or invalid numeric table') from exc


class _DynamoTokens:
    """Keep metadata records separate from the numeric table stream."""

    def __init__(self,stream):
        self.stream,self.pending = stream,deque()

    def record(self):
        if self.pending:
            raise ValueError('DYNAMO element metadata must start on a separate line')
        for line in self.stream:
            words = line.split('#',1)[0].split()
            if words:
                return words
        raise StopIteration

    def mass(self,name):
        try:
            words = self.record()
            if len(words) < 2:
                raise ValueError
            int(words[0])
            return float(words[1].replace('D','e').replace('d','e'))
        except (StopIteration,ValueError) as exc:
            raise ValueError('incomplete '+name+' element metadata') from exc

    def __iter__(self):
        return self

    def __next__(self):
        if not self.pending:
            self.pending.extend(self.record())
        return self.pending.popleft()


@dataclass(frozen=True)
class EAM(_VirialPotential):
    """Alloy EAM: sum_i F_type(rho_i) + sum_i<j phi_type_i,type_j(r).

    density contains one emitter-density table per element. pair contains
    r*phi tables in lower-triangular order (0,0),(1,0),(1,1),... . File values
    are retained in their original energy/length units, normally eV/Angstrom.
    Explicit None or NULL type mappings exclude sites from every environment.
    """
    elements: tuple
    embedding: tuple
    density: tuple
    pair: tuple
    drho: float
    dr: float
    cutoff: float
    type_elements: tuple = ()
    masses: tuple = ()
    array_backend: str = field(default='reference', kw_only=True)
    skin: float = field(default=.3, kw_only=True)

    def __post_init__(self):
        if self.array_backend not in ('reference', 'numpy'):
            raise ValueError('EAM array_backend must be reference or numpy')
        _number(self.skin, 'EAM neighbor skin')
        if self.skin < 0:
            raise ValueError('EAM neighbor skin must be nonnegative')
        elements = tuple(self.elements)
        if not elements or any(not isinstance(e,str) or not e for e in elements) or len(set(elements)) != len(elements):
            raise ValueError('EAM elements must be distinct nonempty names')
        for name in ('drho','dr','cutoff'):
            _number(getattr(self,name),name,positive=True)
        embedding,density,pair = (tuple(tuple(map(float,row)) for row in getattr(self,name))
                                  for name in ('embedding','density','pair'))
        n = len(elements)
        if len(embedding) != n or len(density) not in (n,n*n) or len(pair) != n*(n+1)//2:
            raise ValueError('EAM requires embedding/density for every element and every symmetric pair table')
        if len({len(row) for row in embedding}) != 1 or len({len(row) for row in density+pair}) != 1:
            raise ValueError('EAM tables must share their density and radial grids')
        if self.cutoff > len(density[0])*self.dr*(1+1e-12):
            raise ValueError('EAM cutoff is outside the radial table range')
        mapping = tuple(self.type_elements) or tuple(enumerate(elements,1))
        labels,normalized = {},[]
        for label,element in mapping:
            label = particle_type(label)
            if element == 'NULL':
                element = None
            if label in labels or (element is not None and element not in elements):
                raise ValueError('EAM type mapping must name each particle type once using a table element')
            labels[label] = None if element is None else elements.index(element)
            normalized.append((label,element))
        if all(value is None for value in labels.values()):
            raise ValueError('EAM type mapping requires at least one table element')
        masses = tuple(self.masses) or (1.,)*n
        if len(masses) != n:
            raise ValueError('EAM requires one reference mass per table element')
        for mass in masses:
            _number(mass,'reference mass',positive=True)
        for name,value in (('elements',elements),('embedding',embedding),('density',density),('pair',pair),
                           ('type_elements',tuple(normalized)),('masses',masses)):
            object.__setattr__(self,name,value)
        object.__setattr__(self,'_labels',labels)
        object.__setattr__(self,'_embedding',tuple(_Table(row,self.drho) for row in embedding))
        object.__setattr__(self,'_density',tuple(_Table(row,self.dr) for row in density))
        object.__setattr__(self,'_pair',tuple(_Table(row,self.dr) for row in pair))

    @classmethod
    def from_setfl(cls,path,*,type_elements=(),fs=False):
        with open(path,encoding='ascii') as stream:
            for _ in range(3):
                if not stream.readline():
                    raise ValueError('incomplete setfl header')
            header = stream.readline().split()
            if not header or int(header[0]) != len(header)-1:
                raise ValueError('setfl header must list its element names')
            elements = header[1:]
            grid = stream.readline().split()
            if len(grid) != 5:
                raise ValueError('invalid setfl grid header')
            nrho,drho,nr,dr,cutoff = int(grid[0]),float(grid[1]),int(grid[2]),float(grid[3]),float(grid[4])
            if nrho < 5 or nr < 5:
                raise ValueError('setfl grids require at least five samples')
            tokens = _DynamoTokens(stream)
            embedding,density,masses = [],[],[]
            for _ in elements:
                masses.append(tokens.mass('setfl'))
                embedding.append(_floats(tokens,nrho))
                density.extend(_floats(tokens,nr) for _ in range(len(elements) if fs else 1))
            pair = [_floats(tokens,nr) for _ in range(len(elements)*(len(elements)+1)//2)]
            if next(tokens,None) is not None:
                raise ValueError('unexpected data after setfl tables')
        return cls(elements,embedding,density,pair,drho,dr,cutoff,type_elements,masses)

    @classmethod
    def from_fs(cls,path,*,type_elements=()):
        return cls.from_setfl(path,type_elements=type_elements,fs=True)

    @classmethod
    def from_funcfl(cls,path,*,element='X',type_elements=()):
        with open(path,encoding='ascii') as stream:
            stream.readline()
            metadata,grid = stream.readline().split(),stream.readline().split()
            if len(metadata) < 2 or len(grid) != 5:
                raise ValueError('invalid funcfl header')
            nrho,drho,nr,dr,cutoff = int(grid[0]),float(grid[1]),int(grid[2]),float(grid[3]),float(grid[4])
            if nrho < 5 or nr < 5:
                raise ValueError('funcfl grids require at least five samples')
            tokens = iter(token for line in stream for token in line.split())
            embedding = _floats(tokens,nrho)
            charge = _floats(tokens,nr)
            density = _floats(tokens,nr)
            if next(tokens,None) is not None:
                raise ValueError('unexpected data after funcfl tables')
        pair = tuple(27.2*.529*q*q for q in charge)
        return cls((element,),(embedding,),(density,),(pair,),drho,dr,cutoff,type_elements,
                   (float(metadata[1].replace('D','e').replace('d','e')),))

    @classmethod
    def from_funcfl_alloy(cls,files,*,type_elements=()):
        """Mix named funcfl files using source grids and signed Z_i*Z_j pairs.

        files contains (element,path) rows. Every supplied file is active in
        the common-grid construction; omit unused files explicitly.
        """
        elements=[];samples=[]
        for row in files:
            if not isinstance(row,(tuple,list)) or len(row)!=2:
                raise ValueError('funcfl alloy files require element/path rows')
            element,path=row
            if not isinstance(element,str) or not element or element in elements:
                raise ValueError('funcfl alloy elements must be distinct nonempty names')
            elements.append(element);samples.append(_funcfl_samples(path))
        if not samples:raise ValueError('funcfl alloy requires at least one file')
        mapping=tuple(type_elements)
        if mapping:
            active=set()
            for row in mapping:
                if not isinstance(row,(tuple,list)) or len(row)!=2:
                    raise ValueError('funcfl alloy mappings require type/element rows')
                element=row[1]
                if element in (None,'NULL'):continue
                if not isinstance(element,str) or element not in elements:
                    raise ValueError('funcfl alloy mapping names an unknown element')
                active.add(element)
            if active!=set(elements):
                raise ValueError('funcfl alloy requires every supplied element to have an active type mapping')
        drho=max(s[3] for s in samples);dr=max(s[4] for s in samples)
        rhomax=max((len(s[0])-1)*s[3] for s in samples)
        rmax=max((len(s[1])-1)*s[4] for s in samples)
        for v in (rhomax,rmax):_number(v,'mixed funcfl grid extent',positive=True)
        # std::lround for positive grid extents, rather than Python's
        # ties-to-even round. Source counts intentionally omit an endpoint.
        nrho=floor(rhomax/drho+.5);nr=floor(rmax/dr+.5)
        if min(nrho,nr)<5:raise ValueError('mixed funcfl grids require at least five samples')
        embedding=tuple(_funcfl_resample(s[0],s[3],nrho,drho) for s in samples)
        charges=tuple(_funcfl_resample(s[1],s[4],nr,dr) for s in samples)
        density=tuple(_funcfl_resample(s[2],s[4],nr,dr) for s in samples)
        pair=tuple(tuple(27.2*.529*a*b for a,b in zip(charges[i],charges[j]))
                   for i in range(len(samples)) for j in range(i+1))
        return cls(tuple(elements),embedding,density,pair,drho,dr,max(s[5] for s in samples),
                   mapping,tuple(s[6] for s in samples))

    def _evaluate(self,state,tally):
        original = state
        state,included = _metal_state(state,self._labels,'EAM')
        if not included:
            return Evaluation(0.,((0.,0.,0.),)*len(original.ids))
        types = [self._labels[t] for t in state.types]
        density,forces = [0.]*len(state.ids),[[0.,0.,0.] for _ in state.ids]
        pairs = []
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            if squared == 0:
                raise ValueError('EAM particles overlap')
            r = sqrt(squared)
            if len(self._density) == len(self.elements):
                fi,dfi = self._density[types[i]].at(r)
                fj,dfj = self._density[types[j]].at(r)
            else:
                n = len(self.elements)
                fi,dfi = self._density[types[i]*n+types[j]].at(r)
                fj,dfj = self._density[types[j]*n+types[i]].at(r)
            density[i] += fj
            density[j] += fi
            pairs.append((i,j,delta,r,dfi,dfj))
        energy,derivatives = 0.,[]
        for t,rho in zip(types,density):
            value,derivative = self._embedding[t].at(rho)
            energy += value
            derivatives.append(derivative)
        for i,j,delta,r,dfi,dfj in pairs:
            a,b = max(types[i],types[j]),min(types[i],types[j])
            value,derivative = self._pair[a*(a+1)//2+b].at(r)
            phi = value/r
            energy += phi
            radial = -(derivatives[i]*dfj+derivatives[j]*dfi+(derivative-phi)/r)
            addition = tuple(radial*d/r for d in delta)
            if i != j:
                for axis in range(3):
                    forces[i][axis] += addition[axis]
                    forces[j][axis] -= addition[axis]
            if tally is not None:
                _add_outer(tally,delta,addition)
        complete = [(0.,0.,0.)]*len(original.ids)
        for i,row in zip(included,forces):
            complete[i] = tuple(row)
        return Evaluation(energy,tuple(complete))
