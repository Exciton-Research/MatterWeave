"""Native angular-dependent metal potentials in extended DYNAMO setfl format."""

from dataclasses import dataclass
from math import fsum, isfinite, sqrt

from .core import Evaluation, State, particle_type
from .eam import EAM, _Table, _floats
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer


@dataclass(frozen=True)
class ADP(_VirialPotential):
    """EAM plus squared dipole and traceless quadrupole environment moments.

    pair stores r*phi; dipole and quadrupole store u and w without r scaling.
    Symmetric tables use lower-triangular order (0,0),(1,0),(1,1),... .
    type_elements may explicitly map excluded particle types to None or NULL.
    """

    elements: tuple
    embedding: tuple
    density: tuple
    pair: tuple
    dipole: tuple
    quadrupole: tuple
    drho: float
    dr: float
    cutoff: float
    type_elements: tuple = ()
    masses: tuple = ()

    def __post_init__(self):
        elements = tuple(self.elements)
        mapping = tuple(self.type_elements) or tuple(enumerate(elements,1))
        normalized, included, labels = [], [], {}
        for label,element in mapping:
            label = particle_type(label)
            if label in labels:
                raise ValueError('ADP type mapping repeats a particle type')
            if element == 'NULL':
                element = None
            if element is not None and element not in elements:
                raise ValueError('ADP type mapping names an unknown element')
            labels[label] = None if element is None else elements.index(element)
            normalized.append((label,element))
            if element is not None:
                included.append((label,element))
        if not included:
            raise ValueError('ADP requires at least one included element mapping')
        base = EAM(elements,self.embedding,self.density,self.pair,self.drho,self.dr,self.cutoff,
                   type_elements=included,masses=self.masses)
        if len(base.density) != len(elements):
            raise ValueError('ADP requires one emitter-density table per element')
        size = len(base.pair)
        nr = len(base.density[0])
        for name in ('dipole','quadrupole'):
            rows = tuple(tuple(map(float,row)) for row in getattr(self,name))
            if len(rows) != size or any(len(row) != nr for row in rows):
                raise ValueError('ADP needs dipole and quadrupole tables for every symmetric element pair on the radial grid')
            tables = tuple(_Table(row,self.dr) for row in rows)
            object.__setattr__(self,name,rows)
            object.__setattr__(self,'_'+name,tables)
        for name in ('elements','embedding','density','pair','masses'):
            object.__setattr__(self,name,getattr(base,name))
        object.__setattr__(self,'type_elements',tuple(normalized))
        object.__setattr__(self,'_base',base)
        object.__setattr__(self,'_labels',labels)

    @classmethod
    def from_file(cls, path, *, type_elements=()):
        """Read an extended setfl ADP file, retaining coefficients for restart."""
        with open(path,encoding='ascii') as stream:
            for _ in range(3):
                if not stream.readline():
                    raise ValueError('incomplete ADP comment header')
            header = stream.readline().split('#',1)[0].split()
            if not header or int(header[0]) < 1 or int(header[0]) != len(header)-1:
                raise ValueError('ADP header must list its element names')
            elements = tuple(header[1:])
            grid = stream.readline().split('#',1)[0].split()
            if len(grid) != 5:
                raise ValueError('invalid ADP grid header')
            nrho,nr = int(grid[0]),int(grid[2])
            drho,dr,cutoff = (float(grid[k].replace('D','e').replace('d','e')) for k in (1,3,4))
            if nrho < 5 or nr < 5:
                raise ValueError('ADP grids require at least five samples')
            tokens = iter(token for line in stream for token in line.split('#',1)[0].split())
            embedding,density,masses = [],[],[]
            for _ in elements:
                try:
                    next(tokens)  # Atomic number, lattice constant and lattice name are descriptive.
                    masses.append(float(next(tokens).replace('D','e').replace('d','e')))
                    next(tokens)
                    next(tokens)
                except (StopIteration,ValueError) as exc:
                    raise ValueError('incomplete ADP element metadata') from exc
                embedding.append(_floats(tokens,nrho))
                density.append(_floats(tokens,nr))
            count = len(elements)*(len(elements)+1)//2
            pair,dipole,quadrupole = ([_floats(tokens,nr) for _ in range(count)] for _ in range(3))
            if next(tokens,None) is not None:
                raise ValueError('unexpected data after ADP tables')
        return cls(elements,embedding,density,pair,dipole,quadrupole,drho,dr,cutoff,
                   type_elements=type_elements,masses=masses)

    def _evaluate(self, state, tally):
        if any(t not in self._labels for t in state.types):
            raise ValueError('particle type has no ADP element mapping; use an explicit NULL mapping to exclude it')
        included = [i for i,t in enumerate(state.types) if self._labels[t] is not None]
        if not included:
            return Evaluation(0.,((0.,0.,0.),)*len(state.ids))
        if len(included) == len(state.ids):
            active = state
        else:
            active = State(tuple(state.ids[i] for i in included),tuple(state.masses[i] for i in included),
                tuple(state.positions[i] for i in included),tuple(state.velocities[i] for i in included),
                cell=state.cell,step=state.step,types=tuple(state.types[i] for i in included))
        base = self._base._evaluate(active,tally)
        types = [self._labels[t] for t in active.types]
        n = len(active.ids)
        mu = [[0.,0.,0.] for _ in range(n)]
        lam = [[[0.]*3 for _ in range(3)] for _ in range(n)]
        pairs = []
        for i,j,delta,squared in neighbor_pairs(active,self.cutoff):
            r = sqrt(squared)  # The EAM evaluation already rejects overlapping active particles.
            a,b = max(types[i],types[j]),min(types[i],types[j])
            k = a*(a+1)//2+b
            u,du = self._dipole[k].at(r)
            w,dw = self._quadrupole[k].at(r)
            for axis,d in enumerate(delta):
                mu[i][axis] += u*d
                mu[j][axis] -= u*d
                for other,e in enumerate(delta):
                    value = w*d*e
                    lam[i][axis][other] += value
                    lam[j][axis][other] += value
            pairs.append((i,j,delta,r,u,du,w,dw))
        angular_energy = 0.
        for moment,tensor in zip(mu,lam):
            trace = fsum(tensor[a][a] for a in range(3))/3.
            for a in range(3):
                tensor[a][a] -= trace
            # Computing the traceless tensor first avoids subtracting two large
            # positive energies in an almost isotropic atomic environment.
            angular_energy += .5*fsum(v*v for v in moment)
            angular_energy += .5*fsum(v*v for row in tensor for v in row)
        forces = [list(row) for row in base.forces]
        for i,j,delta,r,u,du,w,dw in pairs:
            difference = tuple(a-b for a,b in zip(mu[i],mu[j]))
            tensor_delta = tuple(fsum((lam[i][a][b]+lam[j][a][b])*delta[b] for b in range(3))
                                 for a in range(3))
            radial = (du*fsum(a*b for a,b in zip(difference,delta))+
                      dw*fsum(a*b for a,b in zip(tensor_delta,delta)))/r
            addition = tuple(-u*d-2*w*t-radial*x for d,t,x in zip(difference,tensor_delta,delta))
            for axis,value in enumerate(addition):
                forces[i][axis] += value
                forces[j][axis] -= value
            if tally is not None:
                _add_outer(tally,delta,addition)
        energy = base.energy+angular_energy
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):
            raise ValueError('ADP energy or force exceeds the finite range')
        complete = [(0.,0.,0.)]*len(state.ids)
        for i,row in zip(included,forces):
            complete[i] = tuple(row)
        return Evaluation(energy,tuple(complete))
