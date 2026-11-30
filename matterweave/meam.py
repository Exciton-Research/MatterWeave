"""Native conventional MEAM with screened angular density and analytic forces."""

from dataclasses import dataclass
from math import isfinite,sqrt
from pathlib import Path
import re
import shlex

from .core import Evaluation,particle_type
from .meam_density import contribution,embedding_gradient,features,screening
from .meam_reference import _COORDINATION,_GLOBAL,_PAIR,_Parameters
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer


def _number(value):
    if isinstance(value,bool):
        raise ValueError('MEAM coefficients must be finite numbers')
    try:
        result = float(str(value).replace('D','e').replace('d','e'))
    except (ValueError,TypeError) as exc:
        raise ValueError('MEAM coefficients must be finite numbers') from exc
    if not isfinite(result):
        raise ValueError('MEAM coefficients must be finite numbers')
    return result


def _library(rows):
    result,names = [],set()
    for row in rows:
        if len(row) != 19 or not isinstance(row[0],str) or not row[0] or row[0] in names:
            raise ValueError('MEAM library requires distinct element names and 19 columns per entry')
        name,lattice = row[:2]
        if lattice not in _COORDINATION:
            raise ValueError('unknown MEAM reference lattice')
        entry = (name,lattice)+tuple(_number(v) for v in row[2:])
        if entry[3] != int(entry[3]) or entry[3] <= 0. or entry[4] <= 0.:
            raise ValueError('MEAM atomic numbers must be positive integers and masses must be positive')
        if entry[2] != _COORDINATION[lattice] or entry[13] != 1.:
            raise ValueError('MEAM library requires reference coordination and t0 = 1')
        if entry[18] not in (-5,0,1,3,4):
            raise ValueError('MEAM supports ibar -5, 0, 1, 3 and 4')
        if entry[10] <= 0. or any(v < 0. for v in entry[6:10]):
            raise ValueError('MEAM lattice constants must be positive and beta values nonnegative')
        names.add(name)
        result.append(entry)
    if not result:
        raise ValueError('MEAM requires at least one library element')
    return tuple(result)


def _records(records,count):
    result = []
    for record in records:
        if len(record) != 3:
            raise ValueError('MEAM parameters require keyword, element indices and value')
        name,indices,value = record
        arity = 0 if name in _GLOBAL else 1 if name == 'rho0' else 2 if name in _PAIR else 3 if name in ('Cmin','Cmax') else -1
        if arity < 0 or len(indices) != arity:
            raise ValueError('unknown MEAM parameter or incorrect number of element indices')
        if any(type(i) is not int or not 1 <= i <= count for i in indices):
            raise ValueError('MEAM parameter indices start at 1 and must refer to selected library elements')
        if name == 'lattce':
            if value not in _COORDINATION:
                raise ValueError('unknown MEAM pair reference lattice')
        else:
            value = _number(value)
        result.append((name,tuple(indices),value))
    return tuple(result)


@dataclass(frozen=True)
class MEAM(_VirialPotential):
    """Baskes MEAM, including alloys, screening, 2NN reference pairs and ZBL.

    Library rows have the conventional 19 columns. Parameters are ordered
    (keyword, one-based element indices, value) records. Files are embedded
    as coefficients in run files and checkpoints.
    """

    library: tuple
    parameters: tuple = ()
    type_elements: tuple = ()

    _columns = 19
    _read_library = staticmethod(_library)
    _parameter_class = _Parameters

    def __post_init__(self):
        library = self._read_library(self.library)
        records = _records(self.parameters,len(library))
        elements = tuple(row[0] for row in library)
        mapping = tuple(self.type_elements) or tuple(enumerate(elements,1))
        labels,normalized = {},[]
        for label,element in mapping:
            label = particle_type(label)
            if element == 'NULL':
                element = None
            if label in labels or (element is not None and element not in elements):
                raise ValueError('MEAM requires distinct type mappings to selected elements or NULL')
            labels[label] = None if element is None else elements.index(element)
            normalized.append((label,element))
        if not any(v is not None for v in labels.values()):
            raise ValueError('MEAM requires at least one included element mapping')
        try:
            p = self._parameter_class(library,records)
        except (OverflowError,ZeroDivisionError) as exc:
            raise ValueError('MEAM coefficients cannot produce finite reference densities and pair tables') from exc
        for name,value in (('library',library),('parameters',records),('type_elements',tuple(normalized)),
                           ('elements',elements),('masses',tuple(row[4] for row in library)),('_labels',labels),
                           ('_parameters',p),('_features',tuple(features(p,a) for a in range(len(library)))),
                           ('cutoff',p.flags['rc'])):
            object.__setattr__(self,name,value)

    @classmethod
    def from_files(cls,library_file,parameter_file=None,*,elements,type_elements=()):
        elements = tuple(elements)
        if not elements or len(set(elements)) != len(elements) or any(not isinstance(e,str) or not e for e in elements):
            raise ValueError('MEAM files require an ordered list of distinct element names')
        tokens = shlex.split(Path(library_file).read_text(encoding='ascii'),comments=True)
        columns = cls._columns
        if len(tokens)%columns:
            raise ValueError(f'{cls.__name__} library entries require {columns} columns')
        selected = {}
        for start in range(0,len(tokens),columns):
            row = tokens[start:start+columns]
            if row[0] in elements and row[0] not in selected:
                selected[row[0]] = row
        if set(elements)-selected.keys():
            raise ValueError('requested MEAM element is missing from the library')
        records = []
        if parameter_file is not None:
            content = Path(parameter_file).read_text(encoding='ascii')
            # Assignments may span lines or share a line; comments and quotes
            # follow the conventional Fortran parameter-file spelling.
            lexer = shlex.shlex(content,posix=True,punctuation_chars='(),=')
            lexer.whitespace_split = True
            lexer.commenters = '#'
            raw = list(lexer)
            tokens = []
            for token in raw:
                tokens.extend(list(token) if all(c in '(),=' for c in token) else [token])
            i = 0
            while i < len(tokens):
                name = tokens[i]
                i += 1
                indices = []
                if i < len(tokens) and tokens[i] == '(':
                    i += 1
                    while i < len(tokens) and tokens[i] != ')':
                        if indices:
                            if tokens[i] != ',':
                                raise ValueError('MEAM element indices must be separated by commas')
                            i += 1
                        if i >= len(tokens) or not re.fullmatch(r'[1-9][0-9]*',tokens[i]):
                            raise ValueError('MEAM element indices must be positive integers')
                        indices.append(int(tokens[i]))
                        i += 1
                    if i >= len(tokens):
                        raise ValueError('unterminated MEAM element indices')
                    i += 1
                if i >= len(tokens) or tokens[i] != '=' or i+1 >= len(tokens):
                    raise ValueError('MEAM parameters require keyword(indices) = value')
                records.append((name,tuple(indices),tokens[i+1]))
                i += 2
        return cls(tuple(selected[e] for e in elements),tuple(records),type_elements)

    def _evaluate(self,state,tally):
        try:
            types = [self._labels[t] for t in state.types]
        except KeyError as exc:
            raise ValueError('particle type has no MEAM element mapping') from exc
        p = self._parameters
        count = len(state.ids)
        centers = getattr(state,'_meam_centers',count)
        owners = getattr(state,'_meam_owners',None)
        width = len(self._features[0])
        moments = [[0.]*width for _ in range(count)]
        neighbors = [[] for _ in range(count)]
        pairs = []
        # Include the complete screening ellipse; unlike a Verlet list this
        # radius does not depend on an arbitrary skin or rebuild schedule.
        radius = self.cutoff*sqrt(max(max(row) for row in p.bounds))
        candidates = state._meam_pairs if owners is not None else neighbor_pairs(state,radius)
        for i,j,delta,squared in candidates:
            if types[i] is None or types[j] is None:
                continue
            if squared == 0.:
                raise ValueError('MEAM does not allow overlapping atoms')
            vector = tuple(-x for x in delta)
            neighbors[i].append((j,vector,squared))
            neighbors[j].append((i,delta,squared))
            if squared < self.cutoff**2:
                pairs.append((i,j,vector,squared))
        active = []
        energy = 0.
        for i,j,v,squared in pairs:
            a,b = types[i],types[j]
            s,ds = screening(p,a,b,i,j,v,squared,neighbors,types)
            if s == 0.:
                continue
            r = sqrt(squared)
            ci,gi = contribution(p,b,v,r,self._features[b])
            cj,gj = contribution(p,a,tuple(-x for x in v),r,self._features[a])
            for k in range(width):
                moments[i][k] += s*ci[k]
                moments[j][k] += s*cj[k]
            phi,dphi = p.tables[min(a,b),max(a,b)].at(r)
            weight = 1. if j<centers else .5
            energy += weight*s*phi
            active.append((i,j,v,r,s,ds,ci,gi,cj,gj,weight*phi,weight*dphi))
        derivatives = []
        for i,(a,values) in enumerate(zip(types,moments)):
            value,gradient = embedding_gradient(p,a,values) if a is not None and i<centers else (0.,[0.]*width)
            energy += value
            derivatives.append(gradient)
        forces = [[0.,0.,0.] for _ in range(count)]

        def apply(i,j,v,gradient):
            a,b = (i,j) if owners is None else (owners[i],owners[j])
            if a!=b:
                for axis in range(3):
                    forces[a][axis] += gradient[axis]
                    forces[b][axis] -= gradient[axis]
            if tally is not None:
                _add_outer(tally,tuple(-x for x in v),gradient)

        for i,j,v,r,s,ds,ci,gi,cj,gj,phi,dphi in active:
            di,dj = derivatives[i],derivatives[j]
            gradient = tuple(s*(dphi*v[c]/r+sum(di[k]*gi[k][c]-dj[k]*gj[k][c] for k in range(width))) for c in range(3))
            apply(i,j,v,gradient)
            coefficient = phi+sum(x*y for x,y in zip(di,ci))+sum(x*y for x,y in zip(dj,cj))
            for k,vector,gradient in ds:
                apply(i,k,vector,tuple(coefficient*x for x in gradient))
        return Evaluation(energy,tuple(tuple(row) for row in forces))
