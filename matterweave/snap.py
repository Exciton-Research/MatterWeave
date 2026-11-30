"""Spectral neighbor analysis energies with analytic SU(2) chain derivatives."""

from dataclasses import dataclass,field
from itertools import product
from math import cos,fsum,hypot,isfinite,pi,sin
from numbers import Integral
from pathlib import Path
import shlex
from types import MappingProxyType

from .core import Evaluation,particle_type
from .covalent_images import _ActiveSites
from .differentiation import Scalar,compose,reverse,value
from .interactions import _number
from .potentials import _VirialPotential
from .pressure import _add_outer
from .snap_math import matrix_layers,indices,contract
from .structure import _edges,_positive_integer


def _sum(terms):
    terms=tuple(terms)
    return compose(fsum(value(x) for x in terms),terms,(1.,)*len(terms))


def _sinc(x):
    return 1.-x*x/6.+x**4/120.-x**6/5040. if abs(x)<1e-3 else sin(x)/x


def _cutoff(r,lower,upper):
    if r<=lower:return 1.,0.
    if r>=upper:return 0.,0.
    angle=.5*pi*(upper-r)/(upper-lower);s,c=sin(angle),cos(angle)
    return s*s,-pi/(upper-lower)*s*c


def _rising_cutoff(r,lower,upper):
    if r<=lower:return 0.,0.
    if r>=upper:return 1.,0.
    angle=.5*pi*(r-lower)/(upper-lower);s,c=sin(angle),cos(angle)
    return s*s,pi/(upper-lower)*s*c


def _quaternion(vector,cutoff,rfac0,rmin0):
    radius=hypot(*vector);alpha=rfac0*pi/(cutoff-rmin0)
    if not radius:
        if rmin0 and rfac0:raise ValueError('SNAP orientation is undefined at overlap with nonzero rmin0')
        return ((1.,0.),(0.,0.)),((0.,0.,0.),(0.,0.,-alpha),(0.,alpha,0.),(-alpha,0.,0.))
    normal=tuple(v/radius for v in vector);theta=rfac0*pi*((radius-rmin0)/(cutoff-rmin0));s,c=sin(theta),cos(theta);g=alpha*_sinc(theta) if not rmin0 else s/radius
    matrix=tuple(tuple(alpha*c*normal[k]*normal[a]+g*((k==a)-normal[k]*normal[a]) for a in range(3)) for k in range(3))
    return ((c,-g*vector[2]),(g*vector[1],-g*vector[0])),(tuple(-alpha*s*n for n in normal),tuple(-v for v in matrix[2]),matrix[1],tuple(-v for v in matrix[0]))


@dataclass(frozen=True)
class SNAP(_VirialPotential):
    """Named rows (element,radius,weight) and (element,coefficient_vector).

    Coefficients contain an intercept, every linear bispectrum coefficient,
    then optional quadratic upper-triangle coefficients in source order.
    """
    elements: tuple
    coefficients: tuple
    twojmax: int = 6
    type_elements: tuple = ()
    rcutfac: float = 1.
    rfac0: float = .99363
    rmin0: float = 0.
    switchflag: int = 1
    bzeroflag: int = 1
    quadraticflag: int = 0
    chemflag: int = 0
    bnormflag: int = 0
    wselfallflag: int = 0
    switchinnerflag: int = 0
    inner_parameters: tuple = ()
    images: bool = False
    search: str = 'auto'
    max_images: int = 100000
    max_sites: int = 1000000
    max_terms: int = 10000000
    cutoff: float = field(init=False)

    def __post_init__(self):
        if isinstance(self.twojmax,bool) or not isinstance(self.twojmax,Integral) or not 0<=self.twojmax<=32:raise ValueError('SNAP twojmax must be an integer from zero through 32')
        object.__setattr__(self,'twojmax',int(self.twojmax))
        for name in ('switchflag','bzeroflag','quadraticflag','chemflag','bnormflag','wselfallflag','switchinnerflag'):
            flag=getattr(self,name)
            if not isinstance(flag,(bool,Integral)) or flag not in (0,1):raise ValueError('SNAP '+name+' must be zero or one')
            object.__setattr__(self,name,int(flag))
        _number(self.rcutfac,'SNAP cutoff factor',positive=True);_number(self.rfac0,'SNAP radial mapping factor',nonnegative=True);_number(self.rmin0,'SNAP radial origin')
        if self.rfac0>1.:raise ValueError('SNAP radial mapping factor must not exceed one')
        for name in ('rcutfac','rfac0','rmin0'):object.__setattr__(self,name,float(getattr(self,name)))
        if type(self.images) is not bool or self.search not in ('auto','all','cell'):raise ValueError('SNAP requires a boolean image choice and valid search')
        for name in ('max_images','max_sites','max_terms'):object.__setattr__(self,name,_positive_integer(getattr(self,name),name))
        metadata={}
        for row in self.elements:
            if len(row)!=3 or not isinstance(row[0],str) or not row[0] or any(c.isspace() or c=='#' for c in row[0]) or row[0]=='NULL':raise ValueError('SNAP elements require a name, radius and weight')
            name,radius,weight=row;_number(radius,'SNAP element radius',positive=True);_number(weight,'SNAP neighbor weight')
            if name in metadata:raise ValueError('duplicate SNAP element')
            metadata[name]=(float(radius),float(weight))
        if not metadata:raise ValueError('SNAP requires element metadata')
        labels={}
        for row in self.type_elements or tuple(enumerate(metadata,1)):
            if len(row)!=2:raise ValueError('SNAP mappings require particle type and element')
            kind=particle_type(row[0]);name=row[1]
            if kind in labels or name!='NULL' and name not in metadata:raise ValueError('SNAP mapping has a duplicate type or unknown element')
            labels[kind]=None if name=='NULL' else name
        active=tuple(dict.fromkeys(name for _,name in sorted(labels.items()) if name is not None))
        if not active:raise ValueError('SNAP requires an active element mapping')
        if self.chemflag and set(active)!=set(metadata):raise ValueError('chemical SNAP requires exactly the mapped elements in its metadata')
        if any(not isfinite(self.rcutfac*(metadata[a][0]+metadata[b][0])) or self.rcutfac*(metadata[a][0]+metadata[b][0])<=self.rmin0 for a,b in product(active,repeat=2)):raise ValueError('SNAP pair cutoffs must be finite and exceed rmin0')
        inner={}
        for row in self.inner_parameters:
            if len(row)!=3 or row[0] not in metadata or row[0] in inner:raise ValueError('SNAP inner switches require unique element, center and half-width rows')
            _number(row[1],'SNAP inner switch center',nonnegative=True);_number(row[2],'SNAP inner switch half-width',nonnegative=True);inner[row[0]]=(float(row[1]),float(row[2]))
        if self.switchinnerflag and (any(name not in inner for name in active) or any(inner[name][1]<=0 for name in active)):raise ValueError('active SNAP inner switches require positive half-widths for every mapped element')
        triples=indices(self.twojmax);channels=len(active) if self.chemflag else 1;count=len(triples)*channels**3;required=1+count+(count*(count+1)//2 if self.quadraticflag else 0);coefficients={}
        for row in self.coefficients:
            if len(row)!=2 or row[0] not in metadata or row[0] in coefficients:raise ValueError('SNAP coefficients require unique named vectors')
            values=tuple(row[1])
            if len(values)!=required:raise ValueError('SNAP coefficient count does not match its angular and chemical settings')
            for coefficient in values:_number(coefficient,'SNAP coefficient')
            coefficients[row[0]]=tuple(map(float,values))
        if any(name not in coefficients for name in active):raise ValueError('every active SNAP element requires coefficients')
        object.__setattr__(self,'elements',tuple((name,*values) for name,values in metadata.items()));object.__setattr__(self,'coefficients',tuple(coefficients.items()));object.__setattr__(self,'type_elements',tuple((kind,name or 'NULL') for kind,name in sorted(labels.items())));object.__setattr__(self,'inner_parameters',tuple((name,*values) for name,values in inner.items()))
        object.__setattr__(self,'_metadata',MappingProxyType(metadata));object.__setattr__(self,'_labels',MappingProxyType(labels));object.__setattr__(self,'_coefficients',MappingProxyType(coefficients));object.__setattr__(self,'_inner',MappingProxyType(inner));object.__setattr__(self,'_active',active);object.__setattr__(self,'_channels',channels);object.__setattr__(self,'_triples',triples);object.__setattr__(self,'_count',count);object.__setattr__(self,'cutoff',max(2*self.rcutfac*metadata[name][0] for name in active))

    def _stars(self,state):
        if any(kind not in self._labels for kind in state.types):raise ValueError('particle type has no SNAP element mapping')
        active=tuple(i for i,kind in enumerate(state.types) if self._labels[kind] is not None);subset=_ActiveSites(state,active);stars=[[] for _ in state.ids];complete=self.images or getattr(state,'_sum_periodic_images',False) or bool(state.cell and any(periodic and width<=2*self.cutoff for width,periodic in zip(state.cell.face_heights,state.cell.periodic)));count=len(active)
        if count>self.max_sites:raise ValueError('SNAP primary sites exceed max_sites')
        limit=getattr(state,'_image_limit',self.max_images)
        for first,second,delta,radius in _edges(subset,self.cutoff,complete,None,self.search,limit,self.max_sites):
            i,j=active[first],active[second];a,b=self._labels[state.types[i]],self._labels[state.types[j]];cutoff=self.rcutfac*(self._metadata[a][0]+self._metadata[b][0])
            if radius>=cutoff:continue
            for center,neighbor,vector,label in ((i,j,tuple(-v for v in delta),b),(j,i,delta,a)):
                if self._metadata[label][1]:stars[center].append((neighbor,vector,cutoff));count+=1
                if count>self.max_sites:raise ValueError('SNAP image stars exceed max_sites')
        return stars

    def _site(self,state,index,star,derivatives):
        name=self._labels[state.types[index]];channel=self._active.index(name) if self.chemflag else 0;tape=[];variables=[];layers=[]
        for neighbor,vector,cutoff in star:
            other=self._labels[state.types[neighbor]];radius=hypot(*vector);sf,ds=_cutoff(radius,self.rmin0,cutoff) if self.switchflag else (1.,0.)
            if self.switchinnerflag:
                center=.5*(self._inner[name][0]+self._inner[other][0]);width=.5*(self._inner[name][1]+self._inner[other][1]);inner,di=_rising_cutoff(radius,center-width,center+width);sf,ds=sf*inner,ds*inner+sf*di
            if not sf and not ds:continue
            if not radius and ds:raise ValueError('SNAP radial switch has an undefined force at overlap')
            quaternion,jacobian=_quaternion(vector,cutoff,self.rfac0,self.rmin0);coordinates=tuple(Scalar(v,tape) for v in vector) if derivatives else vector;variables.append((neighbor,vector,coordinates));flat=tuple(v for pair in quaternion for v in pair);mapped=tuple(compose(v,coordinates,derivative) for v,derivative in zip(flat,jacobian));a,b=mapped[:2],mapped[2:];weight=self._metadata[other][1];normal=tuple(v/radius for v in vector) if radius else (0.,)*3;factor=compose(sf*weight,coordinates,tuple(ds*weight*n for n in normal));u=matrix_layers(a,b,self.twojmax);layers.append((self._active.index(other) if self.chemflag else 0,tuple(tuple((real*factor,imag*factor) for real,imag in layer) for layer in u)))
        fields=[]
        for element in range(self._channels):
            fields.append(tuple(tuple((_sum(layer[j][k][0] for kind,layer in layers if kind==element),_sum(layer[j][k][1] for kind,layer in layers if kind==element)) for k in range((j+1)**2)) for j in range(self.twojmax+1)))
        result=[]
        for first,second,third in product(range(self._channels),repeat=3):
            selves=tuple(self.wselfallflag or kind==channel for kind in (first,second,third))
            for j1,j2,j in self._triples:result.append(contract(fields[first][j1],fields[second][j2],fields[third][j],j1,j2,j,selves,bool(self.bzeroflag),bool(self.bnormflag)))
        return tuple(result),tape,variables

    def _calculate(self,state,tally,derivatives,need_descriptors=False):
        if any(kind not in self._labels for kind in state.types):raise ValueError('particle type has no SNAP element mapping')
        needed=sum(self._labels[kind] is not None and (need_descriptors or any(self._coefficients[self._labels[kind]][1:])) for kind in state.types)
        work=sum(((j1+1)*(j2+1))**2 for j1,j2,j in self._triples)*self._channels**3*needed
        if work>self.max_terms:raise ValueError('SNAP bispectrum contractions exceed max_terms')
        stars=self._stars(state) if needed else [[] for _ in state.ids];forces=[[0.,0.,0.] for _ in state.ids];energies=[];descriptors=[]
        for i,kind in enumerate(state.types):
            name=self._labels[kind]
            if name is None:energies.append(0.);descriptors.append((0.,)*self._count);continue
            coefficients=self._coefficients[name]
            if not need_descriptors and not any(coefficients[1:]):energies.append(coefficients[0]);descriptors.append((0.,)*self._count);continue
            row,tape,variables=self._site(state,i,stars[i],derivatives);terms=[coefficients[0]]+[a*b for a,b in zip(coefficients[1:self._count+1],row)]
            if self.quadraticflag:
                offset=self._count+1
                for first in range(self._count):
                    terms.append(.5*coefficients[offset]*row[first]*row[first]);offset+=1
                    for second in range(first+1,self._count):terms.append(coefficients[offset]*row[first]*row[second]);offset+=1
            energy=_sum(terms);energies.append(value(energy));descriptors.append(tuple(value(v) for v in row))
            if derivatives:
                reverse(energy)
                for neighbor,vector,coordinates in variables:
                    gradient=tuple(v.gradient for v in coordinates)
                    if i!=neighbor:
                        for axis,force in enumerate(gradient):forces[i][axis]+=force;forces[neighbor][axis]-=force
                    if tally is not None:_add_outer(tally,vector,tuple(-g for g in gradient))
                tape.clear()
        if not all(isfinite(v) for v in (*energies,*(v for row in forces for v in row))):raise ValueError('SNAP energy or force exceeds the finite range')
        return Evaluation(fsum(energies),tuple(map(tuple,forces))),tuple(energies),tuple(descriptors)

    def _evaluate(self,state,tally):return self._calculate(state,tally,True)[0]
    def atomic_energies(self,state):return self._calculate(state,None,False)[1]
    def bispectrum(self,state):return self._calculate(state,None,False,True)[2]

    @classmethod
    def from_files(cls,coefficient_file,parameter_file,*,type_elements=(),**options):
        """Read standard SNAP coefficient and parameter files into immutable data."""
        def words(path):
            return [shlex.split(line,comments=True,posix=True) for line in Path(path).read_text().splitlines() if shlex.split(line,comments=True,posix=True)]
        lines=words(coefficient_file)
        if not lines or len(lines[0])!=2:raise ValueError('SNAP coefficient file requires element and coefficient counts')
        try:count,width=map(int,lines[0])
        except ValueError as exc:raise ValueError('SNAP coefficient counts must be integers') from exc
        if count<=0 or width<=0 or width>options.get('max_terms',10000000):raise ValueError('SNAP coefficient count is invalid or exceeds max_terms')
        tokens=[word for line in lines[1:] for word in line];position=0;elements=[];coefficients=[]
        try:
            for _ in range(count):
                name=tokens[position];radius,weight=map(float,tokens[position+1:position+3]);position+=3;values=tuple(map(float,tokens[position:position+width]));position+=width
                if len(values)!=width:raise ValueError('incomplete SNAP coefficient block')
                elements.append((name,radius,weight));coefficients.append((name,values))
        except (IndexError,ValueError) as exc:raise ValueError('invalid SNAP coefficient block') from exc
        if position!=len(tokens):raise ValueError('extra data after SNAP coefficient blocks')
        mapping=tuple(type_elements) or tuple(enumerate((row[0] for row in elements),1));active=tuple(dict.fromkeys(name for kind,name in sorted(mapping) if name!='NULL'));params={};inner={};seen=set();integer={'twojmax','switchflag','bzeroflag','quadraticflag','chemflag','bnormflag','wselfallflag','switchinnerflag'}
        for row in words(parameter_file):
            key=row[0]
            if key in seen:raise ValueError('duplicate SNAP parameter '+key)
            seen.add(key)
            try:
                if key in ('sinner','dinner'):
                    if len(row)!=len(active)+1:raise ValueError('SNAP inner switch parameter count does not match mapped elements')
                    inner[key]=tuple(map(float,row[1:]));continue
                if len(row)!=2:raise ValueError('SNAP parameters require one value')
                if key in integer:params[key]=int(row[1])
                elif key in ('rcutfac','rfac0','rmin0'):params[key]=float(row[1])
                elif key in ('chunksize','parallelthresh'):_positive_integer(int(row[1]),key)
                else:raise ValueError('unknown SNAP parameter '+key)
            except (TypeError,ValueError) as exc:raise ValueError('invalid SNAP parameter '+key) from exc
        if not {'rcutfac','twojmax'}<=seen:raise ValueError('SNAP parameter file requires rcutfac and twojmax')
        if inner:
            if set(inner)!={'sinner','dinner'}:raise ValueError('SNAP inner switching requires both sinner and dinner')
            params['inner_parameters']=tuple((name,s,d) for name,s,d in zip(active,inner['sinner'],inner['dinner']))
        params.update(options)
        return cls(tuple(elements),tuple(coefficients),type_elements=mapping,**params)
