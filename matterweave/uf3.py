"""UF3 cubic radial/tensor splines with complete periodic neighbor-image stars."""

from bisect import bisect_right
from dataclasses import dataclass,field
from itertools import combinations,combinations_with_replacement,product
from math import fsum,hypot,isfinite,sqrt
from numbers import Integral
from pathlib import Path
from types import MappingProxyType

from .core import Evaluation,particle_type
from .covalent_images import _ActiveSites
from .interactions import _number
from .neighbors import neighbor_pairs,image_pairs,_check_search
from .potentials import _VirialPotential
from .pressure import _add_outer


class _Basis:
    def __init__(self,knots):
        knots=tuple(knots)
        for value in knots:_number(value,'UF3 spline knot',nonnegative=True)
        self.knots=tuple(map(float,knots));self.count=len(knots)-4
        if self.count<4 or any(b<a for a,b in zip(knots,knots[1:])):
            raise ValueError('UF3 cubic splines require nondecreasing knots and at least four coefficients')
        if len(set(knots[:4]))!=1 or len(set(knots[-4:]))!=1 or not knots[3]<knots[-4] or not isfinite(knots[-4]-knots[3]):
            raise ValueError('UF3 knots require four repeated endpoints and a positive finite domain')
        if any(knots[i]==knots[i+4] for i in range(self.count)):
            raise ValueError('UF3 spline basis has empty support')
        self.lower,self.upper=self.knots[3],self.knots[-4]

    def sample(self,q,cache):
        key=(self,q)
        if key in cache:return cache[key]
        if not self.lower<=q<=self.upper:raise ValueError('UF3 distance is outside its spline domain')
        t=self.knots;span=min(self.count-1,max(3,bisect_right(t,q)-1));previous={span:1.};quadratic=None
        for degree in range(1,4):
            values={}
            for i in range(span-degree,span+1):
                a,b=t[i+degree]-t[i],t[i+degree+1]-t[i+1]
                values[i]=((q-t[i])/a*previous.get(i,0.) if a else 0.)+((t[i+degree+1]-q)/b*previous.get(i+1,0.) if b else 0.)
            if degree==2:quadratic=values
            previous=values
        result=[]
        for i in range(span-3,span+1):
            a,b=t[i+3]-t[i],t[i+4]-t[i+1]
            slope=(3*quadratic.get(i,0.)/a if a else 0.)-(3*quadratic.get(i+1,0.)/b if b else 0.)
            result.append((i,previous[i],slope))
        result=tuple(result)
        if not all(isfinite(v) for _,value,slope in result for v in (value,slope)):raise ValueError('UF3 basis exceeds the finite range')
        cache[key]=result;return result


class _PairSpline:
    def __init__(self,cutoff,basis,coefficients):
        _number(cutoff,'UF3 pair cutoff',positive=True);self.cutoff=float(cutoff);self.basis=basis
        if not basis.lower<cutoff<=basis.upper:raise ValueError('UF3 pair cutoff must lie inside its spline domain above the lower bound')
        if len(coefficients)!=basis.count:raise ValueError('UF3 pair coefficient count must equal knot count minus four')
        for value in coefficients:_number(value,'UF3 pair coefficient')
        self.coefficients=tuple(map(float,coefficients));self.active=any(self.coefficients)

    def sample(self,r,cache):
        if not self.active or r>=self.cutoff:return 0.,0.
        values=self.basis.sample(r,cache)
        return (fsum(self.coefficients[i]*v for i,v,d in values),fsum(self.coefficients[i]*d for i,v,d in values))


class _TensorSpline:
    def __init__(self,cutoffs,bases,coefficients):
        if len(cutoffs)!=3 or len(bases)!=3:raise ValueError('UF3 triplets require three cutoffs and knot vectors')
        for cutoff,basis in zip(cutoffs,bases):
            _number(cutoff,'UF3 triplet cutoff',positive=True)
            if not basis.lower<cutoff<=basis.upper:raise ValueError('UF3 triplet cutoff must lie inside its spline domain')
        shape=tuple(b.count for b in bases);tensor=[]
        if len(coefficients)!=shape[0]:raise ValueError('UF3 tensor first dimension differs from the ij basis')
        for plane in coefficients:
            if len(plane)!=shape[1]:raise ValueError('UF3 tensor second dimension differs from the ik basis')
            normalized=[]
            for row in plane:
                if len(row)!=shape[2]:raise ValueError('UF3 tensor third dimension differs from the jk basis')
                for value in row:_number(value,'UF3 tensor coefficient')
                normalized.append(tuple(map(float,row)))
            tensor.append(tuple(normalized))
        self.cutoffs=tuple(map(float,cutoffs));self.bases=bases;self.coefficients=tuple(tensor)
        self.active=any(v for plane in tensor for row in plane for v in row)

    def sample(self,radii,cache):
        if not self.active or any(r<b.lower or r>=c for r,b,c in zip(radii,self.bases,self.cutoffs)):
            return 0.,(0.,0.,0.)
        a,b,c=(basis.sample(r,cache) for basis,r in zip(self.bases,radii));values=[];gradients=[[],[],[]]
        for (i,x,dx),(j,y,dy),(k,z,dz) in product(a,b,c):
            coefficient=self.coefficients[i][j][k]
            if not coefficient:continue
            values.append(coefficient*x*y*z)
            gradients[0].append(coefficient*dx*y*z);gradients[1].append(coefficient*x*dy*z);gradients[2].append(coefficient*x*y*dz)
        return fsum(values),tuple(fsum(row) for row in gradients)


def _transpose(tensor):
    return tuple(tuple(tuple(tensor[i][j][k] for k in range(len(tensor[0][0]))) for i in range(len(tensor))) for j in range(len(tensor[0])))


def _uniform(knots):
    nodes=sorted(set(knots))
    if len(nodes)<2:return False
    width=(nodes[-1]-nodes[0])/(len(nodes)-1)
    return all(abs((b-a)-width)<=1e-12*max(abs(width),abs(a),abs(b)) for a,b in zip(nodes,nodes[1:]))


def _read_file(path,body_order):
    lines=Path(path).read_text(encoding='ascii').splitlines();blocks=[];current=None
    for line in lines:
        if line.lstrip().startswith('#UF3 POT'):
            if current is not None:blocks.append(current)
            words=line.split()
            if 'UNITS:' not in words or words.index('UNITS:')+1>=len(words):raise ValueError('UF3 blocks require UNITS metadata')
            current=[words[words.index('UNITS:')+1],[]]
        elif current is not None:
            text=line.split('#',1)[0].strip()
            if text:current[1].append(text)
    if current is not None:blocks.append(current)
    if not blocks:raise ValueError('UF3 file contains no potential blocks')
    pairs=[];triplets=[];elements=[];units=None
    for unit,records in blocks:
        if not records:raise ValueError('empty UF3 potential block')
        descriptor=records[0].split();kind=descriptor[0]
        if kind=='3B' and body_order==2:continue
        order=2 if kind=='2B' else 3 if kind=='3B' else 0
        if not order or len(descriptor) not in (order+3,order+4):raise ValueError('invalid UF3 block descriptor')
        names=descriptor[1:order+1]
        if descriptor[order+1:order+3]!=['0','3']:raise ValueError('UF3 file import requires leading trim zero and trailing trim three')
        spacing=descriptor[-1] if len(descriptor)==order+4 else 'nk'
        if spacing not in ('uk','nk'):raise ValueError('UF3 knot spacing tag must be uk or nk')
        if units is not None and units!=unit:raise ValueError('UF3 blocks must declare consistent units')
        units=unit
        for name in names:
            if name not in elements:elements.append(name)
        tokens=iter(' '.join(records[1:]).split())
        def take(n,converter=float):return tuple(converter(next(tokens)) for _ in range(n))
        try:
            if order==2:
                cutoff=float(next(tokens));count=int(next(tokens));knots=take(count);number=int(next(tokens));coefficients=take(number)
                if spacing=='uk' and not _uniform(knots):raise ValueError('UF3 uniform knot tag disagrees with its knot vector')
                pairs.append((*names,cutoff,knots,coefficients))
            else:
                cutoffs=take(3);counts=take(3,int);knots=tuple(take(n) for n in counts);shape=take(3,int)
                if any(n<4 for n in shape):raise ValueError('UF3 cubic tensor dimensions must be at least four')
                coefficients=tuple(tuple(take(shape[2]) for _ in range(shape[1])) for _ in range(shape[0]))
                if spacing=='uk' and not all(_uniform(row) for row in knots):raise ValueError('UF3 uniform knot tag disagrees with a tensor knot vector')
                triplets.append((*names,(cutoffs[2],cutoffs[1],cutoffs[0]),(knots[2],knots[1],knots[0]),coefficients))
            if next(tokens,None) is not None:raise ValueError('unexpected values after a UF3 coefficient block')
        except (StopIteration,OverflowError) as exc:raise ValueError('incomplete UF3 coefficient block') from exc
    return tuple(elements),tuple(pairs),tuple(triplets),units


@dataclass(frozen=True)
class UF3(_VirialPotential):
    """Ordered pair and center/unordered-neighbor cubic UF3 interactions.

    Pairs: (element_i,element_j,cutoff,knots,coefficients).
    Triplets: (center,j,k,(cut_ij,cut_ik,cut_jk),(knots_ij,knots_ik,knots_jk),tensor).
    Tensor axes are ij,ik,jk. Complete periodic image stars are intrinsic.
    """
    elements: tuple
    pairs: tuple
    triplets: tuple = ()
    type_elements: tuple = ()
    body_order: int = 3
    units: str = 'native'
    search: str = 'auto'
    max_images: int = 100000
    max_sites: int = 1000000
    cutoff: float = field(init=False)

    def __post_init__(self):
        elements=tuple(self.elements)
        if not elements or len(set(elements))!=len(elements) or any(not isinstance(e,str) or not e or not e.isascii() for e in elements):
            raise ValueError('UF3 elements must be distinct nonempty ASCII names')
        if isinstance(self.body_order,bool) or not isinstance(self.body_order,Integral) or self.body_order not in (2,3):raise ValueError('UF3 body_order must be two or three')
        if not isinstance(self.units,str) or not self.units:raise ValueError('UF3 units metadata must be nonempty text')
        for name in ('max_images','max_sites'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,Integral) or value<1:raise ValueError(name+' must be a positive integer')
            object.__setattr__(self,name,int(value))
        names={name:i for i,name in enumerate(elements)};mapping=[];labels={};excluded=set()
        source=self.type_elements or tuple((i+1,e) for i,e in enumerate(elements))
        for row in source:
            if len(row)!=2:raise ValueError('UF3 type_elements require particle type and element or NULL')
            label=particle_type(row[0]);name=row[1]
            if label in labels or label in excluded:raise ValueError('duplicate UF3 particle type mapping')
            if name=='NULL':excluded.add(label)
            elif name in names:labels[label]=names[name]
            else:raise ValueError('unknown UF3 element mapping')
            mapping.append((label,name))
        if not labels:raise ValueError('UF3 requires at least one active element mapping')
        active=set(labels.values());pool={}
        def basis(values):
            candidate=_Basis(values)
            if candidate.knots not in pool:pool[candidate.knots]=candidate
            return pool[candidate.knots]
        pair_rows=[];pair_map={}
        for row in self.pairs:
            if len(row)!=5 or row[0] not in names or row[1] not in names:raise ValueError('UF3 pairs require two known elements, cutoff, knots and coefficients')
            a,b=sorted((names[row[0]],names[row[1]]));key=(a,b)
            if key in pair_map:raise ValueError('duplicate UF3 pair interaction')
            spline=_PairSpline(row[2],basis(row[3]),row[4]);pair_map[a,b]=pair_map[b,a]=spline
            pair_rows.append((elements[a],elements[b],spline.cutoff,spline.basis.knots,spline.coefficients))
        for a,b in combinations_with_replacement(sorted(active),2):
            if (a,b) not in pair_map:raise ValueError('UF3 requires every active element pair')
        triple_rows=[];triple_map={};leg_limits={}
        if self.body_order==2 and self.triplets:raise ValueError('UF3 body_order two cannot contain active triplet records')
        for row in self.triplets:
            if len(row)!=6 or any(name not in names for name in row[:3]):raise ValueError('UF3 triplets require three known elements, cutoffs, knots and tensor')
            a,b,c=(names[name] for name in row[:3]);cuts=tuple(row[3]);knots=tuple(row[4]);tensor=row[5]
            spline=_TensorSpline(cuts,tuple(basis(x) for x in knots),tensor)
            if b>c:
                b,c=c,b
                spline=_TensorSpline((spline.cutoffs[1],spline.cutoffs[0],spline.cutoffs[2]),
                    (spline.bases[1],spline.bases[0],spline.bases[2]),_transpose(spline.coefficients))
            if (a,b,c) in triple_map:raise ValueError('duplicate UF3 center/neighbor interaction')
            if b==c:
                if spline.cutoffs[0]!=spline.cutoffs[1] or spline.bases[0].knots!=spline.bases[1].knots or spline.coefficients!=_transpose(spline.coefficients):
                    raise ValueError('identical UF3 neighbors require a symmetric tensor and equal leg bases')
            triple_map[a,b,c]=spline;triple_rows.append((elements[a],elements[b],elements[c],spline.cutoffs,tuple(b.knots for b in spline.bases),spline.coefficients))
            if a in active and b in active and c in active:
                leg_limits[a,b]=max(leg_limits.get((a,b),0.),spline.cutoffs[0]);leg_limits[a,c]=max(leg_limits.get((a,c),0.),spline.cutoffs[1])
        if self.body_order==3:
            for a in active:
                for b,c in combinations_with_replacement(sorted(active),2):
                    if (a,b,c) not in triple_map:raise ValueError('UF3 requires every active center/neighbor element combination')
        cutoff=max([pair_map[a,b].cutoff for a in active for b in active]+list(leg_limits.values()))
        _check_search(cutoff,self.search)
        if not 0<cutoff*cutoff<float('inf'):raise ValueError('UF3 cutoff squared exceeds the finite range')
        object.__setattr__(self,'elements',elements);object.__setattr__(self,'pairs',tuple(pair_rows));object.__setattr__(self,'triplets',tuple(triple_rows))
        object.__setattr__(self,'type_elements',tuple(mapping));object.__setattr__(self,'body_order',int(self.body_order));object.__setattr__(self,'cutoff',cutoff)
        for name,value in (('_labels',labels),('_pair_map',pair_map),('_triple_map',triple_map),('_leg_limits',leg_limits)):
            object.__setattr__(self,name,MappingProxyType(value))
        object.__setattr__(self,'_excluded_types',frozenset(excluded))

    @classmethod
    def from_file(cls,path,*,body_order=3,type_elements=(),search='auto',max_images=100000,max_sites=1000000):
        if isinstance(body_order,bool) or body_order not in (2,3):raise ValueError('UF3 body_order must be two or three')
        elements,pairs,triplets,units=_read_file(path,body_order)
        return cls(elements,pairs,triplets,type_elements,body_order,units,search,max_images,max_sites)

    def _evaluate(self,state,tally):
        if any(t not in self._labels and t not in self._excluded_types for t in state.types):raise ValueError('particle type has no UF3 element mapping')
        active=tuple(i for i,t in enumerate(state.types) if t not in self._excluded_types);subset=_ActiveSites(state,active)
        if len(active)>self.max_sites:raise ValueError('UF3 image stars exceed max_sites')
        labels=tuple(self._labels[state.types[i]] for i in active);stars=[[] for _ in active];forces=[[0.,0.,0.] for _ in state.ids];energies=[];cache={};sites=len(active)
        cell=state.cell;unique=cell is None or all(not flag or height>2*self.cutoff for flag,height in zip(cell.periodic,cell.face_heights))
        pairs=neighbor_pairs(subset,self.cutoff,method=self.search) if unique else image_pairs(subset,self.cutoff,limit=self.max_images)
        def edge(first,second,vector,r,derivative,factor=1.):
            if not r and derivative:raise ValueError('active UF3 radial force is undefined at overlapping centers')
            addition=tuple(-derivative*(factor*x/r) if r else 0. for x in vector)
            if first!=second:
                for axis,value in enumerate(addition):forces[second][axis]+=value;forces[first][axis]-=value
            if tally is not None:_add_outer(tally,vector,addition)
        for i,j,delta,squared in pairs:
            r=sqrt(squared);a,b=labels[i],labels[j];spline=self._pair_map[a,b]
            if r<spline.cutoff:
                energy,derivative=spline.sample(r,cache);energies.append(2*energy)
                edge(active[i],active[j],tuple(-v for v in delta),r,derivative,2.)
            if self.body_order==3:
                for first,second,vector in ((i,j,tuple(-v for v in delta)),(j,i,tuple(delta))):
                    if r<=self._leg_limits.get((labels[first],labels[second]),0.):
                        sites+=1
                        if sites>self.max_sites:raise ValueError('UF3 image stars exceed max_sites; increase it explicitly')
                        stars[first].append((second,vector,r))
        if self.body_order==3:
            for i,neighbors in enumerate(stars):
                for left,right in combinations(neighbors,2):
                    j,wj,rij=left;k,wk,rik=right
                    if labels[j]>labels[k]:j,k=k,j;wj,wk=wk,wj;rij,rik=rik,rij
                    spline=self._triple_map[labels[i],labels[j],labels[k]]
                    if not spline.active or rij<spline.bases[0].lower or rik<spline.bases[1].lower or rij>=spline.cutoffs[0] or rik>=spline.cutoffs[1]:continue
                    bridge=tuple(y-x for x,y in zip(wj,wk));rjk=hypot(*bridge)
                    energy,derivatives=spline.sample((rij,rik,rjk),cache)
                    if not energy and not any(derivatives):continue
                    energies.append(energy)
                    edge(active[i],active[j],wj,rij,derivatives[0]);edge(active[i],active[k],wk,rik,derivatives[1]);edge(active[j],active[k],bridge,rjk,derivatives[2])
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('UF3 energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))
