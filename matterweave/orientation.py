"""Steinhardt bond order and ten Wolde orientational connection counts."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from heapq import nsmallest
from math import factorial,fsum,hypot,pi,sqrt
from numbers import Integral

from .interactions import _number
from .structure import _edges,_group,_positive_integer


def _degree(value):
    if isinstance(value,bool) or not isinstance(value,Integral) or not 0<=value<=64:raise ValueError('orientational degrees must be integers from zero through 64')
    return int(value)


def _harmonics(degree,vector):
    """Condon-Shortley harmonics in order m=-l,...,+l, with robust polar geometry."""
    radius=hypot(*vector)
    if not radius:raise ValueError('bond orientation is undefined for overlapping selected neighbors')
    xy=hypot(vector[0],vector[1]);cosine=max(-1.,min(1.,vector[2]/radius));sine=xy/radius
    phase=complex(vector[0]/xy,vector[1]/xy) if xy else 1.+0.j
    positive=[];pmm=1.;azimuth=1.+0.j
    for m in range(degree+1):
        if m:pmm*=-(2*m-1)*sine;azimuth*=phase
        value=pmm
        if degree>m:
            previous=pmm;value=(2*m+1)*cosine*pmm
            for k in range(m+2,degree+1):previous,value=value,((2*k-1)*cosine*value-(k+m-1)*previous)/(k-m)
        normalization=sqrt((2*degree+1)/(4*pi)*(factorial(degree-m)/factorial(degree+m)))
        positive.append(normalization*value*azimuth)
    return tuple(((-1 if m%2 else 1)*positive[m].conjugate()) for m in range(degree,0,-1))+tuple(positive)


@lru_cache(maxsize=32)
def _wigner_terms(degree):
    """Exact rational Racah sums before the final square root.

    Identical odd-degree triples cancel under permutation, so their scalar
    third-order invariant is identically zero for any harmonic vector.
    """
    if degree%2:return ()
    facts=tuple(factorial(i) for i in range(3*degree+2));triangle=Fraction(facts[degree]**3,facts[3*degree+1]);terms=[]
    for m1 in range(-degree,degree+1):
        for m2 in range(-degree,degree+1):
            m3=-m1-m2
            if not -degree<=m3<=degree:continue
            total=Fraction(0)
            for t in range(max(0,-m1,m2),min(degree,degree-m1,degree+m2)+1):
                denominator=facts[t]*facts[t+m1]*facts[t-m2]*facts[degree-t]*facts[degree-t-m1]*facts[degree-t+m2]
                total+=Fraction(-1 if t%2 else 1,denominator)
            if not total:continue
            square=triangle*total*total
            for m in (m1,m2,m3):square*=facts[degree+m]*facts[degree-m]
            coefficient=(-1 if (m3%2) else 1)*(-1 if total<0 else 1)*sqrt(float(square));terms.append((m1+degree,m2+degree,m3+degree,coefficient))
    return tuple(terms)


@dataclass(frozen=True)
class BondOrientationalOrder:
    """Per-particle rotational invariants and optional normalized harmonics."""
    ids: tuple
    degrees: tuple
    ql: tuple
    wl: object
    wl_hat: object
    component_degree: object
    components: object
    neighbor_counts: tuple

    def _rows(self,source):
        rows=[]
        for i,q in enumerate(self.ql):
            row=tuple(q)
            if self.wl is not None:row+=tuple(w/sqrt(2*l+1) if source else w for l,w in zip(self.degrees,self.wl[i]))
            if self.wl_hat is not None:row+=self.wl_hat[i]
            if self.components is not None:row+=tuple(v for z in self.components[i] for v in (z.real,z.imag))
            rows.append(row)
        return tuple(rows)

    @property
    def rows(self):
        """Q_l, standard W_l, normalized W_l, then selected complex components."""
        return self._rows(False)

    @property
    def source_rows(self):
        """Use the source's W_l/sqrt(2*l+1) reporting convention."""
        return self._rows(True)


def bond_orientational_order(state,cutoff,*,degrees=(4,6,8,10,12),neighbors=12,wl=False,wl_hat=False,
                             components=None,ids=None,normalization_threshold=1e-6,images=False,
                             special_bonds=None,search='auto',max_images=100000,max_pairs=1000000,max_terms=1000000):
    """Steinhardt harmonic invariants from N nearest or all cutoff neighbors.

    neighbors=None uses every neighbor. Values outside ids and insufficient
    neighborhoods are zero. W_l is the standard full Wigner-3j contraction;
    source_rows supplies the source's differently scaled raw-W columns.
    Normalized components and W_l_hat vanish below the dimensionless Q_l
    threshold. No absolute bond-length threshold is imposed.
    """
    _number(cutoff,'orientational cutoff',positive=True);cutoff=float(cutoff)
    try:degrees=tuple(_degree(v) for v in degrees)
    except TypeError as exc:raise ValueError('orientational degrees require a sequence of integers') from exc
    if not degrees or len(set(degrees))!=len(degrees):raise ValueError('orientational degrees must be nonempty and distinct')
    if neighbors is not None:neighbors=_positive_integer(neighbors,'orientational neighbor count')
    if type(wl) is not bool or type(wl_hat) is not bool:raise ValueError('wl and wl_hat must be booleans')
    if components is not None:
        components=_degree(components)
        if components not in degrees:raise ValueError('component degree must be among the requested degrees')
    _number(normalization_threshold,'orientational normalization threshold',nonnegative=True)
    max_terms=_positive_integer(max_terms,'max_terms')
    if sum((2*l+1)**2 for l in degrees)>max_terms:raise ValueError('orientational degree combinations exceed max_terms')
    centers=_group(state,ids);stars=[[] for _ in state.ids]
    for i,j,delta,r in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):
        if state.ids[i] in centers:stars[i].append((r,state.ids[j],delta))
        if state.ids[j] in centers:stars[j].append((r,state.ids[i],tuple(-v for v in delta)))
    all_q=[];all_w=[];all_hat=[];all_components=[];counts=[]
    coefficients={l:_wigner_terms(l) for l in degrees} if wl or wl_hat else {}
    for star in stars:
        counts.append(len(star))
        if not star or (neighbors is not None and len(star)<neighbors):
            all_q.append((0.,)*len(degrees));all_w.append((0.,)*len(degrees));all_hat.append((0.,)*len(degrees));all_components.append((0.j,)*(2*components+1) if components is not None else ());continue
        selected=nsmallest(neighbors,star) if neighbors is not None else sorted(star);counts[-1]=len(selected);q=[];w=[];hat=[];component_row=()
        for l in degrees:
            harmonics=[_harmonics(l,vector) for _,_,vector in selected]
            average=tuple(complex(fsum(row[m].real for row in harmonics)/len(selected),fsum(row[m].imag for row in harmonics)/len(selected)) for m in range(2*l+1))
            norm=hypot(*(v for z in average for v in (z.real,z.imag)));value=sqrt(4*pi/(2*l+1))*norm;q.append(value)
            normalized=tuple(z/norm for z in average) if norm and value>=normalization_threshold else (0.j,)*(2*l+1)
            if wl or wl_hat:
                terms=coefficients[l];w.append(fsum(c*(average[a]*average[b]*average[d]).real for a,b,d,c in terms));hat.append(fsum(c*(normalized[a]*normalized[b]*normalized[d]).real for a,b,d,c in terms))
            if components==l:component_row=normalized
        all_q.append(tuple(q));all_w.append(tuple(w));all_hat.append(tuple(hat));all_components.append(component_row)
    return BondOrientationalOrder(tuple(state.ids),degrees,tuple(all_q),tuple(all_w) if wl else None,tuple(all_hat) if wl_hat else None,components,tuple(all_components) if components is not None else None,tuple(counts))


def orientational_coordination(state,cutoff,*,degree=6,neighbors=12,threshold=.5,ids=None,order_ids=None,
                               normalization_threshold=1e-6,images=False,special_bonds=None,search='auto',
                               max_images=100000,max_pairs=1000000,max_terms=1000000):
    """Count cutoff neighbors whose normalized harmonic dot product exceeds threshold."""
    _number(threshold,'orientational connection threshold')
    if not -1.<threshold<1.:raise ValueError('orientational connection threshold must lie strictly between minus one and one')
    order=bond_orientational_order(state,cutoff,degrees=(degree,),neighbors=neighbors,components=degree,ids=order_ids,
        normalization_threshold=normalization_threshold,images=images,special_bonds=special_bonds,search=search,max_images=max_images,max_pairs=max_pairs,max_terms=max_terms)
    centers=_group(state,ids);counts=[0]*len(state.ids)
    for i,j,_,_ in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):
        dot=fsum((a*b.conjugate()).real for a,b in zip(order.components[i],order.components[j]))
        if dot>threshold:
            if state.ids[i] in centers:counts[i]+=1
            if state.ids[j] in centers:counts[j]+=1
    return tuple(counts)
