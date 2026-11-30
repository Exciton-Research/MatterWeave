"""Range-preserving pair contractions and certified rational cell-work sums."""

from fractions import Fraction
from math import copysign
from sys import float_info

from .core import Evaluation
from .special_bonds import _pair_weight


class _AmbiguousSum(ArithmeticError):
    pass


class _WorkSum:
    """Enclose the exact sum on a fixed binary grid without denominator growth.

    Each nonintegral division contributes an error strictly between zero
    and one grid unit. Equal rounded endpoints certify the original exact
    rational result. An ambiguous interval requests an exact second pass.
    """
    __slots__=('lower','error')
    _bits=1200
    _scale=1<<_bits

    def __init__(self):self.lower=0;self.error=0

    def __iadd__(self,value):
        value=Fraction(value);q,remainder=divmod(value.numerator<<self._bits,value.denominator);self.lower+=q;self.error+=bool(remainder);return self

    def rounded(self,*,preserve_zero_sign=False):
        try:first=float(Fraction(self.lower,self._scale));last=float(Fraction(self.lower+self.error,self._scale))
        except OverflowError as exc:raise _AmbiguousSum from exc
        if first!=last:raise _AmbiguousSum
        if preserve_zero_sign:
            if not first and copysign(1.,first)!=copysign(1.,last):raise _AmbiguousSum
            return first
        return first if first else 0.


def _pair_result(energy,force,raw):
    if raw:return energy,force
    from .softcore_lj import _finite
    return _finite(energy),_finite(force)


def _range_radial(pair,r,weight,charge_product=None):
    params={} if charge_product is None else dict(charge_product=charge_product)
    energy,force=pair._values(r,False,weight,**params)
    if r and abs(force)<float_info.min:
        # A subnormal or zero float force can still have finite r*F or
        # Cartesian contractions. Recover it before geometric multiplication.
        _,force=pair._values(r,False,weight,_raw=True,**params);force=Fraction(force)
    return energy,force


def _evaluate_softcore(pair,state,tally,*,zero_corrections=False,error='soft-core force is undefined at overlapping centers',exact=False):
    from .softcore_lj import _finite
    lookup={pid:i for i,pid in enumerate(state.ids)};forces=[[Fraction(0) for _ in range(3)] if exact else [_WorkSum() for _ in range(3)] for _ in state.ids];energy=Fraction(0);work=[Fraction(0)]*6 if exact else [_WorkSum() for _ in range(6)];edges={};charged=getattr(pair,'coulomb_weights',False)
    for row in pair._neighbors(state):
        i,j=lookup[row.first],lookup[row.second];delta=row.displacement;r=row.distance;weight=_pair_weight(state,pair.special_bonds,i,j,delta,coul=charged)
        if not weight and not zero_corrections:continue
        charge=Fraction(float(state.charges[i]))*Fraction(float(state.charges[j])) if charged else None
        value,radial=_range_radial(pair,r,weight,charge)
        if pair.cutoff_mode!='none':
            key=weight,charge
            if key not in edges:edges[key]=_range_radial(pair,pair.cutoff,weight,charge)
            edge,edge_force=edges[key];value=Fraction(value)-Fraction(edge)
            if pair.cutoff_mode=='force_shift':value+=(Fraction(r)-Fraction(pair.cutoff))*Fraction(edge_force);radial=Fraction(radial)-Fraction(edge_force)
        if not r and radial:raise ValueError(error)
        energy+=Fraction(value);addition=tuple(Fraction(radial)*Fraction(float(v))/Fraction(r) if r else Fraction(0) for v in delta)
        if i!=j:
            for k,v in enumerate(addition):forces[i][k]+=v;forces[j][k]+=-v
        if tally is not None:
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):work[k]+=Fraction(float(delta[a]))*addition[b]
    try:
        rounded_forces=tuple(tuple(_finite(v) if exact else v.rounded(preserve_zero_sign=True) for v in row) for row in forces)
        values=tuple(_finite(v) if exact else v.rounded() for v in work) if tally is not None else ()
    except _AmbiguousSum:return _evaluate_softcore(pair,state,tally,zero_corrections=zero_corrections,error=error,exact=True)
    if tally is not None:
        for k,v in enumerate(values):tally[k]+=_finite(v)
    return Evaluation(_finite(energy),rounded_forces)
