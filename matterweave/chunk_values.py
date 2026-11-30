"""Numeric per-chunk reductions and label-based spreading to particle rows."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import fsum,isfinite
from numbers import Complex,Integral,Real
from sys import float_info

from .chunk_kinetics import _partition
from .structure import _positive_integer


def _row(value,limit,allow_none=False):
    if isinstance(value,(str,bytes,bytearray)) or isinstance(value,Complex) and not isinstance(value,Real) or getattr(getattr(value,'dtype',None),'kind',None)=='c':raise ValueError('chunk data must be real numeric values')
    try:number=float(value)
    except (TypeError,ValueError,OverflowError):
        result=[]
        try:
            for component in value:
                if len(result)>=limit:raise ValueError('chunk data exceeds max_columns')
                if component is None and allow_none:result.append(None);continue
                if isinstance(component,(str,bytes,bytearray)) or isinstance(component,Complex) and not isinstance(component,Real):raise ValueError('chunk data must be real numeric values')
                number=float(component)
                if not isfinite(number):raise ValueError('chunk data must be finite')
                result.append(number)
        except (TypeError,OverflowError) as exc:raise ValueError('chunk data requires numeric values') from exc
        if not result:raise ValueError('chunk data rows cannot be empty')
        return tuple(result),False
    if not isfinite(number):raise ValueError('chunk data must be finite')
    return (number,),True


def _sum(values):
    try:result=fsum(values)
    except OverflowError:
        try:result=float(sum((Fraction(v) for v in values),Fraction(0)))
        except OverflowError as exc:raise ValueError('chunk sum is not representable') from exc
    if not isfinite(result):raise ValueError('chunk sum is not finite')
    return result


def _mean(values):
    if all(v==values[0] for v in values):return values[0]
    terms=tuple(v/len(values) for v in values)
    if any(v and abs(term)<float_info.min for v,term in zip(values,terms)):return float(sum((Fraction(v) for v in values),Fraction(0))/len(values))
    try:result=fsum(terms)
    except OverflowError:result=float(sum((Fraction(v) for v in values),Fraction(0))/len(values))
    if not isfinite(result):raise ValueError('chunk mean is not finite')
    return result


@dataclass(frozen=True)
class ChunkReduction:
    labels: tuple
    counts: tuple
    rows: tuple
    columns: int
    scalar: bool
    mode: str

    @property
    def values(self):return tuple(row[0] for row in self.rows) if self.scalar else self.rows

    def to_mapping(self):return dict(zip(self.labels,self.values))


def chunk_reduce(state,assignments,values,*,mode='sum',chunks=None,ids=None,
                  max_atoms=1000000,max_chunks=1000000,max_columns=1024):
    """Reduce a finite scalar or equal-width row per owner into labeled chunks.

    Modes are sum/min/max/mean. Empty sums are zero; other empty results are
    None, making undefined statistics explicit. Counts retain the group and
    label-zero selection. Inputs, including unselected rows, are validated.
    """
    if not isinstance(mode,str) or mode not in ('sum','min','max','mean'):raise ValueError('chunk reduction mode must be sum, min, max or mean')
    limit=_positive_integer(max_columns,'max_columns');labels,chunk_labels,members,chosen=_partition(state,assignments,chunks,ids,max_atoms,max_chunks);rows=[];scalar=None;columns=None
    for value in values:
        if len(rows)>=len(state.ids):raise ValueError('chunk data requires one row per particle')
        row,is_scalar=_row(value,limit)
        if scalar is None:scalar=is_scalar;columns=len(row)
        if is_scalar!=scalar or len(row)!=columns:raise ValueError('chunk data rows must have the same number of values')
        rows.append(row)
    if len(rows)!=len(state.ids):raise ValueError('chunk data requires one row per particle')
    reduced=[];counts=[]
    for label in chunk_labels:
        indices=members[label];counts.append(len(indices));result=[]
        for k in range(columns):
            column=tuple(rows[i][k] for i in indices)
            if not column:result.append(0. if mode=='sum' else None)
            else:result.append(_sum(column) if mode=='sum' else min(column) if mode=='min' else max(column) if mode=='max' else _mean(column))
        reduced.append(tuple(result))
    return ChunkReduction(chunk_labels,tuple(counts),tuple(reduced),columns,scalar,mode)


def spread_chunk_values(state,assignments,values,*,chunks=None,ids=None,default=0.,
                         max_atoms=1000000,max_chunks=1000000,max_columns=1024):
    """Spread a ChunkReduction or label-to-value mapping into primary owner order.

    Nonselected, label-zero, missing and undefined values receive default.
    A scalar default repeats across vector components. Mapping labels need
    not be consecutive; extra unused labels are allowed within max_chunks.
    """
    limit=_positive_integer(max_columns,'max_columns');chunk_limit=_positive_integer(max_chunks,'max_chunks');labels,chunk_labels,members,chosen=_partition(state,assignments,chunks,ids,max_atoms,max_chunks)
    if isinstance(values,ChunkReduction):
        if not (len(values.labels)==len(values.rows)==len(values.counts)) or values.columns>limit or values.columns<=0:raise ValueError('invalid chunk reduction data')
        scalar=values.scalar;columns=values.columns;mapping={}
        for label,row in zip(values.labels,values.rows):
            if len(row)!=columns:raise ValueError('invalid chunk reduction row')
            mapping[label]=row
    elif isinstance(values,Mapping):
        mapping={};scalar=None;columns=None
        for label,value in values.items():
            if len(mapping)>=chunk_limit:raise ValueError('chunk values exceed max_chunks')
            if isinstance(label,bool) or not isinstance(label,Integral) or label<=0:raise ValueError('chunk value labels must be positive integers')
            if value is None:mapping[int(label)]=None;continue
            row,is_scalar=_row(value,limit,True)
            if scalar is None:scalar=is_scalar;columns=len(row)
            if is_scalar!=scalar or len(row)!=columns:raise ValueError('chunk values must have the same number of components')
            mapping[int(label)]=row
    else:raise ValueError('chunk values require a reduction or label mapping')
    default_row,default_scalar=_row(default,limit)
    if scalar is None:scalar=default_scalar;columns=len(default_row)
    if len(mapping)>chunk_limit:raise ValueError('chunk values exceed max_chunks')
    if default_scalar:default_row=default_row*columns
    elif len(default_row)!=columns:raise ValueError('chunk default must match the number of components')
    selected=set(chosen);result=[]
    for pid,label in zip(state.ids,labels):
        row=mapping.get(label) if pid in selected and label else None;row=default_row if row is None else tuple(fallback if value is None else value for value,fallback in zip(row,default_row))
        if len(row)!=columns or any(not isfinite(v) for v in row):raise ValueError('chunk spread values must be finite numeric rows')
        result.append(row[0] if scalar else tuple(row))
    return tuple(result)
