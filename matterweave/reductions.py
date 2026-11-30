"""Finite numeric reductions of particle fields and explicit local rows."""

from dataclasses import dataclass
from fractions import Fraction
from math import fsum,isfinite
from numbers import Integral
from sys import float_info

from .chunk_values import _row,_sum
from .mass_means import _ratio
from .region_kinetics import region_particle_ids
from .structure import _group,_positive_integer


_MODES=('sum','min','minabs','max','maxabs','ave','sumsq','avesq','sumabs','aveabs')


@dataclass(frozen=True)
class ValueReduction:
    count: int
    row: tuple
    columns: int
    scalar: bool
    mode: str
    indices: tuple

    @property
    def values(self):return self.row[0] if self.scalar else self.row


@dataclass(frozen=True)
class ParticleReduction(ValueReduction):
    ids: tuple
    owners: tuple


def _data(values,limit,columns,max_columns):
    width=None if columns is None else _positive_integer(columns,'columns');column_limit=_positive_integer(max_columns,'max_columns');rows=[];scalar=None
    if width is not None and width>column_limit:raise ValueError('reduction data exceeds max_columns')
    for value in values:
        if len(rows)>=limit:raise ValueError('reduction data exceeds its row limit')
        row,is_scalar=_row(value,column_limit)
        if scalar is None:scalar=is_scalar;width=len(row) if width is None else width
        if is_scalar!=scalar or len(row)!=width:raise ValueError('reduction rows must have the same number of values')
        rows.append(row)
    if width is None:width=1
    if scalar is None:scalar=width==1
    return tuple(rows),width,scalar


def _replacements(replace,width,mode):
    pairs=[];targets=set();sources=set()
    for pair in replace:
        if len(pairs)>=width:raise ValueError('too many reduction replacements')
        try:
            values=[]
            for value in pair:
                if len(values)>=2:raise ValueError('reduction replacements require column pairs')
                values.append(value)
            pair=tuple(values)
        except TypeError as exc:raise ValueError('reduction replacements require column pairs') from exc
        if len(pair)!=2 or any(isinstance(v,bool) or not isinstance(v,Integral) or not 1<=v<=width for v in pair):raise ValueError('reduction replacements require valid one-based columns')
        target,source=(int(v)-1 for v in pair)
        if target==source or target in targets:raise ValueError('reduction replacement targets must be distinct from their sources and other targets')
        pairs.append((target,source));targets.add(target);sources.add(source)
    if pairs and mode not in ('min','max'):raise ValueError('reduction replacement requires min or max mode')
    if targets.intersection(sources):raise ValueError('reduction replacement chains are not supported')
    return tuple(pairs)


def _squares(values,average):
    divisor=float(len(values)) if average else 1.;terms=tuple(_ratio((v,v),(divisor,)) for v in values)
    if any(v and abs(term)<float_info.min for v,term in zip(values,terms)):
        try:result=float(sum((Fraction(v)**2 for v in values),Fraction(0))/(len(values) if average else 1))
        except OverflowError as exc:raise ValueError('squared reduction is not representable') from exc
    else:result=_sum(terms)
    if not isfinite(result):raise ValueError('squared reduction is not finite')
    return result


def _average(values):
    if all(v==values[0] for v in values):return values[0]
    try:return fsum(values)/len(values)
    except OverflowError:return float(sum((Fraction(v) for v in values),Fraction(0))/len(values))


def _reduce(rows,indices,keys,width,scalar,mode,replace):
    mode='ave' if mode=='mean' else mode
    if not isinstance(mode,str) or mode not in _MODES:raise ValueError('unknown reduction mode')
    pairs=_replacements(replace,width,mode);result=[];winners=[]
    for k in range(width):
        column=tuple(rows[i][k] for i in indices);owner=None
        if not column:value=0. if mode in ('sum','sumabs','sumsq') else None
        elif mode in ('min','max','minabs','maxabs'):
            absolute=mode.endswith('abs');sign=-1. if mode.startswith('max') else 1.;owner=min(indices,key=lambda i:(sign*(abs(rows[i][k]) if absolute else rows[i][k]),keys[i]));value=abs(rows[owner][k]) if absolute else rows[owner][k]
        elif mode in ('sumsq','avesq'):value=_squares(column,mode=='avesq')
        else:
            if mode.endswith('abs'):column=tuple(map(abs,column))
            value=_average(column) if mode in ('ave','aveabs') else _sum(column)
        result.append(value);winners.append(owner)
    for target,source in pairs:
        owner=winners[source];result[target]=None if owner is None else rows[owner][target];winners[target]=owner
    return ValueReduction(len(indices),tuple(result),width,scalar,mode,tuple(winners))


def reduce_values(values,*,mode='sum',replace=(),columns=None,max_rows=1000000,max_columns=1024):
    """Reduce explicit scalar/vector rows, including already selected local data.

    Extrema ties choose the first input row. Replacements use one-based
    (target,criterion) column pairs and only min/max. Empty additive values
    are zero; empty extrema and averages are None. columns specifies the
    width when an empty vector input has no rows from which to infer it.
    """
    limit=_positive_integer(max_rows,'max_rows');rows,width,scalar=_data(values,limit,columns,max_columns);indices=tuple(range(len(rows)))
    return _reduce(rows,indices,indices,width,scalar,mode,replace)


def particle_reduce(state,values,*,mode='sum',ids=None,region=None,step=None,wrapped=True,
                      replace=(),max_atoms=1000000,max_columns=1024):
    """Reduce a finite field per primary owner over a group/region intersection.

    All rows are validated, including outside the group. Extrema ties choose
    the smallest persistent ID, independently of owner storage order.
    indices refer to original primary rows; owners gives their particle IDs.
    """
    limit=_positive_integer(max_atoms,'max_atoms')
    if type(wrapped) is not bool:raise ValueError('wrapped must be a boolean')
    if region is None:
        selected=_group(state,ids)
        if len(selected)>limit:raise ValueError('particle reduction group exceeds max_atoms')
    else:selected=frozenset(region_particle_ids(state,region,ids=ids,step=step,wrapped=wrapped,max_atoms=limit))
    rows,width,scalar=_data(values,len(state.ids),None,max_columns)
    if len(rows)!=len(state.ids):raise ValueError('particle reduction requires one row per particle')
    indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected);record=_reduce(rows,indices,state.ids,width,scalar,mode,replace);owners=tuple(None if i is None else state.ids[i] for i in record.indices)
    return ParticleReduction(record.count,record.row,record.columns,record.scalar,record.mode,record.indices,tuple(state.ids[i] for i in indices),owners)
