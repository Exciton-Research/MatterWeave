"""Finite-series time correlations, cumulative integration and transport scaling."""

from dataclasses import dataclass,replace
from itertools import islice
from math import isfinite
from numbers import Integral,Real

from .heat_flux import _contract
from .interactions import _number
from .mass_rotation import _product,_sum
from .structure import _positive_integer


def _products(factory,denominator,name):
    try:return _contract(factory,denominator)
    except ValueError as exc:raise ValueError(name+' is not representable') from exc


def _samples(values,limit,width_limit):
    try:iterator=iter(values)
    except TypeError as exc:raise ValueError('time correlations require scalar or vector samples') from exc
    rows=[];scalar=None;width=None
    for value in iterator:
        if len(rows)>=limit:raise ValueError('time correlation input exceeds max_samples')
        if scalar is None:scalar=isinstance(value,Real)
        if scalar:row=(value,)
        else:
            try:row=tuple(islice(iter(value),width_limit+1))
            except TypeError as exc:raise ValueError('time correlation samples require a consistent row width') from exc
        if not row or len(row)>width_limit or width is not None and len(row)!=width:raise ValueError('time correlation sample width is empty, inconsistent or exceeds max_columns')
        for number in row:_number(number,'time correlation sample')
        width=len(row);rows.append(tuple(map(float,row)))
    if not rows:raise ValueError('time correlations require at least one sample')
    return tuple(rows),width


def _pairs(selection,width,limit):
    if isinstance(selection,str):
        if selection not in ('auto','upper','lower','auto/upper','auto/lower','full','first'):raise ValueError('unknown time correlation pair selection')
        count=width if selection in ('auto','first') else width*width if selection=='full' else width*(width+1)//2 if selection in ('auto/upper','auto/lower') else width*(width-1)//2
        if count>limit:raise ValueError('time correlation output exceeds max_pairs')
        if selection=='auto':return tuple((i,i) for i in range(width))
        if selection=='first':return tuple((0,i) for i in range(width))
        return tuple((i,j) for i in range(width) for j in range(width) if selection=='full' or selection=='upper' and i<j or selection=='lower' and i>j or selection=='auto/upper' and i<=j or selection=='auto/lower' and i>=j)
    try:rows=tuple(islice(iter(selection),limit+1))
    except TypeError as exc:raise ValueError('time correlation pairs require column index pairs') from exc
    if len(rows)>limit:raise ValueError('time correlation output exceeds max_pairs')
    result=[]
    for row in rows:
        try:row=tuple(islice(iter(row),3))
        except TypeError as exc:raise ValueError('time correlation pairs require two column indices') from exc
        if len(row)!=2 or any(isinstance(v,bool) or not isinstance(v,Integral) or not 0<=v<width for v in row):raise ValueError('time correlation pair index is outside the sample columns')
        result.append(tuple(map(int,row)))
    if len(set(result))!=len(result):raise ValueError('time correlation column pairs must be distinct')
    return tuple(result)


@dataclass(frozen=True)
class SeriesCorrelations:
    """C_ij(lag)=mean(V_i(t)*V_j(t+lag)), with zero-based column pairs."""
    columns: int
    samples: int
    pairs: tuple
    lags: tuple
    times: tuple
    counts: tuple
    values: tuple
    sample_interval: float
    centers: tuple
    demeaned: bool
    prefactor: float


@dataclass(frozen=True)
class CorrelationIntegral:
    pairs: tuple
    times: tuple
    values: tuple


@dataclass(frozen=True)
class ThermalConductivity:
    integral: CorrelationIntegral
    isotropic: object
    temperature: float
    volume: float
    boltzmann: float
    extensive: bool
    conversion: float
    dimension: int

    @property
    def pairs(self):return self.integral.pairs
    @property
    def times(self):return self.integral.times
    @property
    def values(self):return self.integral.values


def time_correlations(values,*,max_lag=None,pairs='auto',sample_interval=1.,
                      demean=False,prefactor=1.,max_samples=1000000,max_columns=256,
                      max_pairs=65536,max_lags=1000000,max_products=10000000):
    """All available time origins, normalized separately by N-lag.

    Seven named source pair selections preserve source column order.
    Explicit pairs use zero-based columns. Requested lags beyond available
    samples have count zero and zero values. Optional demeaning removes
    full-series means using local offsets. No output scheduler is installed.
    Work and output budgets are checked before correlation products.
    """
    limits=tuple(_positive_integer(value,name) for value,name in zip((max_samples,max_columns,max_pairs,max_lags,max_products),('max_samples','max_columns','max_pairs','max_lags','max_products')));_number(sample_interval,'correlation sample interval',positive=True);_number(prefactor,'correlation prefactor')
    if type(demean) is not bool:raise ValueError('correlation demean must be a boolean')
    rows,width=_samples(values,limits[0],limits[1]);count=len(rows);selected=_pairs(pairs,width,limits[2]);max_lag=count-1 if max_lag is None else max_lag
    if isinstance(max_lag,bool) or not isinstance(max_lag,Integral) or max_lag<0:raise ValueError('maximum correlation lag must be a nonnegative integer')
    max_lag=int(max_lag)
    if max_lag+1>limits[3]:raise ValueError('time correlation output exceeds max_lags')
    last=min(max_lag,count-1);work=len(selected)*((last+1)*count-last*(last+1)//2)
    if work>limits[4] or len(selected)*(max_lag+1)>limits[4]:raise ValueError('time correlation work or output exceeds max_products')
    centers=(0.,)*width
    if demean:
        centered=[[] for row in rows];means=[]
        for column in range(width):
            anchor=rows[0][column];offsets=tuple(row[column]-anchor for row in rows)
            if not all(map(isfinite,offsets)):anchor=0.;offsets=tuple(row[column] for row in rows)
            mean=_products(lambda:((value,) for value in offsets),(float(count),),'correlation mean');means.append(_sum((anchor,mean)))
            for row,value in zip(centered,offsets):
                relative=value-mean
                if not isfinite(relative):raise ValueError('centered correlation sample is not representable')
                row.append(relative)
        centers=tuple(means);rows=tuple(map(tuple,centered))
    lags=tuple(range(max_lag+1));counts=tuple(max(0,count-lag) for lag in lags)
    try:times=tuple(_product(float(lag),float(sample_interval)) for lag in lags)
    except ValueError as exc:raise ValueError('correlation lag time is not representable') from exc
    result=[]
    for lag,number in zip(lags,counts):
        result.append(tuple(_products(lambda:((float(prefactor),rows[t][first],rows[t+lag][second]) for t in range(number)),(float(number),),'time correlation') for first,second in selected) if number else (0.,)*len(selected))
    return SeriesCorrelations(width,count,selected,lags,times,counts,tuple(result),float(sample_interval),centers,demean,float(prefactor))


def _integrate(correlation,numerator,denominator,max_products):
    if not isinstance(correlation,SeriesCorrelations):raise ValueError('integration requires SeriesCorrelations')
    limit=_positive_integer(max_products,'max_products');_number(correlation.sample_interval,'correlation sample interval',positive=True);rows=len(correlation.values);width=len(correlation.pairs)
    if not rows or len(correlation.times)!=rows or len(correlation.counts)!=rows or any(len(row)!=width for row in correlation.values):raise ValueError('correlation integration requires consistent lag rows')
    if correlation.lags!=tuple(range(rows)) or any(time!=_product(float(lag),correlation.sample_interval) for lag,time in zip(correlation.lags,correlation.times)):raise ValueError('correlation integration requires a uniform lag grid starting at zero')
    if any(isinstance(count,bool) or not isinstance(count,Integral) or count<=0 for count in correlation.counts):raise ValueError('correlation integration requires measured samples at every lag')
    if width*rows*(rows-1)>limit:raise ValueError('correlation integration exceeds max_products')
    for row in correlation.values:
        for value in row:_number(value,'correlation integration value')
    values=[]
    for end in range(rows):
        row=[]
        for column in range(width):
            def terms():
                for index in range(1,end+1):
                    yield (.5,correlation.sample_interval,*numerator,correlation.values[index-1][column])
                    yield (.5,correlation.sample_interval,*numerator,correlation.values[index][column])
            row.append(_products(terms,denominator,'correlation integral'))
        values.append(tuple(row))
    return CorrelationIntegral(correlation.pairs,correlation.times,tuple(values))


def correlation_integral(correlation,*,prefactor=1.,max_products=10000000):
    """Cumulative trapezoidal integrals, including sample_interval explicitly."""
    _number(prefactor,'correlation integral prefactor')
    return _integrate(correlation,(float(prefactor),),(),max_products)


def green_kubo_conductivity(correlation,temperature,volume,*,boltzmann=1.,
                            extensive=True,conversion=1.,dimension=3,max_products=10000000):
    """Scale heat-current correlations by 1/(kB*T*T*V), or V/(kB*T*T).

    Extensive input is the default heat_flux current. extensive=False is
    for a current already divided by volume. Active Cartesian input columns
    are required. Isotropic conductivity is returned when all active auto
    pairs exist. Scaling precedes products so intermediates need not fit.
    """
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('conductivity dimension must be two or three')
    if not isinstance(correlation,SeriesCorrelations) or not dimension<=correlation.columns<=3:raise ValueError('thermal conductivity requires its active Cartesian correlation columns')
    if any(len(row)!=len(correlation.pairs) for row in correlation.values):raise ValueError('conductivity requires consistent correlation rows')
    for value,name in ((temperature,'temperature'),(volume,'volume'),(boltzmann,'Boltzmann constant'),(conversion,'conductivity conversion')):_number(value,name,positive=True)
    if type(extensive) is not bool:raise ValueError('conductivity extensive must be a boolean')
    selected=tuple(i for i,pair in enumerate(correlation.pairs) if all(v<dimension for v in pair));correlation=replace(correlation,pairs=tuple(correlation.pairs[i] for i in selected),values=tuple(tuple(row[i] for i in selected) for row in correlation.values));numerator=(float(conversion),) if extensive else (float(conversion),float(volume));denominator=(float(boltzmann),float(temperature),float(temperature),float(volume)) if extensive else (float(boltzmann),float(temperature),float(temperature));integral=_integrate(correlation,numerator,denominator,max_products);lookup={pair:i for i,pair in enumerate(correlation.pairs)};isotropic=None
    if all((i,i) in lookup for i in range(dimension)):isotropic=tuple(_products(lambda:((row[lookup[i,i]],) for i in range(dimension)),(float(dimension),),'isotropic conductivity') for row in integral.values)
    return ThermalConductivity(integral,isotropic,float(temperature),float(volume),float(boltzmann),extensive,float(conversion),int(dimension))
