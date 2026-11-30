"""Stable two-ensemble Bennett acceptance-ratio estimation."""

from decimal import Decimal,localcontext
from fractions import Fraction
from math import isfinite

from .interactions import _number
from .structure import _positive_integer
from .free_energy import free_energy_difference,_finite


def bennett_free_energy(forward_deltas,reverse_deltas,temperature,*,
                        boltzmann=1.,tolerance=1e-12,max_iterations=2048):
    """Solve BAR with the finite sample-count correction.

    Forward values are U1-U0 sampled in ensemble zero. Reverse values
    are U0-U1 sampled in ensemble one. Both sequences must be nonempty.
    """
    for value,name in ((temperature,'Bennett temperature'),(boltzmann,'Boltzmann constant'),(tolerance,'Bennett tolerance')):_number(value,name,positive=True)
    max_iterations=_positive_integer(max_iterations,'Bennett max_iterations');first=tuple(forward_deltas);second=tuple(reverse_deltas)
    if not first or not second:raise ValueError('Bennett estimation requires both forward and reverse samples')
    for value in (*first,*second):_number(value,'Bennett energy difference')
    kt=Fraction(float(temperature))*Fraction(float(boltzmann));ratios=tuple(Fraction(float(value))/kt for value in (*first,*second))
    with localcontext() as ctx:
        ctx.prec=120
        largest=max(abs(Decimal(value.numerator)/Decimal(value.denominator)) for value in ratios)
        precision=120+max(0,largest.adjusted()) if largest else 120
    with localcontext() as ctx:
        ctx.prec=precision;D=Decimal;kT=D(kt.numerator)/D(kt.denominator);f=tuple(D(float(value)) for value in first);r=tuple(D(float(value)) for value in second);offset=(D(len(f))/D(len(r))).ln();low=min((*f,*(-value for value in r)));high=max((*f,*(-value for value in r)))
        if low==high:return float(low)
        def exponential(value):return value.exp() if value>=-10000 else D(0)
        def log_accept(value):
            return -value-(1+exponential(-value)).ln() if value>=0 else -(1+exponential(value)).ln()
        def log_sum(values):
            largest=max(values);return largest+sum((exponential(value-largest) for value in values),D(0)).ln()
        def balance(value):return log_sum(tuple(log_accept((energy-value)/kT+offset) for energy in f))-log_sum(tuple(log_accept((energy+value)/kT-offset) for energy in r))
        for _ in range(max_iterations):
            middle=(low+high)/2;residual=balance(middle)
            if not residual or high-low<=D(float(tolerance))*max(kT,abs(middle)):
                result=float(middle)
                if not isfinite(result):raise ValueError('Bennett free energy exceeds finite range')
                return result
            if residual>0:high=middle
            else:low=middle
    raise ValueError('Bennett free energy did not converge within max_iterations')


def thermodynamic_integration(parameters,derivatives):
    """Integrate dF/dlambda on a strictly increasing trapezoidal grid."""
    grid=tuple(parameters);values=tuple(derivatives)
    if len(grid)<2 or len(values)!=len(grid):raise ValueError('integration requires matching grids with at least two points')
    for value in grid:_number(value,'integration parameter')
    for value in values:_number(value,'free-energy derivative')
    grid=tuple(Fraction(float(value)) for value in grid);values=tuple(Fraction(float(value)) for value in values)
    if any(right<=left for left,right in zip(grid,grid[1:])):raise ValueError('integration parameters must be strictly increasing')
    return _finite(sum(((right-left)*(a+b)/2 for left,right,a,b in zip(grid,grid[1:],values,values[1:])),Fraction(0)))


def free_energy_path(stages,temperature,*,boltzmann=1.,weights=None):
    """Sum exponential-average increments along an explicit sequence of stages."""
    stages=tuple(stages)
    if not stages:raise ValueError('a free-energy path requires at least one stage')
    weights=(None,)*len(stages) if weights is None else tuple(weights)
    if len(weights)!=len(stages):raise ValueError('path stage and weight counts must match')
    increments=tuple(free_energy_difference(samples,temperature,boltzmann=boltzmann,weights=selected) for samples,selected in zip(stages,weights))
    return _finite(sum((Fraction(value) for value in increments),Fraction(0)))


def finite_difference_integration(parameters,delta_energy_samples,temperature,
                                   perturbation,*,boltzmann=1.,weights=None):
    """Integrate forward finite-difference free-energy derivatives.

    Each grid point has an ensemble of U(lambda+h)-U(lambda) samples.
    The nonzero signed perturbation h is shared by the grid points.
    """
    _number(perturbation,'free-energy perturbation')
    if not perturbation:raise ValueError('free-energy perturbation must be nonzero')
    grid=tuple(parameters);stages=tuple(delta_energy_samples)
    if len(grid)<2 or len(stages)!=len(grid):raise ValueError('finite-difference integration requires matching grids with at least two points')
    for value in grid:_number(value,'integration parameter')
    grid=tuple(Fraction(float(value)) for value in grid)
    if any(right<=left for left,right in zip(grid,grid[1:])):raise ValueError('integration parameters must be strictly increasing')
    weights=(None,)*len(stages) if weights is None else tuple(weights)
    if len(weights)!=len(stages):raise ValueError('integration stage and weight counts must match')
    derivatives=tuple(Fraction(free_energy_difference(samples,temperature,boltzmann=boltzmann,weights=selected))/Fraction(float(perturbation)) for samples,selected in zip(stages,weights))
    return _finite(sum(((right-left)*(a+b)/2 for left,right,a,b in zip(grid,grid[1:],derivatives,derivatives[1:])),Fraction(0)))
