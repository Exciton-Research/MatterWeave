"""Immutable multistate reduced energies and self-consistent MBAR estimation."""

from dataclasses import dataclass,replace
from decimal import Decimal,localcontext
from fractions import Fraction
from itertools import islice
from numbers import Integral

from .core import State
from .free_energy import energy_perturbation,_finite
from .interactions import _number
from .structure import _positive_integer


def _bounded(values,limit,name):
    values=tuple(islice(iter(values),limit+1))
    if len(values)>limit:raise ValueError(name+' exceeds configured limit')
    return values


@dataclass(frozen=True)
class MultistateObservation:
    energies: tuple
    reduced_potentials: tuple
    temperature: float
    boltzmann: float
    reference: object


def multistate_energies(state,model_states,temperature,*,boltzmann=1.,
                        charges_by_state=None,reference=None,max_states=128):
    """Evaluate explicit models and optional charge rows at fixed coordinates.

    Default outputs are U_k/kT. A reference index outputs (U_k-U_ref)/kT,
    preserving small model differences beneath large common backgrounds.
    """
    if not isinstance(state,State):raise ValueError('multistate energies require a State')
    max_states=_positive_integer(max_states,'multistate max_states');models=_bounded(model_states,max_states,'multistate states');models=tuple(tuple(row) for row in models)
    if len(models)<2:raise ValueError('multistate energies require at least two states')
    if reference is not None and (type(reference) is not int or not 0<=reference<len(models)):raise ValueError('multistate reference must identify a state')
    charges=(None,)*len(models) if charges_by_state is None else _bounded(charges_by_state,max_states,'multistate charge rows')
    if len(charges)!=len(models):raise ValueError('multistate model and charge row counts must match')
    charges=tuple(state.charges if row is None else tuple(row) for row in charges)
    original=state if reference is None or charges[reference] is None else replace(state,charges=charges[reference]);first=() if reference is None else models[reference];observations=tuple(energy_perturbation(original,first,row,temperature,boltzmann=boltzmann,perturbed_charges=charge) for row,charge in zip(models,charges))
    return MultistateObservation(tuple(value.perturbed_energy for value in observations),tuple(-value.log_factor for value in observations),float(temperature),float(boltzmann),reference)


@dataclass(frozen=True)
class MultistateFreeEnergy:
    reduced_free_energies: tuple
    free_energies: tuple
    sample_counts: tuple
    reference: int
    iterations: int
    residual: float
    temperature: float
    boltzmann: float


def multistate_free_energy(reduced_potentials,sample_counts,*,temperature=1.,
                            boltzmann=1.,reference=0,tolerance=1e-10,
                            max_iterations=10000,max_states=128,
                            max_samples=1000000,max_values=1000000):
    """Solve the MBAR estimating equations for K rows and N pooled columns.

    Counts include zero-sample target states and must sum to N. No automatic
    decorrelation, uncertainty estimate, or equilibrium assumption is added.
    """
    for value,name in ((temperature,'multistate temperature'),(boltzmann,'Boltzmann constant'),(tolerance,'MBAR tolerance')):_number(value,name,positive=True)
    max_iterations=_positive_integer(max_iterations,'MBAR max_iterations');max_states=_positive_integer(max_states,'MBAR max_states');max_samples=_positive_integer(max_samples,'MBAR max_samples');max_values=_positive_integer(max_values,'MBAR max_values');rows=_bounded(reduced_potentials,max_states,'MBAR states');k=len(rows)
    if k<2:raise ValueError('MBAR requires at least two states')
    if type(reference) is not int or not 0<=reference<k:raise ValueError('MBAR reference must identify a state')
    counts=_bounded(sample_counts,max_states,'MBAR sample counts')
    if len(counts)!=k or any(isinstance(value,bool) or not isinstance(value,Integral) or value<0 for value in counts):raise ValueError('MBAR requires one nonnegative integer count per state')
    counts=tuple(map(int,counts));n=sum(counts)
    if not n or n>max_samples or k*n>max_values:raise ValueError('MBAR sample or value count exceeds configured limit, or is zero')
    rows=tuple(_bounded(row,n,'MBAR row samples') for row in rows)
    if any(len(row)!=n for row in rows):raise ValueError('MBAR rows must match the total sample count')
    for row in rows:
        for value in row:_number(value,'MBAR reduced potential')
    with localcontext() as ctx:
        ctx.prec=120
        largest=max(abs(Decimal(float(value))) for row in rows for value in row);precision=120+max(0,largest.adjusted()) if largest else 120
    with localcontext() as ctx:
        ctx.prec=precision
        def decimal(value):return Decimal(value.numerator)/Decimal(value.denominator)
        def log_sum(values):
            largest=max(values);return largest+sum(((value-largest).exp() if value-largest>=-10000 else Decimal(0) for value in values),Decimal(0)).ln()
        u=tuple(tuple(decimal(Fraction(float(value))-Fraction(float(base))) for value,base in zip(row,rows[reference])) for row in rows);sampled=tuple(i for i,count in enumerate(counts) if count);logs={i:Decimal(counts[i]).ln() for i in sampled};f=(Decimal(0),)*k;kt=Fraction(float(temperature))*Fraction(float(boltzmann))
        for iteration in range(1,max_iterations+1):
            denominator=tuple(log_sum(tuple(logs[i]+f[i]-u[i][j] for i in sampled)) for j in range(n));new=tuple(-log_sum(tuple(-u[i][j]-denominator[j] for j in range(n))) for i in range(k));new=tuple(value-new[reference] for value in new);residual=max(abs(a-b) for a,b in zip(new,f));f=new
            if residual<=Decimal(float(tolerance)):
                return MultistateFreeEnergy(tuple(_finite(value) for value in f),tuple(_finite(value*decimal(kt)) for value in f),counts,reference,iteration,_finite(residual),float(temperature),float(boltzmann))
    raise ValueError('multistate free energy did not converge within max_iterations')
