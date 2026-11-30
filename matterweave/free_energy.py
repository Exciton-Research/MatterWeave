"""Fixed-coordinate energy perturbations and stable exponential averaging."""

from dataclasses import dataclass,replace
from decimal import Decimal,localcontext
from fractions import Fraction
from math import exp,isfinite

from .core import State,evaluate
from .interactions import _number


def _finite(value):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('free-energy observation exceeds finite range') from exc
    if not isfinite(result):raise ValueError('free-energy observation exceeds finite range')
    return result


@dataclass(frozen=True)
class PerturbationObservation:
    reference_energy: float
    perturbed_energy: float
    delta_energy: float
    temperature: float
    boltzmann: float
    volume: object
    volume_weighted: bool
    log_factor: float

    @property
    def boltzmann_factor(self):
        """Return exp(log_factor), failing if the requested factor overflows."""
        try:value=exp(self.log_factor)
        except OverflowError as exc:raise ValueError('perturbation factor exceeds finite range; use log_factor') from exc
        if not isfinite(value):raise ValueError('perturbation factor exceeds finite range; use log_factor')
        return value


def energy_perturbation(state,reference_potentials,perturbed_potentials,
                        temperature,*,boltzmann=1.,perturbed_charges=None,
                        volume_weighted=False):
    """Compare immutable native models at fixed coordinates and masses.

    All supplied potential energies are included; supply only the terms
    intended to change. Charges can be replaced on an immutable copy.
    """
    if not isinstance(state,State):raise ValueError('energy perturbation requires a State')
    _number(temperature,'perturbation temperature',positive=True);_number(boltzmann,'Boltzmann constant',positive=True)
    if type(volume_weighted) is not bool:raise ValueError('volume_weighted must be a boolean')
    other=state if perturbed_charges is None else replace(state,charges=perturbed_charges)
    reference=tuple(Fraction(float(evaluate(state,(p,)).energy)) for p in reference_potentials);perturbed=tuple(Fraction(float(evaluate(other,(p,)).energy)) for p in perturbed_potentials);first=sum(reference,Fraction(0));second=sum(perturbed,Fraction(0));delta=second-first;volume=None if state.cell is None else state.cell.volume
    if volume is not None:_number(volume,'perturbation cell volume',positive=True)
    if volume_weighted and volume is None:raise ValueError('volume weighting requires a cell')
    with localcontext() as ctx:
        ctx.prec=120;ratio=delta/(Fraction(float(temperature))*Fraction(float(boltzmann)));log_factor=-Decimal(ratio.numerator)/Decimal(ratio.denominator)
        if volume_weighted:log_factor+=Decimal(float(volume)).ln()
    return PerturbationObservation(_finite(first),_finite(second),_finite(delta),float(temperature),float(boltzmann),volume,volume_weighted,_finite(log_factor))


def free_energy_difference(delta_energies,temperature,*,boltzmann=1.,weights=None):
    """Return -kT log(sum(w exp(-dU/kT))/sum(w)).

    Nonnegative weights can represent importance or fluctuating volumes.
    Zero weights are omitted; at least one positive weight is required.
    No statistical uncertainty or equilibrium assumption is inferred.
    """
    _number(temperature,'free energy temperature',positive=True);_number(boltzmann,'Boltzmann constant',positive=True);values=tuple(delta_energies)
    if not values:raise ValueError('free energy averaging requires at least one sample')
    weights=(1.,)*len(values) if weights is None else tuple(weights)
    if len(weights)!=len(values):raise ValueError('sample and weight lengths must match')
    for value in values:_number(value,'perturbation energy')
    for weight in weights:_number(weight,'free energy weight',nonnegative=True)
    samples=tuple((Fraction(float(value)),Fraction(float(weight))) for value,weight in zip(values,weights) if weight)
    if not samples:raise ValueError('free energy averaging requires a positive weight')
    with localcontext() as ctx:
        ctx.prec=120
        def decimal(value):return Decimal(value.numerator)/Decimal(value.denominator)
        kt=Fraction(float(temperature))*Fraction(float(boltzmann));logs=tuple(-decimal(value/kt)+decimal(weight).ln() for value,weight in samples);maximum=max(logs);total=sum(((value-maximum).exp() if value-maximum>=-10000 else Decimal(0) for value in logs),Decimal(0));normalizer=decimal(sum((weight for value,weight in samples),Fraction(0)));result=-decimal(kt)*(maximum+total.ln()-normalizer.ln())
    return _finite(result)
