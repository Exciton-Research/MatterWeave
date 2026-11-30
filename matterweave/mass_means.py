"""Dimensional mass-weighted means without premature normalized-weight loss."""

from fractions import Fraction
from math import frexp,fsum,isfinite,ldexp
from sys import float_info


def _ratio(numerator,denominator):
    value=1.;exponent=0
    for number in numerator:
        mantissa,power=frexp(number);value*=mantissa;exponent+=power
    for number in denominator:
        mantissa,power=frexp(number);value/=mantissa;exponent-=power
    try:result=ldexp(value,exponent)
    except OverflowError as exc:raise ValueError('mass-weighted term is not representable') from exc
    if not isfinite(result):raise ValueError('mass-weighted term is not finite')
    return result


def mass_mean(rows,masses):
    """Three-component mean for validated positive masses and finite rows.

    Callers choose an appropriate local coordinate anchor before this
    operation. Dimensional terms retain tiny masses paired with large
    values. Equal components and subnormal terms retain their input scale.
    """
    scale=max(masses);total=fsum(m/scale for m in masses);result=[]
    try:dimensional=fsum(masses)
    except OverflowError:dimensional=None
    denominator=(dimensional,) if dimensional is not None and isfinite(dimensional) else (scale,total)
    for k in range(3):
        values=tuple(row[k] for row in rows)
        if all(v==values[0] for v in values):result.append(values[0]);continue
        terms=tuple(_ratio((m,v),denominator) for m,v in zip(masses,values))
        if any(v and abs(term)<float_info.min for v,term in zip(values,terms)):
            numerator=sum((Fraction(m)*Fraction(v) for m,v in zip(masses,values)),Fraction(0));exact_mass=sum((Fraction(m) for m in masses),Fraction(0));result.append(float(numerator/exact_mass))
        else:
            try:result.append(fsum(terms))
            except OverflowError:result.append(float(sum((Fraction(m)*Fraction(v) for m,v in zip(masses,values)),Fraction(0))/sum((Fraction(m) for m in masses),Fraction(0))))
    if not all(map(isfinite,result)):raise ValueError('mass-weighted mean is not finite')
    return tuple(result)
