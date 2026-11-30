"""Effective angular free energies from positive Gaussian mixtures."""

from dataclasses import dataclass
from math import atan2, exp, fsum, isfinite, log, pi

from .angle_models import _AngleLaw
from .interactions import _number, _Typed, _typed_terms
from .potentials import HarmonicAngles


class _GaussianAngleLaw(_AngleLaw):
    def __init__(self, angles, temperature, components):
        self.angles = HarmonicAngles(angles, 1., pi).angles
        _number(temperature, 'Gaussian angle thermal energy')
        if not components:
            raise ValueError('Gaussian angles require at least one component')
        self.temperature = float(temperature)
        self.components = tuple(components)
        logs = []
        for row in self.components:
            if len(row) != 3:
                raise ValueError('Gaussian angle components require amplitude, width and center')
            amplitude, width, center = row
            _number(amplitude, 'Gaussian angle amplitude', positive=True)
            _number(width, 'Gaussian angle width', positive=True)
            _number(center, 'Gaussian angle center')
            logs.append(log(amplitude)-log(width)-.5*log(pi/2))
        self.logs = tuple(logs)

    def angular(self, theta):
        """Return energy, first and second derivatives with respect to radians."""
        if not self.temperature:
            return 0., 0., 0.
        try:
            ratios = tuple((theta-center)/width for _, width, center in self.components)
            scores = tuple(prefactor-2*r*r for prefactor, r in zip(self.logs, ratios))
            peak = max(scores)
            if not isfinite(peak):
                raise ValueError('Gaussian angle energy exceeds the finite range')
            weights = tuple(exp(score-peak) for score in scores)
            total = fsum(weights)
            terms = tuple((weight, ratio/width, width) for weight, ratio, (_, width, _) in
                          zip(weights, ratios, self.components) if weight)
            mean = fsum(weight*(ratio/total) for weight, ratio, _ in terms)
            energy = -self.temperature*(peak+log(total))
            derivative = 4*self.temperature*mean
            # Curvature is needed only for a differentiable collinear limit.
            curvature = None
            if not derivative:
                curvature = 4*self.temperature*fsum((weight/total)*(1/width/width-4*(ratio-mean)**2)
                    for weight, ratio, width in terms)
            if not all(map(isfinite, (energy, derivative))) or (curvature is not None and not isfinite(curvature)):
                raise ValueError('Gaussian angle energy or derivative exceeds the finite range')
            return energy, derivative, curvature
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError('Gaussian angle energy or derivative exceeds the finite range') from exc

    def radial(self, c, s):
        energy, derivative, curvature = self.angular(atan2(s, c))
        if not s:
            if derivative:
                raise ValueError('Gaussian angle force is undefined for collinear arms away from a stationary endpoint')
            return energy, -c*curvature
        return energy, -derivative/s

    def _evaluate(self, state, tally):
        result = super()._evaluate(state, tally)
        if not isfinite(result.energy) or not all(isfinite(x) for row in result.forces for x in row):
            raise ValueError('Gaussian angle energy or force exceeds the finite range')
        return result


@dataclass(frozen=True)
class GaussianAngles(_Typed):
    """Rows (i,j,k,type); coefficients (type,T,((A,width,center),...)).

    E=-boltzmann*T*log(sum(A/(width*sqrt(pi/2))*exp(-2*(theta-center)^2/width^2))).
    Widths/centers use radians. boltzmann=1 selects consistent reduced units.
    """
    angles: tuple
    coefficients: tuple
    boltzmann: float = 1.

    def __post_init__(self):
        _number(self.boltzmann, 'Gaussian angle Boltzmann constant', positive=True)
        rows = []
        for row in self.coefficients:
            if len(row) != 3:
                raise ValueError('Gaussian angle coefficients require type, temperature and component rows')
            components = tuple(tuple(values) for values in row[2])
            rows.append((row[0], row[1], components))
        topology, coefficients, terms = _typed_terms(self.angles, rows, 3,
            lambda angles, temperature, components: _GaussianAngleLaw(angles, temperature*self.boltzmann, components))
        object.__setattr__(self, 'angles', topology)
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, '_terms', terms)
