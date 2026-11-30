"""Fixed-cell nonlinear conjugate-gradient minimization of conservative energy."""

from dataclasses import dataclass, replace
from math import cos,fsum,hypot,isfinite,sin,ulp
from numbers import Real

from .core import Evaluation, State, _advance, evaluate


@dataclass(frozen=True)
class MinimizationSettings:
    ftol: float = 1e-6
    etol: float = 0.
    maxiter: int = 1000
    maxeval: int = 10000
    dmax: float = .1
    amax: float = .1
    rotation_scale: float = 1.

    def __post_init__(self):
        for name in ("ftol", "etol", "dmax", "amax", "rotation_scale"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.dmax == 0:
            raise ValueError("dmax must be positive")
        if self.amax == 0 or self.rotation_scale == 0:
            raise ValueError('amax and rotation_scale must be positive')
        if type(self.maxiter) is not int or self.maxiter < 0:
            raise ValueError("maxiter must be a nonnegative integer")
        if type(self.maxeval) is not int or self.maxeval < 1:
            raise ValueError("maxeval must allow at least the initial evaluation")


@dataclass(frozen=True)
class MinimizationResult:
    state: State
    evaluation: Evaluation
    force_norm: float
    iterations: int
    evaluations: int
    reason: str

    @property
    def converged(self):
        return self.reason in ("force tolerance", "energy tolerance", "zero force")


def _norm(forces):
    return hypot(*(hypot(*row) for row in forces))


def _dot(a, b):
    return fsum(x*y for v, w in zip(a, b) for x, y in zip(v, w))


def _tangent(state,forces,constraints):
    if constraints is None:
        return forces
    correction,_ = constraints.forces(state.positions,((0.,)*3,)*len(state.ids),forces,
                                     (1.,)*len(state.ids),state.cell,state.ids)
    return tuple(tuple(a+b for a,b in zip(row,extra)) for row,extra in zip(forces,correction))


def _directions(state,result,settings,constraints=None):
    if state.semiaxes is None:
        return _tangent(state,result.forces,constraints)
    return _tangent(state,result.forces,constraints)+tuple(tuple(t/settings.rotation_scale for t in row) for row in result.torques)


def _measure(state, potentials,settings,constraints=None):
    result = evaluate(state, potentials)
    norm = _norm(_directions(state,result,settings,constraints))
    if not isfinite(result.energy) or not isfinite(norm):
        raise ValueError("total energy or force norm exceeds finite range")
    return result, norm


def minimize(state: State, potentials, settings=MinimizationSettings(),*,constraints=None):
    """Relax coordinates at fixed cell, preserving velocities and the MD step.

    Return the last accepted state on convergence, a budget limit, or a stalled
    line search. The evaluation count includes the initial configuration.
    """
    if not isinstance(settings, MinimizationSettings):
        raise ValueError("expected MinimizationSettings")
    if constraints is not None:
        from .constraints import Rattle
        if not isinstance(constraints,Rattle):
            raise ValueError('constrained minimization requires a Rattle distance topology')
        positions,_ = constraints.positions(state.positions,state.positions,((0.,)*3,)*len(state.ids),
            (1.,)*len(state.ids),state.cell,1.,state.ids)
        state = replace(state,positions=positions,removed_dof=len(constraints.bonds))
    potentials = tuple(potentials)
    if any(getattr(p,'dynamics_only',False) for p in potentials):
        raise ValueError('extended charge propagation requires dynamics rather than energy minimization')
    if any(getattr(p,'reflects_particles',False) for p in potentials):
        raise ValueError('hard reflecting boundaries require dynamics rather than minimization')
    if any(getattr(p,'velocity_dependent',False) for p in potentials):
        raise ValueError('velocity-dependent contacts require dynamics rather than energy minimization')
    current, norm = _measure(state, potentials,settings,constraints)
    if current.charges is not None:
        state = replace(state, charges=current.charges)
    iterations, evaluations = 0, 1
    direction = None
    while True:
        if norm == 0:
            reason = "zero force"
            break
        if norm <= settings.ftol:
            reason = "force tolerance"
            break
        if iterations == settings.maxiter:
            reason = "iteration limit"
            break
        if evaluations == settings.maxeval:
            reason = "evaluation limit"
            break

        gradient = _directions(state,current,settings,constraints)
        unit = tuple(tuple(x/norm for x in row) for row in gradient)
        # Store h / ||F||. The scaled Polak-Ribiere update avoids squaring
        # the potentially large forces in a compressed starting structure.
        if direction is None or iterations % (3*len(unit)) == 0:
            direction = unit
        else:
            beta = max(0., norm/previous_norm - _dot(unit, previous_unit))
            direction = _advance(unit, direction, beta) if isfinite(beta) else unit
            if not all(isfinite(x) for row in direction for x in row):
                direction = unit
        if constraints is not None:
            count = len(state.ids)
            direction = _tangent(state,direction[:count],constraints)+direction[count:]
        slope = _dot(unit, direction)
        if slope <= 0:
            direction, slope = unit, 1.
        count = len(state.ids)
        translations = direction[:count]
        largest = max(abs(x) for row in translations for x in row)
        distance = min(norm,settings.dmax/largest) if largest else norm
        if state.semiaxes is not None:
            rotation = max(hypot(*row) for row in direction[count:])
            if rotation:
                distance = min(distance,settings.amax*settings.rotation_scale/rotation)

        while evaluations < settings.maxeval:
            positions = _advance(state.positions,translations,distance)
            quaternions = state.quaternions
            if state.semiaxes is not None:
                from .rotation import multiply
                rotated = []
                for q,row in zip(state.quaternions,direction[count:]):
                    v = tuple(distance*d/settings.rotation_scale for d in row)
                    angle = hypot(*v)
                    if angle:
                        turn = (cos(angle/2),)+tuple(sin(angle/2)*x/angle for x in v)
                        new = multiply(turn,q)
                        length = hypot(*new)
                        q = tuple(x/length for x in new)
                    rotated.append(q)
                quaternions = tuple(rotated)
            if positions == state.positions and quaternions == state.quaternions:
                break
            evaluations += 1
            try:
                if constraints is not None:
                    positions,_ = constraints.positions(state.positions,positions,((0.,)*3,)*count,
                        (1.,)*count,state.cell,1.,state.ids)
                    if positions == state.positions and quaternions == state.quaternions:
                        break
                    if max(abs(a-b) for row,old in zip(positions,state.positions) for a,b in zip(row,old)) > settings.dmax:
                        distance *= .5
                        continue
                trial_state = replace(state,positions=positions,quaternions=quaternions)
                trial, trial_norm = _measure(trial_state,potentials,settings,constraints)
            except (ValueError, OverflowError, ZeroDivisionError):
                # Shorten invalid trial moves, e.g. into a table's inner core.
                distance *= .5
                continue
            change = trial.energy - current.energy
            decrease = .4 * distance * slope * norm
            # Near a minimum even the true energy decrease can round to zero.
            tied = (change == 0 and decrease <= ulp(current.energy) and trial_norm < norm)
            if (change < 0 and change <= -decrease) or tied:
                break
            distance *= .5
        else:
            reason = "evaluation limit"
            break

        if positions == state.positions and quaternions == state.quaternions:
            reason = "line search stalled"
            break
        previous_unit, previous_norm = unit, norm
        average_energy = .5*abs(current.energy) + .5*abs(trial.energy)
        state, current, norm = trial_state, trial, trial_norm
        if current.charges is not None:
            state = replace(state, charges=current.charges)
        iterations += 1
        if settings.etol and abs(change) <= settings.etol*average_energy:
            reason = "energy tolerance"
            break

    return MinimizationResult(state, current, norm, iterations, evaluations, reason)
