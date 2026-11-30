"""Fixed-cell conjugate-gradient, steepest-descent and damped energy minimization."""

from dataclasses import dataclass, replace
from fractions import Fraction
from math import cos,fsum,hypot,isfinite,sin,ulp
from numbers import Real

from .core import Evaluation, State, _advance, evaluate
from .fire import FIRESettings


@dataclass(frozen=True)
class MinimizationSettings:
    ftol: float = 1e-6
    etol: float = 0.
    maxiter: int = 1000
    maxeval: int = 10000
    dmax: float = .1
    amax: float = .1
    rotation_scale: float = 1.
    method: str = 'cg'
    norm: str = 'two'
    line_search: str = 'backtrack'
    dt: float = .005
    fire: FIRESettings = FIRESettings()

    def __post_init__(self):
        if self.method not in ('cg','sd','quickmin','fire','hftn'):raise ValueError('minimization method must be cg, sd, quickmin, fire or hftn')
        if isinstance(self.fire,dict):object.__setattr__(self,'fire',FIRESettings(**self.fire))
        if not isinstance(self.fire,FIRESettings):raise ValueError('fire must contain FIRESettings or a FIRE controls object')
        if self.norm not in ('two','max','inf'):raise ValueError('minimization force norm must be two, max or inf')
        if self.line_search not in ('backtrack','quadratic'):raise ValueError('minimization line search must be backtrack or quadratic')
        for name in ("ftol", "etol", "dmax", "amax", "rotation_scale", "dt"):
            value = getattr(self, name)
            try:valid=not isinstance(value,bool) and isinstance(value,Real) and isfinite(value) and value>=0
            except (OverflowError,ValueError,TypeError):valid=False
            if not valid:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.dmax == 0:
            raise ValueError("dmax must be positive")
        if self.dt == 0:raise ValueError('minimization dt must be positive')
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



def _selected_norm(forces,style):
    if style=='two':return _norm(forces)
    if style=='max':return max((hypot(*row) for row in forces),default=0.)
    return max((abs(value) for row in forces for value in row),default=0.)


def _convergence_norm(state,result,settings,constraints,euclidean):
    return euclidean if settings.norm=='two' else _selected_norm(_directions(state,result,settings,constraints),settings.norm)


def _dot(a, b):
    return fsum(x*y for v, w in zip(a, b) for x, y in zip(v, w))



def _directional_force(gradient,direction):
    return sum((Fraction(float(a))*Fraction(float(b)) for row,along in zip(gradient,direction) for a,b in zip(row,along)),Fraction(0))


def _quadratic_distance(distance,previous_distance,energy,previous_energy,force,previous_force,uncertainty,previous_uncertainty,maximum):
    # The source quadratic search also estimates a zero directional force
    # from a locally quadratic energy. Bound interpolation and keep the
    # native backtracking acceptance and coordinate-rounding safeguards.
    if not isfinite(uncertainty) or not isfinite(previous_uncertainty):return None
    delta=Fraction(float(distance))-Fraction(float(previous_distance));difference=force-previous_force
    if not delta or not difference or delta*difference>=0:return None
    actual=Fraction(float(energy))-Fraction(float(previous_energy));predicted=-delta*(force+previous_force)/2;resolution=Fraction(float(uncertainty))+Fraction(float(previous_uncertainty))+4*(Fraction(ulp(float(energy)))+Fraction(ulp(float(previous_energy))))
    if abs(actual-predicted)>Fraction(.1)*max(abs(actual),abs(predicted))+resolution:return None
    exact=Fraction(float(distance))-delta*force/difference
    if not 0<exact<Fraction(float(maximum)):return None
    try:result=float(exact)
    except OverflowError:return None
    return result if 0<result<maximum and result!=distance else None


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
    criterion=_convergence_norm(state,result,settings,constraints,norm)
    if not isfinite(result.energy) or not isfinite(criterion) or (not isfinite(norm) and criterion>settings.ftol and settings.maxiter>0 and settings.maxeval>1):
        raise ValueError("total energy or force norm exceeds finite range")
    return result, norm




def _projected_measure(state,potentials,settings,projection):
    # Preserve the unprojected reaction for a coordinate-rounding work bound.
    # Prefix energy/forces are evaluated once, as in ordinary evaluation.
    original=evaluate(state,potentials[:-1]);forces,torques=projection._modify_forces(state,original.forces,original.torques);result=replace(original,forces=tuple(forces),torques=torques);norm=_norm(_directions(state,result,settings))
    criterion=_convergence_norm(state,result,settings,None,norm)
    if not isfinite(result.energy) or not isfinite(criterion) or (not isfinite(norm) and criterion>settings.ftol and settings.maxiter>0 and settings.maxeval>1):raise ValueError('total energy or force norm exceeds finite range')
    work=sum((abs(Fraction(float(a))-Fraction(float(b)))*Fraction(ulp(float(x))) for old,new,position in zip(original.forces,result.forces,state.positions) for a,b,x in zip(old,new,position)),Fraction(0))
    try:uncertainty=float(4*work)
    except OverflowError:uncertainty=float('inf')
    return result,norm,uncertainty


def _validate_models(potentials,constraints=None):
    """Allow one final constant orthogonal projection of conservative forces."""
    from .force_override import ForceOverride
    from .average_force import AverageForce
    from .force_projection import ForceProjection
    candidates=[]
    for index,model in enumerate(potentials):
        eligible=type(model) is ForceProjection
        if type(model) in (ForceOverride,AverageForce):
            eligible=model.region is None and all(value is None or value==0. for value in model.force)
        if eligible:candidates.append((index,model))
    projection=None
    if candidates:
        if len(candidates)!=1 or candidates[0][0]!=len(potentials)-1 or sum(bool(getattr(p,'force_modifier',False)) for p in potentials)!=1:
            raise ValueError('projected minimization requires one final static force modifier')
        if constraints is not None:raise ValueError('projected minimization cannot combine with distance constraints')
        projection=candidates[0][1]
    ordinary=tuple(p for p in potentials if p is not projection)
    if any(getattr(p,'dynamics_only',False) for p in ordinary):
        raise ValueError('this force model requires dynamics rather than energy minimization')
    if any(getattr(p,'reflects_particles',False) for p in ordinary):
        raise ValueError('hard reflecting boundaries require dynamics rather than minimization')
    if any(getattr(p,'velocity_dependent',False) for p in ordinary):
        raise ValueError('velocity-dependent models require dynamics rather than energy minimization')
    return projection


def minimize(state: State, potentials, settings=MinimizationSettings(),*,constraints=None):
    """Relax coordinates at fixed cell, preserving velocities and the MD step.

    Return the last accepted state on convergence, a budget limit, or a stalled
    line search. The evaluation count includes the initial configuration.
    """
    if not isinstance(settings, MinimizationSettings):
        raise ValueError("expected MinimizationSettings")
    potentials=tuple(potentials);projection=_validate_models(potentials,constraints)
    if constraints is not None:
        from .constraints import Rattle
        if not isinstance(constraints,Rattle):
            raise ValueError('constrained minimization requires a Rattle distance topology')
        positions,_ = constraints.positions(state.positions,state.positions,((0.,)*3,)*len(state.ids),
            (1.,)*len(state.ids),state.cell,1.,state.ids)
        state = replace(state,positions=positions,removed_dof=len(constraints.bonds))
    origin=state.positions
    def measure(current):
        if projection is not None:return _projected_measure(current,potentials,settings,projection)
        result,norm=_measure(current,potentials,settings,constraints)
        return result,norm,0.
    current,norm,uncertainty=measure(state)
    if current.charges is not None:
        state = replace(state, charges=current.charges)
    criterion=_convergence_norm(state,current,settings,constraints,norm)
    if settings.method in ('quickmin','fire','hftn'):
        if settings.method=='hftn':from .hftn import relax
        elif settings.method=='fire':from .fire import relax
        else:from .quickmin import relax
        return relax(state,settings,constraints,projection,measure,current,norm,criterion,uncertainty,origin)
    iterations, evaluations = 0, 1
    direction = None
    while True:
        if criterion == 0:
            reason = "zero force"
            break
        if criterion <= settings.ftol:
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
        if settings.method=='sd' or direction is None or iterations % (3*len(unit)) == 0:
            direction = unit
        else:
            beta = max(0., norm/previous_norm - _dot(unit, previous_unit))
            direction = _advance(unit, direction, beta) if isfinite(beta) else unit
            if not all(isfinite(x) for row in direction for x in row):
                direction = unit
        if constraints is not None:
            count = len(state.ids)
            direction = _tangent(state,direction[:count],constraints)+direction[count:]
        if projection is not None:
            count=len(state.ids)
            try:translations,_=projection._modify_forces(state,direction[:count],None)
            except (ValueError,OverflowError):
                direction=unit;translations,_=projection._modify_forces(state,direction[:count],None)
            direction=tuple(translations)+direction[count:]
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

        maximum_distance=distance
        quadratic_used=False
        previous_distance=0.
        previous_energy=current.energy
        previous_uncertainty=uncertainty
        previous_force=_directional_force(gradient,direction) if settings.line_search=='quadratic' else None
        while evaluations < settings.maxeval:
            positions = _advance(state.positions,translations,distance)
            if projection is not None:
                displacement=tuple(tuple(x-before for x,before in zip(row,reference)) for row,reference in zip(positions,origin));displacement,_=projection._modify_forces(state,displacement,None);positions=_advance(origin,displacement,1.)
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
                trial,trial_norm,trial_uncertainty=measure(trial_state)
            except (ValueError, OverflowError, ZeroDivisionError):
                # Shorten invalid trial moves, e.g. into a table's inner core.
                distance *= .5
                continue
            change = trial.energy - current.energy
            decrease = .4 * distance * slope * norm
            # A frozen reaction can couple to rounded coordinates even when
            # the true allowed-direction energy change is below resolution.
            if projection is not None:
                resolution=uncertainty+trial_uncertainty+4*(ulp(current.energy)+ulp(trial.energy))
                resolved=change < 0 and change <= -decrease and abs(change)>resolution
                uncertain=abs(change)<=resolution and decrease<=resolution and trial_norm<norm
                accepted=resolved or uncertain
            else:
                tied = (change == 0 and decrease <= ulp(current.energy) and trial_norm < norm)
                accepted=(change < 0 and change <= -decrease) or tied
            if accepted:break
            next_distance=distance*.5
            if settings.line_search=='quadratic' and not quadratic_used and evaluations<settings.maxeval:
                force=_directional_force(_directions(trial_state,trial,settings,constraints),direction)
                candidate=_quadratic_distance(distance,previous_distance,trial.energy,previous_energy,force,previous_force,trial_uncertainty,previous_uncertainty,maximum_distance)
                previous_distance,previous_energy,previous_force,previous_uncertainty=distance,trial.energy,force,trial_uncertainty
                if candidate is not None:next_distance=candidate;quadratic_used=True
            distance=next_distance
        else:
            reason = "evaluation limit"
            break

        if positions == state.positions and quaternions == state.quaternions:
            reason = "line search stalled"
            break
        previous_unit, previous_norm = unit, norm
        average_energy = .5*abs(current.energy) + .5*abs(trial.energy)
        state,current,norm,uncertainty=trial_state,trial,trial_norm,trial_uncertainty
        if current.charges is not None:
            state = replace(state, charges=current.charges)
        criterion=_convergence_norm(state,current,settings,constraints,norm)
        iterations += 1
        if settings.etol and abs(change) <= settings.etol*average_energy:
            reason = "energy tolerance"
            break

    return MinimizationResult(state, current, criterion, iterations, evaluations, reason)
