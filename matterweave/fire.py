"""Adaptive FIRE and ABC-FIRE relaxation with private artificial velocities."""

from dataclasses import dataclass,replace
from fractions import Fraction
from math import expm1,hypot,isfinite,log1p
from numbers import Real


@dataclass(frozen=True)
class FIRESettings:
    integrator: str = 'eulerimplicit'
    abcfire: bool = False
    tmax: float = 10.
    tmin: float = .02
    delaystep: int = 20
    dtgrow: float = 1.1
    dtshrink: float = .5
    alpha0: float = .25
    alphashrink: float = .99
    vdfmax: int = 2000
    halfstepback: bool = True
    initialdelay: bool = True

    def __post_init__(self):
        if self.integrator not in ('eulerimplicit','verlet','leapfrog','eulerexplicit'):raise ValueError('FIRE integrator must be eulerimplicit, verlet, leapfrog or eulerexplicit')
        for name in ('abcfire','halfstepback','initialdelay'):
            if type(getattr(self,name)) is not bool:raise ValueError('FIRE '+name+' must be true or false')
        for name in ('tmax','tmin','dtgrow','dtshrink','alpha0','alphashrink'):
            value=getattr(self,name)
            try:valid=not isinstance(value,bool) and isinstance(value,Real) and isfinite(value) and value>=0
            except (OverflowError,TypeError,ValueError):valid=False
            if not valid:raise ValueError('FIRE '+name+' must be finite and nonnegative')
        if self.tmax<1 or self.tmin>1:raise ValueError('FIRE timestep multipliers must contain the initial timestep')
        if self.dtgrow<1 or not 0<self.dtshrink<=1:raise ValueError('FIRE timestep growth must be at least one and shrink must lie in (0,1]')
        if not 0<self.alpha0<=1 or not 0<self.alphashrink<=1:raise ValueError('FIRE mixing factors must lie in (0,1]')
        for name in ('delaystep','vdfmax'):
            if type(getattr(self,name)) is not int or getattr(self,name)<0:raise ValueError('FIRE '+name+' must be a nonnegative integer')


def _finite(value):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('FIRE artificial motion exceeds finite range') from exc
    if not isfinite(result):raise ValueError('FIRE artificial motion exceeds finite range')
    return result


def _length(rows):
    scale=max((abs(v) for row in rows for v in row),default=0.)
    return Fraction(scale)*Fraction(hypot(*(v/scale for row in rows for v in row))) if scale else Fraction(0)


def _kick(velocity,gradient,masses,dt):
    return tuple(tuple(_finite(Fraction(v)+dt*Fraction(f)/Fraction(m)) for v,f in zip(row,force)) for row,force,m in zip(velocity,gradient,masses))


def _mix(velocity,gradient,a,b):
    return tuple(tuple(_finite(a*Fraction(v)+b*Fraction(f)) for v,f in zip(row,force)) for row,force in zip(velocity,gradient))


def relax(state,settings,constraints,projection,measure,current,norm,criterion,uncertainty,origin):
    from .minimization import MinimizationResult,_directions,_directional_force,_convergence_norm,_tangent
    from .quickmin import _move
    options=settings.fire;count=len(state.ids);gradient=_directions(state,current,settings,constraints);zero=((0.,)*3,)*len(gradient);velocity=zero;masses=tuple(state.masses)*(2 if state.semiaxes is not None else 1);iterations=0;evaluations=1;last_negative=0;negative=0;dt=Fraction(settings.dt);dtmax=dt*Fraction(options.tmax);dtmin=dt*Fraction(options.tmin);alpha=float(options.alpha0)
    if options.integrator=='leapfrog' and criterion>settings.ftol and settings.maxiter and settings.maxeval>1:velocity=_kick(zero,gradient,masses,-dt/2)
    def tangent(snapshot,rows):
        translations=_tangent(snapshot,rows[:count],constraints)
        if projection is not None:translations,_=projection._modify_forces(snapshot,translations,None)
        return tuple(translations)+rows[count:]
    while True:
        if criterion==0:reason='zero force';break
        if criterion<=settings.ftol:reason='force tolerance';break
        if iterations==settings.maxiter:reason='iteration limit';break
        if evaluations==settings.maxeval:reason='evaluation limit';break
        old_velocity=velocity;old_gradient=gradient;old_charges=state.charges;old_dt=dt;old_alpha=alpha;number=iterations+1;positive=_directional_force(gradient,velocity)>0
        if positive:
            negative=0
            if options.abcfire:alpha=max(alpha,1e-10)
            denominator=1. if not options.abcfire or alpha==1 else -expm1((number-last_negative)*log1p(-alpha));a=Fraction(1-alpha)/Fraction(denominator);b=Fraction(alpha)*_length(velocity)/_length(gradient)/Fraction(denominator)
            if number-last_negative>options.delaystep:dt=min(dt*Fraction(options.dtgrow),dtmax);alpha*=options.alphashrink
        else:
            last_negative=number;negative+=1
            if options.vdfmax and negative>options.vdfmax:reason='nonpositive power limit';break
            if not options.initialdelay or number>=options.delaystep:
                alpha=float(options.alpha0)
                if dt*Fraction(options.dtshrink)>=dtmin:dt*=Fraction(options.dtshrink)
            a=b=Fraction(0)
        trial_dt=dt;accepted=False
        while evaluations<settings.maxeval and trial_dt>0:
            evaluations+=1
            try:
                base=state;force=gradient;v=old_velocity if positive else zero;back=Fraction(0)
                if not positive and options.halfstepback:
                    back=-trial_dt/2;base=_move(state,old_velocity,_finite(back),settings,constraints,projection,origin)
                if not positive and not options.abcfire:
                    if evaluations==settings.maxeval:break
                    evaluations+=1;back_result,_,_=measure(base)
                    if back_result.charges is not None:base=replace(base,charges=back_result.charges)
                    force=_directions(base,back_result,settings,constraints)
                # Match the source estimate before enforcing the actual move below.
                if not options.abcfire:
                    estimated=v if positive else _kick(zero,force,masses,trial_dt);largest=max(abs(x) for row in estimated[:count] for x in row)
                    if largest and trial_dt*Fraction(largest)>Fraction(settings.dmax):trial_dt=Fraction(settings.dmax)/Fraction(largest);continue
                if options.integrator=='eulerexplicit':
                    moved=_mix(v,force,a,b) if positive else v;kicked=_kick(moved,force,masses,trial_dt)
                else:
                    kicked=_kick(v,force,masses,trial_dt/(2 if options.integrator=='verlet' else 1));moved=_mix(kicked,force,a,b) if positive else kicked;kicked=moved
                # Bound the whole accepted move, including any backward correction.
                largest=max(abs(Fraction(x)*trial_dt+Fraction(y)*back) for row,previous in zip(moved[:count],old_velocity[:count]) for x,y in zip(row,previous))
                angular=max((_length((row,))*trial_dt+_length((previous,))*abs(back) for row,previous in zip(moved[count:],old_velocity[count:])),default=Fraction(0))
                ratio=max(largest/Fraction(settings.dmax),angular/(Fraction(settings.amax)*Fraction(settings.rotation_scale)))
                if ratio>1:trial_dt/=max(Fraction(2),ratio);continue
                trial_state=_move(base,moved,_finite(trial_dt),settings,constraints,projection,origin)
                if max(abs(a-b) for row,old in zip(trial_state.positions,state.positions) for a,b in zip(row,old))>settings.dmax:trial_dt/=2;continue
                trial,trial_norm,trial_uncertainty=measure(trial_state)
                if trial.charges is not None:trial_state=replace(trial_state,charges=trial.charges)
                trial_gradient=_directions(trial_state,trial,settings,constraints)
                if options.integrator=='verlet':kicked=_kick(kicked,trial_gradient,masses,trial_dt/2)
                kicked=tangent(trial_state,kicked)
            except (ValueError,OverflowError,ZeroDivisionError):trial_dt/=2;continue
            accepted=True;break
        if not accepted:reason='evaluation limit' if evaluations==settings.maxeval else 'damped motion stalled';break
        unchanged=trial_state.positions==state.positions and trial_state.quaternions==state.quaternions;change=trial.energy-current.energy;average=.5*abs(current.energy)+.5*abs(trial.energy);state,current,norm,uncertainty=trial_state,trial,trial_norm,trial_uncertainty;velocity=kicked;gradient=trial_gradient;iterations+=1;criterion=_convergence_norm(state,current,settings,constraints,norm)
        if settings.etol and iterations-last_negative>options.delaystep and abs(change)<=settings.etol*average:reason='energy tolerance';break
        if iterations>1 and unchanged and velocity==old_velocity and gradient==old_gradient and state.charges==old_charges and dt==old_dt and alpha==old_alpha and criterion>settings.ftol:reason='damped motion stalled';break
    return MinimizationResult(state,current,criterion,iterations,evaluations,reason)
