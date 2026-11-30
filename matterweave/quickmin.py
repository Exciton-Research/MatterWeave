"""Mass-preconditioned QuickMin with separate artificial velocities."""

from dataclasses import replace
from fractions import Fraction
from math import cos,hypot,isfinite,sin

from .core import _advance
from .minimization import (MinimizationResult,_directions,_directional_force,
    _convergence_norm,_tangent)


def _finite(value,label='artificial velocity'):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('QuickMin '+label+' exceeds the finite range') from exc
    if not isfinite(result):raise ValueError('QuickMin '+label+' exceeds the finite range')
    return result


def _move(state,velocity,dt,settings,constraints,projection,origin):
    count=len(state.ids);positions=_advance(state.positions,velocity[:count],dt)
    if projection is not None:
        displacement=tuple(tuple(x-before for x,before in zip(row,reference)) for row,reference in zip(positions,origin));displacement,_=projection._modify_forces(state,displacement,None);positions=_advance(origin,displacement,1.)
    quaternions=state.quaternions
    if state.semiaxes is not None:
        from .rotation import multiply
        rotated=[]
        for q,row in zip(quaternions,velocity[count:]):
            turn=tuple(_finite(Fraction(dt)*Fraction(float(v))/Fraction(settings.rotation_scale),'rotation increment') for v in row);angle=hypot(*turn)
            if angle:
                vector=(cos(angle/2),)+tuple(sin(angle/2)*v/angle for v in turn);q=multiply(vector,q);length=hypot(*q);q=tuple(v/length for v in q)
            rotated.append(q)
        quaternions=tuple(rotated)
    if constraints is not None:
        positions,_=constraints.positions(state.positions,positions,((0.,)*3,)*count,(1.,)*count,state.cell,1.,state.ids)
        if max(abs(a-b) for row,old in zip(positions,state.positions) for a,b in zip(row,old))>settings.dmax:raise ValueError('QuickMin constrained displacement exceeds dmax')
    return replace(state,positions=positions,quaternions=quaternions)


def relax(state,settings,constraints,projection,measure,current,norm,criterion,uncertainty,origin):
    """Run explicit-Euler damped dynamics while preserving the MD snapshot phase."""
    count=len(state.ids);gradient=_directions(state,current,settings,constraints);velocity=((0.,)*3,)*len(gradient);masses=tuple(state.masses)*(2 if state.semiaxes is not None else 1);iterations=0;evaluations=1;last_negative=0
    while True:
        if criterion==0:reason='zero force';break
        if criterion<=settings.ftol:reason='force tolerance';break
        if iterations==settings.maxiter:reason='iteration limit';break
        if evaluations==settings.maxeval:reason='evaluation limit';break
        dot=_directional_force(gradient,velocity)
        if dot<0:velocity=((0.,)*3,)*len(gradient);last_negative=iterations+1
        else:
            square=_directional_force(gradient,gradient);coefficient=dot/square if square else Fraction(0);velocity=tuple(tuple(_finite(Fraction(float(value))*coefficient) for value in row) for row in gradient)
        dt=float(settings.dt);largest=max(abs(v) for row in velocity[:count] for v in row)
        if largest and Fraction(dt)*Fraction(largest)>Fraction(settings.dmax):dt=float(Fraction(settings.dmax)/Fraction(largest))
        if state.semiaxes is not None:
            angular=Fraction(0)
            for row in velocity[count:]:
                scale=max(map(abs,row))
                if scale:angular=max(angular,Fraction(scale)*Fraction(hypot(*(v/scale for v in row))))
            if angular and Fraction(dt)*angular>Fraction(settings.amax)*Fraction(settings.rotation_scale):dt=float(Fraction(settings.amax)*Fraction(settings.rotation_scale)/angular)
        accepted=False
        while evaluations<settings.maxeval and dt>0:
            evaluations+=1
            try:
                kicked=tuple(tuple(_finite(Fraction(float(v))+Fraction(dt)*Fraction(float(force))/Fraction(float(mass))) for v,force in zip(row,force_row)) for row,force_row,mass in zip(velocity,gradient,masses));trial_state=_move(state,velocity,dt,settings,constraints,projection,origin);trial,trial_norm,trial_uncertainty=measure(trial_state)
                if constraints is not None:kicked=_tangent(trial_state,kicked[:count],constraints)+kicked[count:]
                if projection is not None:
                    translations,_=projection._modify_forces(trial_state,kicked[:count],None);kicked=tuple(translations)+kicked[count:]
            except (ValueError,OverflowError,ZeroDivisionError):dt*=.5;continue
            accepted=True;break
        if not accepted:reason='evaluation limit' if evaluations==settings.maxeval else 'damped motion stalled';break
        stalled=False
        if iterations and trial_state.positions==state.positions and trial_state.quaternions==state.quaternions:
            try:
                following=_move(trial_state,kicked,dt,settings,constraints,projection,origin);stalled=following.positions==trial_state.positions and following.quaternions==trial_state.quaternions
            except (ValueError,OverflowError,ZeroDivisionError):pass
        change=trial.energy-current.energy;average=.5*abs(current.energy)+.5*abs(trial.energy);state,current,norm,uncertainty=trial_state,trial,trial_norm,trial_uncertainty;velocity=kicked;iterations+=1
        if current.charges is not None:state=replace(state,charges=current.charges)
        gradient=_directions(state,current,settings,constraints);criterion=_convergence_norm(state,current,settings,constraints,norm)
        if settings.etol and iterations-last_negative>5 and abs(change)<=settings.etol*average:reason='energy tolerance';break
        if stalled and criterion>settings.ftol:reason='damped motion stalled';break
    return MinimizationResult(state,current,criterion,iterations,evaluations,reason)
