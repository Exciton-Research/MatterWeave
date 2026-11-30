"""Hessian-free truncated Newton relaxation in a bounded trust region."""

from dataclasses import replace
from fractions import Fraction
from math import hypot,isfinite,ulp


def _finite(value):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('Newton direction exceeds finite range') from exc
    if not isfinite(result):raise ValueError('Newton direction exceeds finite range')
    return result


def _length(rows):
    scale=max((abs(v) for row in rows for v in row),default=0.)
    return Fraction(scale)*Fraction(hypot(*(float(Fraction(v)/Fraction(scale)) for row in rows for v in row))) if scale else Fraction(0)


def _dot(a,b):return sum((Fraction(x)*Fraction(y) for row,other in zip(a,b) for x,y in zip(row,other)),Fraction(0))


def _add(a,b,scale=1):return tuple(tuple(_finite(Fraction(x)+Fraction(scale)*Fraction(y)) for x,y in zip(row,other)) for row,other in zip(a,b))


def _scale(rows,scale):return tuple(tuple(_finite(Fraction(x)*scale) for x in row) for row in rows)


def _root(value):
    if value<=0:return Fraction(0)
    exponent=(value.numerator.bit_length()-value.denominator.bit_length())//2;unit=Fraction(2)**exponent
    return unit*Fraction(float(value/(unit*unit))**.5)


def _boundary(p,d,radius):
    dd=_dot(d,d);pd=_dot(p,d);gap=max(Fraction(0),radius*radius-_dot(p,p));root=_root(pd*pd+dd*gap)
    # Avoid cancellation when the positive root is much smaller than |p dot d|.
    return gap/(root+pd) if pd>0 and root+pd else (root-pd)/dd


def relax(state,settings,constraints,projection,measure,current,norm,criterion,uncertainty,origin):
    from .minimization import MinimizationResult,_directions,_convergence_norm,_tangent
    from .quickmin import _move
    count=len(state.ids);gradient=_directions(state,current,settings,constraints);zero=((0.,)*3,)*len(gradient);maximum=Fraction(settings.dmax)*Fraction((3*count)**.5)
    if state.semiaxes is not None:maximum+=Fraction(settings.amax)*Fraction(settings.rotation_scale)*Fraction((3*count)**.5)
    radius=maximum;iterations=0;evaluations=1
    class Budget(Exception):pass
    def sample(snapshot):
        nonlocal evaluations
        if evaluations==settings.maxeval:raise Budget
        evaluations+=1;result,n,u=measure(snapshot)
        if result.charges is not None:snapshot=replace(snapshot,charges=result.charges)
        return snapshot,result,n,u
    def tangent(snapshot,rows):
        rows=_tangent(snapshot,rows[:count],constraints)+rows[count:]
        if projection is not None:
            translations,_=projection._modify_forces(snapshot,rows[:count],None);rows=tuple(translations)+rows[count:]
        return rows
    def bounded(rows):
        largest=max(abs(x) for row in rows[:count] for x in row);ratio=Fraction(largest)/Fraction(settings.dmax)
        if state.semiaxes is not None:ratio=max(ratio,max((_length((row,)) for row in rows[count:]),default=Fraction(0))/(Fraction(settings.amax)*Fraction(settings.rotation_scale)))
        return _scale(rows,1/ratio) if ratio>1 else rows
    def transported(snapshot,force,delta):
        rows=_directions(snapshot,force,settings,constraints);translations=_tangent(state,rows[:count],constraints)
        if state.semiaxes is None:return translations
        from .rotation import to_space
        from math import cos,sin
        angular=[]
        for row,turn in zip(rows[count:],delta[count:]):
            angle=hypot(*turn)/(2*settings.rotation_scale)
            q=(cos(angle/2),)+tuple(-sin(angle/2)*x/hypot(*turn) for x in turn) if angle else (1.,0.,0.,0.)
            angular.append(to_space(q,row))
        return translations+tuple(angular)
    def hessian(direction):
        nonlocal evaluations
        size=_length(direction)
        if not size:return zero
        unit=_scale(direction,1/size);height=min(Fraction((3000*ulp(1.))**(1/3)),Fraction(settings.dmax)/4)
        if state.semiaxes is not None:height=min(height,Fraction(settings.amax)*Fraction(settings.rotation_scale)/4)
        # Resolve every nonzero Cartesian directional component at its owner.
        resolution=min((Fraction(ulp(x))/abs(Fraction(d)) for row,along in zip(state.positions,unit[:count]) for x,d in zip(row,along) if d),default=Fraction(0));height=max(height,4*resolution)
        while height>0:
            plus=minus=None
            for sign in (1,-1):
                before=evaluations;delta=_scale(unit,sign*height)
                try:
                    probe=_move(state,delta,1.,settings,constraints,projection,origin);snapshot,out,_,_=sample(probe);value=transported(snapshot,out,delta)
                except (ValueError,OverflowError,ZeroDivisionError):
                    if evaluations==before:
                        if evaluations==settings.maxeval:raise Budget
                        evaluations+=1
                    continue
                if sign==1:plus=value
                else:minus=value
            if plus is not None or minus is not None:
                a,b,denominator=(minus,plus,2*height) if plus is not None and minus is not None else (gradient,plus,height) if plus is not None else (minus,gradient,height)
                return tuple(tuple((Fraction(x)-Fraction(y))*size/denominator for x,y in zip(row,other)) for row,other in zip(a,b))
            height/=2
        raise ValueError('Newton force differences cannot resolve a direction')
    while True:
        if criterion==0:reason='zero force';break
        if criterion<=settings.ftol:reason='force tolerance';break
        if iterations==settings.maxiter:reason='iteration limit';break
        if evaluations==settings.maxeval:reason='evaluation limit';break
        before=evaluations
        try:
            p=zero;r=gradient;d=r;rr=_dot(r,r);tolerance=max(Fraction(settings.ftol),min(_length(gradient)/2,Fraction(.1)/(iterations+1)));edge=False
            for _ in range(min(100,3*len(gradient))):
                hd=hessian(d);curvature=_dot(d,hd)
                if curvature<=0:p=_add(p,d,_boundary(p,d,radius));edge=True;break
                alpha=rr/curvature;candidate=tuple(tuple(Fraction(x)+alpha*Fraction(y) for x,y in zip(row,along)) for row,along in zip(p,d))
                if _length(candidate)>=radius:p=_add(p,d,_boundary(p,d,radius));edge=True;break
                p=_scale(candidate,Fraction(1));r=_add(r,hd,-alpha);next_rr=_dot(r,r)
                if _length(r)<=tolerance*_length(gradient):break
                d=tangent(state,_add(r,d,next_rr/rr));rr=next_rr
            p=tangent(state,bounded(p));p=bounded(p)
            if not _length(p):reason='trust region stalled';break
            hp=hessian(p);predicted=_dot(gradient,p)-_dot(p,hp)/2;trial_state=_move(state,p,1.,settings,constraints,projection,origin)
            if trial_state.positions==state.positions and trial_state.quaternions==state.quaternions:reason='trust region stalled';break
            if max(abs(a-b) for row,old in zip(trial_state.positions,state.positions) for a,b in zip(row,old))>settings.dmax:radius/=2;continue
            trial_state,trial,trial_norm,trial_uncertainty=sample(trial_state);trial_criterion=_convergence_norm(trial_state,trial,settings,constraints,trial_norm);reduction=Fraction(current.energy)-Fraction(trial.energy);resolution=Fraction(ulp(current.energy))+Fraction(ulp(trial.energy))
            if projection is not None:
                resolution+=Fraction(uncertainty)+Fraction(trial_uncertainty) if isfinite(uncertainty) and isfinite(trial_uncertainty) else abs(reduction)+abs(predicted)+1
            uncertain=abs(reduction)<=resolution and predicted<=resolution and trial_norm<norm
            accepted=trial_criterion<=settings.ftol or (reduction>0 and predicted>0 and reduction>=Fraction(.0001)*predicted) or uncertain
        except Budget:reason='evaluation limit';break
        except (ValueError,OverflowError,ZeroDivisionError):
            if evaluations==before:evaluations+=1
            radius/=4;continue
        if not accepted:radius/=4;continue
        length=_length(p)
        if predicted>0 and reduction>Fraction(.75)*predicted and length>=Fraction(.99)*radius:radius=min(2*radius,maximum)
        elif predicted>0 and reduction<Fraction(.25)*predicted and not uncertain:radius/=4
        average=Fraction(abs(current.energy))/2+Fraction(abs(trial.energy))/2;state,current,norm,uncertainty=trial_state,trial,trial_norm,trial_uncertainty;gradient=_directions(state,current,settings,constraints);criterion=trial_criterion;iterations+=1
        if settings.etol and abs(reduction)<=Fraction(settings.etol)*average:reason='energy tolerance';break
    return MinimizationResult(state,current,criterion,iterations,evaluations,reason)
