#!/usr/bin/env python3
"""Parent-cluster uncertainty for sixteen-parent copper confirmation.

Cold and warm reference-cell groups are independent. All quantities belonging
to the same reference-cell parent, including size and component contrasts,
remain paired. The critical value is fixed prospectively, not fit to results.
"""

import numpy as np

PARENTS = 16
T15 = 2.131449545559323
GRADIENTS = dict(temperature_at_cold_volume=(-1,1,0,0),
    volume_at_warm_temperature=(0,-1,1,0),volume_at_cold_temperature=(-1,0,0,1),
    temperature_at_warm_volume=(0,0,1,-1),total=(-1,0,1,0),interaction=(1,-1,1,-1))


def uncertainty(center,variance):
    if not np.isfinite(center) or not np.isfinite(variance) or variance < -1e-12:
        raise ValueError('Finite center and nonnegative variance required')
    se=float(np.sqrt(max(0.,variance))); half=T15*se
    return dict(mean=float(center),standard_error=se,halfwidth=half,
        lower=float(center-half),upper=float(center+half),degrees_freedom=15)


def interval(values):
    a=np.asarray(values,dtype=float)
    if a.shape!=(PARENTS,) or not np.isfinite(a).all():
        raise ValueError('Sixteen finite parent values required')
    return uncertainty(float(a.mean()),float(a.var(ddof=1))/PARENTS)


def decision(estimate,margin=.2):
    if not np.isfinite(margin) or margin<=0: raise ValueError('Positive finite margin required')
    lo,hi=estimate['lower'],estimate['upper']
    within=lo>=-margin and hi<=margin
    outside=lo>margin or hi < -margin
    nonzero=lo>0 or hi<0
    return dict(estimate=estimate,margin_GPa=margin,
        comparison='within_margin' if within else 'resolved_difference' if outside else 'inconclusive',
        interaction='resolved_nonzero' if nonzero else 'practically_small' if within else 'unresolved',
        meets_precision_goal=estimate['halfwidth']<=.15)


def paths(values,labels):
    a=np.asarray(values,dtype=float); m=len(labels)
    if m<1 or len(set(labels))!=m or a.shape!=(4,m,PARENTS) or not np.isfinite(a).all():
        raise ValueError('Four states, unique components and sixteen parents required')
    flat=a.reshape(4*m,PARENTS); cov=np.zeros((4*m,4*m))
    for start in (0,2*m):
        cov[start:start+2*m,start:start+2*m]=np.cov(flat[start:start+2*m],ddof=1)/PARENTS
    means=flat.mean(axis=1); contrasts={}
    for name,g in GRADIENTS.items():
        jac=np.kron(np.asarray(g),np.eye(m)); change=jac@means; vc=jac@cov@jac.T
        estimate=uncertainty(float(change.sum()),float(vc.sum()))
        direct=sum(float(np.var(sum(g[k]*a[k].sum(axis=0) for k in group),ddof=1))/PARENTS
            for group in ((0,1),(2,3)))
        if not np.isclose(direct,vc.sum(),rtol=1e-9,atol=1e-11): raise ValueError('Covariance does not close')
        shares={}
        for j,label in enumerate(labels):
            if estimate['lower']*estimate['upper']>0:
                gradient=np.eye(m)[j]/estimate['mean']-change[j]*np.ones(m)/estimate['mean']**2
                shares[label]=uncertainty(float(change[j]/estimate['mean']),float(gradient@vc@gradient))
            else: shares[label]=None
        contrasts[name]=dict(components={label:decision(uncertainty(change[j],vc[j,j]))
            for j,label in enumerate(labels)},total=decision(estimate),
            covariance_of_component_changes=vc.tolist(),shares=shares,variance_closure=direct)
    return dict(component_order=list(labels),states={s:{label:interval(a[k,j])
        for j,label in enumerate(labels)} for k,s in enumerate('ABCD')},
        covariance_of_state_component_means=cov.tolist(),contrasts=contrasts)
