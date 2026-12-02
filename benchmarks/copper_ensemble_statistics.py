"""Shared-parent component contrasts for the complete four-corner cohort."""

import numpy as np

from benchmarks.copper_confirmation_analysis import interval,uncertainty

GRADIENTS=dict(temperature_at_cold_volume=(-1,1,0,0),volume_at_warm_temperature=(0,-1,1,0),
    volume_at_cold_temperature=(-1,0,0,1),temperature_at_warm_volume=(0,0,1,-1),
    total=(-1,0,1,0),mixed_difference=(1,-1,1,-1))


def component_paths(values,labels):
    """Shape: four states, components, eight parents. AB/CD are paired."""
    a=np.asarray(values,dtype=float);m=len(labels)
    if len(set(labels))!=m or m<2 or a.shape!=(4,m,8) or not np.isfinite(a).all():
        raise ValueError('four states and eight finite parents for each uniquely named component required')
    flat=a.reshape(4*m,8);covariance=np.zeros((4*m,4*m))
    for start in (0,2*m):covariance[start:start+2*m,start:start+2*m]=np.cov(flat[start:start+2*m],ddof=1)/8
    means=flat.mean(axis=1);contrasts={}
    for name,g in GRADIENTS.items():
        jacobian=np.kron(np.asarray(g),np.eye(m));change=jacobian@means;cov=jacobian@covariance@jacobian.T
        total=float(change.sum());variance=float(np.ones(m)@cov@np.ones(m))
        total_result=uncertainty(total,variance);shares={}
        for j,label in enumerate(labels):
            gradient=np.eye(m)[j]/total-change[j]*np.ones(m)/total**2 if total else None
            shares[label]=(uncertainty(change[j]/total,float(gradient@cov@gradient))
                if total_result['lower']*total_result['upper']>0 else None)
        # Independent calculation from each temperature group's parent totals.
        parent_totals=a.sum(axis=1);group_values=[]
        for states in ((0,1),(2,3)):
            group_values.append(sum(float(g[k])*parent_totals[k] for k in states))
        direct_variance=sum(float(np.var(x,ddof=1))/8 for x in group_values)
        if not np.isclose(variance,direct_variance,rtol=1e-9,atol=1e-12):raise ValueError('component covariance does not close')
        contrasts[name]=dict(components={label:uncertainty(change[j],cov[j,j]) for j,label in enumerate(labels)},
            total=total_result,covariance_of_component_changes=cov.tolist(),shares_of_total_change=shares,
            variance_closure=dict(component_sum=variance,direct_total=direct_variance))
    return dict(component_order=list(labels),states={state:{label:interval(a[k,j]) for j,label in enumerate(labels)}
        for k,state in enumerate('ABCD')},covariance_of_component_state_means=covariance.tolist(),contrasts=contrasts,
        note='Component shares divide by the same total shear change and retain the joint covariance. They are conditional on the estimator/increment. These are distinct from a component-specific volume fraction; ratios are never clipped.')


def diagnostic_interval(values,margin):
    if not np.isfinite(margin) or margin<=0:raise ValueError('positive finite diagnostic margin required')
    estimate=interval(values)
    return dict(estimate=estimate,margin_GPa=margin,within_margin=estimate['lower']>=-margin and estimate['upper']<=margin,
        note='Pointwise parent interval wholly within the declared numerical margin; uncalibrated coverage, not a global convergence proof.')
