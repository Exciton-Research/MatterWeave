#!/usr/bin/env python3
"""Quadratic displacement approximation to the explicit EAM density term.

At an ideal cubic FCC site the density derivative under xy shear vanishes.
Its leading response to a periodic displacement u is J*u, where J is the
gradient of sum f'(r)*rx*ry/r at the ideal lattice. Thus the explicit density
curvature starts as sum F''(rho0)*(J*u)^2. This does not assume that the actual
thermal displacement distribution is harmonic, or identify electronic modes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import copper_precision as cohort
from benchmarks.copper_elasticity import state_for
from benchmarks.copper_ensemble_curvature import FrozenShear, table_second
from benchmarks.copper_mechanism import split_regular
from benchmarks.research_followup import digest, write_json


def density_shear_gradient(delta,first,second):
    """Gradient of f'(r)*rx*ry/r with respect to the pair vector."""
    delta=np.asarray(delta,dtype=float); radius=np.linalg.norm(delta,axis=1)
    if np.any(radius==0): raise ValueError('Distinct sites required')
    product=delta[:,0]*delta[:,1]
    geometric=np.column_stack((delta[:,1],delta[:,0],np.zeros(len(delta))))/radius[:,None]
    geometric-=product[:,None]*delta/radius[:,None]**3
    return (second*product/radius**2)[:,None]*delta+first[:,None]*geometric


class DensityQuadratic:
    def __init__(self,model,side,lattice):
        state=state_for(side,lattice); ideal=FrozenShear(model,state.positions,state.cell)
        radius=np.linalg.norm(ideal.delta,axis=1); keep=radius<model.cutoff
        self.positions=np.asarray(state.positions); self.cell=state.cell; self.model=model
        self.i=ideal.i[keep]; self.j=ideal.j[keep]; delta=ideal.delta[keep]; r=radius[keep]
        value,first=ideal.density.at(r)
        labels=np.concatenate((self.i,self.j))
        rho=np.bincount(labels,weights=np.tile(value,2),minlength=len(self.positions))
        self.embedding_second=table_second(ideal.embedding,rho)
        self.gradient=density_shear_gradient(delta,first,table_second(ideal.density,r))
        self.labels=labels
        self.ideal_density_curvature_eV=split_regular(ideal)['nonlinear_density']

    def quadratic(self,displacements,density_scale=1.):
        if not np.isfinite(density_scale) or density_scale<=0: raise ValueError('Positive finite density scale required')
        u=np.asarray(displacements,dtype=float)
        if u.shape!=self.positions.shape or not np.isfinite(u).all(): raise ValueError('Finite site displacements required')
        values=np.sum((self.gradient*density_scale)*(u[self.i]-u[self.j]),axis=1)
        rho_prime=np.bincount(self.labels,weights=np.tile(values,2),minlength=len(u))
        return float(np.sum(self.embedding_second/density_scale**2*rho_prime**2,dtype=np.longdouble))

    def observables(self,positions):
        u=np.asarray(positions,dtype=float)-self.positions
        lengths=np.asarray(self.cell.lengths); u-=lengths*np.rint(u/lengths)
        u-=u.mean(axis=0)
        norm=np.sum(u*u,axis=1)
        return dict(quadratic_density_eV=self.quadratic(u),mean_square_displacement_A2=float(norm.mean()),
            maximum_site_displacement_A=float(np.sqrt(norm.max())))


def static_controls(out):
    p=json.loads(cohort.PROTOCOL.read_text()); records=[]
    for name in p['models']:
        case=next(c for c in cohort.parents(p) if c['model']==name)
        model=cohort.potential(case,p); approximation=DensityQuadratic(model,4,3.615)
        rng=np.random.default_rng(92311); direction=rng.normal(size=approximation.positions.shape)
        direction-=direction.mean(axis=0); direction/=np.sqrt(np.mean(np.sum(direction**2,axis=1)))
        rows=[]
        for amplitude in (1e-5,2e-5,1e-4,1e-3,.01):
            actual=np.mean([split_regular(FrozenShear(model,approximation.positions+sign*amplitude*direction,
                approximation.cell))['nonlinear_density'] for sign in (-1,1)])
            predicted=approximation.quadratic(amplitude*direction)
            rows.append(dict(amplitude_A=amplitude,symmetric_exact_density_eV=float(actual),
                quadratic_density_eV=predicted,relative_difference=float((actual-predicted)/predicted)))
        gauge=max(abs(approximation.quadratic(.01*direction,scale)-approximation.quadratic(.01*direction))
            for scale in (.25,1.,4.))
        passed=abs(approximation.ideal_density_curvature_eV)<1e-20 and abs(rows[0]['relative_difference'])<.01 and gauge<1e-12
        records.append(dict(model=name,particles=256,lattice_A=3.615,ideal_density_curvature_eV=approximation.ideal_density_curvature_eV,
            rows=rows,maximum_density_scale_error_eV=gauge,passed=bool(passed)))
    report=dict(passed=all(r['passed'] for r in records),cases=records,program_sha256=digest(__file__),
        scope='Static cubic-symmetry and local quadratic-displacement controls. Artificial symmetric perturbations, not thermal trajectories or a harmonic-phonon fit. No changes to the empirical tables or primary confirmation criteria.')
    write_json(out,report)
    if not report['passed']: raise ValueError('Density symmetry control failed')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); static_controls(args.out)
