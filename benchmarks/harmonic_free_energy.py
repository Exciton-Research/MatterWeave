#!/usr/bin/env python3
"""Sample a harmonic free-energy change with BAOAB and independent replicas.

This is actual two-particle dynamics, with fixed center of mass, not independent
Gaussian samples. Student intervals are computed across independent replicas.
"""

import argparse
import json
from math import log,sqrt
from pathlib import Path
from statistics import mean,stdev

from benchmarks.reference_throughput import provenance


def interval(values):
    # Predeclared eight independent replicas: t_(.975,7).
    assert len(values)==8
    center=mean(values);half=2.364624251*stdev(values)/sqrt(len(values))
    return dict(mean=center,lower=center-half,upper=center+half,replicas=values)


def sample(stiffness,dt,seed,args):
    import numpy as np
    from matterweave import BAOABIntegrator,Cell,HarmonicBonds,State,multistate_energies
    from matterweave.array_md import periodic_md
    rng=np.random.default_rng(seed)
    relative=rng.normal(0,sqrt(1/stiffness),3)
    relative_velocity=rng.normal(0,sqrt(2.),3)
    position=np.asarray([-.5*relative,.5*relative]);velocity=np.asarray([-.5*relative_velocity,.5*relative_velocity])
    cell=Cell((100.,)*3,periodic=(False,)*3)
    potentials=[HarmonicBonds(((0,1),),k,0.) for k in (1.,4.)]
    frames=periodic_md(position,velocity,cell,potentials=[HarmonicBonds(((0,1),),stiffness,0.)],
                       dt=dt,steps=round((args.burn+args.duration)/dt),integrator=BAOABIntegrator(1.,1.,seed+100000,zero=True))
    burn=round(args.burn/dt);stride=round(1/dt);rows=[];kinetic=[];squared=[];maximum_com=0.
    for frame in frames:
        maximum_com=max(maximum_com,float(np.max(abs(np.mean(frame.positions,axis=0)))))
        if frame.step<=burn or (frame.step-burn)%stride:continue
        state=State((0,1),(1.,1.),tuple(map(tuple,frame.positions)),tuple(map(tuple,frame.velocities)),cell)
        observation=multistate_energies(state,[(p,) for p in potentials],1.)
        q2=float(np.sum((frame.positions[1]-frame.positions[0])**2))
        assert max(abs(u-.5*k*q2) for k,u in zip((1.,4.),observation.energies))<1e-12
        rows.append(observation.energies);kinetic.append(frame.kinetic_energy);squared.append(q2)
    assert len(rows)==args.duration and maximum_com<1e-12
    return dict(seed=seed,energies=rows,kinetic=kinetic,squared_distance=squared,maximum_com=maximum_com)


def main():
    from matterweave import bennett_free_energy,multistate_free_energy,thermodynamic_integration
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--duration',type=int,default=120)
    parser.add_argument('--burn',type=int,default=20)
    args=parser.parse_args()
    if args.duration<4 or args.burn<0:parser.error('duration must be at least four and burn nonnegative')
    args.out.mkdir(parents=True,exist_ok=True)
    exact=1.5*log(4.)
    report=dict(environment=provenance(),settings=dict(temperature=1.,masses=[1.,1.],stiffness=[1.,4.],replicas=8,
                timesteps=[.2,.1,.05],duration=args.duration,burn=args.burn,sample_interval=1.,damping_time=1.,center_of_mass='fixed by zero-momentum initialization and projected thermostat noise',seed_rule='1000 + 100 * timestep_index + 2 * replica + window'),
                exact_free_energy=exact,uncertainty='Pointwise approximate 95% Student intervals across eight independent replica estimators. Correlated frames within a replica are not treated as independent. Prefix estimates and timestep estimates are not independent convergence tests. No correction for multiple comparisons.',cases=[])
    for index,dt in enumerate((.2,.1,.05)):
        replicas=[]
        for replica in range(8):
            windows=[sample(k,dt,1000+100*index+2*replica+window,args) for window,k in enumerate((1.,4.))]
            replicas.append(windows)
            print(json.dumps(dict(dt=dt,replica=replica,sampled=True)),flush=True)
        convergence=[]
        for count in sorted(set((args.duration//4,args.duration//2,args.duration))):
            ti=[];bar=[]
            for windows in replicas:
                first,last=[w['energies'][:count] for w in windows]
                ti.append(thermodynamic_integration((0.,1.),(log(4.)*mean(row[0] for row in first),log(4.)*mean(row[1] for row in last))))
                bar.append(bennett_free_energy([b-a for a,b in first],[a-b for a,b in last],1.))
            convergence.append(dict(samples_per_window=count,ti=interval(ti),bar=interval(bar)))
        # Two-state MBAR and BAR solve the same equation; this is an API control.
        first,last=[w['energies'] for w in replicas[0]]
        pooled=first+last
        mbar=multistate_free_energy(tuple(tuple(row[k] for row in pooled) for k in range(2)),(len(first),len(last)))
        agreement=abs(mbar.free_energies[1]-convergence[-1]['bar']['replicas'][0])
        assert agreement<2e-9
        moments=[]
        for window,k in enumerate((1.,4.)):
            moments.append(dict(stiffness=k,mean_q2=interval([mean(replica[window]['squared_distance']) for replica in replicas]),
                                expected_q2=3/k,mean_kinetic=interval([mean(replica[window]['kinetic']) for replica in replicas]),
                                continuum_kinetic=1.5,baoab_harmonic_kinetic=1.5*(1-k*dt*dt/2)))
        report['cases'].append(dict(dt=dt,convergence=convergence,moments=moments,bar_mbar_api_difference=agreement,replicas=replicas))
        (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(dict(dt=dt,ti=convergence[-1]['ti'],bar=convergence[-1]['bar'])),flush=True)


if __name__=='__main__':main()
