#!/usr/bin/env python3
"""Analyze fixed fluid replicas in independent processes without changing sampling."""

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import mean

from benchmarks.fluid_conditioning import conditioned_analysis
from benchmarks.fluid_confirmation import merge
from benchmarks.fluid_free_energy import analyze_windows,interval
from benchmarks.fluid_independent import observations
from benchmarks.fluid_sensitivity import paired_cost
from benchmarks.reference_throughput import provenance


def analyze_replica(index,windows,settings):
    import numpy as np
    if hasattr(os,'sched_getaffinity'):
        allowed=sorted(os.sched_getaffinity(0));extra=[cpu for cpu in allowed if cpu>=16]
        if extra:os.sched_setaffinity(0,{extra[index%len(extra)]})
    n=settings['particles'];k=len(windows);phase='refined'
    with conditioned_analysis() as calls:
        try:
            result=analyze_windows(windows,settings);result['replica']=index
            keep=[i for i,value in enumerate(settings['activations']) if value!=.3];phase='coarse'
            coarse_windows=[{name:np.asarray(value)[:,keep].tolist() if name=='energy' else value for name,value in windows[i].items()} for i in keep]
            coarse_settings=dict(settings,activations=[settings['activations'][i] for i in keep])
            coarse=analyze_windows(coarse_windows,coarse_settings,fixed_strides=[result['selected_strides'][i] for i in keep])
            result['paired_coarse']={name:coarse[name] for name in ('bar_per_particle','mbar_per_particle','mbar_profile_per_particle','selected_counts','selected_strides','overlap')}
            phase='zero-sample midpoint control'
            if index==0:
                from matterweave import multistate_free_energy
                counts=[result['selected_counts'][i] if i in keep else 0 for i in range(k)]
                retained=np.concatenate([np.asarray(windows[i]['energy'])[::result['selected_strides'][i]] for i in keep]).T/settings['temperature']
                control=multistate_free_energy(retained,counts,temperature=settings['temperature'])
                difference=abs(control.free_energies[-1]/n-coarse['mbar_per_particle'])
                if difference>=1e-8:raise AssertionError('zero-sample midpoint changes the endpoint')
                result['unsampled_midpoint_endpoint_difference']=difference
            result['mean_energy_per_particle']=[mean(np.asarray(w['energy'])[:,i])/n for i,w in enumerate(windows)]
            result['mean_pressure_by_window']=[mean(w['pressure']) for w in windows]
            result['mean_coordination_by_window']=[mean(w['coordination']) for w in windows]
            result['ideal_pressure']=mean(windows[0]['pressure'])
            result['temperature_by_window']=[2*mean(w['kinetic'])/(3*n) for w in windows]
            result['energy_half_means']=[[mean(np.asarray(w['energy'])[:len(w['energy'])//2,i]),mean(np.asarray(w['energy'])[len(w['energy'])//2:,i])] for i,w in enumerate(windows)]
            result['prefixes']=[];phase='prefix BAR'
            for count in (80,160,320):
                prefix=[{name:value[:count] for name,value in window.items()} for window in windows]
                estimate=analyze_windows(prefix,settings,mbar=False,fixed_strides=result['selected_strides'])
                result['prefixes'].append(dict(observations_per_window=count,physical_time=count*settings['sample_interval'],bar_per_particle=estimate['bar_per_particle']))
            result['conditioning']=calls;result['status']='complete';return result
        except (ValueError,ArithmeticError,RuntimeError) as error:
            return dict(replica=index,status='failed',phase=phase,error_type=type(error).__name__,reason=str(error),conditioning=calls)


def analyze(folder,workers=8):
    environment=json.loads((folder/'environment.json').read_text());settings=environment['settings'];k=len(settings['activations'])
    assert settings['timesteps']==[.002] and settings['replicas']==8 and settings['production_time']==32.
    data=observations(folder,k);expected=round(settings['production_time']/settings['sample_interval'])
    for window in data.values():
        if len(window['energy'])!=expected:raise ValueError('incomplete observation file')
    results={}
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
        jobs={pool.submit(analyze_replica,r,[data[0,r,i] for i in range(k)],settings):r for r in range(8)}
        for job in as_completed(jobs):
            result=job.result();results[result['replica']]=result
            print(json.dumps(dict(particles=settings['particles'],replica=result['replica'],status=result['status'])),flush=True)
    replicas=[results[r] for r in range(8)];case=dict(dt=.002,replicas=replicas,status='complete')
    failures=[r for r in replicas if r['status']!='complete']
    if failures:case.update(status='incomplete',failures=failures)
    else:
        for field,key in [('bar_per_particle','bar_per_particle'),('mbar_per_particle','mbar_per_particle'),('ideal_pressure','ideal_pressure')]:case[key]=interval([r[field] for r in replicas])
        case['paired_coarse_mbar']=interval([r['paired_coarse']['mbar_per_particle'] for r in replicas])
        case['paired_endpoint_change']=interval([r['mbar_per_particle']-r['paired_coarse']['mbar_per_particle'] for r in replicas])
        case['cost_normalized_variance']=paired_cost([r['paired_coarse']['mbar_per_particle'] for r in replicas],[r['mbar_per_particle'] for r in replicas],settings)
    report=dict(environment=environment,settings=settings,cases=[case],samples_sha256=hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest(),
                structure_sha256=hashlib.sha256((folder/'structure.csv').read_bytes()).hexdigest(),
                analysis_program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),analysis_environment=provenance(),
                analysis_preconditioning=dict(method='BAR-derived state constants subtracted before the reference MBAR solve and restored afterward. Equivalent MBAR equations; external check uses original unshifted energies.',
                    source_sha256=hashlib.sha256(Path(__file__).with_name('fluid_conditioning.py').read_bytes()).hexdigest(),
                    timing='Computational conditioning introduced after collection began, without changing sampling, estimators, selected frames or statistical definitions.'),
                uncertainty='Approximate pointwise Student intervals across all eight independent replica endpoints. Paired percentile bootstrap over replicas; no calibrated coverage guarantee.',
                thermodynamic_quantity='Excess Helmholtz free energy per particle of the finite force-shifted model at fixed N,V,T; no bulk extrapolation.')
    (folder/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    if failures:raise ValueError('reference analysis failed for one or more retained replicas; see results.json')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--particles',type=int,required=True)
    parser.add_argument('--workers',type=int,default=8);parser.add_argument('--merge',action='store_true');args=parser.parse_args()
    if args.merge:merge(args.data,args.particles)
    analyze(args.data,args.workers)


if __name__=='__main__':main()
