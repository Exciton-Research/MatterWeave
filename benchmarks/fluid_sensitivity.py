#!/usr/bin/env python3
"""Apply the frozen structural and trajectory-length sensitivity analyses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
import hashlib
import json
from math import ceil
from pathlib import Path

from benchmarks.fluid_free_energy import analyze_windows,interval
from benchmarks.fluid_conditioning import conditioned_analysis
from benchmarks.fluid_independent import observations


def paired_cost(coarse,refined,settings):
    import numpy as np
    if len(coarse)!=settings['replicas'] or len(refined)!=settings['replicas']:
        return dict(status='incomplete',reason='all declared paired replicas are required')
    k=len(settings['activations']);steps=round((settings['burn_time']+settings['production_time'])/settings['timesteps'][0])+1
    frames=round(settings['production_time']/settings['sample_interval'])
    old_cost=(k-1)*steps+(k-1)**2*frames;new_cost=k*steps+k*k*frames
    old=np.asarray(coarse);new=np.asarray(refined)
    if not np.isfinite(old).all() or not np.isfinite(new).all():return dict(status='nonfinite')
    if np.var(old,ddof=1)==0:return dict(status='undefined',reason='coarse replica variance is zero')
    rng=np.random.default_rng(20261201);indices=rng.integers(0,len(old),(10000,len(old)))
    old_variance=np.var(old[indices],axis=1,ddof=1);new_variance=np.var(new[indices],axis=1,ddof=1)
    usable=old_variance>0;ratios=new_variance[usable]*new_cost/(old_variance[usable]*old_cost)
    return dict(status='complete',coarse_evaluator_calls=old_cost,refined_evaluator_calls=new_cost,
                ratio=float(np.var(new,ddof=1)*new_cost/(np.var(old,ddof=1)*old_cost)),
                paired_bootstrap_interval=np.quantile(ratios,[.025,.975]).tolist(),
                bootstrap_draws=10000,bootstrap_seed=20261201,degenerate_draws_excluded=int(np.count_nonzero(~usable)))


def estimate(windows,settings,strides):
    try:
        result=analyze_windows(windows,settings,fixed_strides=strides)
        return dict(status='complete',**{key:result[key] for key in ('mbar_per_particle','bar_per_particle','mbar_profile_per_particle','selected_counts','selected_strides')},
                    minimum_adjacent_overlap=min(result['overlap']['adjacent']),overlap_gap=result['overlap']['spectral_gap'])
    except (ValueError,ArithmeticError,RuntimeError) as error:
        return dict(status='failed',error_type=type(error).__name__,reason=str(error))


def sensitivity_replica(arguments):
    reference,windows,settings=arguments
    import numpy as np
    k=len(windows);n=settings['particles'];keep=[i for i,value in enumerate(settings['activations']) if value!=.3]
    coarse_settings=dict(settings,activations=[settings['activations'][i] for i in keep])
    if hasattr(os,'sched_getaffinity'):
        allowed=sorted(os.sched_getaffinity(0));extra=[cpu for cpu in allowed if cpu>=16]
        if extra:os.sched_setaffinity(0,{extra[reference['replica']%len(extra)]})
    with conditioned_analysis():
        replica=reference['replica'];strides=reference['selected_strides']
        def coarse(values):
            return [{key:np.asarray(value)[:,keep].tolist() if key=='energy' else value for key,value in values[i].items()} for i in keep]
        structural=[max(strides[i],ceil(reference['correlation'][i]['structure']['g'])) for i in range(k)]
        result=dict(replica=replica,structural_refined=estimate(windows,settings,structural),
                    structural_coarse=estimate(coarse(windows),coarse_settings,[structural[i] for i in keep]),prefixes=[])
        for time in (8.,16.,32.):
            count=round(time/settings['sample_interval']);prefix=[{name:value[:count] for name,value in window.items()} for window in windows]
            result['prefixes'].append(dict(time=time,refined=estimate(prefix,settings,strides),coarse=estimate(coarse(prefix),coarse_settings,[strides[i] for i in keep])))
        result['energy_half_difference_per_particle']=[];result['structure_half_difference']=[]
        for i,window in enumerate(windows):
            count=len(window['energy']);energy=np.asarray(window['energy'])[:,i]/n;structure=np.asarray(window['structure'])
            result['energy_half_difference_per_particle'].append(float(energy[count//2:].mean()-energy[:count//2].mean()))
            result['structure_half_difference'].append(float(structure[count//2:].mean()-structure[:count//2].mean()))
        return result



def analyze(folder,workers=8):
    import numpy as np
    source=json.loads((folder/'results.json').read_text());settings=source['settings'];k=len(settings['activations']);n=settings['particles']
    assert len(source['cases'])==1 and settings['replicas']==8
    if hashlib.sha256((folder/'samples.csv').read_bytes()).hexdigest()!=source['samples_sha256']:raise ValueError('sample digest differs')
    data=observations(folder,k);keep=[i for i,value in enumerate(settings['activations']) if value!=.3]
    coarse_settings=dict(settings,activations=[settings['activations'][i] for i in keep]);replicas=[]
    tasks=[(reference,[data[0,reference['replica'],i] for i in range(k)],settings) for reference in source['cases'][0]['replicas']]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:replicas=list(pool.map(sensitivity_replica,tasks))
    summary={}
    for label in ('structural_refined','structural_coarse'):
        valid=[r[label]['mbar_per_particle'] for r in replicas if r[label]['status']=='complete']
        summary[label]=dict(complete=len(valid),expected=len(replicas))
        if len(valid)==len(replicas):summary[label]['interval']=interval(valid)
    summary['structural_cost']=paired_cost([r['structural_coarse']['mbar_per_particle'] for r in replicas if r['structural_coarse']['status']=='complete'],
                                         [r['structural_refined']['mbar_per_particle'] for r in replicas if r['structural_refined']['status']=='complete'],settings)
    summary['prefixes']=[]
    for j,time in enumerate((8.,16.,32.)):
        entry=dict(time=time)
        for label in ('refined','coarse'):
            valid=[r['prefixes'][j][label]['mbar_per_particle'] for r in replicas if r['prefixes'][j][label]['status']=='complete']
            entry[label]=dict(complete=len(valid),expected=len(replicas))
            if len(valid)==len(replicas):entry[label]['interval']=interval(valid)
        summary['prefixes'].append(entry)
    summary['energy_half_difference_per_particle']=[interval([r['energy_half_difference_per_particle'][i] for r in replicas]) for i in range(k)]
    summary['structure_half_difference']=[interval([r['structure_half_difference'][i] for r in replicas]) for i in range(k)]
    return dict(settings=settings,replicas=replicas,summary=summary,source_results_sha256=hashlib.sha256((folder/'results.json').read_bytes()).hexdigest(),
                samples_sha256=source['samples_sha256'],program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                conditioning_source_sha256=hashlib.sha256(Path(__file__).with_name('fluid_conditioning.py').read_bytes()).hexdigest(),
                interpretation='Prespecified sensitivity analyses. All eight replicas are retained; failures are reported and intervals require complete results. Prefixes are nested and correlated. Pointwise intervals and short correlation estimates do not establish equilibration or coverage.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--workers',type=int,default=8);args=parser.parse_args()
    report=analyze(args.data,args.workers);args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['summary']))


if __name__=='__main__':main()
