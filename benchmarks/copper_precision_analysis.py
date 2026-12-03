#!/usr/bin/env python3
"""Apply the prospectively registered sixteen-parent copper estimators."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from benchmarks import copper_precision as study
from benchmarks.copper_ensemble_curvature import FrozenShear
from benchmarks.copper_mechanism import split_regular
from benchmarks.copper_precision_statistics import decision, interval, paths
from benchmarks.copper_sampling_analysis import curvature_window, read_rows
from benchmarks.copper_stress_conventions import shear_responses
from benchmarks.research_followup import digest, write_json
from matterweave import Cell

ROOT=study.ROOT
PROTOCOL=study.ANALYSIS
HELPERS=('benchmarks/copper_precision_analysis.py','benchmarks/copper_precision_statistics.py',
    'benchmarks/copper_ensemble_curvature.py','benchmarks/copper_mechanism.py',
    'benchmarks/copper_sampling_analysis.py','benchmarks/copper_stress_conventions.py')
COMPONENTS=('nonlinear_density','remaining_regular','cutoff_boundary','fluctuation')


def registration(data):
    env=json.loads((data/'environment.json').read_text()); p=json.loads(study.PROTOCOL.read_text())
    ap=json.loads(PROTOCOL.read_text())
    if env['protocol']!=p or (data/'registered-analysis-protocol.json').read_bytes()!=PROTOCOL.read_bytes():
        raise ValueError('Registered protocols changed')
    if ap['md_protocol_sha256']!=digest(study.PROTOCOL): raise ValueError('MD protocol digest changed')
    for names in (env['helpers'],env['runtime']):
        for name,sha in names.items():
            if digest(ROOT/name)!=sha: raise ValueError('Registered producer changed: '+name)
    if digest(ROOT/'benchmarks/copper_ensemble_curvature.py')!=ap['derivative_helper_sha256']:
        raise ValueError('Derivative helper changed')
    if digest(ROOT/'benchmarks/copper_mechanism.py')!=ap['split_helper_sha256']:
        raise ValueError('Component helper changed')
    return p,ap


def analyze_case(data,case,out):
    data=Path(data); out=Path(out); p=json.loads(study.PROTOCOL.read_text()); ap=json.loads(PROTOCOL.read_text())
    folder=data/'raw'/case['name']; receipt=study.verify_case(folder)
    if receipt['case']!=case or not receipt['passed']: raise ValueError('Case identity changed')
    if receipt['parent_receipt_sha256']!=digest(data/'raw'/case['parent']/'complete.json'):
        raise ValueError('Reference-cell parent changed')
    rows=read_rows(folder/'energies.csv.gz'); count=round(p['nvt']['duration_ps']/p['scalar_ps'])+1
    if len(rows['step'])!=count or any(not np.isfinite(v).all() for v in rows.values()):
        raise ValueError('Incomplete or nonfinite scalar series')
    if not np.array_equal(rows['step'],np.arange(count)*round(p['scalar_ps']/p['dt_ps'])):
        raise ValueError('Scalar step grid changed')
    if not np.allclose(rows['elapsed_ps'],np.arange(count)*p['scalar_ps'],atol=1e-10,rtol=0.):
        raise ValueError('Elapsed-time grid changed')
    if not np.allclose(rows['volume'],rows['volume'][0],rtol=1e-13,atol=1e-9):
        raise ValueError('Fixed cell volume changed')
    scalar={}
    for name,(start,end) in ap['windows_ps'].items():
        mask=(rows['elapsed_ps']>=start)&(rows['elapsed_ps']<end)
        if mask.sum()!=round((end-start)/p['scalar_ps']): raise ValueError('Scalar window count differs')
        means={k:float(v[mask].mean()) for k,v in rows.items() if k not in ('step','elapsed_ps')}
        kbt=case['target']*p['units']['kb_eV_per_K']; dof=3*case['particles']-3
        scalar[name]=dict(samples=int(mask.sum()),means=means,
            kinetic_variance_ratio=float(np.var(rows['kinetic'][mask],ddof=0))/(.5*dof*kbt*kbt))
    observations=[]; windows={}; controls=[]; energy_error=virial_error=closure=gauge_error=0.
    if case['gamma']==0:
        with np.load(folder/'configurations.npz',allow_pickle=False) as arrays:
            x=arrays['positions']; times=arrays['elapsed_ps']; steps=arrays['steps']
            lengths=arrays['lengths']; types=arrays['types']
        frames=round(p['nvt']['duration_ps']/p['configuration_ps'])+1
        if x.shape!=(frames,case['particles'],3) or not np.isfinite(x).all() or not np.all(types==1):
            raise ValueError('Configuration shape or particle identities differ')
        if not np.allclose(times,np.arange(frames)*p['configuration_ps'],atol=1e-10,rtol=0.):
            raise ValueError('Configuration elapsed-time grid differs')
        if not np.array_equal(steps,np.arange(frames)*round(p['configuration_ps']/p['dt_ps'])):
            raise ValueError('Configuration step grid differs')
        cell=Cell(tuple(lengths)); model=study.potential(case,p)
        if not np.isclose(cell.volume,rows['volume'][0],rtol=1e-13): raise ValueError('Volumes differ')
        start,end=ap['windows_ps']['primary']; anchors=(start,end-p['configuration_ps'])
        for positions,elapsed in zip(x,times,strict=True):
            frozen=FrozenShear(model,positions,cell)
            value=frozen.sweep([1e-4],[.003]); split=split_regular(frozen)
            index=round(elapsed/p['scalar_ps'])
            energy_error=max(energy_error,abs(value['energy_eV']-rows['potential'][index]))
            virial_error=max(virial_error,abs(value['derivative_eV']+rows['wxy'][index]))
            closure=max(closure,abs(sum(split.values())-value['regular_eV']))
            for transfer in ap['validation']['gauge_transfers']:
                for scale in ap['validation']['gauge_density_scales']:
                    changed=split_regular(frozen,transfer,scale)
                    gauge_error=max(gauge_error,*(abs(changed[k]-split[k]) for k in split))
            observations.append(dict(elapsed_ps=float(elapsed),**value,**split))
            if elapsed in anchors:
                controls.append(dict(elapsed_ps=float(elapsed),**frozen.sweep([3e-4,1e-4,3e-5],[.001,.003,.01])))
        if energy_error>1e-7 or virial_error>1e-7 or closure>1e-8 or gauge_error>1e-8:
            raise ValueError('Independent configuration validation failed')
        for name,(start,end) in ap['windows_ps'].items():
            windows[name]={str(c):curvature_window(rows,observations,start,end,c,p,case['target'])
                for c in ap['virial_cadences_ps']}
            for cadence,value in windows[name].items():
                if value['configurations']!=round((end-start)/p['configuration_ps']) or value['virial_samples']!=round((end-start)/float(cadence)):
                    raise ValueError('Analysis observation count differs')
    record=dict(case=case,volume_A3=float(rows['volume'][0]),scalar=scalar,windows=windows,
        observations=observations,numerical_anchors=controls,
        source_receipt_sha256=digest(folder/'complete.json'),analysis_protocol_sha256=digest(PROTOCOL),
        helpers={name:digest(ROOT/name) for name in HELPERS},
        validation=dict(maximum_energy_error_eV=energy_error,maximum_virial_error_eV=virial_error,
            maximum_component_closure_error_eV=closure,maximum_gauge_error_eV=gauge_error))
    target=out/'cases'/(case['name']+'.json.gz'); target.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(record,allow_nan=False,sort_keys=True)+'\n').encode('ascii')
    if target.exists() and gzip.decompress(target.read_bytes())!=payload: raise ValueError('Refuse to replace changed analysis')
    target.write_bytes(gzip.compress(payload,mtime=0))
    print('Analyzed '+case['name'],flush=True)
    return record


def components(row,window='primary',cadence='0.05'):
    value=row['windows'][window][cadence]
    return [value['nonlinear_density_GPa'],value['remaining_regular_GPa'],
        value['analytic']['boundary_GPa'],value['fluctuation_GPa']]


def summarize(records,p):
    groups={}; strain={}
    for row in records:
        c=row['case']; key=(c['model'],c['sampler'],c['particles'],c['state'])
        if c['gamma']==0: groups.setdefault(key,[]).append(row)
        else: strain.setdefault(key,{}).setdefault(c['replica'],{})[int(np.sign(c['gamma']))]=row
    for rows in groups.values():
        rows.sort(key=lambda r:r['case']['replica'])
        if [r['case']['replica'] for r in rows]!=list(range(16)): raise ValueError('Sixteen unique parents required')
    expected=2*2*4+4
    if len(groups)!=expected: raise ValueError('Incomplete condition groups')
    arrays={}; finite={}; paths_report=[]; diagnostics=[]; covariance=[]
    ap=json.loads(PROTOCOL.read_text())
    for model,sampler,n in sorted({key[:3] for key in groups}):
        key=(model,sampler,n)
        for window in ap['windows_ps']:
            values=np.asarray([[components(r,window) for r in groups[(*key,s)]] for s in 'ABCD']).transpose(0,2,1)
            arrays[(*key,window)]=values
            paths_report.append(dict(model=model,sampler=sampler,particles=n,window=window,
                microscopic=paths(values,COMPONENTS)))
            if model=='mishin' and sampler=='langevin':
                values_f=[]; values_green=[]
                for s in 'ABCD':
                    pairs=strain.get((*key,s),{})
                    if sorted(pairs)!=list(range(16)) or any(set(v)!={-1,1} for v in pairs.values()):
                        raise ValueError('Every parent requires both strain signs')
                    responses=[shear_responses(pairs[r][1]['scalar'][window]['means'],
                        pairs[r][-1]['scalar'][window]['means'],p['strain']) for r in range(16)]
                    values_f.append([r['cauchy'] for r in responses]); values_green.append([r['second_piola'] for r in responses])
                f=np.asarray(values_f)[:,None,:]; finite[(*key,window)]=f
                paths_report[-1].update(finite_strain=paths(f,['finite_strain']),
                    second_piola=paths(np.asarray(values_green)[:,None,:],['second_piola']),
                    microscopic_minus_finite_strain=paths(values.sum(axis=1,keepdims=True)-f,['residual']))
                joint=np.concatenate((values,values.sum(axis=1,keepdims=True),f),axis=1)
                for i,s in enumerate('ABCD'):
                    covariance.append(dict(model=model,sampler=sampler,particles=n,state=s,window=window,
                        labels=[*COMPONENTS,'analytic_total','finite_strain'],
                        covariance_of_parent_means=(np.cov(joint[i],ddof=1)/16).tolist()))
        for s in 'ABCD':
            rows=groups[(*key,s)]
            diff=[sum(components(r,'late'))-sum(components(r,'early')) for r in rows]
            diagnostics.append(dict(kind='half_window',model=model,sampler=sampler,particles=n,state=s,
                result=decision(interval(diff))))
            for cadence in ap['virial_cadences_ps'][1:]:
                diff=[sum(components(r,cadence=str(cadence)))-sum(components(r)) for r in rows]
                diagnostics.append(dict(kind='virial_cadence',model=model,sampler=sampler,particles=n,state=s,
                    cadence_ps=cadence,result=decision(interval(diff))))
            for route in ('energy','virial'):
                diff=[r['windows']['primary']['0.05'][route]['total_GPa']-sum(components(r)) for r in rows]
                diagnostics.append(dict(kind='curvature_route',route=route,model=model,sampler=sampler,particles=n,
                    state=s,result=decision(interval(diff))))
    contrasts=[]
    for model in p['models']:
        diff=arrays[(model,'langevin',2048,'primary')]-arrays[(model,'langevin',864,'primary')]
        contrasts.append(dict(kind='size',model=model,microscopic=paths(diff,COMPONENTS)))
        for i,s in enumerate('ABCD'):
            diagnostics.append(dict(kind='size',model=model,sampler='langevin',state=s,
                result=decision(interval(diff[i].sum(axis=0)))))
        if model=='mishin':
            f=finite[(model,'langevin',2048,'primary')]-finite[(model,'langevin',864,'primary')]
            contrasts[-1]['finite_strain']=paths(f,['finite_strain'])
            for i,s in enumerate('ABCD'):
                diagnostics.append(dict(kind='size_finite_strain',model=model,sampler='langevin',state=s,
                    result=decision(interval(f[i,0]))))
    diff=arrays[('mishin','nose_hoover',864,'primary')]-arrays[('mishin','langevin',864,'primary')]
    contrasts.append(dict(kind='sampler',model='mishin',particles=864,microscopic=paths(diff,COMPONENTS)))
    return dict(paths=paths_report,contrasts=contrasts,diagnostics=diagnostics,joint_covariance=covariance)


def analyze(data,out,workers,resume=False,watch=False):
    p,ap=registration(data)
    for name in HELPERS:
        if subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
            raise ValueError('Commit analysis before inference: '+name)
    if out.exists() and not resume: raise ValueError('Fresh analysis output or explicit resume required')
    out.mkdir(parents=True,exist_ok=True)
    helpers={name:digest(ROOT/name) for name in HELPERS}
    stamp=dict(helpers=helpers,registered_environment_sha256=digest(data/'environment.json'),protocol=ap)
    if (out/'environment.json').exists():
        if json.loads((out/'environment.json').read_text())!=stamp: raise ValueError('Analysis environment changed')
    else: write_json(out/'environment.json',stamp)
    records=[]; futures={}; cases=study.branches(p)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending=[]
        for case in cases:
            target=out/'cases'/(case['name']+'.json.gz')
            if target.exists():
                r=json.loads(gzip.decompress(target.read_bytes()))
                if r['case']!=case or r['helpers']!=helpers or r['source_receipt_sha256']!=digest(data/'raw'/case['name']/'complete.json'):
                    raise ValueError('Resumed analysis changed')
                records.append(r)
            else: pending.append(case)
        while pending or futures:
            for case in list(pending):
                if (data/'raw'/case['name']/'complete.json').exists():
                    futures[pool.submit(analyze_case,str(data),case,str(out))]=case
                    pending.remove(case)
                elif not watch:
                    raise ValueError('Case incomplete; use --watch to await registered collection: '+case['name'])
            ready=[f for f in futures if f.done()]
            for future in ready:
                records.append(future.result()); del futures[future]
            if pending and list(data.glob('*-failure.json')):
                raise ValueError('Collection failure retained; do not silently substitute cases')
            if pending or futures: time.sleep(5)
    if len(records)!=576: raise ValueError('Incomplete cohort')
    report=dict(schema='matterweave-copper-precision-v1',registered_protocol=ap,
        inputs=dict(environment_sha256=digest(data/'environment.json'),helpers=helpers),
        cases={r['case']['name']:dict(path='cases/'+r['case']['name']+'.json.gz',
            sha256=digest(out/'cases'/(r['case']['name']+'.json.gz')),validation=r['validation']) for r in records},
        **summarize(records,p))
    write_json(out/'analysis.json',report); return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4); parser.add_argument('--resume',action='store_true')
    parser.add_argument('--watch',action='store_true',help='Analyze complete cases as collection proceeds; summarize only the full cohort')
    a=parser.parse_args(); analyze(a.data.resolve(),a.out.resolve(),a.workers,a.resume,a.watch)
