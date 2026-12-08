#!/usr/bin/env python3
"""Evaluate the registered secondary density-displacement approximation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks import copper_precision as study
from benchmarks.copper_density_symmetry import DensityQuadratic
from benchmarks.copper_precision_statistics import interval, uncertainty
from benchmarks.research_followup import digest, write_json

ROOT=study.ROOT
PROTOCOL=ROOT/'benchmarks/protocols/copper-density-response-protocol.json'


def analyze_case(data,analysis,out,case):
    p=json.loads(study.PROTOCOL.read_text()); folder=Path(data)/'raw'/case['name']
    original=Path(analysis)/'cases'/(case['name']+'.json.gz')
    record=json.loads(gzip.decompress(original.read_bytes()))
    if record['case']!=case or record['source_receipt_sha256']!=digest(folder/'complete.json'):
        raise ValueError('Exact source analysis changed')
    with np.load(folder/'configurations.npz',allow_pickle=False) as arrays:
        positions=arrays['positions']; elapsed=arrays['elapsed_ps']; lengths=arrays['lengths']
    approximation=DensityQuadratic(study.potential(case,p),case['side'],float(lengths[0])/case['side'])
    if not np.allclose(lengths,lengths[0],atol=1e-12,rtol=0.): raise ValueError('Cubic reference cell required')
    original_values={r['elapsed_ps']:r for r in record['observations']}; observations=[]
    conversion=p['units']['GPa_per_eV_per_A3']/approximation.cell.volume
    for x,t in zip(positions,elapsed,strict=True):
        value=approximation.observables(x)
        observations.append(dict(elapsed_ps=float(t),exact_density_GPa=original_values[float(t)]['nonlinear_density']*conversion,
            quadratic_density_GPa=value['quadratic_density_eV']*conversion,
            mean_square_displacement_A2=value['mean_square_displacement_A2'],maximum_site_displacement_A=value['maximum_site_displacement_A']))
    selected=[r for r in observations if 800.<=r['elapsed_ps']<2400.]
    if len(selected)!=320: raise ValueError('Complete registered primary window required')
    means={k:float(np.mean([r[k] for r in selected])) for k in
        ('exact_density_GPa','quadratic_density_GPa','mean_square_displacement_A2')}
    result=dict(case=case,primary_means=means,observations=observations,
        maximum_primary_site_displacement_A=max(r['maximum_site_displacement_A'] for r in selected),
        inputs=dict(coordinates_sha256=digest(folder/'configurations.npz'),exact_analysis_sha256=digest(original)),
        protocol_sha256=digest(PROTOCOL),program_sha256=digest(__file__))
    path=Path(out)/'cases'/(case['name']+'.json.gz'); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(gzip.compress((json.dumps(result,allow_nan=False)+'\n').encode('ascii'),mtime=0))
    return result


def guarded_ratio(numerator,denominator):
    a=np.asarray(numerator); b=np.asarray(denominator); guard=interval(b)
    if guard['lower']*guard['upper']<=0: return None
    mean_a=float(a.mean()); mean_b=float(b.mean()); cov=np.cov(np.asarray([a,b]),ddof=1)/16
    gradient=np.asarray([1/mean_b,-mean_a/mean_b**2])
    return uncertainty(mean_a/mean_b,float(gradient@cov@gradient))


def summarize(records):
    results=[]
    for model in ('u3','mishin'):
        for n in (864,2048):
            states={}
            for state in 'ABCD':
                rows=sorted([r for r in records if (r['case']['model'],r['case']['particles'],r['case']['state'])==(model,n,state)],
                    key=lambda r:r['case']['replica'])
                if [r['case']['replica'] for r in rows]!=list(range(16)): raise ValueError('Sixteen parents per state required')
                states[state]={k:np.asarray([r['primary_means'][k] for r in rows]) for k in
                    ('exact_density_GPa','quadratic_density_GPa','mean_square_displacement_A2')}
            intervals={s:{k:interval(v) for k,v in values.items()} for s,values in states.items()}
            for s,values in states.items():
                intervals[s]['exact_minus_quadratic_GPa']=interval(values['exact_density_GPa']-values['quadratic_density_GPa'])
                intervals[s]['quadratic_over_exact']=guarded_ratio(values['quadratic_density_GPa'],values['exact_density_GPa'])
            residuals={}; interactions={}
            for metric in states['A']:
                residuals[metric]=dict(cold_reference=interval(states['B'][metric]-2*states['A'][metric]),
                    warm_reference=interval(states['C'][metric]-2*states['D'][metric]))
                if metric.endswith('GPa'):
                    cold=states['A'][metric]-states['B'][metric]; warm=states['C'][metric]-states['D'][metric]
                    interactions[metric]=uncertainty(float(cold.mean()+warm.mean()),float(cold.var(ddof=1)+warm.var(ddof=1))/16)
            cold=(states['A']['exact_density_GPa']-states['A']['quadratic_density_GPa'])-(states['B']['exact_density_GPa']-states['B']['quadratic_density_GPa'])
            warm=(states['C']['exact_density_GPa']-states['C']['quadratic_density_GPa'])-(states['D']['exact_density_GPa']-states['D']['quadratic_density_GPa'])
            interactions['exact_minus_quadratic_GPa']=uncertainty(float(cold.mean()+warm.mean()),float(cold.var(ddof=1)+warm.var(ddof=1))/16)
            results.append(dict(model=model,particles=n,states=intervals,temperature_doubling_residuals=residuals,
                interactions=interactions,maximum_site_displacement_A=max(r['maximum_primary_site_displacement_A'] for r in records
                    if r['case']['model']==model and r['case']['particles']==n)))
    return results


def analyze(data,analysis,out,workers):
    p=json.loads(PROTOCOL.read_text()); md=json.loads(study.PROTOCOL.read_text())
    if digest(study.PROTOCOL)!=p['main_md_protocol_sha256'] or digest(study.ANALYSIS)!=p['main_analysis_protocol_sha256']:
        raise ValueError('Registered primary protocols changed')
    if digest(ROOT/'benchmarks/copper_density_symmetry.py')!=p['approximation_helper_sha256']:
        raise ValueError('Registered approximation changed')
    for name in ('benchmarks/copper_density_response.py','benchmarks/copper_density_symmetry.py','benchmarks/protocols/copper-density-response-protocol.json'):
        if subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
            raise ValueError('Commit secondary analysis before inference: '+name)
    report=json.loads((analysis/'analysis.json').read_text())
    if len(report['cases'])!=576: raise ValueError('Complete primary analysis required')
    out.mkdir(parents=True,exist_ok=False)
    cases=[c for c in study.branches(md) if c['gamma']==0 and c['sampler']=='langevin']
    if len(cases)!=256: raise ValueError('Secondary cohort count differs')
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(analyze_case,str(data),str(analysis),str(out),c) for c in cases]
        for future in as_completed(futures): records.append(future.result())
    result=dict(schema='matterweave-copper-density-response-v1',settings=p,groups=summarize(records),
        cases={r['case']['name']:dict(path='cases/'+r['case']['name']+'.json.gz',sha256=digest(out/'cases'/(r['case']['name']+'.json.gz'))) for r in records},
        primary_analysis_sha256=digest(analysis/'analysis.json'),program_sha256=digest(__file__),
        scope=p['scope'])
    write_json(out/'analysis.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--analysis',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4); args=parser.parse_args()
    analyze(args.data.resolve(),args.analysis.resolve(),args.out.resolve(),args.workers)
