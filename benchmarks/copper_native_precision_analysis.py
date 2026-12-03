#!/usr/bin/env python3
"""Analyze all registered native/source companion cases without selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from benchmarks import copper_native_precision as cohort
from benchmarks.copper_ensemble_curvature import FrozenShear
from benchmarks.copper_mechanism import split_regular
from benchmarks.copper_precision_analysis import components
from benchmarks.copper_precision_statistics import decision, interval
from benchmarks.copper_sampling_analysis import curvature_window, read_rows
from benchmarks.research_followup import digest, write_json
from matterweave import Cell

ROOT=cohort.ROOT


def analyze_case(data,case,out):
    p=json.loads(cohort.PROTOCOL.read_text()); s=cohort.settings(p)
    folder=Path(data)/'raw'/case['engine']/case['name']; receipt=cohort.main.verify_case(folder)
    if receipt['case']!=case or receipt['parent_receipt_sha256']!=p['parent_receipt_sha256'][case['parent']]:
        raise ValueError('Case or reference-cell parent changed')
    rows=read_rows(folder/'energies.csv.gz'); count=round(p['duration_ps']/p['scalar_ps'])+1
    if len(rows['step'])!=count or any(not np.isfinite(v).all() for v in rows.values()):
        raise ValueError('Incomplete scalar observations')
    if not np.array_equal(rows['step'],np.arange(count)*round(p['scalar_ps']/p['dt_ps'])):
        raise ValueError('Scalar step grid differs')
    if not np.allclose(rows['elapsed_ps'],np.arange(count)*p['scalar_ps'],atol=1e-10,rtol=0.):
        raise ValueError('Scalar physical-time grid differs')
    if not np.allclose(rows['volume'],rows['volume'][0],atol=1e-9,rtol=1e-13):
        raise ValueError('Fixed cell changed')
    with np.load(folder/'configurations.npz',allow_pickle=False) as arrays:
        x=arrays['positions']; steps=arrays['steps']; times=arrays['elapsed_ps']; lengths=arrays['lengths']; types=arrays['types']
    frames=round(p['duration_ps']/p['configuration_ps'])+1
    if x.shape!=(frames,864,3) or not np.isfinite(x).all() or not np.all(types==1):
        raise ValueError('Incomplete copper coordinate series')
    if not np.array_equal(steps,np.arange(frames)*round(p['configuration_ps']/p['dt_ps'])) or not np.allclose(
            times,np.arange(frames)*p['configuration_ps'],atol=1e-10,rtol=0.):
        raise ValueError('Coordinate grids differ')
    cell=Cell(tuple(lengths)); model=cohort.main.potential(case,s)
    if not np.isclose(cell.volume,rows['volume'][0],rtol=1e-13): raise ValueError('Coordinate volume differs')
    observations=[]; errors=np.zeros(4)
    for positions,elapsed in zip(x,times,strict=True):
        frozen=FrozenShear(model,positions,cell); value=frozen.sweep([1e-4],[.003]); split=split_regular(frozen)
        index=round(elapsed/p['scalar_ps'])
        errors[0]=max(errors[0],abs(value['energy_eV']-rows['potential'][index]))
        errors[1]=max(errors[1],abs(value['derivative_eV']+rows['wxy'][index]))
        errors[2]=max(errors[2],abs(sum(split.values())-value['regular_eV']))
        for a in p['validation']['gauge_transfers']:
            for scale in p['validation']['gauge_density_scales']:
                changed=split_regular(frozen,a,scale)
                errors[3]=max(errors[3],*(abs(changed[k]-split[k]) for k in split))
        observations.append(dict(elapsed_ps=float(elapsed),**value,**split))
    if np.any(errors>np.asarray([1e-7,1e-7,1e-8,1e-8])): raise ValueError('Independent configuration check failed')
    windows={}; scalar={}
    for name,(start,end) in p['windows_ps'].items():
        windows[name]={str(c):curvature_window(rows,observations,start,end,c,s,600.) for c in p['virial_cadences_ps']}
        for cadence,value in windows[name].items():
            if value['configurations']!=round((end-start)/p['configuration_ps']) or value['virial_samples']!=round((end-start)/float(cadence)):
                raise ValueError('Registered window count differs')
        mask=(rows['elapsed_ps']>=start)&(rows['elapsed_ps']<end)
        kbt=600*s['units']['kb_eV_per_K']
        scalar[name]=dict(means={k:float(v[mask].mean()) for k,v in rows.items() if k not in ('step','elapsed_ps')},
            observations=int(mask.sum()),kinetic_variance_ratio=float(np.var(rows['kinetic'][mask],ddof=0))/(.5*(3*864-3)*kbt*kbt))
    record=dict(case=case,windows=windows,scalar=scalar,observations=observations,
        source_receipt_sha256=digest(folder/'complete.json'),protocol_sha256=digest(cohort.PROTOCOL),
        helper_sha256={name:digest(ROOT/name) for name in cohort.HELPERS},
        validation=dict(zip(('energy_eV','potential_virial_eV','component_closure_eV','gauge_eV'),errors.tolist())))
    target=Path(out)/'cases'/case['engine']/(case['name']+'.json.gz'); target.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(record,sort_keys=True,allow_nan=False)+'\n').encode('ascii')
    if target.exists() and gzip.decompress(target.read_bytes())!=payload: raise ValueError('Changed retained analysis')
    target.write_bytes(gzip.compress(payload,mtime=0)); print('Analyzed '+case['engine']+' '+case['name'],flush=True)
    return record


def summarize(records):
    groups={e:sorted([r for r in records if r['case']['engine']==e],key=lambda r:r['case']['replica']) for e in ('native','lammps')}
    for rows in groups.values():
        if [r['case']['replica'] for r in rows]!=list(range(16)): raise ValueError('Sixteen unique parents per engine required')
    summaries={}; diagnostics=[]
    for engine,rows in groups.items():
        values=np.asarray([components(r) for r in rows]).T
        summaries[engine]=dict(response=interval(values.sum(axis=0)),
            components={k:interval(v) for k,v in zip(('D','R','boundary','fluctuation'),values)},
            covariance_of_component_means=(np.cov(values,ddof=1)/16).tolist())
        diagnostics.append(dict(kind='late_minus_early',engine=engine,
            result=decision(interval([sum(components(r,'late'))-sum(components(r,'early')) for r in rows]))))
        for route in ('energy','virial'):
            diagnostics.append(dict(kind='curvature_route',engine=engine,route=route,result=decision(interval([
                r['windows']['primary']['0.05'][route]['total_GPa']-sum(components(r)) for r in rows]))))
        for cadence in (.2,1.,2.):
            diagnostics.append(dict(kind='cadence',engine=engine,cadence_ps=cadence,result=decision(interval([
                sum(components(r,cadence=str(cadence)))-sum(components(r)) for r in rows]))))
    delta=np.asarray([components(a) for a in groups['native']]).T-np.asarray([components(a) for a in groups['lammps']]).T
    covariance=np.cov(delta,ddof=1)/16
    total=interval(delta.sum(axis=0))
    if not np.isclose(covariance.sum(),total['standard_error']**2,atol=1e-11,rtol=1e-9): raise ValueError('Paired component covariance does not close')
    diagnostics.append(dict(kind='native_minus_source',result=decision(total)))
    return dict(engines=summaries,diagnostics=diagnostics,paired_components=dict(
        values={k:interval(v) for k,v in zip(('D','R','boundary','fluctuation'),delta)},
        covariance_of_component_changes=covariance.tolist()))


def analyze(data,out,workers,watch=False,resume=False):
    p=json.loads(cohort.PROTOCOL.read_text()); env=json.loads((data/'environment.json').read_text())
    if env['protocol']!=p: raise ValueError('Registered companion changed')
    for names in (env['helpers'],env['runtime']):
        for name,sha in names.items():
            if digest(ROOT/name)!=sha: raise ValueError('Frozen companion helper changed: '+name)
            if subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
                raise ValueError('Commit analysis before inference: '+name)
    if out.exists() and not resume: raise ValueError('Fresh output or explicit resume required')
    out.mkdir(parents=True,exist_ok=True); stamp=dict(environment_sha256=digest(data/'environment.json'),helpers=env['helpers'])
    if (out/'environment.json').exists():
        if json.loads((out/'environment.json').read_text())!=stamp: raise ValueError('Changed analysis environment')
    else: write_json(out/'environment.json',stamp)
    records=[]; pending=[]; futures={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for c in cohort.cases(p):
            target=out/'cases'/c['engine']/(c['name']+'.json.gz')
            if target.exists():
                record=json.loads(gzip.decompress(target.read_bytes()))
                if record['case']!=c or record['source_receipt_sha256']!=digest(data/'raw'/c['engine']/c['name']/'complete.json') or record['helper_sha256']!=env['helpers']:
                    raise ValueError('Retained companion analysis changed')
                records.append(record)
            else: pending.append(c)
        while pending or futures:
            for c in list(pending):
                if (data/'raw'/c['engine']/c['name']/'complete.json').exists():
                    futures[pool.submit(analyze_case,str(data),c,str(out))]=c; pending.remove(c)
                elif not watch: raise ValueError('Incomplete companion; use --watch')
            for future in [f for f in futures if f.done()]:
                records.append(future.result()); del futures[future]
            if list(data.glob('*-failure.json')): raise ValueError('Companion collection failure retained')
            if pending or futures: time.sleep(5)
    report=dict(schema='matterweave-copper-native-precision-v1',settings=p,cases={
        r['case']['engine']+'/'+r['case']['name']:dict(path='cases/'+r['case']['engine']+'/'+r['case']['name']+'.json.gz',
            sha256=digest(out/'cases'/r['case']['engine']/(r['case']['name']+'.json.gz')),validation=r['validation']) for r in records},
        registered_environment_sha256=digest(data/'environment.json'),**summarize(records))
    write_json(out/'analysis.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--watch',action='store_true'); parser.add_argument('--resume',action='store_true')
    a=parser.parse_args(); analyze(a.data.resolve(),a.out.resolve(),a.workers,a.watch,a.resume)
