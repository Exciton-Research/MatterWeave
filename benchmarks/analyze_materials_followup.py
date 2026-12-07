#!/usr/bin/env python3
"""Recompute fixed precision, bath and salt-resolution follow-up observations."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from benchmarks.analyze_materials_campaign import decision
from benchmarks.materials_followup import PRECISION,SALT
from benchmarks.system_studies import ROOT,digest,write_json

REFERENCES=ROOT/'benchmarks/materials-campaign-references.json'
T95={4:3.182446305284263,16:2.131449545559323}


def interval(values):
    x=np.asarray(values,dtype=float);n=len(x)
    if n not in T95 or not np.isfinite(x).all():
        raise ValueError('Require the complete fixed four- or sixteen-group cohort')
    mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(n));half=T95[n]*se
    return dict(mean=mean,standard_error=se,low=mean-half,high=mean+half,groups=n)


def independent(a,b):
    # Validate both complete groups before combining their variances.
    interval(a);interval(b)
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    mean=float(b.mean()-a.mean());se=float(np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)))
    half=max(T95[len(a)],T95[len(b)])*se
    return dict(mean=mean,standard_error=se,low=mean-half,high=mean+half,groups=[len(a),len(b)])


def size_contrast(a,b):
    registered=independent(a,b);paired=interval(np.asarray(b)-np.asarray(a))
    return dict(mean=registered['mean'],low=min(registered['low'],paired['low']),
        high=max(registered['high'],paired['high']),registered_interval=registered,
        paired_sensitivity_interval=paired,interval='envelope_of_independent_and_paired')


def read_parent(folder,protocol_sha,source=False):
    note=json.loads((folder/'summary.json').read_text())
    if note['protocol_sha256']!=protocol_sha:raise ValueError('Follow-up parent protocol differs')
    if note.get('pilot',False):raise ValueError('Pilots are excluded from scientific results')
    for name,sha in note['artifacts'].items():
        p=folder/name
        if p.exists() and digest(p)!=sha:raise ValueError('Recorded observations changed: '+str(p))
    required=['scalars.csv','rdf.csv']+(['preparation.csv','structure.csv'] if source else [])
    for name in required:
        if not (folder/name).is_file():raise ValueError('Missing observations: '+str(folder/name))
    rows=np.genfromtxt(folder/'scalars.csv',delimiter=',',names=True)
    if source:
        p=json.loads(SALT.read_text());d=p['design']
        warm,end,sample,dt=d['source_warm_ps'],d['source_end_ps'],d['source_sample_ps'],p['salt']['dt']
        if (note['warm'],note['end'])!=(warm,end):raise ValueError('Source primary window changed')
    else:
        p=json.loads((SALT if note['family']=='salt' else PRECISION).read_text())[note['family']]
        warm,end,sample,dt=p['warm'],p['end'],p['sample'],p['dt']
        if 'hot_time' in p and not (folder/'preparation.csv').is_file():raise ValueError('Missing hot-stage trace')
    if note['dt']!=dt:raise ValueError('Production timestep changed')
    if len(rows)!=round(end/sample)+1:raise ValueError('Incomplete fixed scalar cadence')
    if not all(np.isfinite(rows[k]).all() for k in rows.dtype.names):
        raise ValueError('Non-finite retained trajectory')
    stride=round(sample/dt)
    np.testing.assert_allclose(np.diff(rows['step']),stride,rtol=0,atol=0)
    np.testing.assert_allclose(rows['time'],rows['step']*note['dt'],rtol=1e-13,atol=1e-12)
    np.testing.assert_allclose([rows['time'][0],rows['time'][-1]],[0,end],rtol=0,atol=1e-12)
    primary=(rows['time']>=warm-1e-12)&(rows['time']<end-1e-12)
    late=rows['time']>=(warm+end)/2-1e-12
    if int(primary.sum())!=note['sample_rows']:raise ValueError('Sampling count changed')
    for key in note['means']:
        actual=float(rows[key][primary].mean())
        shift=float(rows[key][primary&late].mean()-rows[key][primary&~late].mean())
        np.testing.assert_allclose([actual,shift],[note['means'][key],note['late_minus_early'][key]],rtol=2e-12,atol=1e-12)
    if source:
        structural=np.genfromtxt(folder/'structure.csv',delimiter=',',names=True)
        if len(structural)!=note['structure']['samples'] or len(structural)!=30:
            raise ValueError('Incomplete primary source structure frames')
        np.testing.assert_allclose(structural['time'],np.arange(warm,end),rtol=0,atol=1e-12)
        for key in ('crystal_order','unlike_coordination'):
            np.testing.assert_allclose(structural[key].mean(),note['structure'][key],rtol=2e-12,atol=1e-12)
        if note['hot_order']>=.1:raise ValueError('Salt source preparation did not melt')
    return note


def state(notes,**scope):
    keys=tuple(notes[0]['means'])
    return dict(**scope,groups=len(notes),particles=notes[0]['particles'],
        observations={k:interval([n['means'][k] for n in notes]) for k in keys},
        late_minus_early={k:interval([n['late_minus_early'][k] for n in notes]) for k in keys if k!='msd'})


def reference_density(observed,target,refs):
    r=refs['salt_experiment'];value=r['density_intercept_g_cm3']+r['density_slope_g_cm3_K']*target
    return dict(reference_g_cm3=value,reference_accuracy_context_fraction=r['context_accuracy_relative'],
        difference={k:observed[k]-value for k in ('mean','low','high')},
        relative_difference_percent={k:100*(observed[k]/value-1) for k in ('mean','low','high')},
        scope='Simulation seed interval. Historical calibration accuracy and model/sampling error remain separate.')


def analyze_native(data,out):
    env=json.loads((data/'environment.json').read_text());p=json.loads(PRECISION.read_text());s=json.loads(SALT.read_text())
    refs=json.loads(REFERENCES.read_text());parents={}
    for job in env['jobs']:
        name=f'{job["family"]}-s{job["side"]}-T{job["target"]:g}-r{job["seed"]}-{job["variant"]}'
        note=read_parent(data/name,digest(SALT if job['kind']=='salt' else PRECISION))
        if note['driver_sha256']!=env['programs']['benchmarks/materials_followup.py']:
            raise ValueError('Native follow-up driver differs')
        parents[(job['family'],job['side'],job['target'],job['seed'])]=note
    if len(parents)!=96:raise ValueError('Incomplete fixed native follow-up')
    reports={}
    for family in ('argon','polymer','silicon','salt'):
        q=s if family=='salt' else p;f=q[family]
        seeds=q['seeds'] if family=='salt' else q['seeds'][:q['design'][family]['seed_count']]
        report=dict(family=family,states=[],temperature_response=[],decisions=[],
            trajectories=len(f['sides'])*len(f['temperatures'])*len(seeds),
            protocol_sha256=digest(SALT if family=='salt' else PRECISION),analysis_program_sha256=digest(__file__),
            reference_sha256=digest(REFERENCES))
        for side,target in product(f['sides'],f['temperatures']):
            group=[parents[(family,side,target,seed)] for seed in seeds]
            item=state(group,side=side,target=target)
            if family=='salt':item['reference']=reference_density(item['observations']['density_g_cm3'],target,refs)
            if family=='silicon' and target==refs['silicon_experiment']['temperature_K']:
                value=refs['silicon_experiment']['lattice_A']
                item['reference_relative_difference_percent']={k:100*(item['observations']['lattice_A'][k]/value-1) for k in ('mean','low','high')}
            report['states'].append(item)
            if family=='polymer' and side==8:
                value=item['late_minus_early']['rg2']
                report['decisions'].append(dict(comparison='window',target=target,observable='rg2',primary=True,
                    contrast=value,**decision(value,p['analysis']['polymer_window_margin_sigma2'])))
            if family=='silicon':
                value={k:item['observations']['temperature'][k]-target for k in ('mean','low','high')}
                report['decisions'].append(dict(comparison='temperature',side=side,target=target,primary=False,contrast=value,
                    **decision(value,target*p['analysis']['silicon_temperature_margin_fraction'])))
                value={k:item['observations']['pressure'][k]*1.6021765e6-f['pressure_bar'] for k in ('mean','low','high')}
                report['decisions'].append(dict(comparison='pressure-bar',side=side,target=target,primary=False,contrast=value,
                    **decision(value,p['analysis']['silicon_pressure_margin_bar'])))
            if family=='salt':
                value=item['late_minus_early']['density_g_cm3']
                report['decisions'].append(dict(comparison='density-window',side=side,target=target,primary=False,contrast=value,
                    **decision(value,s['analysis']['density_window_margin_g_cm3'])))
        if len(f['temperatures'])==2:
            low,high=f['temperatures']
            for side in f['sides']:
                keys=next(v for k,v in parents.items() if k[0]==family)['means']
                report['temperature_response'].append(dict(side=side,high_minus_low={key:interval([
                    parents[(family,side,high,seed)]['means'][key]-parents[(family,side,low,seed)]['means'][key]
                    for seed in seeds]) for key in keys}))
                if family in ('silicon','salt'):
                    report['temperature_response'][-1]['secant_volume_expansion_per_K']=interval([
                        (parents[(family,side,high,seed)]['means']['volume']/
                         parents[(family,side,low,seed)]['means']['volume']-1)/(high-low) for seed in seeds])
        if family=='salt':
            report['parent_to_continuation']=[]
            report['parent_to_continuation_scope']='Paired descriptive age-and-mesh change. Not an isolated grid effect; no new independent parents.'
            for side,target in product(f['sides'],f['temperatures']):
                prior=[json.loads((ROOT/'benchmarks/results/materials-campaign'/
                    f'salt-s{side}-T{target:g}-r{seed}-base/summary.json').read_text()) for seed in seeds]
                keys=prior[0]['means']
                report['parent_to_continuation'].append(dict(side=side,target=target,
                    high_minus_low={key:interval([parents[(family,side,target,seed)]['means'][key]-old['means'][key]
                        for seed,old in zip(seeds,prior)]) for key in keys}))
        if family=='polymer':
            small=[parents[(family,4,.8,seed)]['means']['rg2'] for seed in seeds]
            large=[parents[(family,8,.8,seed)]['means']['rg2'] for seed in seeds]
            value=size_contrast(small,large)
            report['decisions'].append(dict(comparison='size',target=.8,observable='rg2',primary=True,contrast=value,
                **decision(value,p['analysis']['polymer_size_margin_sigma2'])))
        if family=='argon':
            for target in f['temperatures']:
                ref=next(r for r in refs['lj_reference']['points'] if abs(r['temperature_reduced']-target/119.8)<1e-10)
                for key,reference_key,se_key,rounding,margin in (
                    ('pressure_reduced','pressure_reduced','pressure_se',.00005 if target==89.85 else .0005,.08),
                    ('energy_reduced','energy_reduced','energy_se',.0005,.03)):
                    observed=interval([parents[(family,3,target,seed)]['means'][key] for seed in seeds])
                    mean=observed['mean']-ref[reference_key]
                    error=float(np.sqrt(observed['standard_error']**2+ref[se_key]**2))
                    value=dict(mean=mean,low=mean-T95[len(seeds)]*error-rounding,
                        high=mean+T95[len(seeds)]*error+rounding,reference_standard_error=ref[se_key],rounding_half_step=rounding)
                    report['decisions'].append(dict(comparison='NIST-reference',target=target,observable=key,
                        primary=key=='pressure_reduced',contrast=value,**decision(value,margin)))
        write_json(out/(family+'.json'),report);reports[family]=report
    return reports


def analyze_source(data,out,native):
    env=json.loads((data/'environment.json').read_text());p=json.loads(SALT.read_text());d=p['design']
    refs=json.loads(REFERENCES.read_text());parents={}
    if env['pilot']:raise ValueError('Source pilot is not scientific evidence')
    for job in env['jobs']:
        name=f'salt-source-s{job["side"]}-T{job["target"]:g}-r{job["seed"]}-{job["grid"]}'
        note=read_parent(data/name,digest(SALT),source=True)
        if note['program_sha256']!=env['program_sha256']:raise ValueError('Source producer differs')
        parents[(job['side'],job['target'],job['seed'],job['grid'])]=note
    if len(parents)!=32:raise ValueError('Incomplete fixed source follow-up')
    report=dict(states=[],mesh_response=[],native_minus_source=[],decisions=[],trajectories=32,
        temperature_response=[],protocol_sha256=digest(SALT),analysis_program_sha256=digest(__file__),
        reference_sha256=digest(REFERENCES))
    for side,target,grid in product(p['salt']['sides'],p['salt']['temperatures'],d['source_grids']):
        group=[parents[(side,target,seed,grid)] for seed in d['source_seeds']]
        item=state(group,side=side,target=target,grid=grid)
        item['structure']={key:interval([n['structure'][key] for n in group]) for key in ('crystal_order','unlike_coordination')}
        item['reference']=reference_density(item['observations']['density_g_cm3'],target,refs)
        report['states'].append(item)
    for side,target in product(p['salt']['sides'],p['salt']['temperatures']):
        a=[parents[(side,target,seed,'original')]['means']['density_g_cm3'] for seed in d['source_seeds']]
        b=[parents[(side,target,seed,'doubled')]['means']['density_g_cm3'] for seed in d['source_seeds']]
        value=interval(np.asarray(b)-np.asarray(a))
        report['mesh_response'].append(dict(side=side,target=target,contrast=value))
        report['decisions'].append(dict(comparison='source-density-grid',side=side,target=target,primary=False,
            contrast=value,**decision(value,p['analysis']['density_grid_margin_g_cm3'])))
        # Source seeds are fresh and do not align with the native parent seeds.
        native_values=[n['means']['density_g_cm3'] for n in native if n['side']==side and n['target']==target]
        report['native_minus_source'].append(dict(side=side,target=target,contrast=independent(b,native_values),
            scope='Independent native/source seed groups and different finite windows; not a paired trajectory or pure engine-effect estimate.'))
    low,high=p['salt']['temperatures']
    for side,grid in product(p['salt']['sides'],d['source_grids']):
        keys=next(iter(parents.values()))['means']
        report['temperature_response'].append(dict(side=side,grid=grid,high_minus_low={key:interval([
            parents[(side,high,seed,grid)]['means'][key]-parents[(side,low,seed,grid)]['means'][key]
            for seed in d['source_seeds']]) for key in keys}))
    write_json(out/'salt-source.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,required=True);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    reports=analyze_native(args.native,args.out)
    native=[json.loads(p.read_text()) for p in args.native.glob('salt-s*/summary.json')]
    source=analyze_source(args.source,args.out,native)
    decisions=[dict(family=f,**item) for f,r in reports.items() for item in r['decisions']]
    decisions += [dict(family='salt-source',**item) for item in source['decisions']]
    write_json(args.out/'decisions.json',dict(all=decisions,primary=[r for r in decisions if r['primary']],
        scope='Pointwise fixed-margin checks, no familywise error correction. Original cohorts remain separate.'))
    print('Recomputed 96 native and 32 source trajectories; all original margins retained.')


if __name__=='__main__':main()
