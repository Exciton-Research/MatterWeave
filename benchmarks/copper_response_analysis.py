#!/usr/bin/env python3
"""Analyze every predeclared targeted Cu run and independent shear estimate."""

import argparse
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks import copper_response as experiment
from benchmarks.copper_confirmation_analysis import describe, interval, verify_case
from benchmarks.copper_path_analysis import elastic
from benchmarks.copper_stress_conventions import shear_responses
from benchmarks.copper_temperature_analysis import measurements, interval_rows
from benchmarks.native_physics import write_data
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, State


def configurational_modulus(curvatures, virials, volume, kbt, conversion=160.2176634):
    """Population variance of U'=-Wxy; same-volume simple-shear curvature."""
    curvatures,virials=np.asarray(curvatures,dtype=float),np.asarray(virials,dtype=float)
    if curvatures.ndim!=1 or virials.shape!=curvatures.shape or len(virials)<2 or not all(
            np.isfinite(x).all() for x in (curvatures,virials)) or not all(
            np.isfinite(x) and x>0 for x in (volume,kbt,conversion)):
        raise ValueError('finite equal-length observations and positive volume/temperature required')
    born=float(curvatures.mean())/volume*conversion
    fluctuation=-float(np.var(virials,ddof=0))/(volume*kbt)*conversion
    return dict(born=born,fluctuation=fluctuation,total=born+fluctuation,observations=len(virials))


def analyze(data, write=True):
    environment=json.loads((data/'environment.json').read_text());p=environment['settings']
    if p!=json.loads(experiment.PROTOCOL.read_text()):raise ValueError('protocol differs')
    plan=experiment.cases(p);collection=json.loads((data/'collection.json').read_text())
    if collection['planned']!=len(plan) or collection['failed'] or sorted(c['name'] for c in collection['cases'])!=sorted(c['name'] for c in plan):
        raise ValueError('incomplete cohort')
    details={};summary=[];receipts={}
    for case in plan:
        folder=data/'raw'/case['name'];receipt=verify_case(folder)
        if any(receipt.get(k)!=v for k,v in case.items()):raise ValueError('case identity differs')
        s=experiment.settings(case,p);metrics={}
        for engine,relative in (('native','energies.csv.gz'),('lammps','lammps/energies.csv.gz')):
            rows=measurements(folder/relative);metrics[engine]=describe(rows,case,s,'nvt')
            for label,start,end in (('previous',32.,96.) if case['model']=='u3' else ('previous',16.,48.),):
                selected=interval_rows(rows,s['dt_ps'],start,end)
                metrics[engine][label]={k:float(np.mean([r[k] for r in selected])) for k in rows[0] if k!='step'}
        detail=dict(case=case,metrics=metrics)
        if case['phase']=='fluctuation':
            with gzip.open(folder/'born.csv.gz','rt') as stream:born=list(csv.DictReader(stream))
            if len(born)!=round(p['duration_ps']/p['born_observation_ps'])+1 or any(
                    int(r['step'])!=i*round(p['born_observation_ps']/s['dt_ps']) for i,r in enumerate(born)):
                raise ValueError('Born observation cadence differs')
            windows={}
            for name,start,end in (('full',64.,160.),('early',64.,112.),('late',112.,160.)):
                selected=[r for r in born if start<=int(r['step'])*s['dt_ps']<end]
                volumes=[float(r['volume']) for r in selected]
                if len(set(volumes))!=1:raise ValueError('fluctuation estimator requires fixed volume')
                windows[name]=configurational_modulus([float(r['curvature_eV']) for r in selected],
                    [float(r['virial_xy_eV']) for r in selected],volumes[0],case['target']*s['units']['kb_eV_per_K'])
                pressure = metrics['native']['means']['pyy'] if name=='full' else metrics['native']['halves'][0 if name=='early' else 1]['pyy']
                windows[name]['green_total']=windows[name]['total']+pressure
            detail['fluctuation']=windows
        details[case['name']]=detail;receipts[case['name']]=digest(folder/'complete.json')
        summary.append(dict(case,status='completed',family='copper-response',dt=s['dt_ps'],
            result_directory='raw/'+case['name'],condition_id='|'.join(map(str,(case['model'],case['particles'],case['target'],case['phase'],case['variant'],case['amount']))),
            primary_metric=dict(label='Pressure',value=metrics['native']['means']['pressure'],unit='GPa'),
            analysis_window=dict(discard_step=round(64/s['dt_ps']),end_step=round(160/s['dt_ps']),block_steps=round(4/s['dt_ps']))))
    responses=[]
    for condition in p['conditions']:
        selected=[d for d in details.values() if d['case']['name'].startswith('cu-response-'+condition['name']+'-')]
        record=dict(condition=condition,engines={},fluctuation={})
        replicas={engine:{} for engine in ('native','lammps')}
        for engine in replicas:
            for profile in ('long','fine'):
                values=[]
                for r in range(8):
                    a,b=sorted([d for d in selected if d['case']['phase']=='strain' and d['case']['variant']==profile and d['case']['replica']==r],key=lambda d:-d['case']['amount'])
                    pair={}
                    for window in ('means','previous',0,1):
                        def m(d):return d['metrics'][engine]['halves'][window] if isinstance(window,int) else d['metrics'][engine][window]
                        pair[str(window)]=elastic(condition['mode'],m(a),m(b),p['strain'])
                        if condition['mode']=='simple_xy_shear':pair[str(window)]['G_S']=shear_responses(m(a),m(b),p['strain'])['second_piola']
                    values.append(pair)
                replicas[engine][profile]=values
            record['engines'][engine]={}
            for key in replicas[engine]['long'][0]['means']:
                record['engines'][engine][key]=dict(profiles={profile:dict(
                    estimate=interval(v['means'][key] for v in values),
                    half_difference=interval(v['1'][key]-v['0'][key] for v in values),
                    window_shift=interval(v['means'][key]-v['previous'][key] for v in values))
                    for profile,values in replicas[engine].items()},
                    fine_minus_long=interval(a['means'][key]-b['means'][key] for a,b in zip(replicas[engine]['fine'],replicas[engine]['long'])))
        record['engine_differences']={profile:{key:interval(a['means'][key]-b['means'][key] for a,b in
            zip(replicas['native'][profile],replicas['lammps'][profile])) for key in replicas['native'][profile][0]['means']}
            for profile in ('long','fine')}
        unstrained=sorted([d for d in selected if d['case']['phase']=='fluctuation'],key=lambda d:d['case']['replica'])
        record['fluctuation']={key:interval(d['fluctuation']['full'][key] for d in unstrained) for key in ('born','fluctuation','total','green_total')}
        record['fluctuation']['half_difference']=interval(d['fluctuation']['late']['total']-d['fluctuation']['early']['total'] for d in unstrained)
        if condition['mode']=='simple_xy_shear':
            record['fluctuation']['minus_strain']={profile:interval(d['fluctuation']['full']['total']-v['means']['C44']
                for d,v in zip(unstrained,replicas['native'][profile])) for profile in ('long','fine')}
        record['replicas']=replicas;responses.append(record)
    report=dict(schema='matterweave-copper-response-v1',conditions=responses,details=details,receipt_sha256=receipts,
        environment_sha256=digest(data/'environment.json'),program_sha256=digest(__file__),
        note='All 120 matched run pairs; original eight parents per condition. Conditional replay is not independent replication. Pointwise t7 intervals have uncalibrated coverage. Infinitesimal configurational simple-shear curvature and finite-strain secants are distinct estimators.')
    if write:
        write_json(data/'analysis.json',report);write_json(data/'summary.json',dict(count=len(summary),cases=summary,failed=0,
            protocol_sha256=digest(experiment.PROTOCOL),limitations=report['note']))
    return report


def source_oracle(folder, lmp):
    """Independent LAMMPS frozen-configuration energy curvature and h sweep."""
    p=json.loads(experiment.PROTOCOL.read_text());results=[]
    for case in experiment.cases(p):
        if case['phase']!='fluctuation':continue
        raw=folder/'raw'/case['name'];saved=np.load(raw/'curvature-configurations.npz')
        spec=p['models'][case['model']];potential=experiment.ROOT.parent/'potentials'/spec['file']
        model=experiment.prior.load_model(potential,spec)
        for index,(positions,step) in enumerate(zip(saved['positions'],saved['steps'])):
            cell=Cell(tuple(saved['lengths']));native={}
            for h in (1e-3,3e-4,1e-4,3e-5,1e-5):
                native[str(h)]=experiment.shear_curvature(model,(1,)*case['particles'],h)(positions,cell)
            dest=folder/'oracle'/case['name']/str(int(step));dest.mkdir(parents=True,exist_ok=False)
            commands=[]
            for gamma in (-p['born_increment'],0.,p['born_increment']):
                f=np.eye(3);f[0,1]=gamma
                state=State(tuple(range(case['particles'])),(63.55,)*case['particles'],positions@f.T,
                    np.zeros_like(positions),Cell(cell.lengths,(gamma*cell.lengths[1],0.,0.)),types=(1,)*case['particles'])
                name=f'state-{gamma:+g}.data';write_data(dest/name,state,{})
                commands+=['clear','units metal','atom_style full','boundary p p p',f'read_data {name}',
                    *experiment.prior.pair_commands(potential,spec),'neighbor .3 bin','compute pv all pressure NULL virial',
                    'thermo_style custom step pe c_pv[4] c_pv[2]','thermo_modify norm no format float %.17g','run 0']
            (dest/'in.run').write_text('\n'.join(commands)+'\n',encoding='ascii')
            run=subprocess.run([str(lmp),'-in','in.run','-log','none'],cwd=dest,capture_output=True,text=True,timeout=180)
            (dest/'screen.txt').write_text(run.stdout+run.stderr,encoding='ascii')
            if run.returncode:raise ValueError('source oracle failed: '+run.stdout[-1000:])
            rows=[];reading=False
            for line in run.stdout.splitlines():
                fields=line.split()
                if fields[:2]==['Step','PotEng']:reading=True
                elif fields[:2]==['Loop','time']:reading=False
                elif reading and len(fields)==4 and fields[0]=='0':rows.append(list(map(float,fields)))
            if len(rows)!=3:raise ValueError('source oracle observations incomplete')
            source_curvature=(rows[2][1]-2*rows[1][1]+rows[0][1])/p['born_increment']**2
            value=native[str(p['born_increment'])]
            delta=(value['curvature']-source_curvature)/cell.volume*p['settings']['units']['GPa_per_eV_per_A3']
            result=dict(case=case['name'],step=int(step),native=native,source_curvature_eV=source_curvature,
                difference_GPa=delta,source_energies_eV=[row[1] for row in rows],
                passed=bool(abs(delta)<.02 and abs(value['energy']-rows[1][1])<1e-7))
            results.append(result)
    report=dict(passed=all(r['passed'] for r in results),configurations=len(results),results=results,
                program_sha256=digest(__file__),lammps_sha256=digest(lmp),tolerance_GPa=.02,
                note='Static same-configuration oracle and numerical-increment sensitivity, not a second fluctuation estimator.')
    write_json(folder/'oracle.json',report)
    if not report['passed']:raise ValueError('source curvature gate failed; retain all outcomes')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--oracle',type=Path,help='also run the frozen-configuration oracle with this LAMMPS binary')
    args=parser.parse_args();r=analyze(args.data.resolve())
    if args.oracle:source_oracle(args.data.resolve(),args.oracle.resolve())
    print('Analyzed',len(r['details']),'matched run pairs')
