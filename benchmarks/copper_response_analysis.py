#!/usr/bin/env python3
"""Analyze every predeclared targeted Cu run and independent shear estimate."""

import argparse
import csv
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_response as experiment
from benchmarks.copper_confirmation_analysis import describe, interval, independent_difference, verify_case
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
    centering=float(virials.mean())**2/(volume*kbt)*conversion
    return dict(born=born,fluctuation=fluctuation,total=born+fluctuation,centering_term=centering,
                mean_virial_eV=float(virials.mean()),observations=len(virials))


def analyze(data, write=True):
    environment=json.loads((data/'environment.json').read_text());p=environment['settings']
    if p!=json.loads(experiment.PROTOCOL.read_text()):raise ValueError('protocol differs')
    plan=experiment.cases(p);collection=json.loads((data/'collection.json').read_text())
    if collection['planned']!=len(plan) or collection['failed'] or any(c['status']!='completed' for c in collection['cases']) or sorted(c['name'] for c in collection['cases'])!=sorted(c['name'] for c in plan):
        raise ValueError('incomplete cohort')
    for name,expected in p['previous_archives'].items():
        if digest(experiment.ROOT/name)!=expected:raise ValueError('previous scientific analysis changed: '+name)
    details={};summary=[];receipts={}
    for case in plan:
        folder=data/'raw'/case['name'];receipt=verify_case(folder)
        if receipt['status']!='completed' or any(receipt.get(k)!=v for k,v in case.items()):raise ValueError('case identity differs')
        s=experiment.settings(case,p);metrics={};initial={}
        for engine,relative in (('native','energies.csv.gz'),('lammps','lammps/energies.csv.gz')):
            rows=measurements(folder/relative);initial[engine]=rows[0];metrics[engine]=describe(rows,case,s,'nvt')
            for label,start,end in (('previous',32.,96.) if case['model']=='u3' else ('previous',16.,48.),):
                selected=interval_rows(rows,s['dt_ps'],start,end)
                metrics[engine][label]={k:float(np.mean([r[k] for r in selected])) for k in rows[0] if k!='step'}
        initial_difference={key:initial['native'][key]-initial['lammps'][key] for key in
            ('potential','kinetic','total','pressure','pxx','pyy','pzz','pxy','pxz','pyz')}
        if max(map(abs,initial_difference.values()))>1e-8:raise ValueError('initial same-state source gate failed: '+case['name'])
        detail=dict(case=case,metrics=metrics,initial_state_difference=initial_difference)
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
        record['thermal']={}
        for engine in ('native','lammps'):
            record['thermal'][engine]={}
            for profile in ('long','fine','unstrained'):
                rows=unstrained if profile=='unstrained' else [d for d in selected if d['case']['phase']=='strain' and d['case']['variant']==profile]
                def parent_values(getter):
                    return [float(np.mean([getter(d['metrics'][engine]) for d in rows if d['case']['replica']==r])) for r in range(8)]
                record['thermal'][engine][profile]=dict(
                    internal_temperature=interval(parent_values(lambda m:m['means']['internal_temperature'])),
                    pressure=interval(parent_values(lambda m:m['means']['pressure'])),
                    kinetic_variance_ratio=interval(parent_values(lambda m:m['kinetic_variance_ratio'])),
                    maximum_com_kinetic_fraction=max(d['metrics'][engine]['maximum_com_kinetic_fraction'] for d in rows),
                    maximum_absolute_momentum=max(d['metrics'][engine]['maximum_absolute_momentum'] for d in rows))
        record['fluctuation']={key:interval(d['fluctuation']['full'][key] for d in unstrained) for key in ('born','fluctuation','total','green_total','centering_term')}
        record['fluctuation']['half_difference']=interval(d['fluctuation']['late']['total']-d['fluctuation']['early']['total'] for d in unstrained)
        if condition['mode']=='simple_xy_shear':
            record['fluctuation']['minus_strain']={profile:interval(d['fluctuation']['full']['total']-v['means']['C44']
                for d,v in zip(unstrained,replicas['native'][profile])) for profile in ('long','fine')}
        else:
            previous=json.loads((experiment.ROOT/'benchmarks/results/copper-path/analysis.json').read_text())
            rows=sorted([r for r in previous['replica_stiffness'] if r['campaign']=='convergence' and
                r['variant']=='long2' and r['particles']==108 and r['target']==300 and r['mode']=='simple_xy_shear'],
                key=lambda r:r['replica'])
            if len(rows)!=8:raise ValueError('all eight earlier cold shear controls required')
            record['fluctuation']['previous_strain_reference']=dict(archive='copper-path',variant='long2',window_ps=[32,96],
                estimate=interval(r['engines']['native']['full']['C44'] for r in rows),
                difference=interval(d['fluctuation']['full']['total']-r['engines']['native']['full']['C44'] for d,r in zip(unstrained,rows)),
                note='Secondary same-state/parent C44 comparison against the earlier window, not a new matched-window cold shear run.')
        record['replicas']=replicas;responses.append(record)
    endpoint_values={}
    for temperature in (300,600):
        selected=sorted([d for d in details.values() if d['case']['phase']=='fluctuation' and
            d['case']['model']=='u3' and d['case']['target']==temperature],key=lambda d:d['case']['replica'])
        endpoint_values[temperature]={key:[d['fluctuation']['full'][key] for d in selected]
            for key in ('born','fluctuation','total','green_total')}
    endpoint={key:independent_difference(endpoint_values[300][key],endpoint_values[600][key])
        for key in endpoint_values[300]}
    component_covariance=sum(np.cov([endpoint_values[t][key] for key in ('born','fluctuation')],ddof=1)/8 for t in (300,600))
    total_variance=endpoint['total']['standard_error']**2
    closure=float(np.ones(2)@component_covariance@np.ones(2))
    if not np.isclose(closure,total_variance,rtol=1e-10,atol=1e-12):raise ValueError('endpoint component covariance does not close')
    endpoint_report=dict(changes=endpoint,component_covariance_of_mean_changes=component_covariance.tolist(),
        variance_closure=dict(component_sum=closure,total=total_variance),
        note='Secondary universal-3 N108 warm-minus-cold endpoint contrast; both temperature and reference volume change. Independent eight-parent temperature groups. Not a volume-versus-heating partition.')
    prefixes=verify_prefixes(data,plan)
    case_index={}
    for name,detail in details.items():
        payload=(json.dumps(detail,indent=2,allow_nan=False)+'\n').encode('ascii')
        relative='case-analysis/'+name+'.json.gz'
        case_index[name]=dict(path=relative,decompressed_sha256=hashlib.sha256(payload).hexdigest())
        if write:
            dest=data/relative;dest.parent.mkdir(exist_ok=True);dest.write_bytes(gzip.compress(payload,mtime=0))
    report=dict(schema='matterweave-copper-response-v1',conditions=responses,cases=case_index,receipt_sha256=receipts,prefixes=prefixes,
        prefix_accounting=dict(replayed_strain_pairs=len(prefixes),
            duration_ns_per_engine=sum(row['engines']['native']['duration_ps'] for row in prefixes.values())/1000,
            note='Only matching strain profiles and bath seeds are replays. The eight Mishin unstrained controls share old parent states but use the strain bath seed, which differs from the earlier prestress seed. No new independent parents.'),
        universal3_endpoint=endpoint_report,
        maximum_initial_state_difference=max(abs(x) for d in details.values() for x in d['initial_state_difference'].values()),
        environment_sha256=digest(data/'environment.json'),program_sha256=digest(__file__),
        note='All 120 matched run pairs; original eight parents per condition. Conditional replay is not independent replication. Pointwise t7 intervals have uncalibrated coverage. Infinitesimal configurational simple-shear curvature and finite-strain secants are distinct estimators.')
    if write:
        write_json(data/'analysis.json',report);write_json(data/'summary.json',dict(count=len(summary),cases=summary,failed=0,
            protocol_sha256=digest(experiment.PROTOCOL),limitations=report['note']))
    return report


def historical_prefix(c, old):
    """A common parent does not imply a replay of a different bath stream."""
    if c['phase']!='strain':return None
    if c['model']=='u3':
        candidates=[v for v in old if v['campaign']=='convergence' and v.get('variant')==('long2' if c['variant']=='long' else 'fine1') and
            v['ensemble']=='NVT' and v['particles']==108 and v['target']==c['target'] and v['replica']==c['replica'] and
            v['mode']==c['mode'] and v['amount']==c['amount'] and v['bath_seed']==c['bath_seed']]
    elif c['model']=='mishin' and c['variant']=='long':
        candidates=[v for v in old if v['campaign']=='mishin' and v['ensemble']=='NVT' and
            v['target']==v['reference_temperature']==600 and v['replica']==c['replica'] and
            v['mode']==c['mode'] and v['amount']==c['amount'] and v['bath_seed']==c['bath_seed']]
    else:return None
    if len(candidates)!=1:raise ValueError('ambiguous historical prefix or different bath stream')
    return candidates[0]


def verify_prefixes(data, plan):
    old=experiment.prior.cases(json.loads(experiment.prior.PROTOCOL.read_text()))
    prefixes={};archive=experiment.ROOT/'benchmarks/results/copper-path'
    for c in plan:
        original=historical_prefix(c,old)
        if original is None:continue
        previous=archive/'raw'/original['name'];verify_case(previous)
        entry=dict(previous_case=original['name'],previous_receipt_sha256=digest(previous/'complete.json'),engines={})
        for engine,relative in (('native','energies.csv.gz'),('lammps','lammps/energies.csv.gz')):
            a=measurements(previous/relative);b=measurements(data/'raw'/c['name']/relative)[:len(a)]
            if a!=b:raise ValueError('historical prefix differs: '+c['name']+' / '+engine)
            entry['engines'][engine]=dict(exact=True,observations=len(a),duration_ps=a[-1]['step']*experiment.settings(c,json.loads(experiment.PROTOCOL.read_text()))['dt_ps'])
        prefixes[c['name']]=entry
    if len(prefixes)!=80:raise ValueError('expected all 80 replayed matched strain prefixes')
    return prefixes


def source_oracle(folder, lmp):
    """Independent LAMMPS frozen-configuration energy curvature and h sweep."""
    p=json.loads(experiment.PROTOCOL.read_text());results=[]
    for case in experiment.cases(p):
        if case['phase']!='fluctuation':continue
        raw=folder/'raw'/case['name'];saved=np.load(raw/'curvature-configurations.npz')
        dt=experiment.settings(case,p)['dt_ps']
        expected=[0,round(p['discard_ps']/dt),round(p['duration_ps']/dt)]
        if saved['positions'].shape!=(3,case['particles'],3) or saved['steps'].tolist()!=expected:
            raise ValueError('oracle needs the initial, discard-boundary and terminal configurations')
        spec=p['models'][case['model']];potential=lammps_potentials()/spec['file']
        model=experiment.prior.load_model(potential,spec)
        for positions,step in zip(saved['positions'],saved['steps']):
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
    print('Analyzed',len(r['cases']),'matched run pairs')
