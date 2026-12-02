#!/usr/bin/env python3
"""Infer the complete fresh Cu cohort with paired parents and estimator sweeps."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks import copper_ensemble as experiment
from benchmarks.copper_ensemble_case import ANALYSIS_PROTOCOL,HELPERS as CASE_HELPERS,analyze_case
from benchmarks.copper_ensemble_statistics import component_paths,diagnostic_interval
from benchmarks.copper_confirmation_analysis import interval,describe,verify_case,expansion as expansion_coefficient,independent_difference
from benchmarks.copper_path_analysis import four_corner
from benchmarks.copper_stress_conventions import shear_responses,fraction_shift
from benchmarks.copper_temperature_analysis import measurements
from benchmarks.research_followup import digest,write_json

CORNERS=((300,300),(600,300),(600,600),(300,600))


def settings(p):
    # Reporting settings do not change the frozen dynamics parameters.
    return dict(p['settings'],block_ps=4.,extra_dof=3)


def analyze(data,write=True,recompute_curvatures=False):
    environment=json.loads((data/'environment.json').read_text());p=json.loads(experiment.PROTOCOL.read_text())
    ap=json.loads(ANALYSIS_PROTOCOL.read_text());s=settings(p);plan=experiment.cases(p)
    if environment['settings']!=p or ap['md_protocol_sha256']!=digest(experiment.PROTOCOL):raise ValueError('frozen experiment differs')
    collection=json.loads((data/'collection.json').read_text())
    if collection['planned']!=224 or collection['completed']!=224 or collection['failed'] or sorted(c['name'] for c in collection['cases'])!=sorted(c['name'] for c in plan) or any(c['status']!='completed' for c in collection['cases']):
        raise ValueError('all 224 declared completed native/source pairs required')
    details={};receipts={};curvatures={};curvature_hashes={};summary=[];maximum_initial=0.
    for case in plan:
        folder=data/'raw'/case['name'];receipt=verify_case(folder)
        if any(receipt.get(k)!=v for k,v in case.items()):raise ValueError('case identity differs')
        if case['ensemble']=='NVT' and receipt['parent_sha256']!=digest(data/'raw'/case['root_name']/'complete.json'):
            raise ValueError('fresh parent receipt differs')
        metrics={};first={}
        for engine,relative in (('native','energies.csv.gz'),('lammps','lammps/energies.csv.gz')):
            rows=measurements(folder/relative);first[engine]=rows[0];metrics[engine]=describe(rows,case,s,case['ensemble'].lower())
        differences={key:first['native'][key]-first['lammps'][key] for key in ('potential','kinetic','total','pressure','pxx','pyy','pzz','pxy','pxz','pyz')}
        maximum_initial=max(maximum_initial,max(map(abs,differences.values())))
        if max(map(abs,differences.values()))>1e-8:raise ValueError('same-state initial source gate failed: '+case['name'])
        details[case['name']]=dict(case=case,metrics=metrics,initial_differences=differences)
        receipts[case['name']]=digest(folder/'complete.json')
        if case.get('response')=='fluctuation':
            path=data/'curvature-cases'/(case['name']+'.json.gz')
            if recompute_curvatures:
                current=analyze_case(data,case,write=False)
                if json.loads(gzip.decompress(path.read_bytes()))!=current:raise ValueError('exact frozen-configuration reanalysis differs')
            current=json.loads(gzip.decompress(path.read_bytes()))
            if current['source_case_receipt_sha256']!=receipts[case['name']] or current['case']!=case or current['analysis_protocol_sha256']!=digest(ANALYSIS_PROTOCOL):
                raise ValueError('unstrained analysis inputs differ')
            if current['helper_sha256']!={name:digest(experiment.ROOT/name) for name in CASE_HELPERS}:
                raise ValueError('unstrained analysis implementation differs')
            curvatures[case['name']]=current;curvature_hashes[str(path.relative_to(data))]=digest(path)
        key='lattice' if case['ensemble']=='NPT' else 'pressure'
        summary.append(dict(case,status='completed',family='copper-ensemble',dt=s['dt_ps'],result_directory='raw/'+case['name'],
            condition_id='|'.join(map(str,(case['model'],case['ensemble'],case['target'],case.get('reference_temperature'),case.get('amount')))),
            primary_metric=dict(label='Lattice' if key=='lattice' else 'Pressure',value=metrics['native']['means'][key],unit='angstrom' if key=='lattice' else 'GPa'),
            analysis_window=dict(discard_step=round(64/s['dt_ps']),end_step=round(160/s['dt_ps']),block_steps=round(4/s['dt_ps']))))
    if len(curvatures)!=64:raise ValueError('all 64 unstrained configuration sweeps required')
    conditions=[];paths=[];expansion=[];components=[];replicas={}
    hkey=str(ap['primary_increment']);wkey=str(ap['primary_shell_halfwidth_A'])
    for model in p['models']:
        model_conditions=[]
        for corner,(target,reference) in zip('ABCD',CORNERS):
            selected=sorted([r for r in curvatures.values() if r['case']['model']==model and r['case']['target']==target and r['case']['reference_temperature']==reference],key=lambda r:r['case']['replica'])
            if [r['case']['replica'] for r in selected]!=list(range(8)):raise ValueError('eight unique parents required at each corner')
            record=dict(condition=dict(name=f'{model}-N864-T{target}-V{reference}',model=model,particles=864,target=target,reference_temperature=reference,corner=corner),
                fluctuation=interval(r['windows']['full']['fluctuation_GPa'] for r in selected),
                centering=interval(r['windows']['full']['centering_GPa'] for r in selected),
                regular=interval(r['windows']['full']['regular_GPa'] for r in selected),estimators={},strain={},checks=[],
                sampling=dict(window_ps=[64,160],parents=8,curvature_observations_per_parent=48,virial_observations_per_parent=480),thermal={})
            for route,parameters in (('energy',ap['energy_increments']),('virial',ap['energy_increments']),('shell',ap['shell_halfwidths_A'])):
                record['estimators'][route]={}
                for parameter in map(str,parameters):
                    values=[r['windows']['full'][route][parameter] for r in selected]
                    estimates={key:interval(v[key+'_GPa'] for v in values) for key in ('affine','total','green_total')}
                    estimates['half_difference']=interval(r['windows']['late'][route][parameter]['total_GPa']-r['windows']['early'][route][parameter]['total_GPa'] for r in selected)
                    if route=='shell':
                        estimates['boundary']=interval(v['boundary_GPa'] for v in values)
                        estimates['pair_observations']=[v['pair_observations'] for v in values]
                    if route=='energy':
                        estimates['bulk_minus_termwise']=interval(v['bulk_affine_GPa']-v['affine_GPa'] for v in values)
                        estimates['crossing_configurations']=[v['crossing_configurations'] for v in values]
                    record['estimators'][route][parameter]=estimates
            strain_values={}
            for engine in ('native','lammps'):
                values=[];halves=[]
                for replica in range(8):
                    pair=sorted([d for d in details.values() if d['case']['model']==model and d['case']['ensemble']=='NVT' and d['case']['target']==target and d['case']['reference_temperature']==reference and d['case']['replica']==replica and d['case']['amount']!=0],key=lambda d:-d['case']['amount'])
                    if len(pair)!=2:raise ValueError('both declared strain signs required')
                    a,b=(d['metrics'][engine] for d in pair)
                    values.append(shear_responses(a['means'],b['means'],p['strain']))
                    halves.append([shear_responses(a['halves'][k],b['halves'][k],p['strain']) for k in (0,1)])
                strain_values[engine]=values
                record['strain'][engine]={quantity:interval(v[quantity] for v in values) for quantity in ('cauchy','second_piola','normal_pressure')}
                record['strain'][engine]['half_difference']=interval(v[1]['cauchy']-v[0]['cauchy'] for v in halves)
                record['thermal'][engine]={key:interval(details[r['case']['name']]['metrics'][engine]['means'][key] for r in selected)
                    for key in ('internal_temperature','pressure','lattice')}
                record['thermal'][engine]['kinetic_variance_ratio']=interval(details[r['case']['name']]['metrics'][engine]['kinetic_variance_ratio'] for r in selected)
            record['strain']['native_minus_source']=interval(a['cauchy']-b['cauchy'] for a,b in zip(strain_values['native'],strain_values['lammps']))
            record['method_minus_strain']={route:interval(r['windows']['full'][route][hkey if route!='shell' else wkey]['total_GPa']-v['cauchy'] for r,v in zip(selected,strain_values['native'])) for route in ('energy','virial','shell')}
            checks=[('Energy 3e-4 minus 1e-4','energy','0.0003','energy',hkey),
                ('Energy 3e-5 minus 1e-4','energy','3e-05','energy',hkey),('Virial minus energy at 1e-4','virial',hkey,'energy',hkey),
                ('Shell .001 minus .003','shell','0.001','shell',wkey),('Shell .01 minus .003','shell','0.01','shell',wkey),
                ('Analytic plus shell versus energy','shell',wkey,'energy',hkey)]
            for label,route_a,key_a,route_b,key_b in checks:
                values=[r['windows']['full'][route_a][key_a]['affine_GPa']-r['windows']['full'][route_b][key_b]['affine_GPa'] for r in selected]
                record['checks'].append(dict(name=label,**diagnostic_interval(values,ap['diagnostic_margin_GPa'])))
            record['declared_protocol_diagnostic_passed']=all(r['within_margin'] for r in record['checks'][:5])
            record['cross_route_diagnostic_passed']=all(r['within_margin'] for r in record['checks'])
            conditions.append(record);model_conditions.append((selected,strain_values))
            replicas[record['condition']['name']]=dict(unstrained_cases=[r['case']['name'] for r in selected],strain=strain_values)
        for engine in ('native','lammps'):
            c,shear,normal=([ [row[1][engine][r][quantity] for r in range(8)] for row in model_conditions] for quantity in ('cauchy','second_piola','normal_pressure'))
            cauchy=four_corner(*c);piola=four_corner(*shear)
            paths.append(dict(campaign=model,model=model,particles=864,engine=engine,cauchy=cauchy,second_piola=piola,
                normal_pressure={key:interval(v) for key,v in zip('ABCD',normal)},
                fraction_shift={route:fraction_shift(c,shear,route) if all(x['volume_fractions'][route] is not None for x in (cauchy,piola)) else None for route in ('original','reverse')}))
        energy=np.asarray([[[r['windows']['full']['energy'][hkey]['affine_GPa'] for r in row[0]],
            [r['windows']['full']['fluctuation_GPa'] for r in row[0]]] for row in model_conditions])
        analytic=np.asarray([[[r['windows']['full']['regular_GPa'] for r in row[0]],
            [r['windows']['full']['shell'][wkey]['boundary_GPa'] for r in row[0]],
            [r['windows']['full']['fluctuation_GPa'] for r in row[0]]] for row in model_conditions])
        components.append(dict(model=model,energy=component_paths(energy,('affine','fluctuation')),
            analytic=component_paths(analytic,('regular','cutoff_boundary','fluctuation'))))
        for engine in ('native','lammps'):
            values={target:[details[c['name']]['metrics'][engine]['means']['lattice'] for c in experiment.parents(p) if c['model']==model and c['target']==target] for target in p['temperatures_K']}
            expansion.append(dict(model=model,particles=864,engine=engine,coefficient_per_K=expansion_coefficient(values[300],values[600],300.)))
    old_path=json.loads((experiment.ROOT/'benchmarks/results/copper-response/stress-conventions.json').read_text());replication=[]
    for row in paths:
        previous=next(r for r in old_path['paths'] if r['campaign']==('baseline' if row['model']=='u3' else 'mishin') and r['engine']==row['engine'])
        replication.append(dict(model=row['model'],engine=row['engine'],state_changes={convention:{key:independent_difference(previous[convention]['states'][key]['replicas'],row[convention]['states'][key]['replicas']) for key in 'ABCD'} for convention in ('cauchy','second_piola')},
            note='Independent new parents, longer common windows and newly estimated NPT reference cells change together. This is not an isolated window or seed effect.'))
    report=dict(schema='matterweave-copper-ensemble-v1',conditions=conditions,paths=paths,component_paths=components,expansion=expansion,
        independent_replication=replication,replicas=replicas,case_receipt_sha256=receipts,curvature_artifact_sha256=curvature_hashes,
        maximum_initial_state_difference=maximum_initial,settings=s,analysis_protocol=ap,
        program_sha256=digest(__file__),analysis_protocol_sha256=digest(ANALYSIS_PROTOCOL),production_environment_sha256=digest(data/'environment.json'),
        scope='All 224 fresh matched pairs, 32 independent parents and 64 unstrained sweeps. Eight parents per model/reference temperature. Complete common [64,160) ps windows. Component shares are conditional on the estimator and remain qualified by all increment/shell diagnostics. Source strain MD and static derivatives do not constitute a source fluctuation trajectory estimator.')
    if write:
        write_json(data/'analysis.json',report);write_json(data/'summary.json',dict(count=224,failed=0,cases=summary,protocol_sha256=digest(experiment.PROTOCOL),limitations=report['scope']))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--recompute-curvatures',action='store_true');args=parser.parse_args()
    report=analyze(args.data.resolve(),recompute_curvatures=args.recompute_curvatures)
    print('Analyzed all 224 fresh pairs;',sum(r['cross_route_diagnostic_passed'] for r in report['conditions']),'of 8 states meet all declared cross-route diagnostics.')
