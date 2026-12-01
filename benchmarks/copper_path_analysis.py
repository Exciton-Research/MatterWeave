#!/usr/bin/env python3
"""Analyze complete copper follow-up cohorts and both covariance-aware paths."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.copper_path import PROTOCOL, BASELINE, cases, settings, ROOT
from benchmarks.copper_confirmation_analysis import interval, uncertainty, describe, verify_case
from benchmarks.copper_temperature_analysis import measurements, interval_rows
from benchmarks.research_followup import digest, write_json

ENGINES = ('native', 'lammps')
ELASTIC = ('C11', 'C12', 'C44', 'B')
HELPERS = ('benchmarks/copper_path.py','benchmarks/copper_confirmation_analysis.py',
           'benchmarks/copper_temperature_analysis.py','benchmarks/fluid_free_energy.py',
           'benchmarks/research_followup.py')


def four_corner(a,b,c,d):
    """AB share cold parents; CD share warm parents; the two groups are independent."""
    for x in (a,b,c,d):interval(x)
    values=np.asarray((a,b,c,d),dtype=float);means=values.mean(axis=1)
    cov=np.zeros((4,4))
    cov[:2,:2]=np.cov(values[:2],ddof=1)/8
    cov[2:,2:]=np.cov(values[2:],ddof=1)/8
    gradients=dict(temperature_at_cold_volume=(-1,1,0,0),volume_at_warm_temperature=(0,-1,1,0),
        volume_at_cold_temperature=(-1,0,0,1),temperature_at_warm_volume=(0,0,1,-1),
        total=(-1,0,1,0),mixed_difference=(1,-1,1,-1))
    result={name:uncertainty(np.dot(g,means),np.asarray(g)@cov@np.asarray(g)) for name,g in gradients.items()}
    denominator=np.asarray(gradients['total']);total=float(denominator@means)
    fractions={}
    for name,gradient in (('original',(0,-1,1,0)),('reverse',(-1,0,0,1))):
        g=np.asarray(gradient);numerator=float(g@means)
        grad=(g*total-numerator*denominator)/total**2 if total else None
        fractions[name]=(uncertainty(numerator/total,grad@cov@grad)
            if result['total']['lower']*result['total']['upper']>0 else None)
    sums={}
    for name,(left,right) in dict(original=('temperature_at_cold_volume','volume_at_warm_temperature'),
                                 reverse=('volume_at_cold_temperature','temperature_at_warm_volume')).items():
        gl,gr=np.asarray(gradients[left]),np.asarray(gradients[right])
        sums[name]=dict(contrast_covariance=float(gl@cov@gr),
            summed_variance=float((gl+gr)@cov@(gl+gr)),total_variance=float(denominator@cov@denominator))
    return dict(states={key:interval(x) for key,x in zip('ABCD',values)},contrasts=result,
                volume_fractions=fractions,covariance_of_state_means=cov.tolist(),variance_closure=sums)


def elastic(mode,plus,minus,h):
    if mode=='simple_xy_shear':return dict(C44=-(plus['pxy']-minus['pxy'])/(2*h))
    if mode=='uniaxial_x':return dict(C11=-(plus['pxx']-minus['pxx'])/(2*h),
        C12=-(plus['pyy']-minus['pyy']+plus['pzz']-minus['pzz'])/(4*h))
    if mode=='isotropic':return dict(B=-(plus['pressure']-minus['pressure'])/(6*h))
    raise ValueError('unknown strain mode')


def estimates(plan,details,p):
    result=[];groups={}
    for case in plan:
        if case['ensemble']!='NVT' or not case['amount']:continue
        key=(case['campaign'],case.get('variant','base'),case['root_name'],case['target'],
             case['reference_temperature'],case['mode'])
        groups.setdefault(key,[]).append(case)
    for key,group in groups.items():
        if len(group)!=2 or {np.sign(c['amount']) for c in group}!={-1,1}:raise ValueError('paired strain signs required')
        plus,minus=sorted(group,key=lambda c:-c['amount']);case=plus
        row={k:case[k] for k in ('campaign','root_name','target','reference_temperature','replica','side','particles','mode','model')}
        row.update(variant=case.get('variant','base'),engines={})
        for engine in ENGINES:
            a,b=(details[c['name']]['metrics'][engine] for c in (plus,minus))
            row['engines'][engine]=dict(full=elastic(case['mode'],a['means'],b['means'],p['path']['strain']),
                halves=[elastic(case['mode'],a['halves'][i],b['halves'][i],p['path']['strain']) for i in (0,1)],
                baseline_prefix=elastic(case['mode'],a['baseline_prefix'],b['baseline_prefix'],p['path']['strain'])
                    if 'baseline_prefix' in a else None)
        result.append(row)
    return result


def analyze(data,baseline=BASELINE,write=True):
    environment=json.loads((data/'environment.json').read_text());p=environment['settings'];plan=cases(p)
    if p!=json.loads(PROTOCOL.read_text()):raise ValueError('follow-up protocol changed')
    for name,expected in p['baseline'].items():
        if digest(baseline/name)!=expected:raise ValueError('baseline inference changed')
    original_evidence=json.loads((baseline/'evidence.json').read_text())
    for name,expected in original_evidence['artifacts'].items():
        if digest(baseline/name)!=expected:raise ValueError('baseline observation changed: '+name)
    for phase in ('primary','robust_roots','robust_branches'):
        selection=[c for c in plan if c['phase']==phase];r=json.loads((data/(phase+'-collection.json')).read_text())
        if r['failed'] or len(r['cases'])!=len(selection) or r['planned']!=len(selection):raise ValueError('incomplete '+phase)
        if sorted(c['name'] for c in selection)!=sorted(c['name'] for c in r['cases']):raise ValueError('cohort identities differ')
        if any(c['status']!='completed' for c in r['cases']):raise ValueError('failed case retained')
    details={};receipts={};summary=[]
    for c in plan:
        folder=data/'raw'/c['name'];receipt=verify_case(folder);receipts[c['name']]=digest(folder/'complete.json')
        if any(receipt.get(k)!=v for k,v in c.items()):raise ValueError('case receipt differs from plan')
        s=settings(c,p);ensemble=c['ensemble'].lower();params=s[ensemble]
        metadata=json.loads((folder/'run.json').read_text())
        if metadata['case']!=c or metadata['dt']!=s['dt_ps'] or metadata['thermal_dof']!=3*c['particles']-3:
            raise ValueError('native metadata differs from the planned case')
        if c['ensemble']=='NVT':
            parent=(baseline if c['parent_archive']=='baseline' else data)/'raw'/c['root_name']
            if receipt['parent_sha256']!=digest(parent/'complete.json'):raise ValueError('parent receipt differs')
        detail=dict(case=c,metrics={})
        for engine,relative in (('native','energies.csv.gz'),('lammps','lammps/energies.csv.gz')):
            rows=measurements(folder/relative);metrics=describe(rows,c,s,ensemble)
            if c['campaign']=='convergence':
                old=p['baseline_settings'][ensemble];selected=interval_rows(rows,s['dt_ps'],old['discard_ps'],old['duration_ps'])
                metrics['baseline_prefix']={k:float(np.mean([r[k] for r in selected])) for k in rows[0] if k!='step'}
            detail['metrics'][engine]=metrics
        details[c['name']]=detail
        condition='|'.join(map(str,(c['model'],c['campaign'],c.get('variant','base'),c['particles'],c['target'],
            c['ensemble'],c.get('reference_temperature',c['target']),c.get('mode','base'),c.get('amount',0))))
        summary.append(dict(c,status='completed',family='copper-path',dt=s['dt_ps'],condition_id=condition,
            result_directory='raw/'+c['name'],primary_metric=dict(label='Lattice' if c['ensemble']=='NPT' else 'Pressure',
            value=detail['metrics']['native']['means']['lattice' if c['ensemble']=='NPT' else 'pressure'],
            unit='angstrom' if c['ensemble']=='NPT' else 'GPa'),analysis_window=dict(discard_step=round(params['discard_ps']/s['dt_ps']),
            end_step=round(params['duration_ps']/s['dt_ps']),block_steps=round(4/s['dt_ps']))))
    replica=estimates(plan,details,p);convergence=[];thermal=[];prestress=[];paths=[]
    for side,target,mode in p['convergence']['strain_conditions']:
        selected=[r for r in replica if r['campaign']=='convergence' and r['side']==side and r['target']==target and r['mode']==mode]
        record=dict(particles=4*side**3,target=target,mode=mode,engines={})
        for engine in ENGINES:
            values={v['name']:sorted([r for r in selected if r['variant']==v['name']],key=lambda r:r['replica']) for v in p['variants']}
            quantities=next(iter(values['long2']))['engines'][engine]['full']
            record['engines'][engine]={key:dict(variants={v:interval(r['engines'][engine]['full'][key] for r in rows) for v,rows in values.items()},
                differences={v:interval(a['engines'][engine]['full'][key]-b['engines'][engine]['full'][key]
                    for a,b in zip(values[v],values['long2'],strict=True)) for v in ('fine1','weak2')},
                extension_shift=interval(r['engines'][engine]['full'][key]-r['engines'][engine]['baseline_prefix'][key] for r in values['long2']),
                long2_half_difference=interval(r['engines'][engine]['halves'][1][key]-r['engines'][engine]['halves'][0][key] for r in values['long2'])) for key in quantities}
        record['engine_differences']={v['name']:{key:interval(r['engines']['native']['full'][key]-r['engines']['lammps']['full'][key]
            for r in selected if r['variant']==v['name']) for key in record['engines']['native']} for v in p['variants']}
        convergence.append(record)
    for variant in p['variants']:
        for target in p['convergence']['npt_temperatures']:
            selected=[d for d in details.values() if d['case']['campaign']=='convergence' and d['case']['ensemble']=='NPT' and
                      d['case']['variant']==variant['name'] and d['case']['target']==target]
            thermal.append(dict(variant=variant['name'],target=target,engines={e:{k:interval(d['metrics'][e]['means'][k] for d in selected)
                for k in ('internal_temperature','lattice','pressure')} for e in ENGINES}))
    for campaign in ('stress','large','mishin'):
        for target in (300,600):
            for reference in (300,600):
                selected=[d for d in details.values() if d['case']['campaign']==campaign and d['case'].get('response')=='prestress'
                          and d['case']['target']==target and d['case']['reference_temperature']==reference]
                prestress.append(dict(campaign=campaign,target=target,reference_temperature=reference,
                    engines={e:{k:interval(d['metrics'][e]['means'][k] for d in selected)
                        for k in ('pressure','pxx','pyy','pzz','pxy','pxz','pyz','internal_temperature')} for e in ENGINES}))
    previous=json.loads((baseline/'analysis.json').read_text())
    for campaign in ('baseline','large','mishin'):
        for engine in ENGINES:
            components={}
            for key in ELASTIC if campaign=='baseline' else ('C44',):
                if campaign=='baseline':
                    def old(t,ref):return next(g for g in previous['groups'] if g['particles']==864 and g['target_K']==t and g['reference']==ref)['engines'][engine][key]['replicas']
                    a,b,c=old(300,'own_npt_volume'),old(600,'cold_npt_volume'),old(600,'own_npt_volume')
                    selected=sorted([r for r in replica if r['campaign']=='reverse' and key in r['engines'][engine]['full']],key=lambda r:r['replica'])
                    d=[r['engines'][engine]['full'][key] for r in selected]
                else:
                    def new(t,v):return [r['engines'][engine]['full'][key] for r in sorted(replica,key=lambda r:r['replica'])
                        if r['campaign']==campaign and r['target']==t and r['reference_temperature']==v]
                    a,b,c,d=new(300,300),new(600,300),new(600,600),new(300,600)
                components[key]=four_corner(a,b,c,d)
            paths.append(dict(campaign=campaign,engine=engine,components=components))
    case_index={}
    for name,d in details.items():
        payload=(json.dumps(d,indent=2,allow_nan=False)+'\n').encode('ascii');path='case-analysis/'+name+'.json.gz'
        case_index[name]=dict(path=path,decompressed_sha256=hashlib.sha256(payload).hexdigest())
        if write:
            dest=data/path;dest.parent.mkdir(exist_ok=True);dest.write_bytes(gzip.compress(payload,mtime=0))
    report=dict(settings=p,convergence=convergence,npt=thermal,prestress=prestress,paths=paths,replica_stiffness=replica,
        cases=case_index,receipt_sha256=receipts,analysis_sha256=digest(__file__),helper_sha256={h:digest(ROOT/h) for h in HELPERS},
        interpretation='All declared cases retained; eight parents per condition. Conditional extensions are not new replicas. Pointwise intervals have uncalibrated coverage.')
    if write:
        write_json(data/'analysis.json',report);write_json(data/'summary.json',dict(cases=summary,count=len(summary),failed=0,
            protocol_sha256=digest(PROTOCOL),limitations=report['interpretation']))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,default=BASELINE);a=parser.parse_args()
    r=analyze(a.data.resolve(),a.baseline.resolve());print('Analyzed',len(r['cases']),'complete follow-up pairs')
