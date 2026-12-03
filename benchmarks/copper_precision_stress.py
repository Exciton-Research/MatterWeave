#!/usr/bin/env python3
"""Aggregate the registered secondary stress conventions without new dynamics."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks import copper_precision as study
from benchmarks.copper_precision_analysis import COMPONENTS,components
from benchmarks.copper_precision_statistics import interval,paths,uncertainty
from benchmarks.copper_stress_conventions import shear_responses
from benchmarks.research_followup import digest,write_json


def joint_covariance(values):
    """Only AB and CD share parents; equal replica indices do not pair groups."""
    a=np.asarray(values,dtype=float)
    if a.ndim!=2 or a.shape[0]%4 or a.shape[1]!=16 or not np.isfinite(a).all():
        raise ValueError('Four-state blocks of sixteen finite parents required')
    cov=np.zeros((len(a),len(a)))
    for base in (0,2):
        indices=[block+state for block in range(0,len(a),4) for state in (base,base+1)]
        cov[np.ix_(indices,indices)]=np.cov(a[indices],ddof=1)/16
    return cov


def fraction_gradients(values):
    a=np.asarray(values,dtype=float)
    if a.shape!=(4,16): raise ValueError('Four states with sixteen parents required')
    cov=joint_covariance(a); mean=a.mean(axis=1); denominator=np.asarray([-1.,0.,1.,0.])
    d=float(denominator@mean); total=uncertainty(d,float(denominator@cov@denominator))
    if total['lower']<=0<=total['upper']: return total,None
    results={}
    for name,numerator in (('original',[0.,-1.,1.,0.]),('reverse',[-1.,0.,0.,1.])):
        numerator=np.asarray(numerator); n=float(numerator@mean)
        results[name]=(n/d,(numerator*d-n*denominator)/(d*d))
    value=results['original'][0]-results['reverse'][0]
    gradient=results['original'][1]-results['reverse'][1]
    results['original_minus_reverse']=(value,gradient)
    return total,results


def fractions(values):
    total,items=fraction_gradients(values)
    if items is None: return dict(total_GPa=total,volume_fractions=None)
    cov=joint_covariance(values)
    return dict(total_GPa=total,volume_fractions={name:uncertainty(value,float(g@cov@g))
        for name,(value,g) in items.items()})


def fraction_shift(first,second):
    _,a=fraction_gradients(first); _,b=fraction_gradients(second)
    if a is None or b is None: return None
    cov=joint_covariance(np.concatenate((first,second),axis=0))
    return {name:uncertainty(b[name][0]-a[name][0],float(g@cov@g))
        for name in a for g in [np.concatenate((-a[name][1],b[name][1]))]}


def stress_group(values,pressure,finite=None,finite_pressure=None):
    a=np.asarray(values,dtype=float); p=np.asarray(pressure,dtype=float)
    if a.shape!=(4,4,16) or p.shape!=(4,16): raise ValueError('Complete microscopic and pressure arrays required')
    cauchy=a.sum(axis=1); green=cauchy+p
    result=dict(cauchy=paths(a,COMPONENTS),green=paths(np.concatenate((a,p[:,None,:]),axis=1),
        [*COMPONENTS,'normal_pressure_correction']),normal_pressure=paths(p[:,None,:],['normal_pressure']),
        cauchy_fractions=fractions(cauchy),green_fractions=fractions(green),
        green_minus_cauchy_fraction=fraction_shift(cauchy,green))
    if finite is not None:
        f=np.asarray(finite); fp=np.asarray(finite_pressure)
        if f.shape!=(4,16) or fp.shape!=(4,16): raise ValueError('Paired finite-strain pressure arrays required')
        piola=f+fp
        result.update(finite_cauchy=paths(f[:,None,:],['finite_cauchy']),
            finite_second_piola=paths(piola[:,None,:],['finite_second_piola']),
            green_minus_finite_second_piola=paths((green-piola)[:,None,:],['residual']),
            finite_cauchy_fractions=fractions(f),finite_second_piola_fractions=fractions(piola),
            second_piola_minus_cauchy_fraction=fraction_shift(f,piola))
    return result


def analyze(analysis,out):
    report=json.loads((analysis/'analysis.json').read_text()); ap=json.loads(study.ANALYSIS.read_text())
    if len(report['cases'])!=576 or report['registered_protocol']!=ap:
        raise ValueError('Complete registered main analysis required')
    records={}; zeros={}; signs={}
    for name,entry in report['cases'].items():
        path=analysis/entry['path']
        if digest(path)!=entry['sha256']: raise ValueError('Source analysis bytes changed: '+name)
        row=json.loads(gzip.decompress(path.read_bytes())); records[name]=row; c=row['case']
        key=(c['model'],c['sampler'],c['particles'],c['state'])
        if c['gamma']==0: zeros.setdefault(key,{})[c['replica']]=row
        else: signs.setdefault(key,{}).setdefault(c['replica'],{})[int(np.sign(c['gamma']))]=row
    groups=[]; strain=json.loads(study.PROTOCOL.read_text())['strain']
    for model,sampler,n in sorted({k[:3] for k in zeros}):
        for window in ap['windows_ps']:
            values=[]; pressure=[]; finite=[]; finite_pressure=[]
            for state in 'ABCD':
                key=(model,sampler,n,state); rows=zeros[key]
                if sorted(rows)!=list(range(16)): raise ValueError('Sixteen unique state parents required')
                values.append([components(rows[r],window) for r in range(16)])
                pressure.append([rows[r]['scalar'][window]['means']['pyy'] for r in range(16)])
                for r in range(16):
                    actual=rows[r]['windows'][window]['0.05']['analytic']['green_GPa']
                    if not np.isclose(sum(values[-1][r])+pressure[-1][r],actual,atol=1e-10,rtol=0.):
                        raise ValueError('Recorded Green response does not close')
                if key in signs:
                    pairs=signs[key]
                    if sorted(pairs)!=list(range(16)) or any(set(v)!={-1,1} for v in pairs.values()):
                        raise ValueError('Both finite strain signs required')
                    responses=[shear_responses(pairs[r][1]['scalar'][window]['means'],
                        pairs[r][-1]['scalar'][window]['means'],strain) for r in range(16)]
                    finite.append([r['cauchy'] for r in responses]); finite_pressure.append([r['normal_pressure'] for r in responses])
            values=np.asarray(values).transpose(0,2,1)
            result=stress_group(values,pressure,finite if finite else None,finite_pressure if finite else None)
            groups.append(dict(model=model,sampler=sampler,particles=n,window=window,**result))
    if len(groups)!=15: raise ValueError('All five conditions and three windows required')
    output=dict(schema='matterweave-copper-precision-stress-v1',groups=groups,
        inputs=dict(analysis_sha256=digest(analysis/'analysis.json'),analysis_protocol_sha256=digest(study.ANALYSIS)),
        program_sha256=digest(__file__),scope='Secondary aggregation of the registered configurations. '
        'Cauchy uses simple shear; Green adds the unstrained total normal pressure; second Piola transforms '
        'the same loaded signed-strain states. No unloading or new dynamics. Approximate pointwise t15 '
        'intervals retain shared-parent and stress-observable covariance; guarded fractions use delta variance.')
    write_json(out,output); return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--analysis',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True); args=parser.parse_args()
    analyze(args.analysis.resolve(),args.out.resolve())
