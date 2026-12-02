#!/usr/bin/env python3
"""Secondary stress transformation of immutable, already sampled Cu states."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.copper_path_analysis import four_corner
from benchmarks.copper_confirmation_analysis import interval, uncertainty
from benchmarks.research_followup import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def shear_responses(plus, minus, h):
    if h <= 0 or not np.isfinite(h):
        raise ValueError('positive finite strain required')
    cauchy = -(plus['pxy']-minus['pxy'])/(2*h)
    correction = (plus['pyy']+minus['pyy'])/2
    # sigma=-P; S=det(F) F^-1 sigma F^-T, Fxy=gamma, det(F)=1.
    return dict(cauchy=cauchy, second_piola=cauchy+correction, normal_pressure=correction)


def fraction_shift(cauchy, piola, path):
    """Joint delta variance including both stress measures of the same roots."""
    values = np.asarray([*cauchy,*piola]); cov = np.zeros((8,8))
    for indices in ([0,1,4,5], [2,3,6,7]):
        cov[np.ix_(indices,indices)] = np.cov(values[indices],ddof=1)/8
    means = values.mean(axis=1); gradients = []; fractions = []
    numerator = np.array((0,-1,1,0) if path == 'original' else (-1,0,0,1))
    denominator = np.array((-1,0,1,0))
    for v in (means[:4], means[4:]):
        total = denominator@v; num = numerator@v
        fractions.append(num/total); gradients.append((numerator*total-num*denominator)/total**2)
    gradient = np.concatenate((-gradients[0],gradients[1]))
    return uncertainty(fractions[1]-fractions[0], gradient@cov@gradient)


def analyze(out):
    pairs = {}; inputs = {}; manifests = {}
    for archive in ('copper-confirmation','copper-path'):
        folder = ROOT/'benchmarks/results'/archive
        report = json.loads((folder/'analysis.json').read_text())
        inputs[archive] = digest(folder/'analysis.json')
        for name, entry in report['cases'].items():
            if 'simple_xy_shear' not in name:
                continue
            payload = gzip.decompress((folder/entry['path']).read_bytes())
            if hashlib.sha256(payload).hexdigest() != entry['decompressed_sha256']:
                raise ValueError('case-analysis bytes differ: '+name)
            detail = json.loads(payload); c = detail['case']
            if not c['amount']:
                continue
            campaign = c.get('campaign','baseline')
            if campaign == 'reverse': campaign = 'baseline'
            key = (campaign,c.get('model','u3'),c['particles'],c['target'],
                   c.get('reference_temperature',c['target']),c.get('variant','base'),
                   c['root_name'],abs(c['amount']),c['replica'])
            pairs.setdefault(key,{})[int(np.sign(c['amount']))] = detail
            manifests[archive+'/'+entry['path']] = entry['decompressed_sha256']
    replicas = []
    for key, signs in sorted(pairs.items()):
        if set(signs) != {-1,1}: raise ValueError('missing strain sign')
        campaign,model,n,t,v,variant,parent,h,r = key
        replicas.append(dict(campaign=campaign,model=model,particles=n,target=t,reference_temperature=v,
            variant=variant,parent=parent,strain=h,replica=r,engines={e:shear_responses(
                signs[1]['metrics'][e]['means'],signs[-1]['metrics'][e]['means'],h) for e in ('native','lammps')}))
    paths = []
    for campaign,n in (('baseline',864),('large',1372),('mishin',864)):
        for engine in ('native','lammps'):
            def arrays(measure):
                result = []
                for t,v in ((300,300),(600,300),(600,600),(300,600)):
                    rows = sorted([r for r in replicas if r['campaign']==campaign and r['particles']==n and
                        r['target']==t and r['reference_temperature']==v and r['strain']==.005],key=lambda r:r['replica'])
                    if len(rows)!=8 or [r['replica'] for r in rows]!=list(range(8)):
                        raise ValueError('four corners require eight unique parents each')
                    result.append([r['engines'][engine][measure] for r in rows])
                return result
            c,s,p = (arrays(m) for m in ('cauchy','second_piola','normal_pressure'))
            paths.append(dict(campaign=campaign,particles=n,model='mishin' if campaign=='mishin' else 'u3',engine=engine,
                cauchy=four_corner(*c),second_piola=four_corner(*s),
                normal_pressure={k:interval(x) for k,x in zip('ABCD',p)},
                fraction_shift={path:fraction_shift(c,s,path) if all(four_corner(*x)['volume_fractions'][path]
                    is not None for x in (c,s)) else None for path in ('original','reverse')}))
    result = dict(schema='matterweave-copper-stress-v1', inputs=inputs, case_analysis_decompressed_sha256=manifests,
        replica_responses=replicas,paths=paths,program_sha256=digest(__file__),
        convention='Same +/-0.005 simple-shear states: G_S=G_Cauchy+(Pyy_plus+Pyy_minus)/2. Secondary second-Piola response conjugate to Green shear. Transformation does not unload the states. Pointwise t7 intervals have uncalibrated coverage; fractions retain parent covariance and are not universal material constants.')
    write_json(out,result); return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();r=analyze(args.out);print('Transformed',len(r['replica_responses']),'strain pairs;',len(r['paths']),'four-corner paths')
