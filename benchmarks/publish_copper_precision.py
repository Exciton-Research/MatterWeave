#!/usr/bin/env python3
"""Publish complete parent inference and an explicit, bounded raw-data subset."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np

from benchmarks import copper_precision as main
from benchmarks import copper_native_precision as companion
from benchmarks.research_followup import digest,write_json

ROOT=main.ROOT
EXCLUDED=('evidence.json','publication-verification.json')


def read(path):
    payload=Path(path).read_bytes()
    return json.loads(gzip.decompress(payload) if str(path).endswith('.gz') else payload)


def compressed_copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(gzip.compress(source.read_bytes(),mtime=0))


def artifacts(folder):
    return {p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob('*'))
        if p.is_file() and p.relative_to(folder).as_posix() not in EXCLUDED}


def case_id(case,kind):
    return case['name'] if kind=='main' else case['engine']+'/'+case['name']


def definitions(kind):
    p=json.loads((main.PROTOCOL if kind=='main' else companion.PROTOCOL).read_text())
    cases=main.parents(p)+main.branches(p) if kind=='main' else companion.cases(p)
    settings=p if kind=='main' else companion.settings(p)
    windows=json.loads(main.ANALYSIS.read_text())['windows_ps'] if kind=='main' else p['windows_ps']
    return p,cases,settings,windows


def selected(case,kind):
    if kind=='native': return case['replica']==0
    return (case['ensemble']=='NVT' and case['gamma']==0 and case['model']=='mishin'
        and case['sampler']=='langevin' and case['particles']==864 and case['state'] in ('A','C') and case['replica']==0)


def restore_curvature_scalars(row):
    """Recover the producer's float64 scalar types after lossless JSON decoding.

    curvature_window multiplies by a NumPy volume conversion. Python float
    and NumPy scalar reductions can round differently despite identical
    values. Restore those types before replaying the frozen summary; leave
    scalar means, counts, pressure and the archived bytes unchanged.
    """
    for cadences in row['windows'].values():
        for value in cadences.values():
            for key in list(value):
                if key.endswith('_GPa') and key!='normal_pressure_GPa': value[key]=np.float64(value[key])
            for route in ('energy','virial','analytic'):
                for key in list(value[route]):
                    if key.endswith('_GPa'): value[route][key]=np.float64(value[route][key])
    return row


def verify(folder,recompute=True):
    evidence=read(folder/'evidence.json'); kind=evidence['kind']
    if evidence['artifacts']!=artifacts(folder): raise ValueError('Published artifacts changed')
    for name,sha in evidence['helpers_sha256'].items():
        if digest(ROOT/name)!=sha: raise ValueError('Published analysis helper changed: '+name)
    report=read(folder/'analysis.json.gz'); proof=read(folder/'raw-verification.json.gz'); env=read(folder/'environment.json')
    p,cases,settings,windows=definitions(kind)
    if env['protocol']!=p: raise ValueError('Published protocol changed')
    analysis_sha=hashlib.sha256(gzip.decompress((folder/'analysis.json.gz').read_bytes())).hexdigest()
    if (not proof['passed'] or proof['cases']!=len(cases) or not proof.get('independent_statistics')
            or proof['inputs']['analysis_sha256']!=analysis_sha
            or proof['inputs']['environment_sha256']!=digest(folder/'environment.json')
            or proof['program_sha256']!=digest(ROOT/'benchmarks/verify_copper_precision.py')):
        raise ValueError('Complete independent private raw/statistical proof required')
    checked={case_id(r['case'],kind):r for r in proof['records']}
    if set(checked)!={case_id(c,kind) for c in cases}: raise ValueError('Verified cohort identities differ')
    receipts={}; originals=0; observations=0; records=[]; subset=[]
    from benchmarks.verify_copper_precision import verify_case
    for c in cases:
        ident=case_id(c,kind); receipt_path=folder/'receipts'/(ident+'.json.gz')
        payload=gzip.decompress(receipt_path.read_bytes()); receipt=json.loads(payload); receipts[ident]=receipt
        if (receipt['case']!=c or not receipt['passed'] or hashlib.sha256(payload).hexdigest()!=checked[ident]['receipt_sha256']):
            raise ValueError('Published receipt differs from verified originals: '+ident)
        originals+=len(receipt.get('original_compressed_sha256',{}))
        if c['ensemble']=='NVT':
            entry=report['cases'][ident]; path=folder/entry['path']
            if digest(path)!=entry['sha256']: raise ValueError('Case observations changed: '+ident)
            row=read(path)
            if row['case']!=c or row['source_receipt_sha256']!=checked[ident]['receipt_sha256']:
                raise ValueError('Case observations do not belong to verified parent: '+ident)
            records.append(restore_curvature_scalars(row)); observations+=len(row['observations'])
        if selected(c,kind):
            verify_case(folder/'selected-raw'/ident,c,settings,c.get('engine')!='native',
                folder/report['cases'][ident]['path'],windows)
            subset.append(ident)
    if kind=='main':
        for c in cases:
            if c['ensemble']=='NVT' and receipts[c['name']]['parent_receipt_sha256']!=checked[c['parent']]['receipt_sha256']:
                raise ValueError('NPT parent linkage changed')
    if subset!=evidence['full_raw_cases']: raise ValueError('Declared raw subset differs')
    if recompute:
        if kind=='main':
            from benchmarks.copper_precision_analysis import summarize
            repeated=summarize(records,p)
        else:
            from benchmarks.copper_native_precision_analysis import summarize
            repeated=summarize(records)
        if any(report[k]!=v for k,v in repeated.items()): raise ValueError('Parent-inference reanalysis differs')
    return dict(passed=True,kind=kind,parent_inference_reanalysis=recompute,
        cases_with_complete_receipts=len(cases),analysis_cases=len(records),saved_configuration_observations=observations,
        complete_raw_cases_verified=subset,original_compressed_hashes_retained=originals,
        full_raw_public=False,full_raw_verified_locally=True,analysis_sha256=analysis_sha,
        evidence_sha256=digest(folder/'evidence.json'),publisher_sha256=digest(__file__),
        scope='All parent-level observations and primary inference are public. Full raw dynamics for the '
        'explicit subset are public and independently decoded. The complete raw cohort was verified '
        'locally; missing public raw arrays prevent complete public raw-to-curvature reanalysis. '
        'Parent-inference reanalysis uses the frozen analysis software, not a second force-field implementation.')


def publish(data,analysis,verification,gates,out,kind):
    p,cases,_,_=definitions(kind)
    if any(not path.is_file() for path in (data/'collection.json',analysis/'analysis.json',verification)):
        raise ValueError('Complete collection, analysis and independent verification required before publication')
    collection=read(data/'collection.json'); report=read(analysis/'analysis.json'); proof=read(verification)
    if collection['completed']!=len(cases) or collection.get('failures') or not proof['passed']:
        raise ValueError('Complete fixed-endpoint cohort and verification required')
    if proof['inputs']['analysis_sha256']!=digest(analysis/'analysis.json'):
        raise ValueError('Verification belongs to another analysis')
    if out.exists(): raise ValueError('Publish into a fresh directory; preserve prior evidence')
    out.mkdir(parents=True)
    compressed_copy(analysis/'analysis.json',out/'analysis.json.gz')
    compressed_copy(verification,out/'raw-verification.json.gz')
    compressed_copy(data/'collection.json',out/'collection.json.gz')
    shutil.copy2(data/'environment.json',out/'environment.json'); shutil.copytree(analysis/'cases',out/'cases')
    shutil.copytree(gates,out/'implementation-gates')
    env=read(data/'environment.json')
    helpers={**env['helpers'],**env['runtime'],
        **(report['inputs']['helpers'] if kind=='main' else {})}
    for name in ('benchmarks/publish_copper_precision.py','benchmarks/verify_copper_precision.py'):
        helpers[name]=digest(ROOT/name)
    for name in ('copper-precision-protocol.json','copper-precision-analysis-protocol.json',
            'copper-precision-planning.json')+(() if kind=='main' else ('copper-native-precision-protocol.json',)):
        shutil.copy2((ROOT/'benchmarks/protocols')/name,out/name)
    raw=[]
    for c in cases:
        ident=case_id(c,kind); source=data/'raw'/ident
        compressed_copy(source/'complete.json',out/'receipts'/(ident+'.json.gz'))
        if selected(c,kind):
            shutil.copytree(source,out/'selected-raw'/ident); raw.append(ident)
    for name in ('recovery-verification.json',):
        if (data/name).exists(): shutil.copy2(data/name,out/name)
    text=('# Copper '+kind+' precision evidence\n\n'
        'This archive contains the complete fixed cohort of per-parent analyses and receipts. '
        '`analysis.json.gz` and `collection.json.gz` decompress to the original reports byte for byte. '
        'The complete private raw-record/statistical check is `raw-verification.json.gz`.\n\n'
        'Full source/native raw records are public only for:\n\n'+''.join('- `'+name+'`\n' for name in raw)+'\n'
        'All other full raw scalar series, coordinates, logs and checkpoints remain retained locally '
        'with the hashes in `receipts/`. This archive supports complete parent-inference reanalysis '
        'and independent decoding of its explicit raw subset. It does not provide complete public '
        'raw-to-curvature reanalysis. Native and source companion arms reuse the same sixteen new '
        'warm NPT parents; do not count them as extra independent preparations.\n\n'
        'Verify from the identified source checkout with:\n\n```bash\n'
        'python -m benchmarks.publish_copper_precision verify --out '+
        (str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out))+'\n```\n')
    (out/'README.md').write_text(text,encoding='ascii')
    write_json(out/'evidence.json',dict(kind=kind,artifacts=artifacts(out),helpers_sha256=helpers,
        full_raw_cases=raw,full_raw_public=False,publisher_sha256=digest(__file__)))
    result=verify(out); write_json(out/'publication-verification.json',result)
    return result


def archive(data,out):
    """Keep every original, including interrupted attempts, outside Git."""
    if out.exists(): raise ValueError('Fresh raw archive required')
    if not (data/'collection.json').exists(): raise ValueError('Complete collection required')
    with tarfile.open(out,'w') as stream: stream.add(data,arcname=data.name)
    value=hashlib.sha256()
    with out.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): value.update(block)
    receipt=dict(file=out.name,bytes=out.stat().st_size,sha256=value.hexdigest(),
        scope='Complete local raw collection including retained interrupted attempts; not uploaded or publicly downloadable.')
    write_json(out.with_suffix(out.suffix+'.json'),receipt); return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('action',choices=('publish','verify','archive'))
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--data',type=Path)
    parser.add_argument('--analysis',type=Path); parser.add_argument('--verification',type=Path)
    parser.add_argument('--gates',type=Path); parser.add_argument('--kind',choices=('main','native'))
    args=parser.parse_args()
    if args.action=='verify': print(json.dumps(verify(args.out.resolve()),indent=2))
    elif args.action=='archive':
        if args.data is None: parser.error('--data required')
        print(json.dumps(archive(args.data.resolve(),args.out.resolve()),indent=2))
    else:
        if any(getattr(args,k) is None for k in ('data','analysis','verification','gates','kind')):
            parser.error('--data, --analysis, --verification, --gates and --kind required')
        print(json.dumps(publish(args.data.resolve(),args.analysis.resolve(),args.verification.resolve(),
            args.gates.resolve(),args.out.resolve(),args.kind),indent=2))
