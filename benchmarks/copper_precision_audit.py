#!/usr/bin/env python3
"""Independently audit completed copper cases while fixed production continues.

This read-only consumer does not aggregate scientific contrasts or change a
producer, endpoint, seed or criterion. Final cohort verification remains
mandatory even after all per-case audits finish.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from benchmarks import copper_precision as main,copper_native_precision as companion
from benchmarks.copper_precision_analysis import registration
from benchmarks.research_followup import digest,write_json
from benchmarks.verify_copper_precision import verify_case

ROOT=main.ROOT


def atomic(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp'); temporary.write_bytes(payload); temporary.replace(path)


def json_bytes(value): return (json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode('ascii')


def inputs(base):
    md=base/'copper-precision'; ma=base/'copper-precision-analysis'
    nd=base/'copper-native-precision'; na=base/'copper-native-precision-analysis'
    p,ap=registration(md); cp=json.loads(companion.PROTOCOL.read_text()); env=json.loads((nd/'environment.json').read_text())
    if env['protocol']!=cp: raise ValueError('Registered native companion changed')
    helpers={}
    for path in (md/'environment.json',ma/'environment.json',nd/'environment.json',na/'environment.json'):
        stamp=json.loads(path.read_text())
        for mapping in ('helpers','runtime'):
            for name,sha in stamp.get(mapping,{}).items():
                if name in helpers and helpers[name]!=sha: raise ValueError('Inconsistent registered helper: '+name)
                helpers[name]=sha
    for name in ('benchmarks/verify_copper_precision.py','benchmarks/copper_precision_audit.py'):
        helpers[name]=digest(ROOT/name)
    items={}
    for cohort,data,analysis,cases,settings,windows in (
            ('main',md,ma,main.parents(p)+main.branches(p),p,ap['windows_ps']),
            ('companion',nd,na,companion.cases(cp),companion.settings(cp),cp['windows_ps'])):
        for c in cases:
            suffix=c['name'] if cohort=='main' else c['engine']+'/'+c['name']; ident=cohort+'/'+suffix
            items[ident]=dict(case=c,folder=str(data/'raw'/suffix),settings=settings,windows=windows,
                analysis=str(analysis/'cases'/(suffix+'.json.gz')) if c['ensemble']=='NVT' else None)
    parents={c['name'] for c in main.parents(p)}
    if len(items)!=672 or len(parents)!=64 or any(i['case'].get('parent') not in parents
            for i in items.values() if i['case']['ensemble']=='NVT'):
        raise ValueError('Exact registered cases and parent linkage required')
    stamp=dict(helpers_sha256=helpers,python=sys.version,numpy=np.__version__,
        input_environment_sha256={str(path):digest(path) for path in
            (md/'environment.json',ma/'environment.json',nd/'environment.json',na/'environment.json')})
    return items,stamp


def bindings(item):
    return dict(receipt_sha256=digest(Path(item['folder'])/'complete.json'),
        analysis_sha256=digest(item['analysis']) if item['analysis'] else None)


def ready(item):
    paths=[Path(item['folder'])/'complete.json']+([Path(item['analysis'])] if item['analysis'] else [])
    return all(p.is_file() and time.time()-p.stat().st_mtime>=2 for p in paths)


def retain(out,ident,result,item,stamp,imported=None):
    value=dict(result=result,inputs=bindings(item),verifier_sha256=stamp['helpers_sha256']['benchmarks/verify_copper_precision.py'],
        auditor_sha256=digest(__file__),imported_parent_preflight=imported)
    target=out/'cases'/(ident+'.json.gz'); payload=gzip.compress(json_bytes(value),mtime=0)
    if target.exists() and target.read_bytes()!=payload: raise ValueError('Refuse changed retained audit: '+ident)
    atomic(target,payload); return value


def audit(out,ident,item,stamp):
    before=bindings(item)
    if item['analysis']:
        row=json.loads(gzip.decompress(Path(item['analysis']).read_bytes()))
        if row['case']!=item['case'] or row['source_receipt_sha256']!=before['receipt_sha256']:
            raise ValueError('Completed analysis belongs to a different trajectory')
    result=verify_case(item['folder'],item['case'],item['settings'],item['case'].get('engine')!='native',
        item['analysis'],item['windows'])
    if bindings(item)!=before: raise ValueError('Input changed during independent audit')
    return retain(out,ident,result,item,stamp)


def run(base,out,workers,watch,resume,parent_verification):
    items,stamp=inputs(base)
    stamp['parent_preflight_sha256']=digest(parent_verification) if parent_verification is not None else None
    for name,sha in stamp['helpers_sha256'].items():
        if digest(ROOT/name)!=sha or subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
            raise ValueError('Committed unchanged audit programs required: '+name)
    if out.exists():
        if not resume or json.loads((out/'environment.json').read_text())!=stamp:
            raise ValueError('Fresh output or identical explicit resume required')
    else: out.mkdir(parents=True); write_json(out/'environment.json',stamp)
    done={}; previous=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
    manifest=previous.get('case_audits_sha256',{})
    for ident,item in items.items():
        path=out/'cases'/(ident+'.json.gz')
        if ident in manifest:
            if digest(path)!=manifest[ident]: raise ValueError('Retained audit bytes changed: '+ident)
            row=json.loads(gzip.decompress(path.read_bytes()))
            if (row['inputs']!=bindings(item) or row['result']['case']!=item['case']
                    or row['verifier_sha256']!=stamp['helpers_sha256']['benchmarks/verify_copper_precision.py']
                    or row['auditor_sha256']!=digest(__file__)):
                raise ValueError('Previously audited inputs changed: '+ident)
            done[ident]=row
    if parent_verification is not None:
        proof=json.loads(parent_verification.read_text()); source_sha=digest(parent_verification)
        expected={ident for ident,item in items.items() if item['case']['ensemble']=='NPT'}
        identities={'main/'+r['case']['name'] for r in proof['records']}
        if (not proof['passed'] or proof['cases']!=64 or len(proof['records'])!=64 or identities!=expected
                or proof['program_sha256']!=stamp['helpers_sha256']['benchmarks/verify_copper_precision.py']
                or proof['inputs']['environment_sha256']!=digest(base/'copper-precision/environment.json')):
            raise ValueError('Exact current independent parent preflight required')
        for result in proof['records']:
            ident='main/'+result['case']['name']; item=items[ident]
            if result['receipt_sha256']!=bindings(item)['receipt_sha256']: raise ValueError('Preflight parent changed')
            if ident not in done: done[ident]=retain(out,ident,result,item,stamp,source_sha)
    pending={ident:item for ident,item in items.items() if ident not in done}; futures={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                for name,sha in stamp['helpers_sha256'].items():
                    if digest(ROOT/name)!=sha: raise ValueError('Frozen audit input changed: '+name)
                for ident,item in list(pending.items()):
                    if len(futures)>=workers*2: break
                    if not ready(item): continue
                    futures[pool.submit(audit,out,ident,item,stamp)]=ident; del pending[ident]
                for future in [f for f in futures if f.done()]:
                    ident=futures.pop(future); done[ident]=future.result(); print('Audited '+ident,flush=True)
                results=[r['result'] for r in done.values()]
                status=dict(status='per_case_audit_complete' if len(done)==len(items) else 'partial_per_case_audit',
                    complete=len(done)==len(items),planned_cases=len(items),verified_cases=len(done),
                    scalar_rows_checked=sum(r['scalar_rows'] for r in results),
                    source_coordinate_frames_decoded=sum((r['coordinates'] or {}).get('frames',0) for r in results),
                    native_terminal_checkpoints_checked=sum(r['native_checkpoint'] is not None for r in results),
                    input_environment_sha256=digest(out/'environment.json'),time=datetime.now(timezone.utc).isoformat(),
                    case_audits_sha256={ident:digest(out/'cases'/(ident+'.json.gz')) for ident in sorted(done)},
                    full_cohort_statistics_verified=False,scientific_resolution_claimed=False,
                    scope='Read-only, per-completed-case raw/estimator checks. Imported parent preflight '
                    'checks retain their original proof hash. No additional trajectories or independent parents. '
                    'This partial record does not replace final complete raw/statistical verification.')
                atomic(out/'status.json',json_bytes(status))
                if len(done)==len(items) or not watch and not futures and not any(ready(i) for i in pending.values()): return status
                if pending or futures: time.sleep(5)
        except Exception as error:
            atomic(out/'failure.json',json_bytes(dict(error=str(error),traceback=traceback.format_exc(),
                verified_cases=len(done),failed_case=ident if 'ident' in locals() else None)))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--base',type=Path,default=ROOT/'build')
    parser.add_argument('--out',type=Path,default=ROOT/'build/copper-precision-continuous-audit')
    parser.add_argument('--parent-verification',type=Path); parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--watch',action='store_true'); parser.add_argument('--resume',action='store_true'); args=parser.parse_args()
    if args.workers<1: parser.error('Positive worker count required')
    print(json.dumps(run(args.base.resolve(),args.out.resolve(),args.workers,args.watch,args.resume,
        args.parent_verification.resolve() if args.parent_verification else None),indent=2))
