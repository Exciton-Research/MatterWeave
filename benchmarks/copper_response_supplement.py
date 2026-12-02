#!/usr/bin/env python3
"""Submit eight already-declared later cases to spare local worker slots.

This changes scheduling only. The canonical collector can reproduce the
entire cohort without this optional coordinator, using any worker count.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import subprocess

from benchmarks.copper_response import ROOT,PROTOCOL,cases,job
from benchmarks.research_followup import digest,write_json


def selection(p):
    return [c for c in cases(p) if c['model']=='mishin' and c['variant']=='long' and
        c['replica']>=5 and not (c['replica']==5 and c['phase']=='strain' and c['amount']<0)]


def submit(out,lmp):
    environment=json.loads((out/'environment.json').read_text());p=environment['settings']
    if p!=json.loads(PROTOCOL.read_text()) or environment['lammps_sha256']!=digest(lmp):
        raise ValueError('use the unchanged active experiment and source executable')
    for name,expected in {**environment['dependencies'],**environment['runtime_sha256']}.items():
        if digest(ROOT/name)!=expected:raise ValueError('frozen producer changed: '+name)
    relative=str(Path(__file__).relative_to(ROOT))
    if subprocess.check_output(['git','show','HEAD:'+relative],cwd=ROOT)!=(ROOT/relative).read_bytes():
        raise ValueError('commit the coordinator before submission')
    plan=selection(p)
    if len(plan)!=8 or any((out/'raw'/c['name']).exists() for c in plan):
        raise ValueError('all eight selected later cases must be unclaimed')
    receipt=out/'supplementary-execution.json'
    if receipt.exists():raise ValueError('supplementary submission already recorded')
    stamp=dict(coordinator_sha256=digest(__file__),environment_sha256=digest(out/'environment.json'),
        cases=[c['name'] for c in plan],workers=8,
        note='Eight later cases from the unchanged 120-case plan; no new trajectories, parents or physical settings. Primary queued jobs reuse completed receipts.')
    write_json(receipt,dict(stamp,status='running'));results=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(job,str(out),p,c,str(lmp)):c for c in plan}
        for future in as_completed(futures):
            case=futures[future]
            try:
                record=future.result();result=dict(name=case['name'],status='completed',receipt_sha256=digest(out/'raw'/case['name']/'complete.json'))
            except Exception as exc:
                result=dict(name=case['name'],status='failed',error=str(exc))
            results.append(result);print(json.dumps(result),flush=True)
    write_json(receipt,dict(stamp,status='completed' if all(r['status']=='completed' for r in results) else 'failed',results=results))
    if any(r['status']!='completed' for r in results):raise ValueError('supplementary submission failure retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--lmp',type=Path,required=True);args=parser.parse_args();submit(args.out.resolve(),args.lmp.resolve())
