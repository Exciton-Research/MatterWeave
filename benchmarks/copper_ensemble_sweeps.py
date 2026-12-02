#!/usr/bin/env python3
"""Compute uniquely owned frozen-configuration sweeps as complete pairs arrive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import time

from benchmarks import copper_ensemble as experiment
from benchmarks.copper_ensemble_case import ANALYSIS_PROTOCOL,HELPERS,analyze_case
from benchmarks.research_followup import digest,write_json


def worker(data,case):
    data=Path(data);path=data/'curvature-cases'/(case['name']+'.json.gz')
    if path.exists():
        report=json.loads(gzip.decompress(path.read_bytes()))
        if report['case']!=case or report['source_case_receipt_sha256']!=digest(data/'raw'/case['name']/'complete.json') or report['helper_sha256']!={name:digest(experiment.ROOT/name) for name in HELPERS}:
            raise ValueError('existing unstrained sweep differs from its frozen inputs')
    else:report=analyze_case(data,case)
    return dict(name=case['name'],status='completed',artifact=str(path.relative_to(data)),sha256=digest(path),
        source_case_sha256=report['source_case_receipt_sha256'],maximum_energy_difference_eV=report['maximum_frozen_energy_difference_eV'],
        maximum_virial_difference_eV=report['maximum_recorded_virial_difference_eV'])


def run(data,workers,wait):
    p=json.loads(experiment.PROTOCOL.read_text());plan=[c for c in experiment.cases(p) if c.get('response')=='fluctuation']
    if len(plan)!=64:raise ValueError('all 64 declared unstrained sweeps required')
    helpers={name:digest(experiment.ROOT/name) for name in (*HELPERS,'benchmarks/copper_ensemble_sweeps.py','benchmarks/copper_ensemble_analysis.py','benchmarks/copper_ensemble_oracle.py','benchmarks/copper_ensemble_statistics.py')}
    for name in helpers:
        if subprocess.check_output(['git','show','HEAD:'+name],cwd=experiment.ROOT)!=(experiment.ROOT/name).read_bytes():
            raise ValueError('commit derivative analysis before collecting sweeps: '+name)
    stamp=dict(helpers_sha256=helpers,analysis_protocol_sha256=digest(ANALYSIS_PROTOCOL),workers=workers,
        production_environment_sha256=digest(data/'environment.json'),
        complete_case_receipts_at_first_start=len(list((data/'raw').glob('*/complete.json'))))
    environment=data/'sweeps-environment.json'
    if environment.exists():
        old=json.loads(environment.read_text())
        if any(old[k]!=stamp[k] for k in ('helpers_sha256','analysis_protocol_sha256','production_environment_sha256')):
            raise ValueError('existing sweep implementation or inputs changed')
    else:write_json(environment,stamp)
    if not wait and not (data/'collection.json').exists():raise ValueError('wait explicitly for production or use a complete cohort')
    pending={};seen=set();rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(rows)<64:
            collection=data/'collection.json'
            if collection.exists():
                result=json.loads(collection.read_text())
                if result['failed'] or result['completed']!=224:raise ValueError('production is incomplete; retain every existing sweep')
            for case in plan:
                path=data/'raw'/case['name']/'complete.json'
                if case['name'] not in seen and path.exists() and time.time()-path.stat().st_mtime>1:
                    seen.add(case['name']);pending[pool.submit(worker,str(data),case)]=case
            for future in list(pending):
                if not future.done():continue
                case=pending.pop(future)
                try:row=future.result()
                except Exception as error:
                    row=dict(name=case['name'],status='failed',error=str(error));write_json(data/(case['name']+'-curvature-failure.json'),row)
                rows.append(row);print(json.dumps(row),flush=True)
            if len(rows)<64:time.sleep(5)
    report=dict(planned=64,completed=sum(r['status']=='completed' for r in rows),failed=sum(r['status']!='completed' for r in rows),
        cases=rows,environment_sha256=digest(environment))
    write_json(data/'curvature-collection.json',report)
    if report['failed']:raise ValueError('frozen-configuration sweep failed; outcomes retained')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();r=run(args.data.resolve(),args.workers,args.wait);print('Completed all',r['completed'],'unstrained sweeps.')
