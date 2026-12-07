#!/usr/bin/env python3
"""Apply unchanged numerical guards to first-seed follow-up endpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import json
from pathlib import Path
from time import sleep,monotonic

from benchmarks.materials_controls import compare,final_arguments,gradient_error,nve
from benchmarks.materials_followup import PRECISION,SALT
from benchmarks.system_studies import ROOT,digest,write_json


def cases():
    result=[]
    for family in ('salt','silicon','argon','polymer'):
        p=json.loads((SALT if family=='salt' else PRECISION).read_text())
        for side in p[family]['sides']:
            result.append(dict(family=family,side=side,target=p[family]['temperatures'][0],
                seed=p['seeds'][0],variant='fine' if family=='salt' else 'base'))
    return result


def collect(job,production,out,lmp,si_potential,wait):
    family=job['family'];side=job['side']
    name=f'{family}-s{side}-T{job["target"]:g}-r{job["seed"]}-{job["variant"]}'
    parent=production/name;stop=monotonic()+wait
    while not (parent/'summary.json').exists():
        if monotonic()>=stop:raise TimeoutError('Missing completed fixed endpoint '+name)
        sleep(15)
    source=parent/'final-checkpoint.npz';note=json.loads((parent/'summary.json').read_text())
    if digest(source)!=note['artifacts']['final-checkpoint.npz']:raise ValueError('Endpoint changed')
    f,args=final_arguments(source)
    folder=out/name;folder.mkdir(parents=True,exist_ok=False)
    matched=[compare(family,side,args,lmp,si_potential,folder/'source-nve')]
    if family in ('silicon','salt'):
        matched.append(compare(family,side,args,lmp,si_potential,folder/'source-npt',npt=True))
    gradient=gradient_error(args);branches=nve(args,f,family,side,folder)
    p=json.loads((SALT if family=='salt' else PRECISION).read_text())
    result=dict(**job,case=name,source_sha256=digest(source),matched=matched,gradient_error=gradient,nve=branches,
        passed=bool(all(r['passed'] for r in matched+branches) and gradient<p['checks']['gradient_error']))
    write_json(folder/'results.json',result)
    print(json.dumps(dict(case=name,numerical_guards=result['passed'])),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--lmp',type=Path,required=True);parser.add_argument('--si-potential',type=Path,required=True)
    parser.add_argument('--wait',type=float,default=0,help='Maximum seconds to wait for each complete endpoint')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    tasks=cases();identity=dict(program_sha256=digest(__file__),
        controls_program_sha256=digest(ROOT/'benchmarks/materials_controls.py'),
        protocols={p.name:digest(p) for p in (PRECISION,SALT)},lammps_sha256=digest(args.lmp),cases=tasks)
    write_json(args.out/'environment.json',identity)
    # Waiting for different endpoint families can overlap; no partial trajectory is used.
    with ProcessPoolExecutor(max_workers=7) as pool:
        pending=[pool.submit(collect,j,args.production.resolve(),args.out.resolve(),args.lmp.resolve(),
                             args.si_potential.resolve(),args.wait) for j in tasks]
        results=[f.result() for f in as_completed(pending)]
    results.sort(key=lambda r:r['case'])
    write_json(args.out/'results.json',dict(**identity,parents=results,new_independent_parents=0,
        passed=all(r['passed'] for r in results),scope='Endpoint numerical checks with the original tolerances. No thermal parents added.',
        artifacts={str(p.relative_to(args.out)):digest(p) for p in sorted(args.out.rglob('*'))
                   if p.is_file() and p.name!='dump'}))


if __name__=='__main__':main()
