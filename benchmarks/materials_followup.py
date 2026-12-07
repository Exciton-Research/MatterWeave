#!/usr/bin/env python3
"""Collect fixed fresh precision cohorts and refined salt thermal continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import IsotropicNPT, PPPM
from benchmarks import materials_campaign as campaign
from benchmarks.materials_controls import final_arguments
from benchmarks.system_studies import KB, ROOT, digest, write_json

PRECISION = ROOT/'benchmarks/materials-precision-protocol.json'
SALT = ROOT/'benchmarks/materials-salt-thermal-protocol.json'
BUILD_SYSTEM = campaign.build_system


def salt_arguments(source, target):
    protocol = json.loads(SALT.read_text())['salt']
    f, args = final_arguments(source)
    # The crystal cell has eight ions per conventional unit cell.
    side = round((len(f.positions)/8)**(1/3))
    terms = tuple(replace(t, mesh=(protocol['mesh_per_side']*side,)*3)
                  if isinstance(t, PPPM) else t for t in args['potentials'])
    args.update(potentials=terms, npt=IsotropicNPT(KB*target,
        protocol['pressure_bar']/1.6021765e6, protocol['tdamp'], protocol['pdamp'],
        tchain=3, pchain=3, extra_dof=3))
    return args, dict(source_checkpoint_sha256=digest(source), source_case=source.parent.name,
        parent_age_ps=8., reset='Preserved positions, velocities and cell; fresh thermostat/piston chains; no velocity rescaling.')


def jobs(out, si_potential, parents):
    protocol = json.loads(PRECISION.read_text()); result = []
    for family in ('polymer', 'silicon', 'argon'):
        p = protocol[family]; seeds = protocol['seeds'][:protocol['design'][family]['seed_count']]
        for side, target, seed in product(reversed(p['sides']), p['temperatures'], seeds):
            result.append(dict(kind='fresh', family=family, side=side, target=target, seed=seed,
                variant='base', out=str(out), si_potential=str(si_potential), parents=str(parents)))
    p = json.loads(SALT.read_text())
    salt = [dict(kind='salt', family='salt', side=side, target=target, seed=seed,
            variant='fine', out=str(out), si_potential=str(si_potential), parents=str(parents))
            for side, target, seed in product(reversed(p['salt']['sides']),p['salt']['temperatures'],p['seeds'])]
    # Launch the costly cells first; completion order never selects parents.
    cost = {('salt',4):100,('polymer',8):80,('silicon',3):60,
            ('salt',3):50,('silicon',2):40,('polymer',4):20,('argon',3):10}
    return sorted(salt+result,key=lambda j:-cost[(j['family'],j['side'])])


def collect(job):
    protocol = SALT if job['kind'] == 'salt' else PRECISION
    campaign.PROTOCOL = protocol
    campaign.build_system = BUILD_SYSTEM
    source = None
    if job['kind'] == 'salt':
        source = Path(job['parents'])/campaign.name_of('salt',job['side'],job['target'],job['seed'])/'final-checkpoint.npz'
        def continuing(*args, **kwargs):
            return salt_arguments(source, job['target'])
        campaign.build_system = continuing
    name = campaign.name_of(job['family'],job['side'],job['target'],job['seed'],job['variant'])
    folder = Path(job['out'])/name
    if (folder/'summary.json').exists():
        saved = json.loads((folder/'summary.json').read_text())
        if saved.get('driver_sha256') != digest(__file__):
            raise ValueError('Existing follow-up uses a different driver')
    print(json.dumps(dict(started=name,protocol_sha256=digest(protocol))),flush=True)
    result = campaign.collect((job['family'],job['side'],job['target'],job['seed'],job['variant'],
                               job['out'],job['si_potential']))
    note = json.loads((folder/'summary.json').read_text())
    note.update(driver_sha256=digest(__file__), protocol_kind=job['kind'])
    write_json(folder/'summary.json',note)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--parents',type=Path,required=True)
    parser.add_argument('--si-potential',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--family',choices=('all','argon','polymer','silicon','salt'),default='all')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    tasks=[j for j in jobs(args.out.resolve(),args.si_potential.resolve(),args.parents.resolve())
           if args.family in ('all',j['family'])]
    identity=args.out/'environment.json'
    if not identity.exists():
        parents={}
        for job in tasks:
            if job['kind']!='salt': continue
            name=campaign.name_of('salt',job['side'],job['target'],job['seed'])
            folder=args.parents/name; checkpoint=folder/'final-checkpoint.npz'
            sha=digest(checkpoint)
            if sha!=json.loads((folder/'summary.json').read_text())['artifacts']['final-checkpoint.npz']:
                raise ValueError('Original salt checkpoint changed: '+name)
            parents[name]=sha
        write_json(identity,dict(base_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            python=platform.python_version(),numpy=np.__version__,workers=args.workers,
            protocols={p.name:digest(p) for p in (PRECISION,SALT)},
            programs={str(p.relative_to(ROOT)):digest(p) for p in
                (Path(__file__),ROOT/'benchmarks/materials_campaign.py',ROOT/'benchmarks/materials_controls.py',ROOT/'benchmarks/system_studies.py')},
            native_modules={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'matterweave').glob('*.py'))},parent_checkpoints=parents,jobs=tasks))
    else:
        note=json.loads(identity.read_text())
        for name,sha in note['programs'].items():
            if digest(ROOT/name)!=sha: raise ValueError('Registered producer changed: '+name)
        for name,sha in note['protocols'].items():
            if digest(ROOT/'benchmarks'/name)!=sha: raise ValueError('Registered protocol changed')
    failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(collect,j):j for j in tasks}
        for future in as_completed(pending):
            try: print(json.dumps(future.result()),flush=True)
            except Exception as error:
                job=pending[future]; name=campaign.name_of(job['family'],job['side'],job['target'],job['seed'],job['variant'])
                failure=dict(case=name,error=repr(error));failures.append(failure)
                write_json(args.out/(name+'.failed.json'),failure);print(json.dumps(failure),flush=True)
    if failures: raise RuntimeError('Follow-up failures retained: '+str(len(failures)))


if __name__=='__main__':
    main()
