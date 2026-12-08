#!/usr/bin/env python3
"""Collect a frozen fresh-seed fluid protocol with durable replica outputs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

from benchmarks.fluid_free_energy import analyze,sample
from benchmarks.reference_throughput import provenance

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'benchmarks/protocols/confirmation-protocol.json'


def settings_for(particles):
    protocol=json.loads(PROTOCOL.read_text())
    if particles not in protocol['particle_counts']:raise ValueError('particle count is outside the frozen protocol')
    settings=dict(protocol)
    settings.update(particles=particles,seed_base=protocol['seed_base']+protocol['particle_seed_spacing']*protocol['particle_counts'].index(particles),
                    refined=True,smoke=False,radial_distribution=dict(bins=50,radius_range=[0.,2.5],coordination_radius=1.,normalization='finite N: ideal-gas g(r)=1 with N(N-1)/2 pair counts and spherical shell volume/V'))
    return settings


def collection_identity(environment):
    # Affinity may differ on recovery; retain the actual original affinity in
    # each worker's metadata. Numerical environment and physical input must agree.
    record={key:environment[key] for key in ('protocol_sha256','program_sha256','collector_sha256','replica','settings')}
    record['runtime']={key:environment['environment'][key] for key in ('module_sha256','python','numpy','threads','cpu_model','platform')}
    return hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()


def verify_replica(folder,expected_identity=None):
    record=json.loads((folder/'complete.json').read_text());environment=json.loads((folder/'environment.json').read_text())
    identity=collection_identity(environment)
    if record['collection_identity']!=identity or (expected_identity is not None and identity!=expected_identity):raise ValueError('completed replica has a different collection identity')
    for name in ('samples.csv','structure.csv'):
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=record[name+'_sha256']:raise ValueError('completed replica digest differs: '+name)
    return record,environment


def collect(out,particles,cpu=None,replica=None):
    if cpu is not None:os.sched_setaffinity(0,{cpu})
    settings=settings_for(particles);digest=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest();out.mkdir(parents=True,exist_ok=True)
    frozen=subprocess.check_output(['git','show','HEAD:benchmarks/protocols/confirmation-protocol.json'],cwd=ROOT)
    if frozen!=PROTOCOL.read_bytes():raise ValueError('commit the frozen protocol before collection')
    common=dict(environment=provenance(),settings=settings,protocol_sha256=digest,
                protocol_commit=subprocess.check_output(['git','log','-1','--format=%H','--','benchmarks/protocols/confirmation-protocol.json'],cwd=ROOT,text=True).strip(),
                program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                collector_sha256=hashlib.sha256((ROOT/'benchmarks/fluid_free_energy.py').read_bytes()).hexdigest())
    indices=range(settings['replicas']) if replica is None else [replica]
    for index in indices:
        if not 0<=index<settings['replicas']:raise ValueError('replica index is outside the frozen protocol')
        folder=out/'replicas'/str(index);folder.mkdir(parents=True,exist_ok=True)
        environment=dict(common,replica=index);identity=collection_identity(environment)
        if (folder/'complete.json').exists():verify_replica(folder,identity)
        else:
            (folder/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
            controls=sample(dict(settings,replica_indices=[index]),folder)
            record=dict(collection_identity=identity,controls=controls,
                        **{name+'_sha256':hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('samples.csv','structure.csv')})
            (folder/'complete.json').write_text(json.dumps(record,indent=2)+'\n')
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()!=digest:raise ValueError('protocol changed during collection')


def merge(out,particles):
    settings=settings_for(particles);records=[];environments=[]
    for replica in range(settings['replicas']):
        record,environment=verify_replica(out/'replicas'/str(replica))
        if environment['settings']!=settings or environment['replica']!=replica:raise ValueError('replica settings differ')
        if environment['protocol_sha256']!=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest():raise ValueError('replica protocol differs')
        if environments:
            for key in ('program_sha256','collector_sha256','protocol_commit'):
                if environment[key]!=environments[0][key]:raise ValueError('replica source differs')
            for key in ('module_sha256','python','numpy','threads','cpu_model','platform'):
                if environment['environment'][key]!=environments[0]['environment'][key]:raise ValueError('replica runtime differs')
        records.append(record);environments.append(environment)
    for name in ('samples.csv','structure.csv'):
        with (out/name).open('w',newline='') as destination:
            writer=None;seen=set()
            for replica in range(settings['replicas']):
                with (out/'replicas'/str(replica)/name).open() as source:
                    rows=csv.DictReader(source)
                    if writer is None:writer=csv.DictWriter(destination,fieldnames=rows.fieldnames,lineterminator='\n');writer.writeheader()
                    for row in rows:
                        if int(row['replica'])!=replica:raise ValueError('replica observation index differs')
                        key=tuple(row[k] for k in ('timestep_index','replica','window'))+(row['step'] if name=='samples.csv' else row['radius_lower'],)
                        if key in seen:raise ValueError('duplicate observation')
                        seen.add(key);writer.writerow(row)
    environment=dict(environments[0]);environment.pop('replica')
    environment['ordinary_endpoint_controls']=[control for record in records for control in record['controls']]
    environment['workers']=[dict(replica=i,affinity=e['environment']['affinity'],collection_identity=record['collection_identity']) for i,(e,record) in enumerate(zip(environments,records))]
    (out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--particles',type=int,required=True);parser.add_argument('--cpu',type=int);parser.add_argument('--replica',type=int)
    group=parser.add_mutually_exclusive_group();group.add_argument('--analyze-only',action='store_true');group.add_argument('--merge-only',action='store_true');args=parser.parse_args()
    if args.replica is not None and (args.analyze_only or args.merge_only):parser.error('--replica is only for collection')
    if not args.analyze_only and not args.merge_only:collect(args.out,args.particles,args.cpu,args.replica)
    if args.replica is not None:return
    if not args.analyze_only:merge(args.out,args.particles)
    analyze(args.out)


if __name__=='__main__':main()
