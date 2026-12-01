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
PROTOCOL=ROOT/'paper/confirmation-protocol.json'


def settings_for(particles):
    protocol=json.loads(PROTOCOL.read_text())
    if particles not in protocol['particle_counts']:raise ValueError('particle count is outside the frozen protocol')
    settings=dict(protocol)
    settings.update(particles=particles,seed_base=protocol['seed_base']+protocol['particle_seed_spacing']*protocol['particle_counts'].index(particles),
                    refined=True,smoke=False,radial_distribution=dict(bins=50,radius_range=[0.,2.5],coordination_radius=1.,normalization='finite N: ideal-gas g(r)=1 with N(N-1)/2 pair counts and spherical shell volume/V'))
    return settings


def collect(out,particles,cpu=None):
    if cpu is not None:os.sched_setaffinity(0,{cpu})
    settings=settings_for(particles);digest=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest();out.mkdir(parents=True,exist_ok=True)
    environment=dict(environment=provenance(),settings=settings,protocol_sha256=digest,
                     protocol_commit=subprocess.check_output(['git','log','-1','--format=%H','--','paper/confirmation-protocol.json'],cwd=ROOT,text=True).strip(),
                     program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     collector_sha256=hashlib.sha256((ROOT/'benchmarks/fluid_free_energy.py').read_bytes()).hexdigest())
    frozen=subprocess.check_output(['git','show','HEAD:paper/confirmation-protocol.json'],cwd=ROOT)
    if frozen!=PROTOCOL.read_bytes():raise ValueError('commit the frozen protocol before collection')
    identity=hashlib.sha256(json.dumps({key:environment[key] for key in ('protocol_sha256','program_sha256','collector_sha256','environment')},sort_keys=True).encode()).hexdigest()
    controls=[]
    for replica in range(settings['replicas']):
        folder=out/'replicas'/str(replica);folder.mkdir(parents=True,exist_ok=True);receipt=folder/'complete.json'
        if receipt.exists():
            record=json.loads(receipt.read_text());assert record['collection_identity']==identity
            for name in ('samples.csv','structure.csv'):assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==record[name+'_sha256']
        else:
            controls_for_replica=sample(dict(settings,replica_indices=[replica]),folder)
            record=dict(protocol_sha256=digest,collection_identity=identity,controls=controls_for_replica,
                        **{name+'_sha256':hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('samples.csv','structure.csv')})
            receipt.write_text(json.dumps(record,indent=2)+'\n')
        controls.extend(record['controls'])
    for name in ('samples.csv','structure.csv'):
        with (out/name).open('w',newline='') as destination:
            writer=None;seen=set()
            for replica in range(settings['replicas']):
                with (out/'replicas'/str(replica)/name).open() as source:
                    rows=csv.DictReader(source)
                    if writer is None:writer=csv.DictWriter(destination,fieldnames=rows.fieldnames,lineterminator='\n');writer.writeheader()
                    for row in rows:
                        assert int(row['replica'])==replica
                        key=tuple(row[k] for k in ('timestep_index','replica','window'))+(row['step'] if name=='samples.csv' else row['radius_lower'],)
                        if key in seen:raise ValueError('duplicate observation')
                        seen.add(key);writer.writerow(row)
    environment['ordinary_endpoint_controls']=controls
    (out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    assert hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()==digest,'protocol changed during collection'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--particles',type=int,required=True);parser.add_argument('--cpu',type=int)
    parser.add_argument('--analyze-only',action='store_true');args=parser.parse_args()
    if not args.analyze_only:collect(args.out,args.particles,args.cpu)
    analyze(args.out)


if __name__=='__main__':main()
