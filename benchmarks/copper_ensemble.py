#!/usr/bin/env python3
"""Collect fresh paired copper parents and all four shear-response corners."""

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_path as prior
from benchmarks.copper_confirmation import initial,metadata,native_row,FIELDS
from benchmarks.copper_confirmation_analysis import verify_case
from benchmarks.copper_temperature import snapshot,strain_state
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest,write_json
from matterweave import IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint
from matterweave.trajectory import write_dump_frame

ROOT=prior.ROOT
PROTOCOL=ROOT/'benchmarks/protocols/copper-ensemble-protocol.json'
HELPERS=('benchmarks/copper_ensemble.py','benchmarks/copper_ensemble_gates.py','benchmarks/protocols/copper-ensemble-protocol.json',
    'benchmarks/copper_path.py','benchmarks/copper_confirmation.py',*prior.HELPERS)


def parents(p):
    return [dict(model=model,campaign=model,side=p['side'],particles=4*p['side']**3,target=target,
        replica=r,seed=spec['seed_base']+100000*index+137*r,ensemble='NPT',phase='parents',
        name=f'cu-ensemble-{model}-N{4*p["side"]**3}-T{target}-r{r}-NPT')
        for r in range(p['replicas']) for model,spec in p['models'].items() for index,target in enumerate(p['temperatures_K'])]


def children(parent,p):
    result=[]
    for target in p['temperatures_K']:
        bath=parent['seed']+(900000 if target==parent['target'] else 1700000)
        for sign in (-1,1,0):
            amount=sign*p['strain']
            result.append(dict(parent,root_name=parent['name'],reference_temperature=parent['target'],
                target=target,ensemble='NVT',phase='branches',mode='simple_xy_shear',amount=amount,
                reference='own_npt_volume' if target==parent['target'] else f'V{parent["target"]}',
                bath_seed=bath,response='strain' if sign else 'fluctuation',
                name=f'cu-ensemble-{parent["model"]}-N{parent["particles"]}-T{target}-V{parent["target"]}-r{parent["replica"]}-{sign:+d}'))
    return result


def cases(p):
    return [c for parent in parents(p) for c in (parent,*children(parent,p))]


def native(folder,state,model,case,s,p):
    ensemble=case['ensemble'];dt=s['dt_ps'];params=s[ensemble.lower()]
    steps=round(params['duration_ps']/dt);observe=round(s['observation_ps']/dt)
    unstrained=ensemble=='NVT' and case['amount']==0
    record=ensemble=='NPT' and case['replica']==0
    coordinate_stride=round(p['configuration_ps']/dt);virial_stride=round(p['virial_ps']/dt)
    options=dict(npt=IsotropicNPT(case['target']*s['units']['kb_eV_per_K'],0.,params['tdamp_ps'],params['pdamp_ps'],
        tchain=3,pchain=3,mtk=True,extra_dof=3)) if ensemble=='NPT' else dict(
        thermostat=Langevin(case['target']*s['units']['kb_eV_per_K'],params['langevin_damp_ps'],case['bath_seed'],zero=True,extra_dof=3))
    meta=metadata(case,s,ensemble);meta.update(model=case['model'],note='Fresh independent copper parent; complete common-window four-corner cohort. No equilibration certificate.')
    write_json(folder/'run.json',meta);saved=[];saved_steps=[];virials=[];started=time.perf_counter()
    with gzip.open(folder/'energies.csv.gz','wt',newline='',encoding='ascii') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(FIELDS)
        dump=gzip.open(folder/'trajectory.dump.gz','wt',encoding='ascii') if record else None
        try:
            for frame in periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                    potentials=(model,),dt=dt,steps=steps,pressure=True,**options):
                if frame.step%observe==0:writer.writerow(native_row(frame,case,s))
                if unstrained and frame.step%virial_stride==0:
                    volume=frame.settings.cell.volume if frame.settings.cell else float(np.prod(frame.settings.box))
                    # Total pressure times volume is potential virial plus kinetic tensor.
                    v=np.asarray(frame.velocities);m=np.asarray(state.masses)
                    virials.append((frame.step,volume,float(frame.pressure_tensor[3]*volume-np.sum(m*v[:,0]*v[:,1])),
                        float(frame.pressure_tensor[1]*volume-np.sum(m*v[:,1]**2))))
                if unstrained and frame.step%coordinate_stride==0:
                    saved.append(np.asarray(frame.positions).copy());saved_steps.append(frame.step)
                if dump and frame.step%coordinate_stride==0:write_dump_frame(dump,frame,frame.forces,frame.settings.box)
        finally:
            if dump:dump.close()
    save_checkpoint(folder/'checkpoint.npz',frame)
    if unstrained:
        np.savez_compressed(folder/'configurations.npz',positions=saved,steps=saved_steps,lengths=state.cell.lengths,
            virials=np.asarray(virials),types=state.types)
    final=snapshot(frame);elapsed=time.perf_counter()-started
    meta.update(status='completed',elapsed_seconds=elapsed);write_json(folder/'run.json',meta)
    return final,elapsed


def job(out,p,case,lmp):
    out=Path(out);folder=out/'raw'/case['name']
    if (folder/'complete.json').exists():return verify_case(folder)
    folder.mkdir(parents=True,exist_ok=False);s=p['settings'];parent_digest=None
    spec=p['models'][case['model']];potential=lammps_potentials()/spec['file']
    if case['ensemble']=='NPT':state=initial(case,s)
    else:
        parent=out/'raw'/case['root_name'];verify_case(parent);parent_digest=digest(parent/'complete.json')
        state=strain_state(parent,case,case['mode'],case['amount'])
        state=replace(state,velocities=np.asarray(state.velocities)*np.sqrt(case['target']/case['reference_temperature']),removed_dof=3)
    np.savez_compressed(folder/'initial.npz',positions=state.positions,velocities=state.velocities,lengths=state.cell.lengths,tilts=state.cell.tilts)
    final,elapsed=native(folder,state,prior.load_model(potential,spec),case,s,p)
    if case['ensemble']=='NPT':
        with gzip.open(folder/'energies.csv.gz','rt') as stream:rows=list(csv.DictReader(stream))
        selected=[float(r['lattice']) for r in rows if s['npt']['discard_ps']<=int(r['step'])*s['dt_ps']<s['npt']['duration_ps']]
        np.savez_compressed(folder/'branch-state.npz',positions=final.positions,velocities=final.velocities,
            lengths=final.cell.lengths,mean_lattice=float(np.mean(selected)))
    seconds=prior.source(folder/'lammps',state,case,s,Path(lmp),potential,spec)
    receipt=dict(case,status='completed',native_seconds=elapsed,source_seconds=seconds,parent_sha256=parent_digest,
        sha256={str(f.relative_to(folder)):digest(f) for f in sorted(folder.rglob('*')) if f.is_file()})
    write_json(folder/'complete.json',receipt);print(json.dumps(dict(name=case['name'],status='completed')),flush=True)
    return receipt


def parent_job(out,p,parent,lmp):
    # A single owner executes the parent and its branches: no overlapping pools.
    return [job(out,p,c,lmp) for c in (parent,*children(parent,p))]


def collect(out,lmp,workers,resume=False,gates=None):
    p=json.loads(PROTOCOL.read_text());out=out.resolve();lmp=lmp.resolve()
    helpers={name:digest(ROOT/name) for name in dict.fromkeys(HELPERS)}
    runtime={str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'matterweave').glob('*.py'))}
    for name in (*helpers,*runtime):
        if subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():raise ValueError('commit frozen producer before collection: '+name)
    for spec in p['models'].values():
        if digest(lammps_potentials()/spec['file'])!=spec['sha256']:raise ValueError('potential changed')
    gate_report=json.loads(gates.read_text())
    if not gate_report['passed'] or len(gate_report['cases'])!=8 or gate_report['protocol_sha256']!=digest(PROTOCOL) or gate_report['runtime_sha256']!=runtime or gate_report['lammps_sha256']!=digest(lmp):
        raise ValueError('eight matching deterministic source gates required')
    stamp=dict(settings=p,dependencies=helpers,runtime_sha256=runtime,lammps_sha256=digest(lmp),gates_sha256=digest(gates))
    if out.exists():
        if not resume or any(json.loads((out/'environment.json').read_text())[k]!=v for k,v in stamp.items()):raise ValueError('fresh output or unchanged explicit resume required')
    else:
        out.mkdir(parents=True);write_json(out/'environment.json',dict(stamp,environment=provenance()))
    failures=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(parent_job,str(out),p,c,str(lmp)):c for c in parents(p)}
        for future in as_completed(futures):
            parent=futures[future]
            try:future.result()
            except Exception as error:
                failure=dict(parent,status='failed',error=str(error));failures.append(failure)
                write_json(out/(parent['name']+'-failure.json'),failure);print(json.dumps(failure),flush=True)
    rows=[]
    for c in cases(p):
        folder=out/'raw'/c['name']
        if (folder/'complete.json').exists():rows.append(verify_case(folder))
    write_json(out/'collection.json',dict(planned=len(cases(p)),completed=len(rows),failed=len(failures),failures=failures,cases=rows))
    if failures or len(rows)!=224:raise ValueError('incomplete fresh cohort; all failures retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--lmp',type=Path,required=True);parser.add_argument('--gates',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=16);parser.add_argument('--resume',action='store_true')
    a=parser.parse_args();collect(a.out,a.lmp,a.workers,a.resume,a.gates)
