#!/usr/bin/env python3
"""Collect the separately registered native/source warm-state confirmation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from benchmarks import copper_precision as main
from benchmarks.copper_sampling import FIELDS, native_values
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave.checkpoint import restart, save_checkpoint

ROOT=main.ROOT
PROTOCOL=ROOT/'benchmarks/protocols/copper-native-precision-protocol.json'
HELPERS=('benchmarks/copper_native_precision.py','benchmarks/copper_native_precision_analysis.py',
    'benchmarks/protocols/copper-native-precision-protocol.json',*main.HELPERS,
    'benchmarks/copper_ensemble_curvature.py','benchmarks/copper_mechanism.py',
    'benchmarks/copper_sampling_analysis.py','benchmarks/copper_precision_analysis.py')


def settings(p):
    result=json.loads(json.dumps(p['main_protocol_snapshot']))
    result['dt_ps']=p['dt_ps']; result['nvt']['duration_ps']=p['duration_ps']
    result['scalar_ps']=p['scalar_ps']; result['configuration_ps']=p['configuration_ps']
    result['case_timeout_seconds']=p['source_timeout_seconds']
    return result


def cases(p):
    bases=[c for c in main.branches(p['main_protocol_snapshot']) if c['model']=='mishin' and
        c['state']=='C' and c['side']==6 and c['sampler']=='langevin' and c['gamma']==0]
    if [c['replica'] for c in bases]!=list(range(16)): raise ValueError('All sixteen warm parents required')
    return [dict(c,engine=engine,dt_ps=p['dt_ps'],name=f"warm-N864-dt0.002-r{c['replica']}")
        for c in bases for engine in ('lammps','native')]


def state_for(case,p):
    folder=ROOT/p['main_data']/'raw'/case['parent']; receipt=main.verify_case(folder)
    if digest(folder/'complete.json')!=p['parent_receipt_sha256'][case['parent']]:
        raise ValueError('Reference-cell parent changed')
    return main.initial(case,settings(p),receipt['mean_lattice_A'])


def native(folder,state,case,p):
    s=settings(p); dt=p['dt_ps']; scalar=round(p['scalar_ps']/dt); coords=round(p['configuration_ps']/dt)
    positions=[]; steps=[]; elapsed=[]; started=time.perf_counter(); count=0
    with gzip.open(folder/'energies.csv.gz','wt',encoding='ascii',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n'); writer.writerow(FIELDS)
        for frame in main.native_frames(state,case,s,round(p['duration_ps']/dt)):
            if time.perf_counter()-started>p['native_timeout_seconds']: raise TimeoutError('Fixed resource limit; partial output retained')
            if frame.step%scalar==0:
                writer.writerow(native_values(frame,frame.step*dt,s)); count+=1
            if frame.step%coords==0:
                positions.append(np.asarray(frame.positions).copy()); steps.append(frame.step); elapsed.append(frame.step*dt)
    if frame.step!=round(p['duration_ps']/dt) or count!=round(p['duration_ps']/p['scalar_ps'])+1:
        raise ValueError('Incomplete native trajectory')
    save_checkpoint(folder/'checkpoint.npz',frame)
    np.savez_compressed(folder/'configurations.npz',positions=positions,steps=steps,elapsed_ps=elapsed,
        lengths=state.cell.lengths,types=state.types)
    return count


def metadata(case,p,status):
    units=dict(temperature='K',potential='eV',kinetic='eV',volume='A^3',wxy='eV',wyy='eV')
    units.update({key:'GPa' for key in ('pxx','pyy','pzz','pxy','pxz','pyz')})
    return dict(status=status,case=case,dt=p['dt_ps'],time_unit='ps',units=units,
        note='Companion warm-state confirmation; reuses all sixteen new main-cohort warm reference-cell parents, not additional parents across cohorts.')


def job(out,case,p,lmp):
    folder=Path(out)/'raw'/case['engine']/case['name']
    if (folder/'complete.json').exists(): return main.verify_case(folder)
    folder.mkdir(parents=True,exist_ok=False); state=state_for(case,p); started=time.perf_counter()
    write_json(folder/'run.json',metadata(case,p,'running'))
    np.savez_compressed(folder/'initial.npz',positions=state.positions,velocities=state.velocities,
        lengths=state.cell.lengths,tilts=state.cell.tilts)
    extra={}
    if case['engine']=='native': native(folder,state,case,p)
    else:
        _,error,originals=main.source_run(folder,state,case,settings(p),Path(lmp))
        extra=dict(maximum_initial_field_difference=error,original_compressed_sha256=originals)
    write_json(folder/'run.json',metadata(case,p,'completed'))
    receipt=dict(case=case,passed=True,seconds=time.perf_counter()-started,
        parent_receipt_sha256=p['parent_receipt_sha256'][case['parent']],**extra,
        sha256={f.name:digest(f) for f in sorted(folder.iterdir()) if f.is_file()})
    write_json(folder/'complete.json',receipt)
    print(json.dumps(dict(completed=case['name'],engine=case['engine'],seconds=receipt['seconds'])),flush=True)
    return receipt


def parent_job(out,case,p,lmp):
    return [job(out,dict(case,engine=engine),p,lmp) for engine in ('lammps','native')]


def fingerprints(lmp,p):
    return dict(protocol=p,lammps_sha256=digest(lmp),helpers={name:digest(ROOT/name) for name in HELPERS},
        runtime={str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'matterweave').glob('*.py'))},
        main_environment_sha256=digest(ROOT/p['main_data']/'environment.json'))


def gate(out,lmp):
    p=json.loads(PROTOCOL.read_text()); out.mkdir(parents=True,exist_ok=False)
    case=cases(p)[0]; state=state_for(case,p); s=settings(p)
    frames=list(main.native_frames(state,case,s,80)); save_checkpoint(out/'checkpoint.npz',frames[37])
    for a,b in zip(restart(out/'checkpoint.npz',steps=43,pressure=True),frames[37:],strict=True):
        for key in ('positions','velocities','forces','pressure_tensor'):
            if not np.array_equal(getattr(a,key),getattr(b,key)): raise ValueError('Native Langevin continuation differs')
        if a.potential_energy!=b.potential_energy or a.kinetic_energy!=b.kinetic_energy:
            raise ValueError('Native continuation energy differs')
    source=out/'source'; source.mkdir()
    _,error,_=main.source_run(source,state,case,s,lmp,duration=.2)
    write_json(out/'results.json',dict(passed=True,exact_native_restart=True,
        observed_native_steps=80,maximum_initial_field_difference=error,**fingerprints(lmp,p),
        scope='Exact 80-step native Langevin checkpoint trace and matched source initial fields at 2 fs. Different engine random streams; no matched stochastic trace claim. Excluded from inference.'))


def collect(out,lmp,gates,workers,resume=False):
    p=json.loads(PROTOCOL.read_text()); stamp=fingerprints(lmp,p)
    if stamp['lammps_sha256']!=p['source_sha256'] or stamp['main_environment_sha256']!=p['main_environment_sha256']:
        raise ValueError('Registered source or reference cohort changed')
    for mapping in (stamp['helpers'],stamp['runtime']):
        for name in mapping:
            if subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
                raise ValueError('Commit companion design before production: '+name)
    control=json.loads(gates.read_text())
    if not control['passed'] or any(control[k]!=v for k,v in stamp.items()): raise ValueError('Matching companion gate required')
    stamp['gate_sha256']=digest(gates)
    if out.exists():
        if not resume or any(json.loads((out/'environment.json').read_text())[k]!=v for k,v in stamp.items()):
            raise ValueError('Fresh output or unchanged explicit resume required')
    else:
        out.mkdir(parents=True); write_json(out/'environment.json',dict(stamp,environment=provenance()))
    failures=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(parent_job,str(out),c,p,str(lmp)):c for c in cases(p) if c['engine']=='lammps'}
        for future in as_completed(futures):
            try: future.result()
            except Exception as error:
                failure=dict(case=futures[future],error=str(error)); failures.append(failure)
                write_json(out/(futures[future]['name']+'-failure.json'),failure); print(json.dumps(failure),flush=True)
    records=[main.verify_case(out/'raw'/c['engine']/c['name']) for c in cases(p)
        if (out/'raw'/c['engine']/c['name']/'complete.json').exists()]
    write_json(out/'collection.json',dict(planned=32,completed=len(records),failures=failures,cases=records))
    if failures or len(records)!=32: raise ValueError('Incomplete companion; all failures retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('kind',choices=('gate','collect'))
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--lmp',type=Path,required=True)
    parser.add_argument('--gates',type=Path); parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--resume',action='store_true'); a=parser.parse_args()
    if a.kind=='gate': gate(a.out.resolve(),a.lmp.resolve())
    else:
        if a.gates is None: parser.error('collection requires --gates')
        collect(a.out.resolve(),a.lmp.resolve(),a.gates.resolve(),a.workers,a.resume)
