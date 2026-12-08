#!/usr/bin/env python3
"""Collect prospectively registered copper precision experiments.

Dynamics use the pinned LAMMPS executable. MatterWeave provides independent
configuration checks and short deterministic controls, not long trajectories
in this cohort. Previously published protocols and observations are untouched.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks.copper_elasticity import state_for
from benchmarks.copper_path import load_model, pair_commands
from benchmarks.copper_sampling import FIELDS, compress_original, native_values, read_dump
from benchmarks.native_physics import reference, write_data
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, IsotropicNPT, Langevin, NoseHoover
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'benchmarks/protocols/copper-precision-protocol.json'
ANALYSIS = ROOT/'benchmarks/protocols/copper-precision-analysis-protocol.json'
HELPERS = ('benchmarks/copper_precision.py', 'benchmarks/protocols/copper-precision-protocol.json',
    'benchmarks/copper_precision_statistics.py',
    'benchmarks/protocols/copper-precision-analysis-protocol.json', 'benchmarks/protocols/copper-precision-planning.json',
    'benchmarks/copper_sampling.py', 'benchmarks/copper_elasticity.py',
    'benchmarks/copper_path.py', 'benchmarks/native_physics.py',
    'benchmarks/reference_throughput.py', 'benchmarks/research_followup.py')


def parents(p):
    return [dict(model=m, state=None, ensemble='NPT', side=6, particles=864,
        target=t, replica=r, sampler='nose_hoover', gamma=0., dt_ps=p['dt_ps'],
        seed=p['parent_seed_base']+1000000*i+100000*j+137*r,
        name=f'{m}-T{t}-r{r}-NPT')
        for i,m in enumerate(p['models']) for j,t in enumerate((300,600))
        for r in range(p['replicas'])]


def branches(p):
    result = []
    for i,m in enumerate(p['models']):
        for j,(state,spec) in enumerate(p['states'].items()):
            for side in p['sides']:
                for r in range(p['replicas']):
                    base = 1000000*i+100000*j+10000*side+137*r
                    samplers = ['langevin']+(['nose_hoover'] if m=='mishin' and side==6 else [])
                    for sampler in samplers:
                        strains = [-p['strain'],0.,p['strain']] if m=='mishin' and sampler=='langevin' else [0.]
                        for gamma in strains:
                            result.append(dict(model=m,state=state,ensemble='NVT',side=side,
                                particles=4*side**3,target=spec['temperature_K'],replica=r,
                                sampler=sampler,gamma=gamma,dt_ps=p['dt_ps'],
                                seed=p['bath_seed_base']+base,geometry_seed=p['geometry_seed_base']+base,
                                parent=f"{m}-T{spec['reference_temperature_K']}-r{r}-NPT",
                                name=f'{m}-{state}-N{4*side**3}-{sampler}-g{gamma:+g}-r{r}'))
    return result


def initial(case, p, lattice=None):
    state = state_for(case['side'],p['initial_lattice_A'] if lattice is None else lattice)
    rng = np.random.default_rng(case.get('geometry_seed',case['seed']))
    positions = np.asarray(state.positions)+rng.uniform(-p['initial_displacement_A'],
        p['initial_displacement_A'],(case['particles'],3))
    mass = 63.55*p['units']['amu_to_eV_ps2_per_A2']
    velocities = rng.normal(0.,np.sqrt(case['target']*p['units']['kb_eV_per_K']/mass),positions.shape)
    velocities -= velocities.mean(axis=0)
    if case['gamma']:
        positions[:,0] += case['gamma']*positions[:,1]
        state = replace(state,cell=Cell(state.cell.lengths,(case['gamma']*state.cell.lengths[1],0.,0.)))
    return replace(state,positions=positions,velocities=velocities,
        masses=(mass,)*case['particles'],removed_dof=3)


def potential(case,p):
    spec=p['models'][case['model']]; path=lammps_potentials()/spec['file']
    if digest(path)!=spec['sha256']: raise ValueError('Potential changed')
    return load_model(path,spec)


def native_frames(state,case,p,steps):
    kbt=case['target']*p['units']['kb_eV_per_K']
    if case['ensemble']=='NPT':
        options=dict(npt=IsotropicNPT(kbt,0.,.1,1.,tchain=3,pchain=3,mtk=True,extra_dof=3))
    elif case['sampler']=='nose_hoover':
        options=dict(nvt=NoseHoover(kbt,.1,tchain=3,extra_dof=3))
    else:
        options=dict(thermostat=Langevin(kbt,.1,case['seed'],zero=True,extra_dof=3))
    return periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
        types=state.types,potentials=(potential(case,p),),dt=p['dt_ps'],steps=steps,pressure=True,**options)


def fixes(case):
    t=case['target']
    if case['ensemble']=='NPT':
        return [f'fix bath all npt temp {t} {t} .1 iso 0 0 1 tchain 3 pchain 3 mtk yes fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    if case['sampler']=='nose_hoover':
        return [f'fix bath all nvt temp {t} {t} .1 tchain 3 tloop 1','fix_modify bath temp full']
    return ['fix move all nve',f"fix bath all langevin {t} {t} .1 {case['seed']} zero yes"]


def parse_screen(path,case,p,duration):
    rows=[]; reading=False; unit=p['units']; dt=p['dt_ps']
    with path.open(encoding='ascii') as stream:
        for line in stream:
            fields=line.split()
            if fields[:3]==['Step','PotEng','KinEng']: reading=True
            elif fields[:2]==['Loop','time']: reading=False
            elif reading and len(fields)==13 and fields[0].isdigit():
                a=np.asarray(list(map(float,fields))); step=int(a[0]); volume=a[4]
                rows.append((step,step*dt,*a[1:5],
                    *(a[5:11]*unit['GPa_per_eV_per_A3']/unit['lammps_bar_per_eV_per_A3']),
                    a[11]*volume/unit['lammps_bar_per_eV_per_A3'],
                    a[12]*volume/unit['lammps_bar_per_eV_per_A3']))
    count=round(duration/p['scalar_ps'])+1
    if len(rows)!=count or not np.isfinite(rows).all(): raise ValueError('Incomplete scalar grid')
    if not np.array_equal(np.asarray(rows)[:,0],np.arange(count)*round(p['scalar_ps']/dt)):
        raise ValueError('Scalar step grid differs')
    return rows


def source_run(folder,state,case,p,lmp,*,duration=None):
    duration=p[case['ensemble'].lower()]['duration_ps'] if duration is None else duration
    dt=p['dt_ps']; spec=p['models'][case['model']]
    write_data(folder/'system.data',replace(state,masses=(63.55,)*case['particles']),{})
    commands=['units metal','atom_style full','boundary p p p','atom_modify sort 0 0',
        'read_data system.data',*pair_commands(lammps_potentials()/spec['file'],spec),
        'neighbor .3 bin','neigh_modify every 1 delay 0 check yes',
        'compute full all temp','compute_modify full extra/dof 3',
        'compute tensor all pressure full','compute potential all pressure NULL virial',*fixes(case),
        # Keep completed observables separate from the thermostat/piston cache.
        'compute completed_temp all temp','compute_modify completed_temp extra/dof 3',
        'compute completed_pressure all pressure completed_temp',
        f'timestep {dt}', 'thermo_style custom step pe ke c_completed_temp vol '+
        ' '.join(f'c_completed_pressure[{i}]' for i in range(1,7))+' c_potential[4] c_potential[2]',
        'thermo_modify norm no format float %.17g',f"thermo {round(p['scalar_ps']/dt)}"]
    recorded=case['ensemble']=='NVT' and case['gamma']==0
    if recorded:
        commands += [f"dump coordinates all custom {round(p['configuration_ps']/dt)} coordinates.dump id type xu yu zu",
            'dump_modify coordinates sort id format float %.17g']
    commands += [f'run {round(duration/dt)}','write_restart checkpoint.lmp']
    (folder/'in.run').write_text('\n'.join(commands)+'\n',encoding='ascii')
    # Stream directly to a retained file; a failed or timed-out run keeps its output.
    with (folder/'screen.txt').open('w',encoding='ascii') as stream:
        run=subprocess.run([str(lmp),'-in','in.run','-log','none'],cwd=folder,
            stdout=stream,stderr=subprocess.STDOUT,timeout=p['case_timeout_seconds'])
    if run.returncode: raise RuntimeError('Source failed; retained screen.txt in '+str(folder))
    rows=parse_screen(folder/'screen.txt',case,p,duration)
    with gzip.open(folder/'energies.csv.gz','wt',newline='',encoding='ascii') as stream:
        writer=csv.writer(stream,lineterminator='\n'); writer.writerow(FIELDS); writer.writerows(rows)
    first=native_values(next(iter(native_frames(state,case,p,0))),0.,p)
    error=float(np.max(abs(np.asarray(first[2:])-np.asarray(rows[0][2:]))))
    if error>p['gates']['field_tolerance']: raise ValueError('Initial physical fields differ: '+str(error))
    if recorded: read_dump(folder/'coordinates.dump',case,p,folder)
    originals={name:compress_original(folder/name) for name in
        (('system.data','screen.txt','coordinates.dump') if recorded else ('system.data','screen.txt'))}
    return rows,error,originals


def verify_case(folder):
    receipt=json.loads((folder/'complete.json').read_text())
    for name,sha in receipt['sha256'].items():
        if digest(folder/name)!=sha: raise ValueError('Retained case changed: '+str(folder/name))
    return receipt


def job(out,case,p,lmp):
    out=Path(out); folder=out/'raw'/case['name']
    if (folder/'complete.json').exists(): return verify_case(folder)
    folder.mkdir(parents=True,exist_ok=False); started=time.perf_counter(); parent_sha=None
    lattice=None
    if case['ensemble']=='NVT':
        parent=out/'raw'/case['parent']; r=verify_case(parent)
        lattice=r['mean_lattice_A']; parent_sha=digest(parent/'complete.json')
    state=initial(case,p,lattice)
    np.savez_compressed(folder/'initial.npz',positions=state.positions,velocities=state.velocities,
        lengths=state.cell.lengths,tilts=state.cell.tilts)
    rows,error,originals=source_run(folder,state,case,p,Path(lmp))
    extra={}
    if case['ensemble']=='NPT':
        lo,hi=p['npt']['mean_window_ps']
        values=[r[5]**(1/3)/case['side'] for r in rows if lo<=r[1]<hi]
        if len(values)!=round((hi-lo)/p['scalar_ps']): raise ValueError('Parent averaging grid differs')
        extra['mean_lattice_A']=float(np.mean(values))
    receipt=dict(case=case,passed=True,seconds=time.perf_counter()-started,
        parent_receipt_sha256=parent_sha,maximum_initial_field_difference=error,
        original_compressed_sha256=originals,**extra,
        sha256={f.name:digest(f) for f in sorted(folder.iterdir()) if f.is_file()})
    write_json(folder/'complete.json',receipt)
    print(json.dumps(dict(completed=case['name'],seconds=receipt['seconds'])),flush=True)
    return receipt


def gate_job(out,p,lmp,model,t,ensemble):
    case=next(c for c in parents(p) if c['model']==model and c['target']==t)
    case=dict(case,ensemble=ensemble,gamma=.005 if ensemble=='NVT' else 0.)
    state=initial(case,p); folder=Path(out)/f'{model}-T{t}-{ensemble}'; folder.mkdir()
    source=folder/'lammps'; source.mkdir()
    spec=p['models'][model]
    control=['unfix integrate',*fixes(case)]
    thermo,coordinates,boxes=reference(source,str(lmp),replace(state,masses=(63.55,)*case['particles']),{},
        pair_commands(lammps_potentials()/spec['file'],spec),p['dt_ps'],80,fixes=control,
        units='metal',independent_thermo=True,record_boxes=True,extra_dof=3)
    frames=list(native_frames(state,case,p,80)); errors=np.zeros(7)
    for f,trow,x,b in zip(frames,thermo,coordinates,boxes,strict=True):
        errors=np.maximum(errors,(np.max(abs(f.positions-x[:,1:4])),np.max(abs(f.velocities-x[:,4:7])),
            np.max(abs(f.forces-x[:,7:10])),np.max(abs(np.asarray(f.settings.box)-b)),
            abs(f.potential_energy-trow[1]),abs(f.kinetic_energy-trow[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-trow[5:11]/p['units']['lammps_bar_per_eV_per_A3']))))
    save_checkpoint(folder/'checkpoint.npz',frames[37])
    for a,b in zip(restart(folder/'checkpoint.npz',steps=43,pressure=True),frames[37:],strict=True):
        for key in ('positions','velocities','forces'):
            if not np.array_equal(getattr(a,key),getattr(b,key)): raise ValueError('Native continuation differs')
        if a.chain_state!=b.chain_state: raise ValueError('Native chain phase differs')
    result=dict(model=model,target=t,ensemble=ensemble,errors=errors.tolist(),
        exact_native_restart=True,passed=bool(max(errors)<=p['gates']['deterministic_tolerance']))
    write_json(folder/'comparison.json',result)
    if not result['passed']: raise ValueError('Deterministic gate failed: '+str(result))
    return result


def fingerprints(lmp):
    return dict(protocol=json.loads(PROTOCOL.read_text()),
        helpers={name:digest(ROOT/name) for name in HELPERS},
        runtime={str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'matterweave').glob('*.py'))},
        lammps_sha256=digest(lmp))


def gates(out,lmp,workers):
    p=json.loads(PROTOCOL.read_text()); out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(gate_job,str(out),p,str(lmp),m,t,e)
            for m in p['models'] for t in (300,600) for e in ('NPT','NVT')]
        records=[f.result() for f in as_completed(futures)]
    report=dict(passed=all(r['passed'] for r in records),cases=records,**fingerprints(lmp))
    write_json(out/'results.json',report)


def collect(out,lmp,workers,gate_path,resume=False):
    stamp=fingerprints(lmp); p=stamp['protocol']
    if stamp['lammps_sha256']!=p['source']['sha256']: raise ValueError('Source binary changed')
    for name in (*stamp['helpers'],*stamp['runtime']):
        if subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
            raise ValueError('Commit frozen producer before production: '+name)
    gate=json.loads(gate_path.read_text())
    if not gate['passed'] or len(gate['cases'])!=8 or any(gate[k]!=v for k,v in stamp.items()):
        raise ValueError('Eight matching deterministic gates required')
    stamp['gates_sha256']=digest(gate_path)
    if out.exists():
        if not resume or any(json.loads((out/'environment.json').read_text())[k]!=v for k,v in stamp.items()):
            raise ValueError('Fresh output or unchanged explicit resume required')
    else:
        out.mkdir(parents=True); write_json(out/'environment.json',dict(stamp,environment=provenance()))
        (out/'registered-analysis-protocol.json').write_bytes(ANALYSIS.read_bytes())
    all_records=[]
    for phase,cases in (('parents',parents(p)),('branches',branches(p))):
        failures=[]; records=[]
        # Longest branches first, with an independent task for each branch.
        cases=sorted(cases,key=lambda c:(-c['particles'],c['name']))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(job,str(out),c,p,str(lmp)):c for c in cases}
            for future in as_completed(futures):
                try: records.append(future.result())
                except Exception as error:
                    failure=dict(case=futures[future],error=str(error)); failures.append(failure)
                    write_json(out/(futures[future]['name']+'-failure.json'),failure)
                    print(json.dumps(failure),flush=True)
        write_json(out/(phase+'-collection.json'),dict(planned=len(cases),completed=len(records),failures=failures,cases=records))
        if failures or len(records)!=len(cases): raise ValueError('Incomplete '+phase+'; all failures retained')
        all_records.extend(records)
    write_json(out/'collection.json',dict(planned=640,completed=len(all_records),passed=True,cases=all_records))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=('gates','collect')); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--lmp',type=Path,required=True); parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--gates',type=Path); parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    if a.workers<1: parser.error('workers must be positive')
    if a.kind=='gates': gates(a.out.resolve(),a.lmp.resolve(),a.workers)
    else:
        if a.gates is None: parser.error('collection requires --gates')
        collect(a.out.resolve(),a.lmp.resolve(),a.workers,a.gates.resolve(),a.resume)
