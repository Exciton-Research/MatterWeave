#!/usr/bin/env python3
"""Long matched-Hamiltonian salt NPT calculations at both spatial resolutions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from matterweave import Cell, PPPM, State
from benchmarks.materials_campaign import build_system, salt_observations
from benchmarks.materials_controls import source_commands
from benchmarks.materials_followup import SALT
from benchmarks.native_physics import write_data
from benchmarks.system_studies import AMU, ROOT, digest, pair_histogram, rdf_normalization, write_json

BASE_PROTOCOL=ROOT/'benchmarks/materials-campaign-protocol.json'


def jobs(out,lmp,pilot=False):
    p=json.loads(SALT.read_text());d=p['design']
    result=[dict(side=s,target=t,seed=r,grid=g,out=str(out),lmp=str(lmp),pilot=pilot)
        for s,t,r,g in product(p['salt']['sides'],p['salt']['temperatures'],d['source_seeds'],d['source_grids'])]
    return sorted(result,key=lambda j:-(10*j['side']+(5 if j['grid']=='doubled' else 0)))


def name_of(j):
    return f'salt-source-s{j["side"]}-T{j["target"]:g}-r{j["seed"]}-{j["grid"]}'


def prepare(job):
    p=json.loads(SALT.read_text());base=json.loads(BASE_PROTOCOL.read_text());d=p['design']
    args,_=build_system('salt',job['side'],job['target'],job['seed'])
    if job['grid']=='doubled':
        args['potentials']=tuple(replace(t,mesh=tuple(2*n for n in t.mesh)) if isinstance(t,PPPM)
                                else t for t in args['potentials'])
    velocity=args['velocities']*np.sqrt(base['salt']['hot_temperature']/job['target'])
    state=State(range(len(velocity)),args['masses']/AMU,args['positions'],velocity,Cell(args['box']),
                types=args['types'],charges=args['charges'])
    topology,commands,special=source_commands('salt',args,Path('unused-Si.sw'))
    dt=p['salt']['dt'];end=.4 if job['pilot'] else d['source_end_ps']
    hot_steps=round(d['source_hot_ps']/dt);steps=round(end/dt);stride=round(d['source_sample_ps']/dt)
    target=job['target'];hot=base['salt']['hot_temperature']
    lines=['units metal','atom_style full','boundary p p p','read_data system.data',*commands,special,
        'neighbor .3 bin','neigh_modify every 1 delay 0 check yes','compute full all temp',
        'compute_modify full extra/dof 3','compute tensor all pressure full',
        'compute completed_temp all temp','compute_modify completed_temp extra/dof 3',
        'compute completed_pressure all pressure completed_temp',
        'variable facex equal lx','variable facey equal ly','variable facez equal lz',
        'fix boundx all halt 1 v_facex <= 18.0 error hard',
        'fix boundy all halt 1 v_facey <= 18.0 error hard',
        'fix boundz all halt 1 v_facez <= 18.0 error hard',f'timestep {dt:.17g}',
        'thermo_style custom step c_completed_temp pe ke etotal c_completed_pressure vol density lx ly lz',
        'thermo_modify norm no format float %.17g',f'thermo {stride}',
        f'fix hot all nvt temp {hot:g} {hot:g} {p["salt"]["tdamp"]:g} tchain 3',
        'fix_modify hot temp full',f'run {hot_steps}',
        'write_dump all custom hot.dump id type xu yu zu vx vy vz modify sort id format float %.17g',
        'unfix hot','velocity all zero linear',f'velocity all scale {target:g} temp full','reset_timestep 0',
        f'fix bath all npt temp {target:g} {target:g} {p["salt"]["tdamp"]:g} '+
        f'iso 1 1 {p["salt"]["pdamp"]:g} tchain 3 pchain 3 fixedpoint 0 0 0 flip no',
        'fix_modify bath temp full','fix_modify bath press tensor',
        'dump frames all custom 500 configurations.dump id type xu yu zu vx vy vz',
        'dump_modify frames sort id format float %.17g',f'run {steps}',
        'write_restart final.restart']
    return state,topology,lines,steps,hot_steps,stride


def thermo_tables(text):
    tables=[];rows=None
    for line in text.splitlines():
        values=line.split()
        if len(values)==11 and values[0]=='Step' and values[2]=='PotEng':
            rows=[];tables.append(rows)
        elif values[:2]==['Loop','time']:
            rows=None
        elif rows is not None and len(values)==11 and values[0].isdigit():
            rows.append(list(map(float,values)))
    if len(tables)!=2: raise ValueError('Expected exactly hot and NPT thermo tables')
    return [np.array(r) for r in tables]


def hot_order(path,side):
    lines=path.read_text().splitlines()
    if lines[:1]!=['ITEM: TIMESTEP']: raise ValueError('Invalid source hot-stage coordinates')
    count=int(lines[3]);box=np.array([float(lines[i].split()[1])-float(lines[i].split()[0]) for i in (5,6,7)])
    values=np.array([list(map(float,line.split())) for line in lines[9:9+count]])
    return salt_observations(values[:,2:5],box,values[:,1],side)['crystal_order']


def dump_frames(path):
    with path.open() as stream:
        while True:
            line=stream.readline()
            if not line:return
            if line.strip()!='ITEM: TIMESTEP':raise ValueError('Invalid source coordinate header')
            step=int(stream.readline());stream.readline();count=int(stream.readline());stream.readline()
            bounds=np.array([list(map(float,stream.readline().split())) for _ in range(3)])
            columns=stream.readline().split()[2:]
            values=np.array([list(map(float,stream.readline().split())) for _ in range(count)])
            if columns[:5]!=['id','type','xu','yu','zu']:raise ValueError('Unexpected source coordinate columns')
            yield step,values[:,2:5],bounds[:,1]-bounds[:,0],values[:,1]


def structure(folder,job,warm,end,dt):
    rows=[];edges=np.linspace(0.,8.,101);rdf=np.zeros((100,3))
    for step,x,box,types in dump_frames(folder/'configurations.dump'):
        time=step*dt
        if time<warm-1e-12 or time>=end-1e-12:continue
        obs=salt_observations(x,box,types,job['side'])
        rows.append((step,time,obs['unlike_coordination'],obs['crystal_order']))
        first,second=x[types==1],x[types==2];volume=float(np.prod(box))
        for column,points in ((0,first),(2,second)):
            rdf[:,column]+=pair_histogram(points,box,edges)/rdf_normalization(len(points),volume,edges)
        delta=first[:,None]-second[None,:];delta-=box*np.rint(delta/box)
        counts=np.histogram(np.linalg.norm(delta,axis=2),bins=edges)[0]
        rdf[:,1]+=counts/(len(first)*len(second)/volume*(4*np.pi/3*np.diff(edges**3)))
    if not rows:
        if job['pilot']:return dict(samples=0)
        raise ValueError('No primary source structure frames')
    np.savetxt(folder/'structure.csv',rows,delimiter=',',header='step,time,unlike_coordination,crystal_order',comments='')
    np.savetxt(folder/'rdf.csv',np.column_stack(((edges[:-1]+edges[1:])/2,rdf/len(rows))),
               delimiter=',',header='r,g11,g12,g22',comments='')
    return dict(samples=len(rows),unlike_coordination=float(np.mean([r[2] for r in rows])),
                crystal_order=float(np.mean([r[3] for r in rows])))


def collect(job):
    folder=Path(job['out'])/name_of(job);saved=folder/'summary.json'
    if saved.exists():
        note=json.loads(saved.read_text())
        if note['program_sha256']!=digest(__file__) or note['protocol_sha256']!=digest(SALT):
            raise ValueError('Source follow-up producer changed')
        for path,sha in note['artifacts'].items():
            if digest(folder/path)!=sha: raise ValueError('Source artifact changed')
        return dict(case=name_of(job),reused=True)
    folder.mkdir(parents=True,exist_ok=False)
    state,topology,lines,steps,hot_steps,stride=prepare(job)
    write_data(folder/'system.data',state,topology)
    (folder/'in.run').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(started=name_of(job),pilot=job['pilot'])),flush=True)
    start=perf_counter()
    result=subprocess.run([job['lmp'],'-in','in.run','-log','none'],cwd=folder,
        capture_output=True,text=True,timeout=14400)
    (folder/'screen.txt').write_text(result.stdout+result.stderr)
    if result.returncode: raise RuntimeError((result.stdout+result.stderr)[-4000:])
    hot,rows=thermo_tables(result.stdout)
    np.testing.assert_array_equal(hot[:,0],np.arange(0,hot_steps+1,stride))
    np.testing.assert_array_equal(rows[:,0],np.arange(0,steps+1,stride))
    if not np.isfinite(rows).all(): raise ValueError('Non-finite source trajectory')
    order=hot_order(folder/'hot.dump',job['side'])
    base=json.loads(BASE_PROTOCOL.read_text())
    if order>=base['checks']['salt_hot_order_max']: raise ValueError('Source hot preparation did not disorder the crystal')
    dt=json.loads(SALT.read_text())['salt']['dt'];p=json.loads(SALT.read_text())['design']
    warm=.1 if job['pilot'] else p['source_warm_ps'];end=steps*dt
    data=np.column_stack((rows[:,0],rows[:,0]*dt,rows[:,1],rows[:,2]/len(state.ids),rows[:,5],rows[:,6],rows[:,7],rows[:,8:11]))
    header='step,time,temperature,potential_per_particle,pressure_bar,volume,density_g_cm3,lx,ly,lz'
    np.savetxt(folder/'scalars.csv',data,delimiter=',',header=header,comments='')
    np.savetxt(folder/'preparation.csv',hot,delimiter=',',header='step,temperature,pe,ke,total,pressure_bar,volume,density_g_cm3,lx,ly,lz',comments='')
    mask=(data[:,1]>=warm-1e-12)&(data[:,1]<end-1e-12);late=data[:,1]>=(warm+end)/2-1e-12
    keys=header.split(',')[2:]
    structural=structure(folder,job,warm,end,dt)
    note=dict(case=name_of(job),side=job['side'],target=job['target'],seed=job['seed'],grid=job['grid'],
        particles=len(state.ids),dt=dt,warm=warm,end=end,pilot=job['pilot'],hot_order=order,
        protocol_sha256=digest(SALT),program_sha256=digest(__file__),lammps_sha256=digest(job['lmp']),
        sample_rows=int(mask.sum()),structure=structural,elapsed_seconds=perf_counter()-start,
        means={k:float(data[mask,i+2].mean()) for i,k in enumerate(keys)},
        late_minus_early={k:float(data[mask&late,i+2].mean()-data[mask&~late,i+2].mean()) for i,k in enumerate(keys)},
        artifacts={p.name:digest(p) for p in sorted(folder.iterdir()) if p.is_file()})
    write_json(saved,note)
    return dict(case=name_of(job),seconds=note['elapsed_seconds'],density=note['means']['density_g_cm3'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--lmp',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    tasks=jobs(args.out.resolve(),args.lmp.resolve(),args.pilot)
    if args.pilot:tasks=tasks[:1]
    identity=args.out/'environment.json'
    if not identity.exists():
        write_json(identity,dict(python=platform.python_version(),numpy=np.__version__,pilot=args.pilot,
            protocol_sha256=digest(SALT),base_protocol_sha256=digest(BASE_PROTOCOL),program_sha256=digest(__file__),
            lammps_sha256=digest(args.lmp),programs={str(p.relative_to(ROOT)):digest(p) for p in
                (ROOT/'benchmarks/native_physics.py',ROOT/'benchmarks/materials_controls.py',
                 ROOT/'benchmarks/materials_campaign.py',ROOT/'benchmarks/system_studies.py')},jobs=tasks))
    else:
        note=json.loads(identity.read_text())
        if note['program_sha256']!=digest(__file__) or note['protocol_sha256']!=digest(SALT):
            raise ValueError('Registered source producer changed')
    failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(collect,j):j for j in tasks}
        for future in as_completed(pending):
            try:print(json.dumps(future.result()),flush=True)
            except Exception as error:
                failure=dict(case=name_of(pending[future]),error=repr(error));failures.append(failure)
                write_json(args.out/(failure['case']+'.failed.json'),failure);print(json.dumps(failure),flush=True)
    if failures:raise RuntimeError('Source follow-up failures retained: '+str(len(failures)))


if __name__=='__main__':main()
