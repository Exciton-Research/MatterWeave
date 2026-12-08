"""Run the fixed multi-system physics demonstrations for the software paper."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
from itertools import product
import json
from math import exp, pi, sqrt, tanh
from multiprocessing import get_context
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from matterweave import Cell, DipoleField, GranularContact, Langevin, LennardJones
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint
from benchmarks.materials_campaign import build_system
from benchmarks.system_studies import chain_coordinates, pair_histogram, polymer_observations, rdf_normalization

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'benchmarks/package-physics-protocol.json'


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def cases(p):
    rows = []
    for state, (rho, temperature) in enumerate(product(p['fluid']['densities'],p['fluid']['temperatures'])):
        for replica in range(p['replicas']):
            rows.append(dict(family='fluid', state=state, replica=replica, density=rho, temperature=temperature,
                seed=730001+1000*state+137*replica, name=f'fluid-rho{rho}-T{temperature}-r{replica}'))
    for state, temperature in enumerate(p['polymer']['temperatures']):
        for replica in range(p['replicas']):
            rows.append(dict(family='polymer',state=state,replica=replica,temperature=temperature,
                seed=740001+1000*state+137*replica,name=f'polymer-T{temperature}-r{replica}'))
    g=p['granular']
    for i,(speed,tangent,friction,damping,dt) in enumerate(product(g['relative_speeds'],g['tangential_ratios'],g['frictions'],g['normal_dampings'],g['timesteps'])):
        rows.append(dict(family='granular',speed=speed,tangential_ratio=tangent,friction=friction,
            damping=damping,dt=dt,name=f'collision-{i:02d}'))
    for state,field in enumerate(p['dipolar']['fields']):
        for replica in range(p['replicas']):
            rows.append(dict(family='dipolar',state=state,replica=replica,field=field,
                seed=760001+1000*state+137*replica,name=f'dipolar-E{field}-r{replica}'))
    return rows


def velocities(count, temperature, rng):
    v=rng.normal(size=(count,3));v-=v.mean(axis=0)
    return v*sqrt((3*count-3)*temperature/np.sum(v*v))


def thermal_case(case,p,folder):
    family=case['family'];spec=p[family];rng=np.random.default_rng(case['seed'])
    if family=='fluid':
        side=3;rho=case['density'];a=(4/rho)**(1/3)
        basis=np.array([(0,0,0),(.5,.5,0),(.5,0,.5),(0,.5,.5)])
        x=a*np.array([np.array(q)+b for q in product(range(side),repeat=3) for b in basis])
        x+=rng.uniform(-.02,.02,x.shape)
        args=dict(positions=x,velocities=velocities(len(x),case['temperature'],rng),
            box=np.full(3,side*a),model=LennardJones(cutoff=spec['cutoff'],skin=.3,cutoff_mode=spec['cutoff_mode']))
    else:
        args,initial=build_system('polymer',4,case['temperature'],case['seed'])
        args.pop('nvt',None);args.pop('npt',None)
    args.update(dt=spec['dt'],steps=spec['warmup_steps']+spec['measurement_steps'],pressure=True,
        thermostat=Langevin(case['temperature'],spec['langevin_damp'],case['seed']+500000,zero=True,extra_dof=3))
    count=len(args['positions']);box=np.asarray(args['box']);rows=[];hist=np.zeros(80,dtype=np.int64)
    edges=np.linspace(0,2.5,81);origin=None;chain_origin=None;end_origin=None
    for frame in periodic_md(**args):
        if frame.step==spec['warmup_steps']:
            origin=frame.positions.copy()
            if family=='polymer':
                chain=chain_coordinates(frame.positions,box)
                end_origin=chain[:,-1].copy()
                chain_origin=frame.positions.reshape(-1,8,3).mean(axis=1).copy()
        if frame.step<=spec['warmup_steps'] or (frame.step-spec['warmup_steps'])%spec['sample_every']:
            continue
        row=dict(time=(frame.step-spec['warmup_steps'])*spec['dt'],
            temperature=2*frame.kinetic_energy/(3*count-3),pressure=frame.pressure_tensor.scalar,
            potential_per_particle=frame.potential_energy/count,
            msd=float(np.mean(np.sum((frame.positions-origin)**2,axis=1))))
        if family=='fluid':
            hist+=pair_histogram(frame.positions,box,edges)
        else:
            row.update(polymer_observations(frame.positions,box))
            ends=chain_coordinates(frame.positions,box)[:,-1]
            row['end_to_end_memory']=float(np.sum(ends*end_origin)/np.sum(end_origin**2))
            centers=frame.positions.reshape(-1,8,3).mean(axis=1)
            row['chain_center_msd']=float(np.mean(np.sum((centers-chain_origin)**2,axis=1)))
        rows.append(row)
    save_checkpoint(folder/'final.npz',frame)
    summary={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='time'}
    summary.update(final_msd=rows[-1]['msd'],particles=count,
        mean_temperature_minus_target=summary['temperature']-case['temperature'])
    if family=='polymer':
        summary['final_end_to_end_memory']=rows[-1]['end_to_end_memory']
        summary['rg2_late_minus_early']=float(np.mean([r['rg2'] for r in rows[len(rows)//2:]])-
                                                 np.mean([r['rg2'] for r in rows[:len(rows)//2]]))
        extra=dict(initialization=initial)
    else:
        rdf=hist/(len(rows)*rdf_normalization(count,float(np.prod(box)),edges))
        nve=[]
        for dt in spec['nve_timesteps']:
            energy0=None;maximum=0.;momentum0=None;max_momentum=0.
            for state in periodic_md(frame.positions,frame.velocities,box,model=args['model'],
                    dt=dt,steps=round(spec['nve_duration']/dt),pressure=True):
                energy=state.potential_energy+state.kinetic_energy
                momentum=np.sum(state.velocities,axis=0)
                if energy0 is None:energy0=energy;momentum0=momentum.copy()
                maximum=max(maximum,abs(energy-energy0)/count)
                max_momentum=max(max_momentum,float(np.linalg.norm(momentum-momentum0)))
            nve.append(dict(dt=dt,duration=spec['nve_duration'],maximum_energy_change_per_particle=maximum,
                            maximum_total_momentum_change=max_momentum))
        summary['coordination_below_1_5']=float(2*np.sum(hist[:48])/(len(rows)*count))
        extra=dict(rdf_radius=((edges[:-1]+edges[1:])/2).tolist(),rdf=rdf.tolist(),nve=nve)
    return rows,summary,extra


def granular_case(case,p,folder):
    s=p['granular'];v=case['speed'];t=case['tangential_ratio']
    term=GranularContact(normal_stiffness=s['normal_stiffness'],normal_damping=case['damping'],
        tangential_damping=s['tangential_damping'],friction=case['friction'],lever_arm=s['lever_arm'])
    rows=[];energy0=None;momentum0=None;angular0=None;max_p=0.;max_l=0.;max_overlap=0.
    for f in periodic_md([[0,0,0],[s['initial_separation'],0,0]],[[v/2,v*t/2,0],[-v/2,-v*t/2,0]],
            Cell((10,10,10),periodic=(False,)*3),radii=s['radii'],angular_velocities=np.zeros((2,3)),
            potentials=(term,),dt=case['dt'],steps=round(s['duration']/case['dt']),pressure=True):
        energy=f.kinetic_energy+f.potential_energy
        momentum=np.sum(f.velocities,axis=0)
        angular=np.sum(np.cross(f.positions,f.velocities)+.1*f.angular_velocities,axis=0)
        if energy0 is None:energy0=energy;momentum0=momentum.copy();angular0=angular.copy()
        max_p=max(max_p,float(np.linalg.norm(momentum-momentum0)))
        max_l=max(max_l,float(np.linalg.norm(angular-angular0)))
        separation=float(np.linalg.norm(f.positions[1]-f.positions[0]))
        max_overlap=max(max_overlap,1-separation)
        if f.step%20==0:
            rows.append(dict(time=f.step*case['dt'],energy=energy,separation=separation,
                             rotational_kinetic=float(.05*np.sum(f.angular_velocities**2))))
    normal=(f.positions[1]-f.positions[0])/np.linalg.norm(f.positions[1]-f.positions[0])
    summary=dict(energy_loss_fraction=1-(f.kinetic_energy+f.potential_energy)/energy0,
        normal_separation_speed_ratio=float(np.dot(f.velocities[1]-f.velocities[0],normal)/v),
        final_rotational_kinetic=float(.05*np.sum(f.angular_velocities**2)),maximum_overlap=max_overlap,
        maximum_total_momentum_change=max_p,maximum_total_angular_momentum_change=max_l,
        final_separation=float(np.linalg.norm(f.positions[1]-f.positions[0])))
    if t==0:
        exact=exp(-case['damping']*pi/(2*sqrt(2*s['normal_stiffness']-case['damping']**2/4)))
        summary.update(analytic_restitution=exact,
            restitution_error=summary['normal_separation_speed_ratio']-exact)
    save_checkpoint(folder/'final.npz',f)
    return rows,summary,{}


def dipolar_case(case,p,folder):
    s=p['dipolar'];n=s['particles'];rng=np.random.default_rng(case['seed'])
    q=rng.normal(size=(n,4));q/=np.linalg.norm(q,axis=1)[:,None]
    field=DipoleField((0,0,case['field']),((1,0,0,s['dipole_magnitude']),))
    x=np.array(list(product((0.,3.),repeat=3)))
    args=dict(positions=x,velocities=rng.normal(0,sqrt(s['temperature']),(n,3)),
        box=Cell((100,100,100),periodic=(False,)*3),semiaxes=np.full((n,3),.5),quaternions=q,
        angular_momenta=rng.normal(0,sqrt(.1*s['temperature']),(n,3)),potentials=(field,),
        thermostat=Langevin(s['temperature'],s['langevin_damp'],case['seed']+500000,angmom=s['angmom']),
        dt=s['dt'],steps=s['warmup_steps']+s['measurement_steps'],pressure=True)
    rows=[]
    for f in periodic_md(**args):
        if f.step<=s['warmup_steps'] or (f.step-s['warmup_steps'])%s['sample_every']:continue
        moments=field.space_dipoles(f)
        rows.append(dict(time=(f.step-s['warmup_steps'])*s['dt'],
            alignment=float(np.mean(np.asarray(moments)[:,2])/s['dipole_magnitude']),
            rotational_kinetic=float(np.sum(f.angular_momenta**2)/.2)))
    alpha=s['dipole_magnitude']*case['field']/s['temperature']
    expected=0. if alpha==0 else 1/tanh(alpha)-1/alpha
    summary=dict(mean_alignment=float(np.mean([r['alignment'] for r in rows])),
        analytic_alignment=expected,mean_rotational_kinetic=float(np.mean([r['rotational_kinetic'] for r in rows])),
        continuum_rotational_kinetic=1.5*n*s['temperature'])
    summary['alignment_minus_analytic']=summary['mean_alignment']-expected
    save_checkpoint(folder/'final.npz',f)
    return rows,summary,{}


def run_case(case,p,out):
    folder=Path(out)/case['name'];folder.mkdir()
    started=time.monotonic()
    try:
        function=granular_case if case['family']=='granular' else dipolar_case if case['family']=='dipolar' else thermal_case
        rows,summary,extra=function(case,p,folder)
        if not all(np.isfinite(list(row.values())).all() for row in rows):raise ValueError('Nonfinite observation')
        with (folder/'observations.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
        result=dict(case=case,completed=True,seconds=time.monotonic()-started,summary=summary,extra=extra,
            observations_sha256=digest(folder/'observations.csv'),checkpoint_sha256=digest(folder/'final.npz'))
    except Exception as error:
        import traceback
        (folder/'error.txt').write_text(traceback.format_exc())
        result=dict(case=case,completed=False,error=type(error).__name__+': '+str(error))
    write(folder/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--families',nargs='+',choices=('fluid','polymer','granular','dipolar'))
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    p=json.loads(PROTOCOL.read_text());plan=[c for c in cases(p) if not args.families or c['family'] in args.families]
    runtime={path.name:digest(path) for path in sorted((ROOT/'matterweave').glob('*.py'))}
    record=dict(protocol=p,protocol_sha256=digest(PROTOCOL),driver_sha256=digest(__file__),runtime_sha256=runtime,
        python=sys.version,numpy=np.__version__,platform=platform.platform(),workers=args.workers,
        engine_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),planned_cases=plan)
    write(out/'design.json',record);results=[]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
        tasks=[pool.submit(run_case,c,p,str(out)) for c in plan]
        for task in as_completed(tasks):
            result=task.result();results.append(result)
            print(json.dumps(dict(name=result['case']['name'],completed=result['completed'],error=result.get('error'))),flush=True)
            write(out/'progress.json',dict(finished=len(results),planned=len(plan),failed=sum(not r['completed'] for r in results)))
    record.update(cases=sorted(results,key=lambda r:r['case']['name']),
        sources_unchanged=all(digest(ROOT/'matterweave'/n)==h for n,h in runtime.items()) and digest(PROTOCOL)==record['protocol_sha256'],
        completed=sum(r['completed'] for r in results),failed=sum(not r['completed'] for r in results))
    write(out/'results.json',record)
    if record['failed'] or not record['sources_unchanged']:raise SystemExit('Failures retained')


if __name__=='__main__':main()
