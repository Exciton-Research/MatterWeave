"""Thermal charge ensembles, analytic covariances and independent scalar paths."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import exp,expm1,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import (ChargeDynamics,ChargeEquilibration,State,Cell,velocity_verlet,
    NoseHoover,IsotropicNPT,AnisotropicNPT,TriclinicNPT,AxisNPT,Langevin)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.charge_damping import analytic,continuation
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source,dump_rows


def definition(masses,total,temperature,tau,seed):
    center=3.5*total/6;parent=ChargeEquilibration(((1,0.,3.),(2,0.,4.)),cutoff=3.,total_charge=total);p=ChargeDynamics(parent,mass_by_type=((1,masses[0]),(2,masses[1])),damping_time=tau,bath_temperature=temperature,bath_seed=seed);s=State((0,1),(1e30,)*2,((0.,)*3,(2.,0.,0.)),((0.,)*3,)*2,Cell((20.,)*3),types=(1,2),charges=(center,total-center),charge_velocities=(0.,0.));return s,p,center


def covariance(time,inertia,temperature,tau):
    frequency=sqrt(6/inertia);a=analytic(time,1.,0.,0.,frequency,tau);b=analytic(time,0.,1.,0.,frequency,tau);flow=np.array((a,b)).T;equilibrium=np.diag((temperature/6,temperature/inertia));return equilibrium-flow@equilibrium@flow.T


def measure(values,target):
    whitened=np.linalg.solve(np.linalg.cholesky(target),np.asarray(values).T).T;mean=whitened.mean(axis=0);moment=whitened.T@whitened/len(values);eigenvalues=np.linalg.eigvalsh(moment);statistic=float(len(values)*np.dot(mean,mean))
    if statistic>30 or min(eigenvalues)<.55 or max(eigenvalues)>1.45:raise AssertionError(('thermal ensemble covariance',statistic,eigenvalues))
    return dict(mean=np.asarray(values).mean(axis=0).tolist(),covariance=(np.asarray(values).T@np.asarray(values)/len(values)).tolist(),whitened_mean_statistic=statistic,whitened_moment_eigenvalues=eigenvalues.tolist())


def ensembles(args):
    records=[];count=256;dt=.002;steps=100
    for masses,total,temperature,tau in product(((.3,.7),(.02,.03)),(0.,.2),(.02,.1),(.1,.5)):
        name=f'ensemble-{masses[0]}-{total}-{temperature}-{tau}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);inertia=sum(masses);source=State(tuple(range(count)),(inertia,)*count,tuple((2+2*(i%16),2+2*(i//16),2.) for i in range(count)),((0.,)*3,)*count,Cell((40.,)*3,periodic=(False,)*3));write_data(root/'system.data',source);commands=['units lj','atom_style atomic','boundary f f f','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','fix spring all spring/self 6','fix_modify spring energy yes','fix integrate all nve',f'fix bath all langevin {temperature:.17g} {temperature:.17g} {tau:.17g} 1701','fix axes all setforce NULL 0 0',f'timestep {dt:.17g}','thermo_style custom step pe ke','thermo_modify norm no format float %.17g',f'thermo {steps}',f'dump samples all custom {steps} owners.dump id xu yu zu vx vy vz','dump_modify samples sort id format float %.17g',f'run {steps}'];rows=run_source(args,root,commands,3);owners=dump_rows(root/'owners.dump',count)
        if len(rows)!=2 or len(owners)!=2:raise AssertionError('source thermal endpoint count')
        source_samples=np.column_stack((owners[-1][:,1]-owners[0][:,1],owners[-1][:,4]));native=[]
        for seed in range(1,count+1):
            state,p,center=definition(masses,total,temperature,tau,seed)
            for end,result in velocity_verlet(state,[p],dt,steps):pass
            native.append((end.charges[0]-center,end.charge_velocities[0]))
        target=covariance(dt*steps,inertia,temperature,tau);source_measure=measure(source_samples,target);native_measure=measure(native,target);(root/'native-samples.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source-thermo.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,source_sampled_frames=2,native_trajectories=count,native_frames=count*(steps+1),duration=dt*steps,dt=dt,charge_masses=masses,total_charge=total,temperature=temperature,damping_time=tau,analytic_covariance=target.tolist(),source=source_measure,native=native_measure);records.append(record);print(json.dumps(record),flush=True)
    return records


def scalar_paths():
    records=[];dt=.001;steps=80
    for index,(masses,total,temperature,tau) in enumerate(product(((.3,.7),(.02,.03)),(0.,.2),(.02,.1),(.1,.5)),1):
        s,p,center=definition(masses,total,temperature,tau,index);q=center;v=0.;maximum=0.;c=exp(-dt/(2*tau));b=-tau*expm1(-dt/(2*tau));alpha=-expm1(-dt/tau);inertia=sum(masses)
        def kick(q,v,step,phase):
            z=[Random(f'matterweave-charge-bath/{index}/{step}/{phase}/{pid}').gauss(0.,1.) for pid in (0,1)];noise=sqrt(temperature*alpha)*(sqrt(masses[0])*z[0]-sqrt(masses[1])*z[1])/inertia;return c*v-b*6*(q-center)/inertia+noise
        states=velocity_verlet(s,[p],dt,steps);next(states)
        for step,(state,result) in enumerate(states):
            v=kick(q,v,step,0);q+=dt*v;v=kick(q,v,step+1,1);maximum=max(maximum,abs(q-state.charges[0]),abs(v-state.charge_velocities[0]))
        if maximum>3e-14:raise AssertionError(('closed scalar thermal oscillator',maximum))
        records.append(dict(case='closed-stochastic-scalar-'+str(index),frames=steps+1,max_absolute_error=maximum))
    return records


def continuations(args):
    records=[];s,p,center=definition((.3,.7),.2,.1,.3,83);s=replace(s,masses=(1.,2.),positions=((2.,2.,2.),(4.,2.,2.)),velocities=((.01,.02,.03),(-.02,.01,.01)),cell=Cell((8.,9.,10.)))
    for kind in ('point','sphere','body'):
        geometry=dict(radii=(.2,.3),angular_velocities=((.1,.2,.3),)*2) if kind=='sphere' else dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2) if kind=='body' else {}
        for name,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('triclinic',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('axes',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y')))),('langevin',dict(thermostat=Langevin(.1,.3,91)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,charge_velocities=s.charge_velocities,potentials=[p],dt=.0001,steps=8,pressure=True,**geometry,**options));continuation(args.out/(kind+'-'+name+'.npz'),frames);records.append(dict(case=kind+'-'+name,frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-source.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,charges=s.charges,charge_velocities=s.charge_velocities,potentials=[potential_spec(p)],dt=.0001,stages=[dict(name='motion',steps=4),dict(name='bath',steps=4,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('charge bath protocol count')
    for a,b in zip(after,frames[3:]):
        for field in ('positions','velocities','forces','charges','charge_velocities'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('charge bath protocol pressure')
    records.append(dict(case='deleted-source-protocol',frames=len(frames),exact_restart=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);controls=ensembles(args);checks=scalar_paths();restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_ensemble_controls=controls,independent_scalar_paths=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_ensemble_controls=len(controls),source_sampled_frames=sum(r['source_sampled_frames'] for r in controls),native_trajectories=sum(r['native_trajectories'] for r in controls),native_frames=sum(r['native_frames'] for r in controls),independent_scalar_paths=len(checks),exact_continuations=len(restarts))),flush=True)


if __name__=='__main__':main()
