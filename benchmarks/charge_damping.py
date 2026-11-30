"""Cold charge baths against viscous source oscillators and analytic decay."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,exp,fsum,sin,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (ChargeDynamics,ChargeEquilibration,State,Cell,NoseHoover,
    IsotropicNPT,AnisotropicNPT,TriclinicNPT,AxisNPT,Langevin)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_charge_dynamics import model,system


def analytic(t,q,v,center,frequency,tau):
    a=.5/tau;d=q-center;discriminant=a*a-frequency*frequency
    if abs(discriminant)<1e-13*frequency*frequency:
        b=v+a*d;wave=d+b*t;return center+exp(-a*t)*wave,exp(-a*t)*(b-a*wave)
    if discriminant<0:
        omega=sqrt(-discriminant);b=(v+a*d)/omega;wave=d*cos(omega*t)+b*sin(omega*t)
        return center+exp(-a*t)*wave,exp(-a*t)*(-a*wave-d*omega*sin(omega*t)+b*omega*cos(omega*t))
    root=sqrt(discriminant);first=-frequency*frequency/(a+root);second=-a-root;c=(v-second*d)/(first-second);other=d-c
    return center+c*exp(first*t)+other*exp(second*t),first*c*exp(first*t)+second*other*exp(second*t)


def continuation(path,frames):
    middle=(len(frames)-1)//2;save_checkpoint(path,frames[middle]);after=list(restart(path,steps=len(frames)-1-middle,pressure=True))
    if len(after)!=len(frames)-middle:raise AssertionError('charge cooling continuation count')
    for a,b in zip(after,frames[middle:]):
        for field in ('positions','velocities','forces','charges','charge_velocities','angular_velocities','angular_momenta','quaternions','torques'):
            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if (a.pressure_tensor!=b.pressure_tensor or a.charge_kinetic_energy!=b.charge_kinetic_energy or a.extended_energy is not None or b.extended_energy is not None):raise AssertionError('charge cooling energy/pressure continuation')


def oscillators(args):
    records=[]
    for masses,total,regime in product(((.3,.7),(.02,.03)),(0.,.2),('under','critical','over','weak')):
        inertia=sum(masses);frequency=sqrt(6/inertia);tau={'under':.5,'critical':.5/frequency,'over':.02,'weak':2.}[regime];center=(.6+3.5*total)/6;initial_q=.15;initial_v=.02;native_errors=[];source_errors=[];heat_errors=[]
        for dt in (.002,.001,.0005):
            name=f'oscillator-{masses[0]}-{total}-{regime}-{dt}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);reference=State((0,),(inertia,),((4.,4.,4.),),((initial_v,0.,0.),),Cell((20.,)*3));write_data(root/'system.data',reference);commands=['units lj','atom_style atomic','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','fix spring all spring/self 6','fix_modify spring energy yes',f'displace_atoms all move {initial_q-center:.17g} 0 0 units box',f'fix drag all viscous {inertia/tau:.17g}','fix integrate all nve',f'timestep {dt:.17g}','thermo_style custom step pe ke','thermo_modify norm no format float %.17g','thermo 1','dump frames all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify frames sort id format float %.17g',f'run {round(.2/dt)}'];rows=run_source(args,root,commands,3);owners=dump_rows(root/'owners.dump',1)
            parent=ChargeEquilibration(((1,-.4,3.),(2,.2,4.)),cutoff=3.,total_charge=total,tolerance=1e-13);p=ChargeDynamics(parent,mass_by_type=((1,masses[0]),(2,masses[1])),damping_time=tau);s=State((0,1),(1e30,)*2,((0.,)*3,(2.,0.,0.)),((0.,)*3,)*2,Cell((20.,)*3),types=(1,2),charges=(initial_q,total-initial_q),charge_velocities=(initial_v,-initial_v));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,charge_velocities=s.charge_velocities,potentials=[p],dt=dt,steps=round(.2/dt),pressure=True));native_error=source_error=difference=0.;heat=0.;heat_error=0.;initial_energy=frames[0].potential_energy+frames[0].charge_kinetic_energy;before=None;native=[]
            if len(rows)!=len(frames) or len(owners)!=len(frames):raise AssertionError('mapped charge/source oscillator frame count')
            for f,row,owner in zip(frames,rows,owners):
                q,v=analytic(f.step*dt,initial_q,initial_v,center,frequency,tau);source_q=float(owner[0,1])-4+center;source_v=float(owner[0,4]);native_error=max(native_error,abs(f.charges[0]-q),abs(f.charge_velocities[0]-v));source_error=max(source_error,abs(source_q-q),abs(source_v-v));difference=max(difference,abs(source_q-f.charges[0]),abs(source_v-f.charge_velocities[0]));power=p.damping_power(f)
                if before is not None:heat+=dt*.5*(before+power)
                before=power;heat_error=max(heat_error,abs(f.potential_energy+f.charge_kinetic_energy+heat-initial_energy));native.append(dict(step=f.step,charge=float(f.charges[0]),rate=float(f.charge_velocities[0]),energy=float(f.potential_energy),charge_kinetic=float(f.charge_kinetic_energy),temperature=p.temperature(f),removed_power=power,analytic_charge=q,analytic_rate=v))
                if f.extended_energy is not None or abs(fsum(f.charges)-total)>1e-15 or abs(fsum(f.charge_velocities))>1e-15:raise AssertionError('cold bath energy/charge constraint')
            if difference>native_error+source_error+2e-13 or native_error>.002 or source_error>.02:raise AssertionError(('damped oscillator agreement',name,native_error,source_error,difference))
            continuation(root/'continuation.npz',frames);(root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,charge_masses=masses,total_charge=total,regime=regime,damping_time=tau,dt=dt,frames=len(frames),native_analytic_error=native_error,source_analytic_error=source_error,max_source_native_difference=difference,heat_balance_error=heat_error,exact_restart=True);records.append(record);print(json.dumps(record),flush=True);native_errors.append(native_error);source_errors.append(source_error);heat_errors.append(heat_error)
        ratios=[a/b for a,b in zip(native_errors,native_errors[1:])];heat_ratios=[a/b for a,b in zip(heat_errors,heat_errors[1:])];source_ratios=[a/b for a,b in zip(source_errors,source_errors[1:])]
        if not all(3.6<r<4.4 for r in ratios+heat_ratios) or not all(1.7<r<2.4 for r in source_ratios):raise AssertionError(('damped oscillator refinement',masses,total,regime,ratios,heat_ratios,source_ratios))
        (args.out/f'refinement-{masses[0]}-{total}-{regime}.json').write_text(json.dumps(dict(native_errors=native_errors,source_errors=source_errors,heat_errors=heat_errors,native_ratios=ratios,source_ratios=source_ratios,heat_ratios=heat_ratios),indent=2)+'\n')
    return records


def ensembles(args):
    records=[];s=system();p=replace(model(),damping_time=.3)
    for kind in ('point','sphere','body'):
        geometry=dict(radii=(.2,.3),angular_velocities=((.1,.2,.3),)*2) if kind=='sphere' else dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2) if kind=='body' else {}
        for name,bath in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('triclinic',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('axes',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy'))),('langevin',dict(thermostat=Langevin(.1,.3,83)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,charge_velocities=s.charge_velocities,potentials=[p],dt=.0001,steps=8,pressure=True,**geometry,**bath));continuation(args.out/(kind+'-'+name+'.npz'),frames);records.append(dict(kind=kind,bath=name,frames=len(frames),exact_restart=True))
    return records


def independent():
    from decimal import Decimal,localcontext
    from random import Random
    records=[];rng=Random(101);s=system()
    for index in range(36):
        tau=10**rng.uniform(-4,4);dt=10**rng.uniform(-5,-1);p=replace(model(),damping_time=tau);gradient=p.model.charge_gradient(s)
        with localcontext() as context:
            context.prec=100;D=Decimal;c=(-D(dt)/D(tau)).exp();a=(D(gradient[1])-D(gradient[0]))/(D(.3)+D(.7));expected=float(c*D(.02)+D(tau)*(1-c)*a)
        actual=p.kick(s,dt).charge_velocities[0];error=abs(actual-expected)
        if error>5e-17:raise AssertionError('100-digit damped kick')
        records.append(dict(case='100-digit-constant-force-kick',index=index,absolute_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);controls=oscillators(args);checks=independent();continuations=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=controls,independent=checks,native_continuations=continuations);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(controls),matched_frames=sum(v['frames'] for v in controls),independent=len(checks),exact_continuations=len(controls)+len(continuations))),flush=True)


if __name__=='__main__':main()
