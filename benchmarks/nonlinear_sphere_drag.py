"""Schiller-Naumann source forces/trajectories and independent moving-fluid work."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import exp,pi,ulp
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import State,Cell,NonlinearSphereDrag,LennardJones,UniformField,evaluate,velocity_verlet
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_nonlinear_sphere_drag import system,literal


BASE=(.001,-.002,0.)
PARAMETERS=((.1,.1),(1.,.01),(10.,1.))
FLUIDS=((0.,)*3,(.2,-.1,.1))


def compare(args,name,s,density,viscosity,fluid,*,ids=None,compose=False,dynamic=False,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if not any(s.cell.tilts):
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line for line in lines if not line.endswith('xy xz yz'))+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group];commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    model=NonlinearSphereDrag(density,viscosity,fluid_velocity=fluid,particles=ids);potentials=(LennardJones(epsilon=.03),UniformField(force=BASE),model) if compose else (model,)
    if compose:commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes','fix drive all addforce '+' '.join(map(str,BASE)),'fix_modify drive energy yes']
    commands += [f'fix damping selected viscous/nonlinear {density:.17g} {viscosity:.17g} velocity '+' '.join(format(v,'.17g') for v in fluid),'compute stress all pressure NULL virial','thermo_style custom step pe '+' '.join('c_stress['+str(i)+']' for i in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1'];columns='id xu yu zu fx fy fz vx vy vz'
    if dynamic:
        commands += ['fix integrate all nve/sphere','timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,8);source=dump_rows(root/'owners.dump',len(s.ids));samples=list(velocity_verlet(s,potentials,.0001,8,virial=True))
    else:
        commands += ['run 0','write_dump all custom before.dump '+columns+' modify sort id format float %.17g'];velocities=tuple(tuple(v*(1+.1*(i+1)) for v in row) for i,row in enumerate(s.velocities));current=replace(s,step=1,velocities=velocities)
        for i,row in enumerate(velocities,1):commands += [f'group changed id {i}','velocity changed set '+' '.join(format(v,'.17g') for v in row)+' units box','group changed delete']
        commands += ['reset_timestep 1','run 0','write_dump all custom after.dump '+columns+' modify sort id format float %.17g'];rows=run_source(args,root,commands,8);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));samples=[(state,evaluate(state,potentials,virial=True)) for state in (s,current)]
    error=0.;native=[]
    if len(rows)!=len(samples) or len(source)!=len(samples):raise AssertionError('nonlinear drag source frame count')
    for row,owners,(state,result) in zip(rows,source,samples):
        expected=np.array((result.energy,*(v/s.cell.volume for v in result.virial),*np.array(state.positions).ravel(),*np.array(result.forces).ravel(),*np.array(state.velocities).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel()));record=dict(step=state.step,positions=state.positions,forces=result.forces,velocities=state.velocities)
        for key,method in (('relative_dissipation',model.dissipation_rate),('reynolds',model.reynolds_numbers)):
            try:record[key]=method(state)
            except ValueError as exc:
                if not audit:raise
                record[key]=None;record[key+'_unrepresentable']=str(exc)
        native.append(record)
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        expected=np.array(samples[-1][1].forces);observed=source[-1][:,4:7]
        if np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-11,atol=0.):raise AssertionError('source nonlinear drag audit must differ')
        if not np.all(np.isfinite(expected)):raise AssertionError('native nonlinear force must remain finite')
    elif not np.isfinite(error) or error>2e-11:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(90);records=[]
    for index in range(36):
        s=system();speed=10.**rng.uniform(-6.,6.);s=replace(s,radii=tuple(rng.uniform(.1,1.) for _ in s.ids),velocities=tuple(tuple(speed*rng.uniform(-1.,1.) for k in range(3)) for _ in s.ids));p=NonlinearSphereDrag(10.**rng.uniform(-3.,3.),10.**rng.uniform(-3.,3.),fluid_velocity=tuple(speed*rng.uniform(-.5,.5) for k in range(3)),particles=None if index%2 else s.ids[::2]);actual=evaluate(s,(p,));forces,reynolds,power=literal(s,p);error=max(max(abs(a-b)/max(1.,abs(b)) for row,expected in zip(actual.forces,forces) for a,b in zip(row,expected)),abs(p.dissipation_rate(s)-power)/max(1.,abs(power)),max(abs(a-b)/max(1.,abs(b)) for a,b in zip(p.reynolds_numbers(s),reynolds)))
        if error>2e-14:raise AssertionError(('100-digit nonlinear drag',index,error))
        records.append(dict(case='100-digit-force-reynolds-relative-power',index=index,max_scaled_error=error))
    s=State((0,),(2.,),((1.,1.,1.),),((1.,0.,0.),),radii=(.5,),angular_velocities=((0.,)*3,));p=NonlinearSphereDrag(1e-30,1.);actual=evaluate(s,(p,));error=abs(actual.forces[0][0]+3*pi)
    if error>4*ulp(3*pi):raise AssertionError('closed low-Re Stokes drag')
    records.append(dict(case='closed-stokes-limit',force=actual.forces[0],max_absolute_error=error));s=replace(s,velocities=((.7,0.,0.),));p=NonlinearSphereDrag(1.,.1,fluid_velocity=(.2,0.,0.));b=.687;k=6*pi*.1*.5/2;a=.15*(2*.5/.1)**b;exact=.2+((.5**(-b)+a)*exp(b*k*.1)-a)**(-1/b);errors=[]
    for dt,steps in ((.001,100),(.0005,200),(.00025,400)):
        final=list(velocity_verlet(s,(p,),dt,steps))[-1][0];errors.append(abs(final.velocities[0][0]-exact))
    if not all(1.9<x/y<2.1 for x,y in zip(errors,errors[1:])):raise AssertionError('closed nonlinear moving-fluid decay')
    records.append(dict(case='closed-nonlinear-velocity-limit',time=.1,timesteps=(.001,.0005,.00025),errors=errors));s=replace(s,velocities=((.2,0.,0.),));actual=evaluate(s,(p,))
    if actual.forces!=((0.,)*3,) or p.dissipation_rate(s)!=0.:raise AssertionError('closed no-slip fluid frame')
    records.append(dict(case='closed-no-slip',force=(0.,)*3,relative_dissipation=0.));s=replace(s,velocities=((0.,)*3,));actual=evaluate(s,(p,))
    if actual.forces[0][0]<=0. or p.dissipation_rate(s)<=0.:raise AssertionError('moving fluid accelerates a stationary particle')
    records.append(dict(case='closed-fluid-acceleration',force=actual.forces[0],particle_power=0.,relative_dissipation=p.dissipation_rate(s)));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=system();records=[]
    for label,fluid in (('rest',(0.,)*3),('flow',(.2,-.1,.1)),('reverse',(-.1,.2,0.))):
        model=NonlinearSphereDrag(1.,.01,fluid_velocity=fluid,particles=(0,1,2),virial_mode='position')
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,90)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**controls));name='ensemble-'+label+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials[1]!=model:raise AssertionError('moving-fluid drag restored')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy is not None:raise AssertionError('exact nonlinear sphere continuation')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=system();records=[];audits=[]
    def state(kind,speed):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if kind=='skew' else (0.,)*3),velocities=tuple(tuple(v*speed for v in row) for row in base.velocities))
        if kind=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for kind,group,(density,viscosity),speed,fluid,compose in product(('orthogonal','skew','unwrapped'),('all','half','empty'),PARAMETERS,(.01,1.,100.),FLUIDS,(False,True)):
        s=state(kind,speed);ids=None if group=='all' else (s.ids[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{kind}-{group}-{density}-{viscosity}-{speed}-{fluid}-{compose}',s,density,viscosity,fluid,ids=ids,compose=compose))
    for density,viscosity in PARAMETERS:
        for fluid in FLUIDS:
            s=replace(state('orthogonal',1.),velocities=(fluid,)*len(base.ids));records.append(compare(args,f'no-slip-{density}-{viscosity}-{fluid}',s,density,viscosity,fluid))
    for kind,group,(density,viscosity),fluid,compose in product(('orthogonal','skew'),('all','half'),PARAMETERS,FLUIDS,(False,True)):
        s=state(kind,1.);records.append(compare(args,f'trajectory-{kind}-{group}-{density}-{viscosity}-{fluid}-{compose}',s,density,viscosity,fluid,ids=None if group=='all' else s.ids[::2],compose=compose,dynamic=True))
    s=State((0,),(1.,),((1.,1.,1.),),((1e-200,0.,0.),),Cell((8.,)*3),radii=(.5,),angular_velocities=((0.,)*3,));audits.append(compare(args,'audit-speed-square-underflow',s,1e-100,1e100,(0.,)*3,audit='bare-speed-square-underflow'));s=replace(s,velocities=((1e90,0.,0.),));audits.append(compare(args,'audit-reynolds-power-overflow',s,1e200,1e-300,(0.,)*3,audit='reynolds-and-power-overflow-before-force'));s=replace(s,velocities=((1e308,0.,0.),));audits.append(compare(args,'audit-relative-velocity-overflow',s,1e-300,1e-300,(-1e308,0.,0.),audit='relative-velocity-and-speed-overflow'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
