"""Center viscous drag: source trajectories, force moments and discrete motion."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,ulp
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import State,Cell,ViscousDrag,UniformField,LennardJones,evaluate,velocity_verlet
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_viscous_drag import fixture,geometry


BASE=(.001,-.002,0.)


def prepare(root,s,gamma,scales,ids,dimension,compose):
    root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines()
    if not any(s.cell.tilts):lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if compose:commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes','fix drive all addforce '+' '.join(map(str,BASE)),'fix_modify drive energy yes']
    commands += [f'fix damping selected viscous {gamma:.17g}'+''.join(f' scale {kind} {value:.17g}' for kind,value in scales),'compute stress all pressure NULL virial','thermo_style custom step pe '+' '.join('c_stress['+str(i)+']' for i in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1'];return s,commands


def compare(args,name,s,gamma,scales,*,ids=None,dimension=3,compose=False,dynamic=False,audit=None):
    root=args.out/name;s,commands=prepare(root,s,gamma,scales,ids,dimension,compose);model=ViscousDrag(gamma,particles=ids,type_scales=scales);potentials=(LennardJones(epsilon=.03),UniformField(force=BASE),model) if compose else (model,);columns='id xu yu zu fx fy fz vx vy vz'
    if dynamic:
        commands += ['fix integrate all nve','timestep .001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,8);source=dump_rows(root/'owners.dump',len(s.ids));samples=list(velocity_verlet(s,potentials,.001,8,virial=True))
    else:
        commands += ['run 0','write_dump all custom before.dump '+columns+' modify sort id format float %.17g'];velocities=tuple(tuple(v*(1+.1*(i+1)) for v in row) for i,row in enumerate(s.velocities));current=replace(s,step=1,velocities=velocities)
        for i,row in enumerate(velocities,1):commands += [f'group changed id {i}','velocity changed set '+' '.join(format(v,'.17g') for v in row)+' units box','group changed delete']
        commands += ['reset_timestep 1','run 0','write_dump all custom after.dump '+columns+' modify sort id format float %.17g'];rows=run_source(args,root,commands,8);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));samples=[(state,evaluate(state,potentials,virial=True)) for state in (s,current)]
    error=0.;native=[];volume=64. if dimension==2 else s.cell.volume
    if len(rows)!=len(samples) or len(source)!=len(samples):raise AssertionError('viscous-drag source frame count')
    for row,owners,(state,result) in zip(rows,source,samples):
        expected=np.array((result.energy,*(v/volume for v in result.virial),*np.array(state.positions).ravel(),*np.array(result.forces).ravel(),*np.array(state.velocities).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel()));native.append(dict(step=state.step,positions=state.positions,forces=result.forces,virial=result.virial,velocities=state.velocities,dissipation_rate=model.dissipation_rate(state)))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        expected=np.array(samples[-1][1].forces);observed=source[-1][:,4:7]
        if np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-12,atol=0.):raise AssertionError('source viscous range audit must differ')
        if not np.all(np.isfinite(expected)):raise AssertionError('native viscous range audit must remain finite')
    elif not np.isfinite(error) or error>2e-11:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def duplicate_audit(args):
    root=args.out/'audit-duplicate-types';s,commands=prepare(root,fixture(),.1,((1,.5),(1,2.)),None,3,False);commands += ['run 0','write_dump all custom owners.dump id fx fy fz modify sort id format float %.17g'];run_source(args,root,commands,8);source=dump_rows(root/'owners.dump',len(s.ids))
    try:ViscousDrag(.1,type_scales=((1,.5),(1,2.)))
    except ValueError as exc:message=str(exc)
    else:raise AssertionError('duplicate native drag scale must be rejected')
    if max(abs(a+.2*v) for a,v in zip(source[0][0,1:],s.velocities[0]))>3e-17:raise AssertionError('source retains last duplicate type scale')
    (root/'native.json').write_text(json.dumps(dict(rejected=message,source_last_scale=2.),indent=2)+'\n');return dict(case=root.name,native_rejected=True,source_last_scale=2.)


def independent():
    rng=Random(89);records=[]
    for index in range(36):
        mass=rng.uniform(.1,8.);gamma=rng.uniform(-.02,.02);scale=rng.uniform(.1,2.);velocity=tuple(rng.uniform(-1.,1.) for k in range(3));position=(1.,2.,3.);s=State((0,),(mass,),(position,),(velocity,));model=ViscousDrag(gamma,type_scales=((1,scale),));final=list(velocity_verlet(s,(model,),.001,16))[-1][0]
        with localcontext() as context:
            context.prec=100;D=Decimal;c=D(gamma)*D(scale)*D(.001)/D(mass);factor=(1-c/2)**2*(1-c)**15;drift=D(.001)*(1-c/2)*(1-(1-c)**16)/c;expected_v=tuple(float(D(v)*factor) for v in velocity);expected_x=tuple(float(D(x)+D(v)*drift) for x,v in zip(position,velocity));power=float(sum(D(gamma)*D(scale)*D(v)**2 for v in velocity))
        error=max(max(abs(a-b) for a,b in zip(final.velocities[0],expected_v)),max(abs(a-b) for a,b in zip(final.positions[0],expected_x)),abs(model.dissipation_rate(s)-power));bound=128*ulp(max(1.,*map(abs,expected_v),*map(abs,expected_x)))
        if error>bound:raise AssertionError(('100-digit discrete drag motion',index,error,bound))
        records.append(dict(case='100-digit-discrete-motion-power',index=index,max_absolute_error=error,rounding_bound=bound))
    s=State((0,),(2.,),((1.,1.,1.),),((1.,0.,0.),));model=ViscousDrag(.1);errors=[]
    for dt,steps in ((.01,100),(.005,200),(.0025,400)):
        final=list(velocity_verlet(s,(model,),dt,steps))[-1][0];errors.append(abs(final.velocities[0][0]-exp(-.05)))
    if not all(1.9<a/b<2.1 for a,b in zip(errors,errors[1:])):raise AssertionError('first-order continuous drag limit')
    records.append(dict(case='closed-exponential-limit',time=1.,timesteps=(.01,.005,.0025),errors=errors));final=list(velocity_verlet(s,(UniformField(force=(.05,0.,0.)),model),.01,100))[-1][0]
    with localcontext() as context:
        context.prec=100;D=Decimal;terminal=D(.05)/D(.1);c=D(.1)*D(.01)/2;expected=float(terminal+(D(1)-terminal)*(1-c/2)**2*(1-c)**99)
    error=abs(final.velocities[0][0]-expected)
    if error>64*ulp(1.):raise AssertionError('closed driven Stokes discrete response')
    records.append(dict(case='closed-driven-response',terminal_velocity=float(terminal),velocity=final.velocities[0],max_absolute_error=error));h=1e-4;force=evaluate(s,(model,)).forces[0][0];plus=replace(s,velocities=((1+h*force/2,0.,0.),));minus=replace(s,velocities=((1-h*force/2,0.,0.),));derivative=(plus.kinetic_energy-minus.kinetic_energy)/(2*h);error=abs(derivative+.1)
    if error>2e-12:raise AssertionError('drag power equals kinetic energy derivative')
    records.append(dict(case='closed-drag-power',removed_power=.1,energy_derivative=derivative,max_absolute_error=error));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    records=[];model=ViscousDrag(.01,particles=(0,1,2),type_scales=((1,.5),(2,2.)),virial_mode='position')
    for shape in ('point','sphere','body','mixed'):
        s=replace(geometry(fixture(),shape),types=(1,2,1,2));kwargs=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,89)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**kwargs,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials[1]!=model:raise AssertionError('viscous drag model restored')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                    if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy is not None:raise AssertionError('exact viscous-drag continuation')
            with np.load(path,allow_pickle=False) as archive:version=json.loads(archive['metadata'].item())['version']
            records.append(dict(case=name,frames=len(frames),exact_restart=True,checkpoint_version=version))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[]
    def state(shape,kind,dimension):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if kind=='skew' else (0.,)*3))
        if kind=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),velocities=tuple((x,y,0.) for x,y,z in s.velocities),cell=Cell((8.,)*3,(s.cell.tilts[0],0.,0.)))
        return geometry(s,shape)
    for shape,kind,group,gamma,typed,dimension,compose in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),(-.01,0.,.1),(False,True),(2,3),(False,True)):
        s=state(shape,kind,dimension);ids=None if group=='all' else (s.ids[::2] if group=='half' else ());scales=((1,.5),(3,-2.)) if typed else ();records.append(compare(args,f'snapshot-{shape}-{kind}-{group}-{gamma}-{typed}-{dimension}-{compose}',s,gamma,scales,ids=ids,dimension=dimension,compose=compose))
    for shape,kind,group,gamma,typed,dimension,compose in product(('point','sphere','body','mixed'),('orthogonal','skew'),('all','half'),(-.01,.1),(False,True),(2,3),(False,True)):
        s=state(shape,kind,dimension);ids=None if group=='all' else s.ids[::2];scales=((1,.5),(3,-2.)) if typed else ();records.append(compare(args,f'trajectory-{shape}-{kind}-{group}-{gamma}-{typed}-{dimension}-{compose}',s,gamma,scales,ids=ids,dimension=dimension,compose=compose,dynamic=True))
    s=State((0,),(1.,),((1.,1.,1.),),((1e-300,0.,0.),),Cell((8.,)*3));audits.append(compare(args,'audit-coefficient-overflow',s,1e308,((1,2.),),audit='precomputed-coefficient-overflow'));s=replace(s,masses=(1e-300,),velocities=((1e150,0.,0.),));audits.append(compare(args,'audit-coefficient-underflow',s,1e-300,((1,1e-100),),audit='precomputed-coefficient-underflow'));audits.append(duplicate_audit(args));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
