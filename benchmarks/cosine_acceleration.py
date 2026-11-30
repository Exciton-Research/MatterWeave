"""Cosine external drive: source forces, trajectories and analytic work/motion."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin,ulp
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import State,Cell,CosineAcceleration,LennardJones,evaluate,velocity_verlet
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_cosine_acceleration import fixture,literal


def compare(args,name,s,amplitude,*,ids=None,dynamic=False,pair=False,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if not any(s.cell.tilts):
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line for line in lines if not line.endswith('xy xz yz'))+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','processors 1 1 1','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    model=CosineAcceleration(amplitude,particles=ids);potentials=(LennardJones(epsilon=.03),model) if pair else (model,)
    if pair:commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes']
    commands += [f'fix drive selected accelerate/cos {amplitude:.17g}','compute stress all pressure NULL virial','thermo_style custom step pe '+' '.join('c_stress['+str(i)+']' for i in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1']
    if dynamic:
        commands += ['fix integrate all nve','timestep .001','dump samples all custom 1 owners.dump id xu yu zu fx fy fz vx vy vz','dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,8);source=dump_rows(root/'owners.dump',len(s.ids));states=[item[0] for item in velocity_verlet(s,potentials,.001,8)]
    else:
        commands += ['run 0','write_dump all custom before.dump id xu yu zu fx fy fz vx vy vz modify sort id format float %.17g'];moves=tuple((.01*(i+1),-.02*(i+1),.03*(i+1)) for i in range(len(s.ids)));current=replace(s,positions=tuple(tuple(v+d for v,d in zip(row,delta)) for row,delta in zip(s.positions,moves)))
        for i,delta in enumerate(moves,1):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in delta)+' units box','group shifted delete']
        commands += ['run 0','write_dump all custom after.dump id xu yu zu fx fy fz vx vy vz modify sort id format float %.17g'];rows=run_source(args,root,commands,8);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));states=[s,current]
    error=0.;native=[]
    if len(rows)!=len(states) or len(source)!=len(states):raise AssertionError('cosine acceleration source frame count')
    for row,owners,current in zip(rows,source,states):
        actual=evaluate(current,potentials,virial=True);values=(actual.energy,*(v/current.cell.volume for v in actual.virial),*np.array(current.positions).ravel(),*np.array(actual.forces).ravel(),*np.array(current.velocities).ravel());observed=(*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel());expected=np.array(values);observed=np.array(observed);native.append(dict(energy=actual.energy,forces=actual.forces,virial=actual.virial,positions=current.positions,velocities=current.velocities))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        expected=np.array(native[-1]['forces']);observed=source[-1][:,4:7]
        if np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-11,atol=0.):raise AssertionError('source cosine-drive audit must differ')
        if not np.all(np.isfinite(expected)):raise AssertionError('native drive audit must remain finite')
    elif not np.isfinite(error) or error>2e-11:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(85);records=[]
    for index in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,8.) for _ in s.ids),positions=tuple(tuple(rng.uniform(0.,8.) for k in range(3)) for _ in s.ids));model=CosineAcceleration(rng.uniform(-.3,.3),particles=None if index%2 else s.ids[::2],virial_mode='position');actual=evaluate(s,(model,),virial=True);forces=literal(s,model);error=max(abs(a-b) for row,expected in zip(actual.forces,forces) for a,b in zip(row,expected))
        if error>3e-15:raise AssertionError(('100-digit cosine drive',index,error))
        records.append(dict(case='100-digit-random-force',index=index,max_absolute_error=error,position_moment=actual.virial,position_moment_lower=actual.virial_lower))
    s=State((0,1),(1.,3.),((1.,1.,0.),(1.,1.,4.)),((.1,0.,0.),(-.2,0.,0.)),Cell((8.,)*3));model=CosineAcceleration(.5);final=list(velocity_verlet(s,(model,),.01,100))[-1][0];error=max(max(abs(final.positions[i][0]-(s.positions[i][0]+s.velocities[i][0]+.5*a)),abs(final.velocities[i][0]-(s.velocities[i][0]+a))) for i,a in enumerate((.5,-.5)))
    if error>200*ulp(1.):raise AssertionError('closed constant-phase acceleration')
    records.append(dict(case='closed-constant-phase-motion',time=1.,max_absolute_error=error,rounding_bound=200*ulp(1.)));s=State((0,),(1.,),((1.,1.,2.),),((.1,0.,.3),),Cell((8.,)*3));model=CosineAcceleration(.2);omega=2*pi*.3/8;phase=pi/2;expected_x=1.+.1+.2*(cos(phase)-cos(phase+omega)-omega*sin(phase))/omega**2;expected_v=.1+.2*(sin(phase+omega)-sin(phase))/omega;errors=[]
    for dt,steps in ((.01,100),(.005,200),(.0025,400)):
        final=list(velocity_verlet(s,(model,),dt,steps))[-1][0];errors.append(max(abs(final.positions[0][0]-expected_x),abs(final.velocities[0][0]-expected_v)))
    if errors[0]/errors[1]<3.9 or errors[1]/errors[2]<3.9:raise AssertionError('closed moving-phase second-order integration')
    records.append(dict(case='closed-moving-phase-motion',time=1.,timesteps=(.01,.005,.0025),errors=errors));bottom=State((0,),(2.,),((0.,0.,0.),),((0.,)*3,),Cell((8.,)*3));top=replace(bottom,positions=((1.,0.,4.),));model=CosineAcceleration(.5);work=evaluate(bottom,(model,)).forces[0][0]-evaluate(top,(model,)).forces[0][0]
    if work!=2.:raise AssertionError('closed nonconservative loop work')
    records.append(dict(case='closed-rectangle-work',loop_work=work,potential_energy=0.));s=State((0,1),(1.,3.),((1.,1.,0.),(1.,1.,4.)),((0.,)*3,)*2,Cell((8.,)*3));actual=evaluate(s,(model,))
    if actual.forces!=((.5,0.,0.),(-1.5,0.,0.)):raise AssertionError('closed mass-weighted acceleration forces')
    records.append(dict(case='closed-mass-weighted-force',forces=actual.forces));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();model=CosineAcceleration(.1,particles=(0,2),virial_mode='position');records=[]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,85)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials[1]!=model:raise AssertionError('cosine acceleration settings restored')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                    if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.potential_energy!=b.potential_energy or a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy:raise AssertionError('exact driven ensemble continuation')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[]
    def state(shape,geometry):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return shaped(s,shape)
    for shape,geometry,group,amplitude,pair in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),(-.1,0.,.1),(False,True)):
        s=state(shape,geometry);ids=None if group=='all' else (s.ids[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{amplitude}-{pair}',s,amplitude,ids=ids,pair=pair))
    for shape,geometry,group,amplitude,pair in product(('point','sphere','body','mixed'),('orthogonal','skew'),('all','half'),(-.1,.1),(False,True)):
        s=state(shape,geometry);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{amplitude}-{pair}',s,amplitude,ids=ids,pair=pair,dynamic=True))
    s=State((0,1),(1.,3.),((.01,.01,0.),(.01,.01,5e307)),((0.,)*3,)*2,Cell((.1,.1,1e308)));audits.append(compare(args,'audit-phase-product',s,.1,audit='raw-angle-overflow'));audits.append(compare(args,'audit-inactive-large-phase',s,0.,audit='zero-times-invalid-phase'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
