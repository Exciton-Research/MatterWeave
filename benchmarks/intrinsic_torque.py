"""Constant intrinsic torque: matched source fields/spin and analytic dynamics."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,sin,ulp
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import (State,Cell,IntrinsicTorque,BlockRegion,SphereRegion,
    MovingRegion,OpenRegion,evaluate,velocity_verlet)
from matterweave.region_kinetics import region_particle_ids
from benchmarks.mass_rotation import write_data
from benchmarks.boolean_regions import source_regions
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture,shaped


BASE=(.003,-.002,.001)


def region_for(kind):
    if kind=='none':return None
    if kind=='sphere':return SphereRegion((2.7,2.7,2.3),1.4)
    if kind=='moving':return MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.))
    return BlockRegion((-1.,3.3,-1.,4.,-1.,4.))


def prepare(root,s,ids,torque,every,region,base):
    root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if not any(s.cell.tilts):
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line for line in lines if not line.endswith('xy xz yz'))+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group,'group rotors id '+' '.join(str(s.ids.index(pid)+1) for pid in finite),'group points subtract all rotors']
    commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if region is not None:commands += source_regions(region,dual=False)
    if base:commands += ['fix baseline rotors addtorque/atom '+' '.join(map(str,BASE))]
    commands += ['fix drive selected addtorque/atom '+' '.join(format(v,'.17g') for v in torque)+f' every {every}'+(' region container' if region is not None else ''),'thermo_style custom step f_drive[1] f_drive[2] f_drive[3]','thermo_modify norm no format float %.17g','thermo 1'];return s,commands


def compare(args,name,s,torque,*,ids,every=1,region=None,base=False,dynamic=False,audit=None):
    root=args.out/name;s,commands=prepare(root,s,ids,torque,every,region,base);spin='omegax omegay omegaz' if s.radii is not None else 'angmomx angmomy angmomz';columns='id xu yu zu tqx tqy tqz '+spin;model=IntrinsicTorque(torque,particles=ids,every=every,region=region);finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));potentials=(IntrinsicTorque(BASE,particles=finite),model) if base else (model,)
    if dynamic:
        commands += ['fix rotate rotors '+('nve/sphere' if s.radii is not None else 'nve/asphere'),'fix translate points nve','timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,4);source=dump_rows(root/'owners.dump',len(s.ids));states=[item[0] for item in velocity_verlet(s,potentials,.0001,8)]
    else:
        commands += ['run 0','write_dump all custom before.dump '+columns+' modify sort id format float %.17g'];moves=tuple((.02*(i+1),0.,0.) for i in range(len(s.ids)));current=replace(s,step=1,positions=tuple(tuple(v+d for v,d in zip(row,delta)) for row,delta in zip(s.positions,moves)))
        for i,delta in enumerate(moves,1):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in delta)+' units box','group shifted delete']
        commands += ['reset_timestep 1','run 0','write_dump all custom after.dump '+columns+' modify sort id format float %.17g'];rows=run_source(args,root,commands,4);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));states=[s,current]
    error=0.;native=[];original=(0.,)*3
    if len(rows)!=len(states) or len(source)!=len(states):raise AssertionError('intrinsic-torque source frame count')
    for row,owners,current in zip(rows,source,states):
        result=evaluate(current,potentials);spin=current.angular_velocities if current.radii is not None else current.angular_momenta
        if current.step%every==0:
            selected=region_particle_ids(current,region,ids=ids) if region is not None else ids;original=tuple(len(selected)*v if base else 0. for v in BASE)
        expected=np.array((*original,*np.array(current.positions).ravel(),*np.array(result.torques).ravel(),*np.array(spin).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel()));native.append(dict(step=current.step,positions=current.positions,torques=result.torques,spin=spin,source_original_torque=original))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        if np.array_equal(source[-1][:,4:7],np.array(native[-1]['torques'])):raise AssertionError('source intrinsic torque audit must differ')
    elif not np.isfinite(error) or error>2e-11:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def point_audit(args):
    s=shaped(fixture(),'mixed');root=args.out/'audit-intrinsic-point';s,commands=prepare(root,s,s.ids,(.01,.02,.03),1,None,False);commands += ['run 0','write_dump all custom owners.dump id tqx tqy tqz modify sort id format float %.17g'];run_source(args,root,commands,4);source=dump_rows(root/'owners.dump',len(s.ids))
    try:evaluate(s,(IntrinsicTorque((.01,.02,.03)),))
    except ValueError as exc:message=str(exc)
    else:raise AssertionError('native torque on intrinsic point must be rejected')
    if tuple(source[0][0,1:])!=(.01,.02,.03):raise AssertionError('source stores torque on the point slot')
    (root/'native.json').write_text(json.dumps(dict(rejected=message,source_point_torque=tuple(source[0][0,1:])),indent=2)+'\n');return dict(case=root.name,native_rejected=True,source_point_torque=(.01,.02,.03))


def independent():
    rng=Random(86);records=[]
    for index in range(36):
        mass=rng.uniform(.1,8.);radius=rng.uniform(.1,1.);omega=tuple(rng.uniform(-1.,1.) for k in range(3));torque=tuple(rng.uniform(-.3,.3) for k in range(3));s=State((0,),(mass,),((0.,)*3,),((0.,)*3,),radii=(radius,),angular_velocities=(omega,));final=list(velocity_verlet(s,(IntrinsicTorque(torque),),.01,16))[-1][0]
        with localcontext() as context:
            context.prec=100;D=Decimal;inertia=D('.4')*D(mass)*D(radius)**2;expected=tuple(float(D(v)+D(t)*D(.01)*16/inertia) for v,t in zip(omega,torque))
        error=max(abs(a-b) for a,b in zip(final.angular_velocities[0],expected));bound=64*ulp(max(1.,*map(abs,expected)))
        if error>bound:raise AssertionError(('100-digit sphere spin',index,error,bound))
        records.append(dict(case='100-digit-sphere-spin',index=index,max_absolute_error=error,rounding_bound=bound))
    s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),semiaxes=((.5,)*3,),angular_momenta=((0.,0.,.04),));final=list(velocity_verlet(s,(IntrinsicTorque((0.,0.,.1)),),.01,100))[-1][0];error=max(abs(a-b) for a,b in zip(final.quaternions[0],(cos(.225),0.,0.,sin(.225))))
    if error>4e-15 or abs(final.angular_momenta[0][2]-.14)>3e-15:raise AssertionError('closed body orientation with constant space torque')
    records.append(dict(case='closed-body-spin',angle=.45,angular_momentum=final.angular_momenta[0],max_absolute_error=error));s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),radii=(.5,),angular_velocities=((0.,)*3,));final=list(velocity_verlet(s,(IntrinsicTorque((0.,0.,.1),every=3),),.01,6))[-1][0]
    if abs(final.angular_velocities[0][2]-.01)>3e-18:raise AssertionError('closed scheduled torque half-step endpoints')
    records.append(dict(case='closed-scheduled-pulses',steps=6,every=3,angular_velocity=final.angular_velocities[0]));s=replace(s,positions=((3.1,0.,0.),));region=MovingRegion(BlockRegion((-1.,3.05,-1.,1.,-1.,1.)),displacement=('.02*s',0.,0.));final=list(velocity_verlet(s,(IntrinsicTorque((0.,0.,.1),every=3,region=region),),.01,9))[-1][0]
    if abs(final.angular_velocities[0][2]-.0125)>4e-18:raise AssertionError('closed moving-region torque entry')
    records.append(dict(case='closed-moving-region-entry',steps=9,entry_step=3,angular_velocity=final.angular_velocities[0]));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();region=MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.));model=IntrinsicTorque((.01,.02,.03),particles=(1,2,3),every=3,region=region);records=[]
    for shape in ('sphere','body','mixed'):
        current=shaped(s,shape);geometry=dict(radii=current.radii,angular_velocities=current.angular_velocities,semiaxes=current.semiaxes,quaternions=current.quaternions,angular_momenta=current.angular_momenta)
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,86)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials[1]!=model:raise AssertionError('intrinsic torque settings restored')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                    if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy:raise AssertionError('exact intrinsic-torque ensemble continuation')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[]
    def state(shape,geometry):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return shaped(s,shape)
    torques=((0.,)*3,(.01,0.,0.),(.01,-.02,.03))
    for shape,geometry,group,region_kind,every,torque,compose in product(('sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),('none','block','sphere','moving'),(1,3),torques,(False,True)):
        s=state(shape,geometry);finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));ids=finite if group=='all' else (finite[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{region_kind}-{every}-{torque}-{compose}',s,torque,ids=ids,every=every,region=region_for(region_kind),base=compose))
    for shape,geometry,group,region_kind,every,torque,compose in product(('sphere','body','mixed'),('orthogonal','skew'),('all','half'),('none','moving'),(1,3),torques[1:],(False,True)):
        s=state(shape,geometry);finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));ids=finite if group=='all' else finite[::2];records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{region_kind}-{every}-{torque}-{compose}',s,torque,ids=ids,every=every,region=region_for(region_kind),base=compose,dynamic=True))
    opened=OpenRegion(BlockRegion((-1.,3.3,-1.,4.,-1.,4.)),(1,));s=state('sphere','orthogonal');audits.append(compare(args,'audit-open-membership',s,(.01,.02,.03),ids=s.ids,region=opened,audit='source-open-surface-matches-all'));audits.append(point_audit(args));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
