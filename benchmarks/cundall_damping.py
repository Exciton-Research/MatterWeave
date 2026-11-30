"""Matched Cundall snapshots/trajectories and independent mechanical work."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import nextafter,ulp
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import State,Cell,CundallDamping,LennardJones,UniformField,IntrinsicTorque,evaluate,velocity_verlet
from benchmarks.sphere_rotational_drag import prepare,BASE
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_cundall_damping import DampedForces,literal
from tests.test_sphere_rotational_drag import system


DRIVE=(.01,-.02,.03)
MODES=dict(none={},typed=dict(type_scales=((1,.5),(3,-2.))),particle=dict(scale='1+.01*s+.1*x'))


def compare(args,name,s,linear,angular,options,*,ids=None,compose=False,dynamic=False,audit=None,force=DRIVE,native_chain=False,postforce=False):
    root=args.out/name;s,commands=prepare(root,s,linear,options,ids,True);commands=[line for line in commands if not line.startswith('fix damping')];commands += ['fix push all addforce '+' '.join(format(v,'.17g') for v in force),'fix_modify push energy yes']
    if compose:commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes']
    suffix=''
    if options.get('type_scales'):suffix=''.join(f' scale {kind} {ratio:.17g}' for kind,ratio in options['type_scales'])
    elif 'scale' in options:suffix=' scale v_dragscale'
    commands += [f'fix damping selected damping/cundall {linear:.17g} {angular:.17g}'+suffix];policy=CundallDamping(linear,angular,particles=ids,**options);terms=(UniformField(force=force),IntrinsicTorque(BASE))
    if compose:terms=(LennardJones(epsilon=.03),*terms)
    active=(*terms,policy) if native_chain else (DampedForces(policy,terms),)
    if postforce:
        commands += ['fix after all addforce .002 .001 -.001','fix_modify after energy yes'];active=(*active,UniformField(force=(.002,.001,-.001)))
    columns='id xu yu zu fx fy fz tqx tqy tqz vx vy vz omegax omegay omegaz'
    if dynamic:
        commands += ['fix integrate all nve/sphere','timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids));samples=list(velocity_verlet(s,active,.0001,8))
    else:
        commands += ['run 0','write_dump all custom before.dump '+columns+' modify sort id format float %.17g'];velocities=tuple(tuple(v*(1+.1*(i+1)) for v in row) for i,row in enumerate(s.velocities));spins=tuple(tuple(v*(1+.1*(i+1)) for v in row) for i,row in enumerate(s.angular_velocities));current=replace(s,step=1,velocities=velocities,angular_velocities=spins)
        for i,(v,w) in enumerate(zip(velocities,spins),1):commands += [f'set atom {i} vx {v[0]:.17g} vy {v[1]:.17g} vz {v[2]:.17g}',f'set atom {i} omega '+' '.join(format(x,'.17g') for x in w)]
        commands += ['reset_timestep 1','run 0','write_dump all custom after.dump '+columns+' modify sort id format float %.17g'];rows=run_source(args,root,commands);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));samples=[(state,evaluate(state,active)) for state in (s,current)]
    error=0.;native=[]
    if len(rows)!=len(source) or len(rows)!=len(samples):raise AssertionError('Cundall source frame count')
    for row,owners,(state,result) in zip(rows,source,samples):
        expected=np.array((result.energy,*np.array(state.positions).ravel(),*np.array(result.forces).ravel(),*np.array(result.torques).ravel(),*np.array(state.velocities).ravel(),*np.array(state.angular_velocities).ravel()));observed=np.array((row[1],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel(),*owners[:,10:13].ravel(),*owners[:,13:16].ravel()));base=evaluate(state,terms);response=policy.apply(state,base.forces,base.torques);native.append(dict(step=state.step,positions=state.positions,velocities=state.velocities,angular_velocities=state.angular_velocities,integration_forces=result.forces,integration_torques=result.torques,**asdict(response)))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        expected=np.array(samples[-1][1].forces);observed=source[-1][:,4:7]
        if np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-12,atol=0.):raise AssertionError('Cundall source range audit must differ')
        if not np.all(np.isfinite(expected)):raise AssertionError('native Cundall forces must remain finite')
    elif not np.isfinite(error) or error>2e-11:raise AssertionError((name,error))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(91);records=[]
    for index in range(36):
        s=system();s=replace(s,velocities=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for i in s.ids),angular_velocities=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for i in s.ids));forces=tuple(tuple(rng.uniform(-10.,10.) for k in range(3)) for i in s.ids);torques=tuple(tuple(rng.uniform(-1.,1.) for k in range(3)) for i in s.ids);linear=rng.uniform(-.2,1.2);angular=rng.uniform(-.2,1.2);scale=rng.uniform(-2.,2.);ids=None if index%2 else s.ids[::2];actual=CundallDamping(linear,angular,particles=ids,scale=scale).apply(s,forces,torques);f,t,p,a=literal(s,forces,torques,linear,angular,(scale,)*len(s.ids),ids);error=max(abs(x-y) for left,right in ((actual.forces,f),(actual.torques,t)) for row,target in zip(left,right) for x,y in zip(row,target));error=max(error,abs(actual.damping_power-p),abs(actual.removed_power-a))
        if error:raise AssertionError('100-digit Cundall force/torque/power')
        records.append(dict(case='100-digit-wrenches-and-power',index=index,max_absolute_error=error))
    s=State((0,),(2.,),((0.,)*3,),((1.,0.,0.),),radii=(.5,),angular_velocities=((0.,0.,1.),));model=DampedForces(CundallDamping(.5,.25),(UniformField(force=(2.,0.,0.)),IntrinsicTorque((0.,0.,.2))));final=list(velocity_verlet(s,(model,),.01,100))[-1][0];error=max(abs(final.positions[0][0]-1.25),abs(final.velocities[0][0]-1.5),abs(final.angular_velocities[0][2]-1.75))
    if error>100*ulp(2.):raise AssertionError('closed Cundall constant acceleration/spin')
    records.append(dict(case='closed-constant-acceleration-spin',time=1.,position=final.positions[0],velocity=final.velocities[0],angular_velocity=final.angular_velocities[0],max_absolute_error=error));response=CundallDamping(.5,.25).apply(s,((4.,0.,0.),),((0.,0.,2.),))
    if response.damping_power!=2.5 or response.removed_power!=2.5:raise AssertionError('closed Cundall mechanical power')
    records.append(dict(case='closed-work',damping_power=response.damping_power,removed_power=response.removed_power));s=replace(s,velocities=((1e200,0.,0.),),angular_velocities=((0.,)*3,));response=CundallDamping(1e-300,0.,scale=1e-100).apply(s,((1e300,0.,0.),))
    if response.removed_power!=0. or abs(response.damping_power/1e100-1.)>3e-16:raise AssertionError('ideal and rounded power separated')
    records.append(dict(case='unresolved-force-correction',ideal_power=response.damping_power,removed_power=response.removed_power));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[]
    def state(kind):
        s=replace(system(),cell=Cell((8.,)*3,(1.,-.5,.25) if kind=='skew' else (0.,)*3))
        if kind=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for kind,group,linear,angular,(mode,options),compose in product(('orthogonal','skew','unwrapped'),('all','half','empty'),(-.1,0.,.8,1.2),(0.,.4,1.),MODES.items(),(False,True)):
        s=state(kind);ids=None if group=='all' else (s.ids[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{kind}-{group}-{linear}-{angular}-{mode}-{compose}',s,linear,angular,options,ids=ids,compose=compose))
    for kind,group,linear,(mode,options),compose in product(('orthogonal','skew'),('all','half'),(-.1,.4,.8),MODES.items(),(False,True)):
        s=state(kind);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{kind}-{group}-{linear}-{mode}-{compose}',s,linear,.3,options,ids=ids,compose=compose,dynamic=True))
    s=State((0,),(1.,),((1.,1.,1.),),((1e-200,0.,0.),),Cell((8.,)*3),radii=(.5,),angular_velocities=((0.,)*3,));audits.append(compare(args,'audit-product-sign-underflow',s,.5,0.,{},force=(-1e-200,0.,0.),audit='negative-force-velocity-product-underflows'));s=replace(s,velocities=((1e-10,0.,0.),));audits.append(compare(args,'audit-scaled-coefficient-overflow',s,1e308,0.,dict(type_scales=((1,2.),)),force=(1e-300,0.,0.),audit='scaled-coefficient-overflow-before-force'));s=replace(s,velocities=((1.,0.,0.),));audits.append(compare(args,'audit-near-unit-cancellation',s,nextafter(1.,2.),0.,dict(scale=1.-2**-52),force=(1.,0.,0.),audit='coefficient-rounded-before-near-unit-subtraction'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent());(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']))),flush=True)


if __name__=='__main__':main()
