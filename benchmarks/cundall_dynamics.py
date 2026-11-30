"""Ordered native Cundall chains, source ordering and contact-aware continuation."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,CundallDamping,NoseHoover,IsotropicNPT,Langevin,UniformField,evaluate,velocity_verlet
from benchmarks.cundall_damping import compare,independent,MODES
from benchmarks.particle_expressions import continuation
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart
from tests.test_cundall_dynamics import models
from tests.test_sphere_rotational_drag import system


def continuations(args):
    records=[];s=system()
    for mode,options in (('none',{}),('typed',dict(type_scales=((1,.5),(2,2.)))),('particle',dict(scale='factor*radius^2*(1+.01*s)',parameters=(('factor',2.),)))):
        terms=(*models(options),UniformField(force=(.002,.001,-.001)))
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,92)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=terms,dt=.0001,steps=8,pressure=True,**controls));name='ensemble-'+mode+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials!=terms:raise AssertionError('Cundall force order must survive continuation')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy is not None:raise AssertionError('Cundall pressure and dissipative energy')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    from matterweave import GranularSDS
    from tests.test_granular_sds import pair
    from tests.test_mdr import pair as mdr_pair,model as mdr_model
    s=mdr_pair();s=replace(s,positions=(s.positions[0],(2.99,2.,2.)))
    for name,s,contact in (('sliding-rolling-twisting',pair(),GranularSDS(normal_stiffness=100.,tangential_stiffness=20.,friction=10.,rolling=(10.,.2,10.),twisting=(2.,.1,10.))),('mdr-radius-memory',s,mdr_model())):
        terms=(contact,CundallDamping(.4,.3,scale='radius'),UniformField(force=(.002,.001,-.001)));frames=list(periodic_md(s.positions,s.velocities,(8.,)*3,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=terms,dt=.0001,steps=8,pressure=True));path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
        for a,b in zip(after,frames[4:]):
            for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
            if a.contact_history!=b.contact_history or a.pressure_tensor!=b.pressure_tensor:raise AssertionError('Cundall contact metadata')
        records.append(dict(case=name,frames=len(frames),exact_restart=True,contact_rows=len(frames[-1].contact_history)))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def state(kind):
        s=replace(system(),cell=Cell((8.,)*3,(1.,-.5,.25) if kind=='skew' else (0.,)*3))
        if kind=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for kind,group,linear,(mode,options),compose,postforce in product(('orthogonal','skew','unwrapped'),('all','half','empty'),(-.1,.4,.8),MODES.items(),(False,True),(False,True)):
        s=state(kind);ids=None if group=='all' else (s.ids[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{kind}-{group}-{linear}-{mode}-{compose}-{postforce}',s,linear,.3,options,ids=ids,compose=compose,native_chain=True,postforce=postforce))
    for kind,group,linear,(mode,options),compose,postforce in product(('orthogonal','skew'),('all','half'),(.4,.8),MODES.items(),(False,True),(False,True)):
        s=state(kind);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{kind}-{group}-{linear}-{mode}-{compose}-{postforce}',s,linear,.3,options,ids=ids,compose=compose,dynamic=True,native_chain=True,postforce=postforce))
    checks=independent();s=system();terms=models();first=evaluate(s,terms);extra=UniformField(force=(.002,.001,-.001));after=evaluate(s,(*terms,extra));before=evaluate(s,(*terms[:-1],extra,terms[-1]))
    if after.forces==before.forces:raise AssertionError('Cundall order must be observable')
    for actual,base in zip(after.forces,first.forces):
        for a,b,c in zip(actual,base,extra.force):
            if a!=b+c:raise AssertionError('post-damping force remains undamped')
    checks.append(dict(case='closed-post-damping-addition',postforce=extra.force,ordering_changes_forces=True));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=checks,native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(checks),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
