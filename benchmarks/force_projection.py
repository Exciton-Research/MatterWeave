"""Source line/plane projections, exact directional ratios and constrained forces."""

import argparse
from dataclasses import asdict,replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import State,Cell,ForceProjection,ForceOverride,UniformField,evaluate,velocity_verlet
from benchmarks.force_override import compare,prepare,BASE,POST
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_force_projection import literal
from tests.test_intrinsic_torque import fixture,shaped


DIRECTIONS=((1.,0.,0.),(1.,2.,-3.),(-.2,.3,.4))


def audits(args):
    records=[]
    cases=(('direction-norm-overflow',(1e308,)*3,(.1,.2,.3)),('direction-norm-underflow',(1e-300,)*3,(.1,.2,.3)),('dot-overflow',(1.,)*3,(1.7e308,)*3),('near-parallel-residual',(1.,1.,0.),(1.,1.+2**-52,0.)))
    for mode,(name,direction,force) in product(('line','plane'),cases):
        if name=='near-parallel-residual' and mode=='line':continue
        s=State((0,),(1.,),((1.,1.,1.),),((0.,)*3,),Cell((8.,)*3));root=args.out/('audit-'+mode+'-'+name);s,commands=prepare(root,s,s.ids,direction,None,False,False,projection=mode);index=next(i for i,line in enumerate(commands) if line.startswith('fix prior '));commands[index:index]=['fix previous all addforce '+' '.join(format(v,'.17g') for v in force)];commands += ['run 0','write_dump all custom owners.dump id fx fy fz modify sort id format float %.17g'];model=ForceProjection(direction,mode);response=model.apply(s,(force,));native=evaluate(s,(ForceOverride(force),model)).forces
        if name=='direction-norm-underflow':
            (root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
            if not completed.returncode or 'Illegal fix '+mode+'force command' not in completed.stdout:raise AssertionError('source squared direction norm underflow rejects')
            rejected=True
        else:
            rows=run_source(args,root,commands,11);source=dump_rows(root/'owners.dump',1)[0][:,1:4]
            if np.all(np.isfinite(source)) and np.allclose(source,np.array(native),rtol=1e-12,atol=0.):raise AssertionError('source projection arithmetic audit must differ')
            (root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');rejected=False
        if not np.all(np.isfinite(native)):raise AssertionError('native projected force must remain finite')
        (root/'native.json').write_text(json.dumps(dict(forces=native,response=asdict(response)),indent=2)+'\n');records.append(dict(case=root.name,source_rejected=rejected,native_force_finite=True))
    return records


def independent():
    rng=Random(96);records=[]
    for index in range(36):
        s=fixture();forces=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for i in s.ids);s=replace(s,velocities=tuple(tuple(rng.uniform(-1.,1.) for k in range(3)) for i in s.ids));direction=tuple(rng.uniform(-2.,2.) for k in range(3));mode='line' if index%2 else 'plane';ids=None if index%3 else s.ids[::2];r=ForceProjection(direction,mode,particles=ids).apply(s,forces);expected,power=literal(s,forces,direction,mode,ids);error=max(abs(a-b) for row,target in zip(r.forces,expected) for a,b in zip(row,target));error=max(error,abs(r.mechanical_power_change-power))
        if error:raise AssertionError('100-digit force projection and power')
        records.append(dict(case='100-digit-projection-work',index=index,mode=mode,max_absolute_error=error))
    s=State((0,),(2.,),((1.,1.,1.),),((0.,1.,.5),));base=UniformField(force=(2.,3.,4.))
    for mode,target_x,target_v in (('line',(1.5,2.,1.5),(1.,1.,.5)),('plane',(1.,2.75,2.5),(0.,2.5,2.5))):
        final=list(velocity_verlet(s,(base,ForceProjection((1.,0.,0.),mode)),.01,100))[-1][0];error=max(abs(a-b) for row,target in ((final.positions[0],target_x),(final.velocities[0],target_v)) for a,b in zip(row,target))
        if error>3e-14:raise AssertionError('closed projected acceleration with unmodified initial velocity')
        records.append(dict(case='closed-'+mode+'-motion',positions=final.positions,velocities=final.velocities,max_absolute_error=error))
    s=fixture();old=((1.,2.,3.),)*4;line=ForceProjection((1.,1.,0.),'line').apply(s,old);plane=ForceProjection((1.,1.,0.),'plane').apply(s,old)
    if line.forces!=((1.5,1.5,0.),)*4 or plane.forces!=((-.5,.5,3.),)*4:raise AssertionError('closed complementary projections')
    records.append(dict(case='closed-complements',line=line.forces[0],plane=plane.forces[0]));reference=ForceProjection((1.,2.,-3.)).apply(s,old).forces
    for factor in (-1.,2.**900,2.**-900):
        if ForceProjection(tuple(factor*v for v in (1.,2.,-3.))).apply(s,old).forces!=reference:raise AssertionError('exact projection scale/sign invariance')
    records.append(dict(case='closed-direction-scale-invariance',factors=(-1.,2.**900,2.**-900),exact=True));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    records=[]
    for mode,shape in product(('line','plane'),('point','sphere','body','mixed')):
        s=fixture() if shape=='point' else shaped(fixture(),shape);terms=(NMPair(epsilon=.03),UniformField(force=BASE),ForceProjection((1.,2.,-3.),mode,particles=(1,2,3)),UniformField(force=POST));geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,96)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+mode+'-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials!=terms:raise AssertionError('force projection order must survive continuation')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','angular_velocities','torques','quaternions','angular_momenta'):
                    if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy is not None:raise AssertionError('force projection pressure/energy continuation')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def state(shape,geometry):
        s=fixture() if shape=='point' else shaped(fixture(),shape);s=replace(s,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for shape,geometry,group,mode,direction,composition in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),('line','plane'),DIRECTIONS,('bare','base','post')):
        s=state(shape,geometry);ids=s.ids if group=='all' else (s.ids[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{mode}-{direction}-{composition}',s,direction,ids=ids,base=composition!='bare',post=composition=='post',projection=mode))
    for shape,geometry,group,mode,direction,post in product(('point','sphere','body','mixed'),('orthogonal','skew'),('all','half'),('line','plane'),DIRECTIONS,(False,True)):
        s=state(shape,geometry);ids=s.ids if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{mode}-{direction}-{post}',s,direction,ids=ids,base=True,post=post,dynamic=True,projection=mode))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits(args),independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(result['source_audits']),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
