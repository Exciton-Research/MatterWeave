"""Multi-face MDR region histories, source confinement and independent forces."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import exp,hypot,sqrt
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np

from matterweave import (MDRContact,BlockRegion,PrismRegion,CylinderRegion,PlaneRegion,SphereRegion,MovingRegion,
    State,Cell,evaluate,NoseHoover,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.mdr import compare,continuation,analytic as foundations
from benchmarks.sphere_contacts import reference
from tests.test_mdr_facets import material


def cases():
    bounds=(3.499,4.501)*3
    yield 'block',BlockRegion(bounds),(4.,)*3
    prism=PrismRegion(bounds,(.01,.005,-.007));center=tuple(x+d for x,d in zip(bounds[::2],prism._cell.cartesian((.5,)*3)));yield 'prism',prism,center
    for axis in 'xyz':
        point=[4.,4.,4.];point[('xyz'.index(axis)+1)%3]+=.099;yield 'cylinder-'+axis,CylinderRegion(axis=axis,center=(4.,)*3,radius=.6,lower=3.499,upper=4.501),tuple(point)


def separate_facets(model):
    rows=[]
    for region,gamma in model.region_walls:
        moving=type(region) is MovingRegion;base=region.region if moving else region;facets=[]
        if type(base) in (PlaneRegion,SphereRegion):facets.append(base)
        elif type(base) is BlockRegion:
            for axis in range(3):
                for position,sign in ((base.bounds[2*axis],1.),(base.bounds[2*axis+1],-1.)):
                    origin=tuple(position if k==axis else 0. for k in range(3));normal=tuple(sign if k==axis else 0. for k in range(3));facets.append(PlaneRegion(origin,normal))
        elif type(base) is PrismRegion:
            origin=np.array(base.bounds[::2]);basis=np.asarray(base._cell.vectors)
            for axis in range(3):
                normal=np.cross(basis[(axis+1)%3],basis[(axis+2)%3])
                facets.extend((PlaneRegion(tuple(origin),tuple(normal)),PlaneRegion(tuple(origin+basis[axis]),tuple(-normal))))
        else:
            facets.append(replace(base,lower=None,upper=None));axis='xyz'.index(base.axis)
            for position,sign in ((base.lower,1.),(base.upper,-1.)):
                if position is None:continue
                origin=tuple(position if k==axis else base.center[k] for k in range(3));normal=tuple(sign if k==axis else 0. for k in range(3));facets.append(PlaneRegion(origin,normal))
        rows.extend((replace(region,region=facet) if moving else facet,gamma) for facet in facets)
    return replace(model,region_walls=tuple(rows))


def history_audit(args):
    root=args.out/'audit-single-region-history';root.mkdir(parents=True,exist_ok=True);s=State((0,),(1.,),((4.,)*3,),((.3,.2,-.4),),Cell((8.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),));p=material(rolling=(.1,.02,.1),twisting=(.1,.02,.1),region_walls=((BlockRegion((3.499,4.501)*3),0.),),wall_dt=.0002);thermo,source=reference(root,args.lmp,s,p,.0002,160);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=160,pressure=True));errors=[float(np.max(abs(f.forces-a[:,7:10]))) for f,a in zip(frames,source)];record=dict(case=root.name,max_unmodified_source_force_difference=max(errors),first_different_step=next(i for i,error in enumerate(errors) if error>1e-9),source_mapping='history-slot to contact-index is consumed as its inverse')
    if args.patched_lmp:
        patched=root/'patched';patched.mkdir(exist_ok=True);_,atoms=reference(patched,args.patched_lmp,s,p,.0002,160);error=max(float(np.max(abs(f.forces-a[:,7:10]))) for f,a in zip(frames,atoms));record['max_patched_source_force_difference']=error
        if error>1e-8:raise AssertionError(('isolated history-index audit',error))
    if args.rebuilt_lmp:
        rebuilt=root/'rebuilt-baseline';rebuilt.mkdir(exist_ok=True);_,atoms=reference(rebuilt,args.rebuilt_lmp,s,p,.0002,160);error=max(float(np.max(abs(a-b))) for a,b in zip(atoms,source));record['max_rebuilt_baseline_difference']=error
        if error>1e-13:raise AssertionError(('rebuilt source archive differs from pinned binary',error))
    (root/'native.json').write_text(json.dumps([dict(step=f.step,positions=f.positions.tolist(),forces=f.forces.tolist(),radii=f.radii.tolist(),contact_history=f.contact_history) for f in frames],indent=2)+'\n');(root/'comparison.json').write_text(json.dumps(record,indent=2)+'\n');return [record]


def independent():
    records=foundations()
    for name,region,point in cases():
        origin_point=point
        for offset in (.003,.008,.015):
            point=tuple(x+d for x,d in zip(origin_point,(offset,-.6*offset,.4*offset)));s=State((0,),(1.,),(point,),((0.,)*3,),radii=(.5,));p=MDRContact(young=1000.,yield_stress=1e8,region_walls=((region,None),));result=evaluate(s,[p]);contacts=[]
            if type(region) in (BlockRegion,PrismRegion):
                basis=np.array(((1.002,0.,0.),(0.,1.002,0.),(0.,0.,1.002))) if type(region) is BlockRegion else np.array(((1.002,0.,0.),(.01,1.002,0.),(.005,-.007,1.002)));origin=np.array((3.499,)*3);point_array=np.array(point)
                for i in range(3):
                    normal=np.cross(basis[(i+1)%3],basis[(i+2)%3]);normal/=np.linalg.norm(normal)
                    for location,n in ((origin,normal),(origin+basis[i],-normal)):contacts.append((float(np.dot(point_array-location,n)),n))
            else:
                axis='xyz'.index(region.axis);delta=tuple(x-c if k!=axis else 0. for k,(x,c) in enumerate(zip(point,region.center)));rho=hypot(*delta);contacts=[(region.radius-rho,tuple(-x/rho for x in delta)),(point[axis]-region.lower,tuple(float(k==axis) for k in range(3))),(region.upper-point[axis],tuple(-float(k==axis) for k in range(3)))];
            expected=np.zeros(3);n=16384
            for distance,normal in contacts:
                overlap=.5-distance
                if overlap<=0.:continue
                A,B=2.,1.;a=B*sqrt(overlap/A*(1-overlap/A));values=[]
                for index in range(n+1):
                    x=a*index/n;height=A*x*x/(B*(B*.5+sqrt(B*B*.25-x*x)));values.append(overlap-height)
                force=2*p.modulus*a/(3*n)*(values[0]+values[-1]+4*sum(values[1:-1:2])+2*sum(values[2:-1:2]));force*=1+exp(10.7*overlap/.5-10.);expected+=force*np.array(normal)
            error=float(np.max(abs(np.array(result.forces[0])-expected)))
            if error>2e-8:raise AssertionError(('independent multi-face foundation',name,error))
            records.append(dict(case=name,offset=offset,active_faces=sum(distance<.5 for distance,normal in contacts),absolute_error=error))
    return records


def continuations(args):
    records=[]
    for name,region,point in cases():
        p=material(region_walls=((MovingRegion(region,displacement=('.000002*s',0.,0.)),None),),wall_dt=.0002);s=State((0,),(1.,),(point,),((.3,.2,-.4),),Cell((8.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),))
        for bath,options in (('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93,omega=True)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=8,pressure=True,**options));continuation(args.out/(name+'-'+bath+'.npz'),frames);records.append(dict(case=name+'-'+bath,frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    from matterweave.native import potential_spec
    region=MovingRegion(BlockRegion((3.499,4.501)*3),displacement=('.000002*s',0.,0.));p=material(region_walls=((region,None),),wall_dt=.0002);s=State((0,),(1.,),((4.,)*3,),((.3,.2,-.4),),Cell((8.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),));path=args.out/'deleted-source.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,periodic=s.cell.periodic,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[potential_spec(p)],dt=.0002,stages=[dict(name='motion',steps=24),dict(name='bath',steps=16,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[20]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[20:]):raise AssertionError('MDR face protocol tail count')
    for a,b in zip(after,frames[20:]):
        for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor or a.contact_history!=b.contact_history:raise AssertionError('MDR face protocol memory or pressure')
    records.append(dict(case='deleted-source-protocol',frames=len(frames),exact_restart=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--patched-lmp');parser.add_argument('--rebuilt-lmp');parser.add_argument('--tight-lmp',required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];adhesive_controls=[];adhesive_audits=[];dt=.0002
    for (name,region,point),motion,damping,law,gamma,trigger in product(tuple(cases()),('fixed','linear','shake'),(1,2),('linear_history','mindlin'),(0.,.01),(.5,.99)):
        shape=region if motion=='fixed' else MovingRegion(region,displacement=('.000002*s','-.000001*s','.000001*s') if motion=='linear' else ('.001*(1-cos(.04*s))','-.001*(1-cos(.04*s))','.001*(1-cos(.04*s))'));s=State((0,),(1.,),(point,),((.3,.2,-.4),),Cell((8.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),));p=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,damping_type=damping,bulk_trigger=trigger,tangential=law,tangential_stiffness=50.,tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),region_walls=((shape,gamma),),wall_dt=dt);label=f'{name}-{motion}-{damping}-{law}-{gamma}-{trigger}'
        if gamma:
            adhesive_audits.append(compare(args,label,s,p,steps=160,dt=dt,source_model=separate_facets(p),strict=False,checkpoint=False));tight=SimpleNamespace(out=args.out,lmp=args.tight_lmp);adhesive_controls.append(compare(tight,label+'-tight-root',s,p,steps=160,dt=dt,source_model=separate_facets(p)))
        else:records.append(compare(args,label,s,p,steps=160,dt=dt,source_model=separate_facets(p)))
    checks=independent();restarts=continuations(args);audits=history_audit(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,tightened_source_controls=adhesive_controls,adhesive_source_audits=adhesive_audits,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),tightened_source_controls=len(adhesive_controls),tightened_source_frames=sum(r['frames'] for r in adhesive_controls),source_audits=len(audits)+len(adhesive_audits),independent=len(checks),exact_continuations=len(records)+len(adhesive_controls)+len(restarts))),flush=True)


if __name__=='__main__':main()
