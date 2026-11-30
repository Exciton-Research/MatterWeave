"""MDR curved/translated surfaces against source paths and elastic foundations."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import exp,hypot
from pathlib import Path
import platform

import numpy as np

from matterweave import (MDRContact,PlaneRegion,SphereRegion,CylinderRegion,MovingRegion,
    State,Cell,NoseHoover,AxisNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.mdr import compare,continuation,analytic as foundations
from benchmarks.sphere_contacts import reference


def cases():
    center=(4.,4.,4.);distance=.501
    yield 'plane',PlaneRegion((0.,0.,3.)),(4.,4.,3.+distance),(0.,0.,1.)
    n=(1/3,2/3,2/3);yield 'tilted-plane',PlaneRegion(center,(1.,2.,2.)),tuple(x+distance*a for x,a in zip(center,n)),n
    for side in ('in','out'):
        sign=-1. if side=='in' else 1.;point=(4.+2.+sign*distance,4.,4.);normal=(-1.,0.,0.) if side=='in' else (1.,0.,0.);yield 'sphere-'+side,SphereRegion(center,2.,side),point,normal
        for axis in 'xyz':
            k=(('xyz'.index(axis)+1)%3);point=list(center);point[k]+=2.+sign*distance;normal=tuple((-1. if side=='in' else 1.) if a==k else 0. for a in range(3));yield 'cylinder-'+axis+'-'+side,CylinderRegion(axis=axis,center=center,radius=2.,side=side),tuple(point),normal


def independent():
    records=foundations()
    # A local rigid flat gives the source MDR normal response independently
    # of boundary curvature. Curvature still changes modular spin resistance.
    for index,(name,region,point,normal) in enumerate(cases()):
        for delta in (.001,.02,.12):
            position=tuple(x-(.501-(.5-delta))*n for x,n in zip(point,normal));s=State((0,),(1.,),(position,),((0.,)*3,),radii=(.5,));p=MDRContact(young=1000.,yield_stress=1e8,region_walls=((region,None),));r=evaluate(s,[p]);d=.5-region.contacts(position)[0][0];A,B=2.,1.;n=16384;a=B*((d/A)*(1-d/A))**.5;values=[]
            for i in range(n+1):
                x=a*i/n;height=A*x*x/(B*(B*.5+(B*B*.25-x*x)**.5));values.append(d-height)
            force=2*p.modulus*a/(3*n)*(values[0]+values[-1]+4*sum(values[1:-1:2])+2*sum(values[2:-1:2]));force*=1+exp(10.7*d/.5-10.);error=max(abs(f-force*n) for f,n in zip(r.forces[0],normal))
            if error>2e-8:raise AssertionError(('independent curved foundation',name,delta,error))
            records.append(dict(case='independent-foundation-'+name,overlap=delta,absolute_error=error))
    return records


def ensembles(args):
    records=[];dt=.0002
    for name,region,point,normal in list(cases())[:4]:
        motion=MovingRegion(region,displacement=tuple(format(.00001*n,'.17g')+'*s' for n in normal));p=MDRContact(young=1000.,yield_stress=3.,region_walls=((motion,None),),wall_dt=dt);s=State((0,),(1.,),(point,),((.01,.02,-.02),),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),))
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93,omega=True)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=dt,steps=8,pressure=True,**options));continuation(args.out/(name+'-'+bath+'.npz'),frames);records.append(dict(case=name+'-'+bath,frames=len(frames),exact_restart=True))
    for name,region,point,periodic,axes in (('periodic-plane',PlaneRegion(),(4.,4.,.501),(True,True,False),('x','y')),('periodic-cylinder',CylinderRegion(center=(4.,4.,4.),radius=2.),(5.499,4.,4.),(False,False,True),('z',))):
        motion=MovingRegion(region,displacement=('.000001*s',0.,0.));p=MDRContact(young=1000.,yield_stress=3.,region_walls=((motion,None),),wall_dt=dt);s=State((0,),(1.,),(point,),((.01,.02,-.02),),Cell((12.,)*3,periodic=periodic),radii=(.5,),angular_velocities=((.1,.2,.3),));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=dt,steps=8,pressure=True,npt=AxisNPT(.1,.001,.3,1.,axes=axes)));continuation(args.out/(name+'-axis-npt.npz'),frames);records.append(dict(case=name+'-axis-npt',frames=len(frames),exact_restart=True))
    return records


def initial_contact_audit(args):
    root=args.out/'audit-initial-plastic-contact';root.mkdir(parents=True,exist_ok=True);s=State((0,),(1.,),((2.,2.,.49),),((.02,.01,-.02),),Cell((8.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),));p=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),),wall_dt=.0001);thermo,atoms=reference(root,args.lmp,s,p,.0001,0);native=evaluate(s,[p]);difference=max(abs(float(a)-b) for a,b in zip(atoms[0][0,7:10],native.forces[0]));(root/'native.json').write_text(json.dumps(dict(forces=native.forces,source_forces=atoms[0][0,7:10].tolist(),max_absolute_difference=difference),indent=2)+'\n')
    if difference>2e-5:raise AssertionError('initial plastic wall setup audit changed')
    return [dict(case=root.name,max_initial_force_difference=difference,convention='Native uses one initial foundation evaluation; source performs an additional run-zero setup.')]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];dt=.0002
    for (name,region,point,normal),motion,damping,law,gamma in product(tuple(cases()),('fixed','linear','shake'),(1,2),('linear_history','mindlin'),(0.,.01)):
        shape=region
        if motion!='fixed':
            factor='s' if motion=='linear' else '(1-cos(.04*s))';amplitude=.00002 if motion=='linear' else .003;shape=MovingRegion(region,displacement=tuple(format(amplitude*n,'.17g')+'*'+factor for n in normal))
        s=State((0,),(1.,),(point,),(tuple(.02*(k+1)-.4*n for k,n in enumerate(normal)),),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),));p=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,damping_type=damping,tangential=law,tangential_stiffness=50.,tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),region_walls=((shape,gamma),),wall_dt=dt);records.append(compare(args,f'{name}-{motion}-{damping}-{law}-{gamma}',s,p,steps=160,dt=dt))
    checks=independent();audits=initial_contact_audit(args);restarts=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(checks),exact_continuations=len(records)+len(restarts))),flush=True)


if __name__=='__main__':main()
