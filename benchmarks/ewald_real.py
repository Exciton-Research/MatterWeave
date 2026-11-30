#!/usr/bin/env python3
"""Real Ewald charge/multipole terms, dummy-kspace source and stable limits."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from math import cos,pi,sin,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (EwaldReal,DipoleEwaldReal,Ewald,DipoleEwald,ReciprocalEwald,ReciprocalDipoleEwald,
                         Cell,State,SpecialBonds,NoseHoover,IsotropicNPT,ViscousDrag,evaluate,pressure_tensor)
from matterweave.array_md import periodic_md
from matterweave.cell_basis import canonical_cell,rotate,rotation_quaternion
from matterweave.rotation import multiply
from matterweave.native import potential_spec
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.native_physics import write_data as write_points
from benchmarks.dipoles import write_data as write_bodies
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from tests.test_reciprocal_dipoles import fixture
from tests.test_ewald_real import point,decimal_pi,erfc_reference


def model_for(body,weight=1.,alpha=.6,dielectric=1.7):
    graph=SpecialBonds(((0,1),),lj=(1.,)*3,coul=(weight,1.,1.))
    return DipoleEwaldReal(2.5,((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=alpha,dielectric=dielectric,special_bonds=graph) if body else EwaldReal(2.5,alpha=alpha,dielectric=dielectric,special_bonds=graph)


def system(skew=False,static=False):
    s=fixture();return replace(s,cell=Cell((8.,9.,8.),(.3,0.,0.) if skew else (0.,)*3),semiaxes=((.4,)*3,(.5,)*3),velocities=((0.,)*3,)*2 if static else s.velocities,angular_momenta=((0.,)*3,)*2 if static else s.angular_momenta)


def source(args,root,s,p,body):
    root.mkdir(parents=True,exist_ok=True)
    if body:
        write_bodies(root/'system.data',s,p);commands=['units lj','atom_style hybrid sphere dipole molecular','boundary '+' '.join('p' if v else 'f' for v in s.cell.periodic),'read_data system.data','mass * 1']+[f'set atom {i+1} mass {mass}' for i,mass in enumerate(s.masses)]+['pair_style lj/cut/dipole/long '+str(p.cutoff),'pair_coeff * * 0 1']
    else:
        write_points(root/'system.data',s,dict(bonds=[(0,1,1)]));commands=['units lj','atom_style full','boundary '+' '.join('p' if v else 'f' for v in s.cell.periodic),'read_data system.data','pair_style coul/long '+str(p.cutoff),'pair_coeff * *','pair_modify table 0']
    commands+=['bond_style zero','bond_coeff *','special_bonds lj 1 1 1 coul '+' '.join(map(str,p.special_bonds.coul)),'dielectric '+str(p.dielectric),'kspace_style zero 1e-13','kspace_modify gewald '+str(p.alpha),'thermo 1','thermo_style custom step pe pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id fx fy fz'+(' tqx tqy tqz' if body else ''),'dump_modify owners sort id format float %.17g','run 0'];thermo=run_source(args,root,commands,8);return thermo[0],dump_rows(root/'owners.dump',2)[0]


def motion(s,terms,body,steps=8,**options):
    geometry=dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta) if body else {}
    return list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=steps,pressure=True,**geometry,**options))


def matched(args):
    records=[]
    controls=list(product((False,True),(.25,1.),(.2,.6,1.1),(1.,1.7),(False,True)))+[(False,0.,a,d,skew) for a,d,skew in product((.2,.6,1.1),(1.,1.7),(False,True))]
    for body,weight,alpha,dielectric,skew in controls:
        tag='-'.join(map(str,(int(body),weight,alpha,dielectric,int(skew))));root=args.out/tag;s=system(skew,True);p=model_for(body,weight,alpha,dielectric);row,owners=source(args,root,s,p,body);actual=evaluate(s,(p,),virial=True);errors=(abs(actual.energy-row[1]),float(np.max(abs(np.asarray(actual.forces)-owners[:,1:4]))),float(np.max(abs(np.asarray(actual.torques)-owners[:,4:7]))) if body else 0.,float(np.max(abs(np.asarray(pressure_tensor(s,actual))-row[2:]))))
        if not np.isfinite(errors).all() or max(errors)>5e-8:raise AssertionError(('real Ewald source',tag,errors))
        frames=motion(s,(p,),body);continuation(root/'phase.npz',frames,mid=3);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,charges=s.charges,box=s.cell.lengths,tilts=s.cell.tilts,potentials=[potential_spec(p)],dt=.0001,steps=8)
        if body:payload.update(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
        (root/'native-input.json').write_text(json.dumps(payload,indent=2)+'\n');record=dict(case=tag,source_static_frames=1,native_continuation_frames=len(frames),**dict(zip(('energy_error','force_error','torque_error','pressure_error'),errors)),exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def partitions(args):
    records=[]
    for body,weight,alpha,dielectric,skew in product((False,True),(0.,.3,1.),(.2,.6),(1.,1.7),(False,True)):
        s=system(skew);p=model_for(body,weight,alpha,dielectric);common=dict(cutoff=p.cutoff,alpha=p.alpha,kmax=5,dielectric=p.dielectric,neutralizing_background=True);full=(DipoleEwald(dipoles=p.dipoles,include_charge_charge=p.include_charge_charge,special_bonds=p.special_bonds,**common) if body else Ewald(special_bonds=p.special_bonds,**common));reciprocal=ReciprocalDipoleEwald(dipoles=p.dipoles,include_charge_charge=p.include_charge_charge,**common) if body else ReciprocalEwald(**common);a=evaluate(s,(full,),virial=True);b=evaluate(s,(p,reciprocal),virial=True);error=max(abs(a.energy-b.energy),float(np.max(abs(np.asarray(a.forces)-b.forces))),float(np.max(abs(np.asarray(a.virial)-b.virial))))
        if body:error=max(error,float(np.max(abs(np.asarray(a.torques)-b.torques))),float(np.max(abs(np.asarray(a.virial_lower)-b.virial_lower))))
        if error>8e-15:raise AssertionError(('full/real/reciprocal partition',body,weight,alpha,error))
        records.append(dict(case='partition-'+str((body,weight,alpha,dielectric,skew)),max_energy_force_torque_virial=error))
    return records


def derivatives(args):
    records=[];h=1e-5
    for body,weight,alpha in product((False,True),(0.,.3,1.),(.2,.6)):
        s=system(True);p=model_for(body,weight,alpha);actual=evaluate(s,(p,),virial=True);maximum=np.zeros(3)
        for axis in range(3):
            values=[];turns=[]
            for sign in (-1,1):
                x=np.asarray(s.positions).copy();x[0,axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                if body:
                    q=[cos(h/2),0.,0.,0.];q[axis+1]=sign*sin(h/2);quaternions=list(s.quaternions);quaternions[0]=multiply(q,quaternions[0]);turns.append(evaluate(replace(s,quaternions=quaternions),(p,)).energy)
            maximum[0]=max(maximum[0],abs(actual.forces[0][axis]+(values[1]-values[0])/(2*h)))
            if body:maximum[1]=max(maximum[1],abs(actual.torques[0][axis]+(turns[1]-turns[0])/(2*h)))
        for i,j in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=np.eye(3);transform[i,j]+=sign*h;cell,rotation=canonical_cell(np.asarray(s.cell.vectors)@transform,s.cell.periodic);positions=tuple(rotate(rotation,row) for row in np.asarray(s.positions)@transform);turn=rotation_quaternion(rotation);quaternions=tuple(multiply(turn,q) for q in s.quaternions);values.append(evaluate(replace(s,positions=positions,quaternions=quaternions,cell=cell),(p,)).energy)
            component=actual.virial[((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)).index((i,j))] if i<=j else (actual.virial_lower[((1,0),(2,0),(2,1)).index((i,j))] if body else actual.virial[((0,1),(0,2),(1,2)).index((j,i))+3]);maximum[2]=max(maximum[2],abs(component+(values[1]-values[0])/(2*h)))
        if max(maximum)>3e-9:raise AssertionError(('real Ewald derivatives',body,weight,alpha,maximum))
        records.append(dict(case='derivatives-'+str((body,weight,alpha)),max_force=float(maximum[0]),max_torque=float(maximum[1]),max_nine_virial=float(maximum[2])))
    return records


def range_controls(args):
    records=[];graph=SpecialBonds(((0,1),),lj=(0.,)*3,coul=(0.,)*3)
    for tag,s,p in [('tiny-screened-force',point(1e-100,charges=(1e150,1e150)),EwaldReal(2.5,alpha=1e-100,special_bonds=graph)),('high-screened-tail',point(1.,charges=(1e150,1e150)),EwaldReal(2.5,alpha=30.,dielectric=1e-300)),('coincident-point',point(0.),EwaldReal(2.5,alpha=.6,special_bonds=graph))]:
        actual=evaluate(s,(p,),virial=True)
        with localcontext() as context:
            context.prec=1250 if tag=='high-screened-tail' else 100;D=Decimal;root=decimal_pi().sqrt();charge=D(s.charges[0])*D(s.charges[1])/D(p.dielectric)
            if tag=='high-screened-tail':screen=erfc_reference(D(30));energy=charge*screen;force=-charge*(screen+60*D(-900).exp()/root)
            elif tag=='tiny-screened-force':energy=-2*D(p.alpha)*charge/root;force=4*D(p.alpha)**3*D(1e-100)*charge/(3*root)
            else:energy=-2*D(p.alpha)*charge/root;force=D(0)
            error=max(abs(actual.energy/float(energy)-1),abs(actual.forces[0][0]/float(force)-1) if force else abs(actual.forces[0][0]))
        if error>5e-14:raise AssertionError(('independent dimensional screened limit',tag,error))
        records.append(dict(case=tag,energy=actual.energy,force=actual.forces[0],max_relative_energy_force=error))
    s=replace(system(),positions=((0.,)*3,)*2,quaternions=((1.,0.,0.,0.),)*2,velocities=((0.,)*3,)*2,angular_momenta=((0.,)*3,)*2);p=model_for(True,0.);frames=motion(s,(p,),True,steps=2);continuation(args.out/'coincident-body.npz',frames,mid=0);records.append(dict(case='coincident-body',energy=frames[0].potential_energy,force=frames[0].forces.tolist(),torque=frames[0].torques.tolist(),exact_checkpoint=True));return records


def source_energy_audits(args):
    records=[];h=1e-5
    for skew in (False,True):
        s=system(skew,True);p=model_for(True,0.);root=args.out/('source-zero-weight-energy-'+str(skew));root.mkdir(parents=True,exist_ok=True);samples=[]
        for tag,offset in (('base',0.),('minus',-h),('plus',h)):
            x=np.asarray(s.positions).copy();x[0,0]+=offset;row,owners=source(args,root/tag,replace(s,positions=x),p,True);samples.append((row[1],owners))
        actual=evaluate(s,(p,),virial=True);native_values=[]
        for offset in (-h,h):
            x=np.asarray(s.positions).copy();x[0,0]+=offset;native_values.append(evaluate(replace(s,positions=x),(p,)).energy)
        source_gradient=-(samples[2][0]-samples[1][0])/(2*h);native_gradient=-(native_values[1]-native_values[0])/(2*h);source_force=float(samples[0][1][0,1]);error=abs(actual.forces[0][0]-native_gradient)
        if any(sample[0] for sample in samples) or abs(source_force-source_gradient)<1e-4 or error>3e-10 or abs(actual.forces[0][0]-source_force)>5e-8:raise AssertionError('actual source zero-weight dipole energy audit')
        record=dict(case=root.name,source_energy=samples[0][0],source_negative_energy_gradient=source_gradient,source_force_x=source_force,native_energy=actual.energy,native_force_x=actual.forces[0][0],native_force_gradient_error=error,reason='Source pair_lj_cut_dipole_long reports ecoul only for factor_coul>0 even though its fully corrected forces and torques remain nonzero at factor zero.');print(json.dumps(record),flush=True);records.append(record)
    return records


def native_controls(args):
    records=[]
    for body,mode,weight in product((False,True),('nve','nvt','npt'),(0.,.3)):
        s=system(mode!='npt');p=model_for(body,weight);options=dict(nvt=NoseHoover(.01,.3)) if mode=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if mode=='npt' else {};terms=(p,) if body or mode!='nve' else (p,ViscousDrag(.03));frames=motion(s,terms,body,**options);root=args.out/('native-'+str((body,mode,weight)));root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=3);records.append(dict(case=root.name,frames=len(frames),exact_checkpoint=True))
    for body in (False,True):
        s=system();p=model_for(body,.3);root=args.out/('protocol-'+str(body));root.mkdir(parents=True,exist_ok=True);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,charges=s.charges,box=s.cell.lengths,potentials=[potential_spec(p)],dt=.0001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.0002)])
        if body:payload.update(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
        path=root/'input.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);path.rename(root/'archived-input.json');frames=list(run_protocol(run,pressure=True))
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=root.name,frames=len(frames),deleted_original_input=True,exact_checkpoints=4))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source_rows=matched(args);splits=partitions(args);gradients=derivatives(args);ranges=range_controls(args);audits=source_energy_audits(args);native=native_controls(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source_rows,partitions=splits,derivatives=gradients,range_controls=ranges,source_audits=audits,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_static_controls=len(source_rows),partition_controls=len(splits),derivative_controls=len(gradients),range_controls=len(ranges),source_audits=len(audits),native_controls=len(native),exact_checkpoints=len(source_rows)+sum(row.get('exact_checkpoints',1) for row in native)+sum(row.get('exact_checkpoint',False) for row in ranges))),flush=True)


if __name__=='__main__':main()
