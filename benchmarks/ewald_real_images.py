#!/usr/bin/env python3
"""Screened periodic images in primitive cells, self terms, lifted graphs and restart."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import cos,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import (EwaldReal,DipoleEwaldReal,PeriodicImages,ImageSpecialBonds,
                         Ewald,DipoleEwald,ReciprocalEwald,ReciprocalDipoleEwald,evaluate,pressure_tensor,NoseHoover,IsotropicNPT)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from matterweave.cell_basis import canonical_cell,rotate,rotation_quaternion
from matterweave.rotation import multiply
from benchmarks.native_physics import write_data as write_points
from benchmarks.dipoles import write_data as write_bodies
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from tests.test_ewald_real_images import system,model,oracle


def select_single(s):return replace(s,ids=(0,),masses=(s.masses[0],),positions=(s.positions[0],),velocities=(s.velocities[0],),types=(s.types[0],),charges=(s.charges[0],),semiaxes=(s.semiaxes[0],),quaternions=(s.quaternions[0],),angular_momenta=(s.angular_momenta[0],))


def motion(s,p,body,steps=8,**options):
    geometry=dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta) if body else {}
    return list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[p],dt=.0001,steps=steps,pressure=True,**geometry,**options))


def matched(args):
    records=[]
    for body,skew,single,cutoff,alpha in product((False,True),(False,True),(False,True),(1.9,2.3),(.4,.8)):
        tag='-'.join(map(str,(body,skew,single,cutoff,alpha)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);s=system(skew);s=select_single(s) if single else s;s=replace(s,velocities=((0.,)*3,)*len(s.ids),angular_momenta=((0.,)*3,)*len(s.ids));p=replace(model(body),cutoff=cutoff,alpha=alpha)
        if body:
            write_bodies(root/'system.data',s,p);commands=['units lj','atom_style hybrid sphere dipole','boundary p p p','read_data system.data']+[f'set atom {i+1} mass {mass}' for i,mass in enumerate(s.masses)]+['pair_style lj/cut/dipole/long '+str(cutoff),'pair_coeff * * 0 1']
        else:
            write_points(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style coul/long '+str(cutoff),'pair_coeff * *','pair_modify table 0']
        commands+=['neighbor .1 nsq','neigh_modify every 1 delay 0 check yes','kspace_style zero 1e-13','kspace_modify gewald '+str(alpha),'thermo 1','thermo_style custom step pe pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id fx fy fz'+(' tqx tqy tqz' if body else ''),'dump_modify owners sort id format float %.17g','run 0'];thermo=run_source(args,root,commands,8);raw=dump_rows(root/'owners.dump',len(s.ids))[0];wrapped=PeriodicImages(p);actual=evaluate(s,[wrapped],virial=True);errors=(abs(actual.energy-thermo[0][1]),float(np.max(abs(np.asarray(actual.forces)-raw[:,1:4]))),float(np.max(abs(np.asarray(actual.torques)-raw[:,4:7]))) if body else 0.,float(np.max(abs(np.asarray(pressure_tensor(s,actual))-thermo[0][2:]))))
        if max(errors)>2e-7:raise AssertionError(('primitive image source',tag,errors))
        frames=motion(s,wrapped,body);continuation(root/'phase.npz',frames,mid=3);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,charges=s.charges,box=s.cell.lengths,tilts=s.cell.tilts,potentials=[potential_spec(wrapped)],dt=.0001,steps=8)
        if body:payload.update(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
        (root/'native-input.json').write_text(json.dumps(payload,indent=2)+'\n');record=dict(case=tag,source_static_frames=1,native_continuation_frames=len(frames),**dict(zip(('energy_error','force_error','torque_error','pressure_error'),errors)),exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def independent(args):
    records=[]
    for body,skew,graph in product((False,True),(False,True),('none','pair','self')):
        s=system(skew);p=model(body);special=None if graph=='none' else ImageSpecialBonds(((0,1,1,0,0),) if graph=='pair' else ((0,0,1,0,0),),lj=(1.,)*3,coul=(.3,1.,1.));weights={} if graph=='none' else ({(0,1,1,0,0):.3,(1,0,-1,0,0):.3} if graph=='pair' else {(0,0,1,0,0):.3,(0,0,-1,0,0):.3});wrapped=PeriodicImages(p,image_special_bonds=special);actual=evaluate(s,(wrapped,),virial=True);energy,forces,torques,virial=oracle(s,p,body,weights);error=max(abs(actual.energy-energy),float(np.max(abs(np.asarray(actual.forces)-forces))),float(np.max(abs(np.asarray(actual.virial)-virial[:6]))))
        if body:error=max(error,float(np.max(abs(np.asarray(actual.torques)-torques))),float(np.max(abs(np.asarray(actual.virial_lower)-virial[6:]))))
        if error>3e-13:raise AssertionError('independent double-neighbor lattice sum')
        common=dict(cutoff=p.cutoff,alpha=p.alpha,kmax=7);full=PeriodicImages(DipoleEwald(dipoles=p.dipoles,**common) if body else Ewald(**common),image_special_bonds=special);reciprocal=ReciprocalDipoleEwald(dipoles=p.dipoles,**common) if body else ReciprocalEwald(**common);whole=evaluate(s,(full,),virial=True);parts=evaluate(s,(wrapped,reciprocal),virial=True);partition=max(abs(whole.energy-parts.energy),float(np.max(abs(np.asarray(whole.forces)-parts.forces))),float(np.max(abs(np.asarray(whole.virial)-parts.virial))))
        if body:partition=max(partition,float(np.max(abs(np.asarray(whole.torques)-parts.torques))),float(np.max(abs(np.asarray(whole.virial_lower)-parts.virial_lower))))
        # The chosen lifted corrections lie inside the finite real cutoff.
        if partition>3e-13:raise AssertionError(('image real/reciprocal partition',body,skew,graph,partition))
        frames=motion(s,wrapped,body);root=args.out/('oracle-'+str((body,skew,graph)));root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=3);records.append(dict(case=root.name,explicit_lattice_error=error,partition_error=partition,exact_checkpoint=True))
    return records


def derivatives(args):
    records=[];h=1e-5
    for body,single in product((False,True),repeat=2):
        s=system(True);s=select_single(s) if single else s;p=PeriodicImages(model(body));actual=evaluate(s,(p,),virial=True);maximum=np.zeros(3)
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
                transform=np.eye(3);transform[i,j]+=sign*h;cell,rotation=canonical_cell(np.asarray(s.cell.vectors)@transform,s.cell.periodic);positions=tuple(rotate(rotation,row) for row in np.asarray(s.positions)@transform);turn=rotation_quaternion(rotation);quaternions=tuple(multiply(turn,q) for q in s.quaternions);values.append(evaluate(replace(s,cell=cell,positions=positions,quaternions=quaternions),(p,)).energy)
            component=actual.virial[((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)).index((i,j))] if i<=j else (actual.virial_lower[((1,0),(2,0),(2,1)).index((i,j))] if body else actual.virial[((0,1),(0,2),(1,2)).index((j,i))+3]);maximum[2]=max(maximum[2],abs(component+(values[1]-values[0])/(2*h)))
        if max(maximum)>3e-8:raise AssertionError(('screened image derivatives',body,single,maximum))
        records.append(dict(case='derivatives-'+str((body,single)),force_error=float(maximum[0]),torque_error=float(maximum[1]),nine_virial_error=float(maximum[2])))
    return records


def native_controls(args):
    records=[]
    for body,bath in product((False,True),('nve','nvt','npt')):
        s=system(bath!='npt');p=PeriodicImages(model(body));options=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else {};frames=motion(s,p,body,**options);root=args.out/('native-'+str((body,bath)));root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=3);records.append(dict(case=root.name,frames=len(frames),exact_checkpoint=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);gradients=derivatives(args);native=native_controls(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,derivatives=gradients,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_static_controls=len(source),independent_controls=len(analytic),derivative_controls=len(gradients),native_controls=len(native),exact_checkpoints=len(source)+len(analytic)+len(native))),flush=True)


if __name__=='__main__':main()
