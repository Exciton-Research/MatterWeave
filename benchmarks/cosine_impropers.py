"""Cossq/ring source geometry, molecular trajectories and independent energies."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_cosine_impropers import models,STYLES,system,write_data,independent_energy


def profiles():
    c,r=models()
    return (('cossq',c),('cossq-zero',replace(c,coefficients=((1,.7,0.),))),('cossq-half-pi',replace(c,coefficients=((1,.7,pi/2),))),
        ('ring',r),('ring-zero',replace(r,coefficients=((1,.003,0.),))),('ring-signed',replace(r,coefficients=((1,-.003,1.23),))))


def compare(args,label,p,bath='static',s=None):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    data=root/'molecule.data';write_data(data,p,s);options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,steps,data_file=data,
        pre_commands=('improper_style '+STYLES[type(p)][1],),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.array(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>2e-10:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def independent():
    records=[]
    for label,p in profiles():
        for q in (.1,.4,1.,1.7,2.5):
            s=system();x=list(s.positions);x[3]=(2.+cos(q),2.+sin(q),2.7);s=replace(s,positions=x)
            actual=evaluate(s,(p,),virial=True);expected=independent_energy(s,p);error=abs(actual.energy-expected)
            if error>3e-14:raise AssertionError(('independent',label,q,error))
            records.append(dict(case=label,coordinate=q,energy=actual.energy,max_error=error))
    return records


def geometry_audit(args):
    records=[];p=models()[0]
    for shift in (0.,.7):
        s=system();x=list(s.positions)
        for i in (2,3):x[i]=(x[i][0]+shift,x[i][1]-.3*shift,x[i][2]+.5*shift)
        s=replace(s,positions=x);name='audit-pair-vector-'+str(shift);compare(args,name,p,s=s)
        a,b,c=(np.array(s.displacement(i,j)) for i,j in ((0,1),(2,1),(3,2)))
        n,m=np.cross(a,b),np.cross(b,c);plane_cos=float(n@m/(np.linalg.norm(n)*np.linalg.norm(m)))
        raw=json.loads((args.out/(name+'-static')/'thermo.json').read_text())[0][1]
        records.append(dict(shift=shift,raw_source_energy=raw,native_energy=evaluate(s,(p,)).energy,plane_cosine=plane_cos))
    if abs(records[0]['native_energy']-records[1]['native_energy'])>1e-15 or abs(records[0]['plane_cosine']-records[1]['plane_cosine'])<.01:
        raise AssertionError('source pair-vector geometry audit')
    return records


def small_sine_audit(args):
    p=models()[0];theta=1e-5;h=1e-7;native=[];source=[]
    for label,q in (('minus',theta-h),('center',theta),('plus',theta+h)):
        root=args.out/'audit-small-sine'/label;root.mkdir(parents=True,exist_ok=True);s=system()
        x=((1.,2.,2.),(2.,2.,2.),(3.,2.,2.),(3.+cos(q),2.+sin(q),2.),s.positions[4]);s=replace(s,positions=x)
        write_data(root/'molecule.data',p,s)
        rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,0,
            data_file=root/'molecule.data',pre_commands=('improper_style cossq',))
        a=evaluate(s,(p,));native.append(a.energy);source.append(float(rows[0,1]))
        if label=='center':
            nw=-a.forces[3][0]*sin(q)+a.forces[3][1]*cos(q)
            sw=-atoms[0][3,7]*sin(q)+atoms[0][3,8]*cos(q)
    gradient=-(native[2]-native[0])/(2*h)
    if abs(nw-gradient)>2e-9 or abs(nw-sw)<.01:raise AssertionError('small-sine cossq source audit')
    return dict(native_work=nw,native_negative_energy_derivative=gradient,raw_source_work=sw,
        raw_source_negative_energy_derivative=-(source[2]-source[0])/(2*h),native_gradient_error=abs(nw-gradient))


def native_controls(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell(system().cell.lengths))
    for p in models():
        label=STYLES[type(p)][0]
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*5)),('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls))
                name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.002,.001,.0005):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.02/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for i,q in enumerate((.2,.8,1.6,2.8)):
            s=system();x=list(s.positions);x[3]=(2.+cos(q),2.+sin(q),2.7)
            rows.append(compare(args,label+'-scan-'+str(i),p,s=replace(s,positions=x)))
    for p in models():
        for geometry in ('orthogonal','partial','wound'):
            s=system()
            if geometry=='orthogonal':s=replace(s,cell=Cell(s.cell.lengths))
            elif geometry=='partial':s=replace(s,cell=Cell(s.cell.lengths,s.cell.tilts,(True,False,True)))
            else:s=replace(s,positions=((s.positions[0][0]+s.cell.lengths[0],*s.positions[0][1:]),*s.positions[1:]))
            rows.append(compare(args,STYLES[type(p)][0]+'-'+geometry,p,s=s))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),geometry_audits=geometry_audit(args),small_sine_audit=small_sine_audit(args),
        native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
