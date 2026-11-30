"""Ordered bond-angle cross terms, source scans and independent virtual work."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import CrossAngles,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_cross_angles import model,write_data
from tests.test_angle_extensions import system


def profiles():
    p=model()
    return (('combined',p),('bond-bond',replace(p,coefficients=((1,.4,0.,0.,1.,1.3,.8),))),
        ('left-angle',replace(p,coefficients=((1,0.,.2,0.,1.,1.3,.8),))),
        ('right-angle',replace(p,coefficients=((1,0.,0.,-.3,1.,1.3,.8),))),
        ('reversed',CrossAngles(((2,1,0,1),),((1,.4,-.3,.2,1.3,1.,.8),))),
        ('signed',replace(p,coefficients=((1,-.4,-.2,.3,1.,1.3,.8),))))


def compare(args,label,p,bath='static',theta=1.1,stretch=(1.,1.)):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system(theta);positions=list(s.positions)
    for i,scale in zip((0,2),stretch):positions[i]=tuple(y+scale*(x-y) for x,y in zip(s.positions[i],s.positions[1]))
    s=replace(s,positions=positions);data=root/'molecule.data';write_data(data,p,s);options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,steps,
        data_file=data,pre_commands=('angle_style cross',),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=(p,),dt=.0002,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.array(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def independent():
    records=[]
    for label,p in profiles():
        i,j,k,_=p.angles[0];_,ss,k0,k1,r0,r1,target=p.coefficients[0]
        for left,right,theta in product((.85,1.1,1.45),(1.2,1.6),(.2,1.1,2.3)):
            x=[None]*3;x[j]=(0.,)*3;x[i]=(left,0.,0.);x[k]=(right*cos(theta),right*sin(theta),0.)
            s=replace(system(),positions=x);a=evaluate(s,(p,),virial=True)
            dr0,dr1,d=left-r0,right-r1,theta-target
            radial0,radial1=ss*dr1+k0*d,ss*dr0+k1*d
            angular=k0*dr0+k1*dr1
            expected=(ss*dr0*dr1+angular*d,-radial0,-radial1,-angular)
            observed=(a.energy,a.forces[i][0],a.forces[k][0]*cos(theta)+a.forces[k][1]*sin(theta),
                right*(-a.forces[k][0]*sin(theta)+a.forces[k][1]*cos(theta)))
            error=max(abs(v-w) for v,w in zip(observed,expected))
            if error>3e-14:raise AssertionError((label,left,right,theta,error))
            records.append(dict(case=label,left=left,right=right,theta=theta,max_error=error))
    return records


def audit(args):
    p=model();root=args.out/'audit-small-sine';theta=1e-5;h=1e-7;se=[];ne=[]
    for label,value in (('minus',theta-h),('center',theta),('plus',theta+h)):
        folder=root/label;folder.mkdir(parents=True,exist_ok=True);s=system(value);data=folder/'molecule.data';write_data(data,p,s)
        rows,atoms=reference(folder,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,0,
            data_file=data,pre_commands=('angle_style cross',))
        se.append(float(rows[0,1]));a=evaluate(s,(p,));ne.append(a.energy)
        if label=='center':
            nw=1.2*(-a.forces[2][0]*sin(theta)+a.forces[2][1]*cos(theta))
            sw=1.2*(-atoms[0][2,7]*sin(theta)+atoms[0][2,8]*cos(theta))
    ng,sg=-(ne[2]-ne[0])/(2*h),-(se[2]-se[0])/(2*h)
    if abs(nw-ng)>3e-9 or abs(sw-sg)<.01:raise AssertionError((nw,ng,sw,sg))
    return dict(native_angular_work=nw,native_negative_energy_derivative=ng,raw_source_angular_work=sw,
        raw_source_negative_energy_derivative=sg,native_gradient_error=abs(nw-ng),source_gradient_error=abs(sw-sg))


def native_controls(args):
    records=[];s,p=system(),model()
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*3)),
            ('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=(p,),dt=.0002,steps=8,pressure=True,**params,**control))
            name='ensemble-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames)
            records.append(dict(case=name,exact_restart=True))
    drifts=[]
    for dt in (.002,.001,.0005):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            potentials=(p,),dt=dt,steps=round(.04/dt)))
        energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('cross angle NVE refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,ratios=ratios)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for i,(theta,stretch) in enumerate(product((.4,1.1,2.2),((.8,1.2),(1.2,.8)))):
            rows.append(compare(args,label+'-scan-'+str(i),p,theta=theta,stretch=stretch))
    for i,theta in enumerate((0.,pi)):rows.append(compare(args,'bond-bond-collinear-'+str(i),profiles()[1][1],theta=theta))
    numerical=audit(args);native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,
        lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),
        numerical_audit=numerical,native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r.get('exact_restart',False) for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),
        exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
