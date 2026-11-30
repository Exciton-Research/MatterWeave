"""Quartic/simple-Fourier/MM3 source controls and conservative-energy audits."""

import argparse
from dataclasses import replace
import json
from math import atan2,cos,hypot,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import MM3Angles,SimpleFourierAngles,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_bending_polynomials import models,write_data,SCHEMAS,decimal_polynomial
from tests.test_angle_extensions import system


def angle(s):
    a,b=s.displacement(0,1),s.displacement(2,1)
    u=np.array(a)/hypot(*a);v=np.array(b)/hypot(*b)
    return atan2(float(np.linalg.norm(np.cross(u,v))),float(u@v))


def correction(p,theta):
    if type(p) is not MM3Angles:return 0.
    return decimal_polynomial(p,theta)[0]-decimal_polynomial(p,theta,source=True)[0]


def compare(args,label,p,bath='static',theta=1.1):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system(theta);data=root/'molecule.data';write_data(data,p,s);style,_=SCHEMAS[type(p)]
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,steps,
        data_file=data,pre_commands=('angle_style '+style,),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=(p,),dt=.0002,steps=steps,pressure=True,**options))
    errors=np.zeros(7);offsets=[]
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        bias=correction(p,angle(replace(s,positions=a[:,1:4],cell=cell)));offsets.append(bias)
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]-bias),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.array(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-10:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    (root/'energy-corrections.json').write_text(json.dumps(offsets)+'\n')
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),max_raw_energy_bias=max(map(abs,offsets)),
        max_errors=dict(zip(('position','velocity','force','corrected_energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def audits(args):
    records=[]
    for label,p,theta,h in (('mm3-energy',models()[1],2.8,1e-5),
            ('quartic-small-sine',models()[0],1e-5,1e-7),
            ('fourier-fractional-pi',models()[2],pi-1e-5,1e-6)):
        root=args.out/('audit-'+label);source_energies=[];native_energies=[]
        for suffix,current in (('minus',theta-h),('center',theta),('plus',theta+h)):
            path=root/suffix;path.mkdir(parents=True,exist_ok=True);s=system(current);data=path/'molecule.data';write_data(data,p,s)
            rows,atoms=reference(path,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,0,
                data_file=data,pre_commands=('angle_style '+SCHEMAS[type(p)][0],))
            source_energies.append(float(rows[0,1]));native_energies.append(evaluate(s,(p,)).energy)
            if suffix=='center':
                a=evaluate(s,(p,));u=np.array(s.displacement(0,1));v=np.array(s.displacement(2,1));length=np.linalg.norm(v)
                normal=np.cross(u,v);tangent=np.cross(normal,v);tangent/=np.linalg.norm(tangent)
                native_work=float(length*np.array(a.forces[2])@tangent)
                source_work=float(length*atoms[0][2,7:10]@tangent)
        native_gradient=-(native_energies[2]-native_energies[0])/(2*h)
        source_gradient=-(source_energies[2]-source_energies[0])/(2*h)
        if abs(native_work-native_gradient)>3e-8:raise AssertionError((label,native_work,native_gradient))
        if abs(source_work-source_gradient)<1e-4:raise AssertionError(('source discrepancy not reproduced',label))
        result=dict(case=label,native_angular_work=native_work,native_negative_energy_derivative=native_gradient,
            raw_source_angular_work=source_work,raw_source_negative_energy_derivative=source_gradient,
            native_gradient_error=abs(native_work-native_gradient),source_gradient_error=abs(source_work-source_gradient))
        records.append(result);print(json.dumps(result),flush=True)
    return records


def independent(profiles):
    records=[]
    for label,p in profiles:
        for theta in (.05,.4,.8,1.1,1.7,2.8,3.1):
            state=replace(system(theta),positions=((1.1,0.,0.),(0.,)*3,(1.2*cos(theta),1.2*sin(theta),0.)))
            a=evaluate(state,(p,))
            work=1.2*(-a.forces[2][0]*sin(theta)+a.forces[2][1]*cos(theta))
            actual=(a.energy,-work)
            if type(p) is SimpleFourierAngles:
                _,k,c,n=p.coefficients[0];expected=(k*(1+c*cos(n*theta)),-k*c*n*sin(n*theta))
            else:expected=decimal_polynomial(p,theta)
            error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if error>3e-14:raise AssertionError((label,theta,error))
            records.append(dict(case=label,theta=theta,max_scaled_error=error))
    return records


def native_controls(args):
    records=[];refinement=[];s=system()
    for p in models():
        label=SCHEMAS[type(p)][1]
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*3)),
                ('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    potentials=(p,),dt=.0002,steps=8,pressure=True,**params,**control))
                name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames)
                records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.002,.001,.0005):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=(p,),dt=dt,steps=round(.04/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError((label,'NVE refinement',drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);profiles=list(zip(('quartic','mm3','fourier-real'),models()))
    profiles.extend((('fourier-integer',SimpleFourierAngles(((0,1,2,1),),((1,.4,1.,3.),))),
        ('fourier-constant',SimpleFourierAngles(((0,1,2,1),),((1,.4,-.7,0.),)))))
    rows=[]
    for label,p in profiles:
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for i,theta in enumerate((.05,.4,.8,1.1,1.7,2.8,3.1)):rows.append(compare(args,label+'-angle-'+str(i),p,theta=theta))
    numerical=audits(args);native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,
        lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        numerical_audits=numerical,independent=independent(profiles),native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r.get('exact_restart',False) for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),
        exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
