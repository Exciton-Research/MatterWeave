"""Matched tabulated molecular forces with independent conservative energies."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import atan2,cos,fsum,hypot,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import TabulatedAngles,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_bonded_tables import model,write_data,write_table,decimal_curve,polynomial
from tests.test_angle_extensions import system


def oracle(p):
    """Dense high-precision splines and exact Simpson integrals of cubic forces."""
    _,x,e,f,fp,eq=p.coefficients[0];n=p.resolution or len(x)
    grid=tuple(x[0]+i*((x[-1]-x[0])/(n-1)) for i in range(n-1))+(x[-1],)
    initial_force=decimal_curve(x,f,fp);initial_energy=decimal_curve(x,e,(-f[0],-f[-1]))
    forces=tuple(float(initial_force(q)) for q in grid);energies=tuple(float(initial_energy(q)) for q in grid)
    if p.interpolation=='spline':
        force=decimal_curve(grid,forces,fp);raw=decimal_curve(grid,energies,(-forces[0],-forces[-1]))
    else:
        def linear(values,q):
            i=min(n-2,max(0,sum(a<=q for a in grid)-1));t=(q-grid[i])/(grid[i+1]-grid[i])
            return values[i]*(1-t)+values[i+1]*t
        force=lambda q:linear(forces,q)
        raw=lambda q:linear(energies,q)
    def area(a,b):return (b-a)*(float(force(a))+4*float(force((a+b)/2))+float(force(b)))/6
    def sample(q):
        i=min(n-2,max(0,sum(a<=q for a in grid)-1))
        integrated=fsum((e[0],-fsum(area(a,b) for a,b in zip(grid[:i],grid[1:i+1])),-area(grid[i],q)))
        return integrated,float(force(q)),float(raw(q))
    return sample


def coordinate(s,angle):
    a=s.displacement(0,1)
    if not angle:return hypot(*a)
    b=s.displacement(2,1);cross=(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
    return atan2(hypot(*cross),sum(x*y for x,y in zip(a,b)))


def geometry(angle,q):
    s=system(q if angle else 1.1)
    if not angle:s=replace(s,positions=((2.+q,2.,2.),*s.positions[1:]))
    return s


def compare(args,label,p,bath='static',q=1.1,omit_fp=False,wound=False):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    angle=isinstance(p,TabulatedAngles);s=geometry(angle,q);data=root/'molecule.data';table=root/'forces.table'
    if wound:
        s=replace(s,cell=Cell((4.,)*3),positions=((3.5,2.,2.),(2.,2.,2.),(2.+1.5*cos(q),2.+1.5*sin(q),2.))) if angle else replace(s,positions=((s.positions[0][0]+10.,2.,2.),*s.positions[1:]))
    write_data(data,p,s);write_table(table,p)
    if omit_fp:
        text=table.read_text();line=text.splitlines()[2];table.write_text(text.replace(line,'N '+str(len(p.coefficients[0][1]))+' EQ '+format(.8*180/pi if angle else .8,'.17g')))
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;kind='angle' if angle else 'bond'
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,steps,
        data_file=data,pre_commands=(kind+'_style table '+p.interpolation+' '+str(p.resolution),),
        fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=(p,),dt=.0002,steps=steps,pressure=True,**options))
    errors=np.zeros(7);corrections=[];sample=oracle(p);raw_error=0.
    for frame,t,a,cell in zip(frames,rows,atoms,cells):
        source=replace(s,positions=a[:,1:4],cell=cell);q=coordinate(source,angle)
        integrated,_,raw=sample(q);correction=raw-integrated;raw_error=max(raw_error,abs(raw-t[1]))
        corrections.append(dict(coordinate=q,independent_raw_energy=raw,conservative_energy=integrated,source_minus_native_energy=correction))
        frame_cell=frame.settings.cell or Cell(frame.settings.box)
        errors=np.maximum(errors,[np.max(abs(frame.positions-a[:,1:4])),np.max(abs(frame.velocities-a[:,4:7])),
            np.max(abs(frame.forces-a[:,7:10])),abs(frame.potential_energy-(t[1]-correction)),abs(frame.kinetic_energy-t[2]),
            np.max(abs(np.array(frame.pressure_tensor)-t[5:11])),np.max(abs(np.array(frame_cell.vectors)-cell.vectors))])
    if max(errors)>5e-11 or raw_error>4e-13:raise AssertionError((name,errors,raw_error))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    (root/'energy-corrections.json').write_text(json.dumps(corrections,indent=2)+'\n')
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),independent_raw_energy_error=raw_error,
        max_raw_energy_offset=max(abs(row['source_minus_native_energy']) for row in corrections),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def independent():
    records=[]
    for angle,interpolation,n in product((False,True),('linear','spline'),(5,11)):
        p=model(angle,interpolation,n);sample=oracle(p);curve=p._terms[0].curve;lo,hi=p.coefficients[0][1][0],p.coefficients[0][1][-1]
        for i in range(17):
            q=lo+(hi-lo)*i/16;u,f,raw=sample(q);actual=curve.sample(q)
            error=max(abs(actual[0]-u),abs(actual[1]-f),abs(curve.source_energy(q)-raw))
            if error>3e-14:raise AssertionError(('independent integral',q,error))
            if interpolation=='spline' and max(abs(u-polynomial(q)[0]),abs(f-polynomial(q)[1]))>4e-14:
                raise AssertionError('quartic analytic oracle')
            records.append(dict(angle=angle,interpolation=interpolation,resolution=n,coordinate=q,max_error=error))
    return records


def native_controls(args):
    records=[];refinement=[];s=system()
    for angle in (False,True):
        p=model(angle)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*3)),
                ('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    potentials=(p,),dt=.0002,steps=8,pressure=True,**params,**control))
                name='ensemble-'+str(angle)+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames)
                records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',angle,drifts,ratios))
        refinement.append(dict(angle=angle,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def work_audit(args):
    records=[]
    for angle in (False,True):
        p=model(angle,'linear',5);q=1.1;h=1e-5;source=[];native=[]
        for label,value in (('minus',q-h),('center',q),('plus',q+h)):
            name=('angle' if angle else 'bond')+'-linear-work-'+label
            compare(args,name,p,q=value);root=args.out/(name+'-static')
            source.append(json.loads((root/'thermo.json').read_text())[0][1]);native.append(evaluate(geometry(angle,value),(p,)).energy)
        s=geometry(angle,q);a=evaluate(s,(p,));work=1.2*(-a.forces[2][0]*sin(q)+a.forces[2][1]*cos(q)) if angle else a.forces[0][0]
        native_gradient=-(native[2]-native[0])/(2*h);source_gradient=-(source[2]-source[0])/(2*h)
        if abs(work-native_gradient)>3e-10 or abs(work-source_gradient)<1e-3:raise AssertionError(('independent energy interpolation',angle,work,native_gradient,source_gradient))
        records.append(dict(angle=angle,native_work=work,native_negative_energy_derivative=native_gradient,
            raw_source_negative_energy_derivative=source_gradient,native_gradient_error=abs(work-native_gradient)))
    return records


def small_sine_audit(args):
    p=model(True);theta=1e-5;h=1e-7;source=[];native=[]
    for label,q in (('minus',theta-h),('center',theta),('plus',theta+h)):
        root=args.out/'audit-small-sine'/label;root.mkdir(parents=True,exist_ok=True)
        s=system(q);write_table(root/'forces.table',p);write_data(root/'molecule.data',p,s)
        rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,0,
            data_file=root/'molecule.data',pre_commands=('angle_style table spline 9',))
        source.append(float(rows[0,1]));a=evaluate(s,(p,));native.append(a.energy)
        if label=='center':
            native_work=1.2*(-a.forces[2][0]*sin(q)+a.forces[2][1]*cos(q))
            source_work=1.2*(-atoms[0][2,7]*sin(q)+atoms[0][2,8]*cos(q))
    gradient=-(native[2]-native[0])/(2*h)
    if abs(native_work-gradient)>2e-9 or abs(source_work-native_work) < .1:raise AssertionError('small-sine source audit')
    return dict(native_work=native_work,analytic_force=polynomial(theta)[1],native_negative_energy_derivative=gradient,
        raw_source_work=source_work,raw_source_negative_energy_derivative=-(source[2]-source[0])/(2*h),
        native_gradient_error=abs(native_work-gradient))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for angle,interpolation,n in product((False,True),('linear','spline'),(5,11)):
        p=model(angle,interpolation,n);label=('angle' if angle else 'bond')+'-'+interpolation+'-'+str(n)
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for i,q in enumerate((.4,.8,1.1,1.7,2.7)):rows.append(compare(args,label+'-scan-'+str(i),p,q=q))
    for angle,interpolation in product((False,True),('linear','spline')):
        p=model(angle,interpolation,11);p=replace(p,coefficients=(p.coefficients[0][:4],))
        rows.append(compare(args,('angle' if angle else 'bond')+'-default-derivatives-'+interpolation,p,omit_fp=True))
    for angle in (False,True):
        rows.append(compare(args,('angle' if angle else 'bond')+'-wound-path',model(angle),q=2.5 if angle else 1.1,wound=True))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),energy_work_audits=work_audit(args),small_sine_audit=small_sine_audit(args),native_ensembles=native,refinement=refinement,
        exact_continuations=sum(row['exact_restart'] for row in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(row['frames'] for row in rows),
        exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
