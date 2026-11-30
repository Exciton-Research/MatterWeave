"""Dreiding LJ/Morse hydrogen bonds, angle offsets and source force/work audits."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import acos,cos,exp,hypot,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import (DreidingHydrogenBonds,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_dreiding_hbond import system,model,periodic_triangle,write_data


def source(args,folder,s,p,bath='static',steps=None):
    folder.mkdir(parents=True,exist_ok=True);data=folder/'bonds.data';write_data(data,s,p.bonds)
    offset=any(row[-1]!=pi for row in p.coefficients)
    style='hbond/dreiding/'+p.method+('/angleoffset' if offset else '')
    row=p.coefficients[0];inner,outer,angle,equilibrium=row[-4:]
    settings=f'{style} 4 {inner:.17g} {outer:.17g} {angle*180/pi:.17g}'+(f' {equilibrium*180/pi:.17g}' if offset else '')
    commands=[f'pair_style hybrid/overlay zero {p.cutoff:.17g} {settings}','pair_coeff * * zero','bond_style harmonic','bond_coeff 1 0 1']
    for row in p.coefficients:
        donor,acceptor,hydrogen=row[:3]
        if any(t>max(s.types) for t in (donor,acceptor,hydrogen)):continue
        a,b=sorted((donor,acceptor));flag='i' if donor==a else 'j';fields=list(row[3:-2])+[row[-2]*180/pi]
        if offset:fields.append(row[-1]*180/pi)
        commands.append(f'pair_coeff {a} {b} {style} {hydrogen} {flag} '+' '.join(format(v,'.17g') for v in fields))
    fixes=[];controls={}
    if bath=='nvt':
        controls['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        controls['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    weights=p.special_bonds.lj if p.special_bonds is not None else (1.,)*3
    count=(0 if bath=='static' else 16) if steps is None else steps
    rows,atoms,cells=reference(folder,args.lmp,s,{},commands,.0005,count,data_file=data,pre_commands=('atom_modify map array',),
        fixes=fixes,record_cells=True,independent_thermo=True,special='special_bonds lj '+' '.join(map(str,weights))+' coul 1 1 1')
    (folder/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    return rows,atoms,cells,controls


def radial_reference(p,row,r):
    if p.method=='lj':
        epsilon,sigma=row[3:5];x=sigma/r;v=epsilon*(5*x**12-6*x**10);dv=60*epsilon*(x**10-x**12)/r
    else:
        depth,alpha,length=row[3:6];x=exp(-alpha*(r-length));v=depth*(x*x-2*x);dv=2*depth*alpha*(x-x*x)
    inner,outer=row[-4:-2]
    if r>inner:
        denominator=(outer*outer-inner*inner)**3
        switch=(outer*outer-r*r)**2*(outer*outer+2*r*r-3*inner*inner)/denominator
        ds=-12*r*(outer*outer-r*r)*(r*r-inner*inner)/denominator
        dv=dv*switch+v*ds;v*=switch
    return v,dv


def winding_correction(s,p):
    u,v,w=s.displacement(0,1),s.displacement(2,1),s.displacement(0,2);row=p.coefficients[0]
    c=sum(a*b for a,b in zip(u,v))/(hypot(*u)*hypot(*v));angle=acos(max(-1.,min(1.,c)))+pi-row[-1]
    _,derivative=radial_reference(p,row,hypot(*w));power=row[-5]
    force=tuple(-derivative*cos(angle)**power*x/hypot(*w) for x in w)
    displacement=tuple(a-b+c for a,b,c in zip(w,u,v))
    return tuple(displacement[a]*force[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)))


def compare(args,name,s,p,bath='static',wound=False):
    case=name+'-'+bath;folder=args.out/case
    rows,atoms,cells,controls=source(args,folder,s,p,bath);steps=len(rows)-1
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
        dt=.0005,steps=steps,pressure=True,**controls));errors=np.zeros(7);raw_pressure=0.;corrections=[]
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        correction=np.asarray(winding_correction(s,p))/s.cell.volume if wound else np.zeros(6)
        pressure=row[5:11]+correction;raw_pressure=max(raw_pressure,float(np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))))
        if wound:corrections.append(dict(raw_source_pressure=row[5:11].tolist(),independent_correction=correction.tolist()))
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-pressure)),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-10:raise AssertionError((case,errors))
    if steps:continuation(folder/'restart.npz',frames)
    result=dict(case=case,frames=len(frames),exact_restart=bool(steps),max_raw_pressure_difference=raw_pressure,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    if wound:result['periodic_work_audit']=corrections
    print(json.dumps(result),flush=True);return result


def equilibrium(method,angle):
    x=(1.+1.6*cos(pi-angle),1.6*sin(pi-angle),0.);r=hypot(*x)
    s=State((0,1,2),(1.,)*3,((3.,3.,3.),(4.,3.,3.),tuple(v+3. for v in x)),((0.,)*3,)*3,Cell((12.,)*3),types=(1,3,2))
    radial=(.4,r) if method=='lj' else (.4,1.2,r)
    p=DreidingHydrogenBonds(((0,1),),((1,2,3,*radial,4,r+.5,r+1.,pi/2,angle),),method)
    return s,p


def force_audits(args):
    audits=[]
    for method,angle in product(('lj','morse'),(140*pi/180,165*pi/180)):
        s,p=equilibrium(method,angle);name=f'{method}-angular-minimum-{round(angle*180/pi)}';folder=args.out/name
        rows,atoms,cells,controls=source(args,folder,s,p);actual=evaluate(s,(p,),virial=True)
        raw=atoms[0][:,7:10];flat=int(np.argmax(abs(raw)));i,axis=divmod(flat,3);values=[]
        for sign in (-1,1):
            x=[list(row) for row in s.positions];x[i][axis]+=sign*1e-5
            r,_,_,_=source(args,folder/('minus' if sign<0 else 'plus'),replace(s,positions=x),p);values.append(r[0,1])
        derivative=-(values[1]-values[0])/2e-5;native_error=abs(actual.forces[i][axis]-derivative);source_error=abs(raw[i,axis]-derivative)
        if abs(actual.energy-rows[0,1])>3e-13 or native_error>1e-8 or source_error<1e-4:raise AssertionError(('source sine floor audit',method,angle,native_error,source_error))
        audits.append(dict(case=name,source_energy=float(rows[0,1]),native_energy=actual.energy,particle=i,axis=axis,
            source_force=float(raw[i,axis]),native_force=actual.forces[i][axis],negative_source_energy_derivative=derivative,
            native_derivative_error=native_error,source_derivative_error=float(source_error)))
    return audits


def native_controls(args):
    records=[];refinement={};s=system()
    for method,offset in product(('lj','morse'),(0.,.15)):
        p=model(method,offset);label=f'{method}-offset-{offset}'
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*5,angular_velocities=((.1,.2,.3),)*5)),
                ('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.0005,steps=8,pressure=True,**params,**control));case=f'{label}-ensemble-{geometry}-{bath}'
                continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.08/dt)))
            energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('Dreiding NVE refinement',label,drifts,ratios))
        refinement[label]=dict(max_energy_drifts=drifts,ratios=ratios)
    return records,refinement


def independent():
    records=[]
    for method,angle in product(('lj','morse'),(pi/2,140*pi/180,165*pi/180,pi)):
        s,p=equilibrium(method,angle);a=evaluate(s,(p,),virial=True)
        error=max(abs(a.energy+.4),*(abs(v) for row in a.forces for v in row))
        if error>2e-14:raise AssertionError(('independent hydrogen-bond minimum',method,angle,error))
        records.append(dict(method=method,equilibrium=angle,expected_energy=-.4,max_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[];s=system()
    for method,offset in product(('lj','morse'),(0.,.15)):
        label=f'{method}-offset-{offset}';p=model(method,offset)
        for weighted,bath in product((False,True),('nve','nvt','npt')):
            rows.append(compare(args,label+('-weighted' if weighted else ''),s,model(method,offset,weighted=weighted),bath))
        for index,radius in enumerate((2.2,2.8-1e-8,2.8,2.8+1e-8,4.5-1e-8,4.5,4.5+1e-8)):
            arm=tuple(a-b for a,b in zip(s.positions[2],s.positions[0]));length=hypot(*arm);x=list(s.positions)
            x[2]=tuple(a+radius*d/length for a,d in zip(s.positions[0],arm))
            rows.append(compare(args,label+f'-radial-{index}',replace(s,positions=x),p))
        reverse=replace(p,coefficients=tuple((2,1,*row[2:]) for row in p.coefficients))
        rows.append(compare(args,label+'-reverse-role',s,reverse))
        for index in range(2):rows.append(compare(args,label+f'-hydrogen-{index}',s,replace(p,coefficients=(p.coefficients[index],))))
        rows.append(compare(args,label+'-odd-powers',s,replace(p,coefficients=tuple((*row[:-5],3,*row[-4:]) for row in p.coefficients))))
        rows.append(compare(args,label+'-sharp-cutoff',s,model(method,offset,inner=3.5,outer=3.5)))
        w=periodic_triangle();wrapped=replace(model(method,offset,inner=2.4,outer=3.2),bonds=((0,1),))
        rows.append(compare(args,label+'-wound',w,wrapped,wound=True))
        crossing=State((0,1,2),(1.,)*3,((2.,3.,3.),(3.,3.35,3.15),(6.499,3.,3.)),
            ((0.,)*3,(0.,)*3,(.4,0.,0.)),Cell((12.,)*3),types=(1,3,2))
        rows.append(compare(args,label+'-cutoff-crossing',crossing,replace(p,bonds=((0,1),)),'nve'))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        native_ensembles=native,refinement=refinement,independent=independent(),source_force_audits=force_audits(args),
        exact_continuations=sum(row['exact_restart'] for row in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
