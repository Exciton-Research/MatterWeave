"""Meltable wormlike-chain source controls and stable two-state limits."""

import argparse
from dataclasses import replace
import json
from math import atan2,cos,hypot,pi
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_meltable_angles import model,write_data,decimal_reference
from tests.test_angle_extensions import system


def profiles():
    p=model()
    return (('two-state',p),('negative-melting',replace(p,coefficients=((1,4.,.8,-2.5,.7),))),
            ('equal-stiffness',replace(p,coefficients=((1,3.4,3.4,2.5,.7),))))


def compare(args,label,p,bath='static',theta=1.1):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system(theta);data=root/'molecule.data';write_data(data,p,s);options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,steps,
        data_file=data,pre_commands=('angle_style mwlc',),fixes=fixes,record_cells=True,independent_thermo=True)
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
    for mu,temp in ((2.5,.7),(-2.5,.7),(0.,1.),(1000.,.01),(-1000.,.01)):
        p=replace(model(),coefficients=((1,4.,.8,mu,temp),))
        for x in (0.,.1,.5,1.,2.):
            c=x-1.;s=max(0.,1-c*c)**.5
            actual=p._terms[0].radial(c,s);expected=decimal_reference(p,x)
            error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if error>3e-14:raise AssertionError((mu,temp,x,error))
            records.append(dict(melting=mu,temperature=temp,one_plus_cosine=x,max_scaled_error=error))
    return records


def audits(args):
    rows=[]
    cases=(('underflow',replace(model(),coefficients=((1,10000.,8000.,1000.,1.),))),
           ('negative-melting-overflow',replace(model(),coefficients=((1,3.4,3.4,-1000.,.01),))))
    for name,p in cases:
        root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);s=system();write_data(root/'molecule.data',p,s)
        (root/'in.run').write_text('\n'.join(['units lj','atom_style full','boundary p p p','angle_style mwlc',
            'read_data molecule.data','pair_style zero 3.5','pair_coeff * *','thermo_style custom step pe',
            'thermo_modify norm no format float %.17g','dump frames all custom 1 dump id fx fy fz',
            'dump_modify frames sort id format float %.17g','run 0'])+'\n')
        source=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45)
        (root/'source-output.txt').write_text(source.stdout+source.stderr)
        a=evaluate(s,(p,));u=np.array(s.displacement(0,1));v=np.array(s.displacement(2,1));u/=np.linalg.norm(u);v/=np.linalg.norm(v)
        c=float(u@v);cross=float(np.linalg.norm(np.cross(u,v)));x=1+c if c>=0 else cross*cross/(1-c)
        energy,derivative=decimal_reference(p,x)
        error=abs(a.energy-energy)/max(1.,abs(energy))
        # The independent derivative is with respect to cosine; use an angle tangent.
        tangent=np.cross(np.cross(u,v),v);tangent/=np.linalg.norm(tangent)
        work=hypot(*s.displacement(2,1))*float(np.array(a.forces[2])@tangent)
        work_error=abs(work-derivative*cross)/max(1.,abs(derivative*cross))
        if max(error,work_error)>3e-13:raise AssertionError((name,error,work_error))
        row=dict(case=name,source_returncode=source.returncode,native_energy=a.energy,
            analytic_scaled_energy_error=error,analytic_scaled_work_error=work_error)
        if (root/'dump').exists():
            lines=(root/'dump').read_text().splitlines();i=next((j for j,line in enumerate(lines) if line.startswith('ITEM: ATOMS')),None)
            if i is not None:
                values=np.array([list(map(float,line.split()[1:])) for line in lines[i+1:i+4]])
                row['source_forces_finite']=bool(np.isfinite(values).all())
        rows.append(row);print(json.dumps(row),flush=True)
    return rows


def native_controls(args):
    s,p=system(),model();records=[]
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*3)),
            ('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=(p,),dt=.0002,steps=8,pressure=True,**params,**control))
            name='ensemble-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames)
            records.append(dict(case=name,exact_restart=True))
    drifts=[]
    for dt in (.0008,.0004,.0002):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.02/dt)))
        energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('meltable bending refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,ratios=ratios)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):records.append(compare(args,label,p,bath))
        for i,theta in enumerate((0.,.4,1.1,2.2,pi)):records.append(compare(args,label+'-angle-'+str(i),p,theta=theta))
    numerical=audits(args);native,refinement=native_controls(args)
    report=dict(python=platform.python_version(),numpy=np.__version__,
        lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,
        independent=independent(),numerical_audits=numerical,native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r.get('exact_restart',False) for r in records)+len(native))
    (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),
        exact_continuations=report['exact_continuations'])),flush=True)


if __name__=='__main__':main()
