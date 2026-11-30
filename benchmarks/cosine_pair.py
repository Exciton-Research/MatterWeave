"""Cosine-squared adhesion/WCA source controls, stable limits and restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import json
from math import cos,nextafter,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import (CosineSquaredPair,PeriodicImages,SpecialBonds,State,Cell,evaluate,
    NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_cosine_pair import model,write_data
from tests.test_mie import system
from tests.test_rebo_images import repeated


PROFILES=(('soft',CosineSquaredPair(.4,1.,2.8)),('wca-tail',CosineSquaredPair(.4,1.,2.8,True)),
    ('wca-only',CosineSquaredPair(.4,1.4,1.4,True)),('negative-strength',CosineSquaredPair(-.4,1.,2.8)))


def compare(args,label,p,bath,weighted=False,crossing=None):
    name=f'{label}-{bath}'+('-weighted' if weighted else '')+(f'-crossing-{crossing}' if crossing else '')
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system();data=None
    special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6)) if weighted else None
    if label=='typed':
        data=root/'coefficients.data';write_data(data,p)
        commands=[]
        if weighted:
            p=replace(p,special_bonds=special)
            data.write_text(data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')+
                '\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
            commands=['bond_style harmonic','bond_coeff 1 0 1']
    else:commands=[f'pair_style cosine/squared {p.cutoff:.17g}',f'pair_coeff * * {p.epsilon:.17g} {p.sigma:.17g}'+(' wca' if p.wca else '')]
    if crossing:
        sign=1 if crossing=='out' else -1
        s=State((0,1),(1.,)*2,((2.,3.,3.),(2.+p.cutoff-sign*.001,3.,3.)),
            ((-sign*.2,0.,0.),(sign*.2,0.,0.)),Cell((10.,)*3))
    controls={};fixes=[]
    if bath=='nvt':
        controls['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        controls['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0005,16,data_file=data,
        pre_commands=('pair_style cosine/squared 3',) if data is not None else (),fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj .2 .4 .6 coul 1 1 1' if weighted else 'special_bonds lj/coul 1 1 1')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0005,steps=16,pressure=True,**controls))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((name,errors))
    continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=True,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def static_controls(args):
    records=[]
    for label,p in PROFILES:
        radii=(.8*p.sigma,p.sigma-1e-8,p.sigma,p.sigma+1e-8,p.cutoff-1e-8,nextafter(p.cutoff,0.),p.cutoff)
        if not p.wca:radii=(0.,*radii)
        for index,r in enumerate(radii):
            name=f'{label}-edge-{index}';root=args.out/name;root.mkdir(parents=True,exist_ok=True)
            s=State((0,1),(1.,)*2,((0.,)*3,(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3))
            rows,atoms=reference(root,args.lmp,s,{},[f'pair_style cosine/squared {p.cutoff:.17g}',
                f'pair_coeff * * {p.epsilon:.17g} {p.sigma:.17g}'+(' wca' if p.wca else '')],.0005,0)
            a=evaluate(s,(p,),virial=True);errors=dict(energy=abs(a.energy-rows[0,1]),force=float(np.max(abs(np.asarray(a.forces)-atoms[0][:,7:10]))))
            if max(errors.values())>3e-12:raise AssertionError((name,r,errors))
            records.append(dict(case=name,radius=r,native_energy=a.energy,source_energy=float(rows[0,1]),
                native_force=a.forces[1][0],source_force=float(atoms[0][1,7]),frames=1,max_errors=errors))
    for label,p in (PROFILES[0],('wca-tail',CosineSquaredPair(.4,1.4,2.8,True)),PROFILES[2]):
        name=label+'-primitive-images';root=args.out/name;root.mkdir(parents=True,exist_ok=True)
        s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.3,)*3));big=repeated(s,(4,)*3)
        rows,atoms=reference(root,args.lmp,big,{},[f'pair_style cosine/squared {p.cutoff:.17g}',
            f'pair_coeff * * {p.epsilon:.17g} {p.sigma:.17g}'+(' wca' if p.wca else '')],.0005,0)
        a=evaluate(s,(PeriodicImages(p),),virial=True)
        errors=dict(energy=abs(a.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10].mean(axis=0)))),
            pressure=max(abs(v/s.cell.volume-w) for v,w in zip(a.virial,rows[0,5:11])))
        if a.forces!=((0.,)*3,) or max(errors.values())>3e-11:raise AssertionError((name,errors))
        records.append(dict(case=name,source_particles=64,frames=1,max_errors=errors))
    return records


def independent():
    records=[]
    for label,p in PROFILES:
        for r in (.8*p.sigma,p.sigma,1.2*p.sigma,(p.sigma+p.cutoff)/2,p.cutoff):
            if r>=p.cutoff:energy,force=0.,0.
            elif r<=p.sigma:
                if p.wca:
                    power=(p.sigma/r)**6;energy=p.epsilon*(power*power-2*power+(1. if p.cutoff==p.sigma else 0.))
                    force=12*p.epsilon*power*(power-1.)/r
                else:energy,force=-p.epsilon,0.
            else:
                t=pi*(r-p.sigma)/(2*(p.cutoff-p.sigma));energy=-p.epsilon*cos(t)**2
                force=-p.epsilon*pi/(2*(p.cutoff-p.sigma))*sin(2*t)
            error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(p.radial(r),(energy,force)))
            if error>3e-14:raise AssertionError(('independent cosine law',label,r,error))
            records.append(dict(kind='analytic_profile',case=label,radius=r,max_scaled_error=error))
    for epsilon,sigma in ((.4,1.),(.7,1.4),(1.,.9)):
        p=CosineSquaredPair(epsilon,sigma,sigma,True);r=nextafter(sigma,0.)
        with localcontext() as ctx:
            ctx.prec=80;e,s,d=map(Decimal.from_float,(epsilon,sigma,r));power=(s/d)**6
            expected=(float(e*(power-1)**2),float(12*e*power*(power-1)/d))
        actual=p.radial(r);error=max(abs(a/b-1.) for a,b in zip(actual,expected))
        if error>3e-14:raise AssertionError(('WCA double root',epsilon,sigma,error))
        records.append(dict(kind='Decimal_WCA_endpoint',radius=r,energy=actual[0],force=actual[1],max_relative_error=error))
    return records


def native_controls(args):
    s=system();p=model();records=[]
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),
            ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                dt=.0005,steps=8,pressure=True,**params,**control));case=f'ensemble-{geometry}-{bath}'
            continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
    drifts=[]
    for dt in (.002,.001,.0005):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)))
        energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('cosine-squared NVE refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,ratios=ratios)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for label,p in PROFILES:
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
    for weighted in (False,True):
        for bath in ('nve','nvt','npt'):rows.append(compare(args,'typed',model(),bath,weighted=weighted))
    for direction in ('in','out'):rows.append(compare(args,'soft',PROFILES[0][1],'nve',crossing=direction))
    rows.extend(static_controls(args));native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        native_ensembles=native,refinement=refinement,independent=independent(),
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
