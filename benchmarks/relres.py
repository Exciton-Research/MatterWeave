"""Fine/coarse RelRes LJ forces, source mixing and endpoint slope conventions."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import RelResLennardJones,RelResPairs,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_relres import model,table,FIELDS,system,write_data,oracle,actual


def uniform(p):
    return RelResPairs(tuple((i,i,*(getattr(p,name) for name in FIELDS)) for i in (1,2)),fine_inner=p.fine_inner,fine_outer=p.fine_outer,coarse_inner=p.coarse_inner,cutoff=p.cutoff,cutoff_mode=p.cutoff_mode)


def compare(args,label,p,bath='static',s=None,weighted=False,images=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=replace(system(),charges=(0.,)*4) if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    special=SpecialBonds(((0,1),(1,2),(2,3)),(.3,.6,.9),(0.,)*3) if weighted else None
    if weighted:p=replace(p,special_bonds=special)
    data=root/'molecule.data';write_data(data,p,s,special);pre=[f'pair_style lj/relres {p.fine_inner} {p.fine_outer} {p.coarse_inner} {p.cutoff}'];commands=['pair_modify mix '+p.mix+' shift '+('no' if p.cutoff_mode=='none' else 'yes')];fixes=[];options={}
    if weighted:pre+=['bond_style harmonic']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;thermo,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,fixes=fixes,record_cells=True,independent_thermo=True,special='special_bonds lj .3 .6 .9 coul 0 0 0' if weighted else 'special_bonds lj/coul 1 1 1')
    term=PeriodicImages(p) if images else p;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(term,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>5e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))));print(json.dumps(record),flush=True);return record


def profiles():
    p=model();return (('hybrid',p),('fine-only',replace(p,coarse_epsilon=0.,coarse_sigma=0.)),('coarse-only',replace(p,fine_epsilon=0.,fine_sigma=0.)),('sharp-join',replace(p,fine_outer=p.fine_inner)),('sharp-cutoff',replace(p,coarse_inner=p.cutoff)))


def independent():
    records=[]
    for label,p in profiles():
        for mode in ('none','energy_shift','force_shift'):
            p=replace(p,cutoff_mode=mode)
            for r in (.5,.9,1.2,p.fine_inner,(p.fine_inner+p.fine_outer)/2,p.fine_outer,2.1,2.5,nextafter(p.cutoff,0.),p.cutoff):
                expected=oracle(p,r);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual(p,r),expected))
                if error>2e-13:raise AssertionError(('independent source polynomial',label,mode,r,error))
                records.append(dict(case=label,mode=mode,distance=r,scaled_error=error))
    p=replace(model(),coarse_epsilon=0.,coarse_sigma=0.);r=nextafter(p.cutoff,0.);error=max(abs(a/b-1) for a,b in zip(actual(p,r),oracle(p,r)))
    if error>6e-14:raise AssertionError(('fine-only tail',error))
    records.append(dict(case='fine-only-tail-relative',scaled_error=error));return records


def source_slopes(args):
    p=model();h=1e-6;values=[]
    for label,r in (('minus',p.fine_outer-h),('join',p.fine_outer),('plus',p.fine_outer+h)):
        root=args.out/('audit-slope-'+label);root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));data=root/'molecule.data';write_data(data,uniform(p),s)
        thermo,atoms=reference(root,args.lmp,s,{},['pair_modify shift yes'],.0001,0,data_file=data,pre_commands=['pair_style lj/relres 1.3 1.7 2.2 3']);values.append(float(atoms[0][1,7]));(root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n')
    left=(values[1]-values[0])/h;right=(values[2]-values[1])/h;analytic=p._coarse._core(p.fine_outer,with_slope=True)[2]
    if max(abs(left+analytic),abs(right-analytic))>2e-5:raise AssertionError(('source CG slope convention',left,right,analytic))
    return dict(case='coarse-side-slope',distance=p.fine_outer,spacing=h,source_left_slope=left,source_right_slope=right,analytic_coarse_slope=analytic,native_left_slope=(p.radial(p.fine_outer)[1]-p.radial(p.fine_outer-h)[1])/h)


def ensembles(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for mode in ('none','energy_shift','force_shift'):
        p=table(mode=mode)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+mode+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',mode,drifts,ratios))
        refinement.append(dict(mode=mode,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for label,p in profiles():
        for bath,mode in product(('nve','nvt','npt'),('none','energy_shift')):records.append(compare(args,label+'-'+mode,uniform(replace(p,cutoff_mode=mode)),bath))
        for r in (.8,1.2,1.3,1.5,1.7,2.1,2.5,2.9,3.):
            s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));records.append(compare(args,label+'-scan-'+str(r),uniform(p),s=s))
    s=replace(system(),types=(1,2,3,1));rows=((1,1,.3,.9,.2,1.),(2,2,.2,.8,0.,0.),(3,3,0.,0.,.15,1.1))
    for rule,bath in product(('geometric','arithmetic','sixthpower'),('nve','nvt','npt')):records.append(compare(args,'classified-'+rule,RelResPairs(rows,mix=rule),bath,s=s))
    for bath in ('nve','nvt','npt'):records.append(compare(args,'weighted',table(),bath,weighted=True))
    s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,));records.append(compare(args,'primitive',table(),s=s,images=True));native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),source_audits=[source_slopes(args)],native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
