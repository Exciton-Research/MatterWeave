"""N-M and split-core wells against source, analytic laws and continuation."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import isfinite,nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import (NMPair,SplitNMPair,RadialMixture,PeriodicImages,SpecialBonds,State,Cell,evaluate,
    NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_nm_pairs import models,oracle,write_data,system


def mixed(p):
    return RadialMixture(((1,1,replace(p,epsilon=.15,repulsive=8.,attractive=5.,cutoff=2.8)),
        (1,2,replace(p,epsilon=.23,repulsive=4.,attractive=6.,cutoff=3.)),
        (2,2,replace(p,epsilon=.17,repulsive=9.,attractive=5.,cutoff=2.9))))


def compare(args,label,p,s=None,bath='static',typed=False,weighted=False,images=False):
    root=args.out/(label+'-'+bath+('-typed' if typed else '')+('-weighted' if weighted else ''));root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    data=root/'molecule.data';write_data(data,p,s);style='nm/cut/split' if isinstance(p,SplitNMPair) else 'nm/cut';potential=mixed(p) if typed else p;commands=[]
    if typed:
        text=data.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start);text=text[:start]+'PairIJ Coeffs # '+style+'\n\n'+'\n'.join(' '.join(map(str,(a,b,q.epsilon,q.length,q.repulsive,q.attractive,q.cutoff))) for a,b,q in potential.pairs)+text[end:];data.write_text(text)
    if p.cutoff_mode=='energy_shift':commands+=['pair_modify shift yes']
    if weighted:
        topology=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6),coul=(.9,.8,.7));potential=replace(potential,special_bonds=topology);text=data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n');data.write_text(text+'\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n');commands+=['bond_style harmonic','bond_coeff 1 0 1']
    options={};fixes=[]
    if bath=='nvt':options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3);fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=(f'pair_style {style} {p.cutoff}',),fixes=fixes,record_cells=True,independent_thermo=True,special='special_bonds lj .2 .4 .6 coul .9 .8 .7' if weighted else 'special_bonds lj/coul 1 1 1')
    if images:potential=PeriodicImages(potential)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(potential,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if not np.all(np.isfinite(errors)) or max(errors)>3e-10:raise AssertionError((root.name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))));print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for cls,(n,m),length in product((NMPair,SplitNMPair),((12.,6.),(9.,5.),(4.,6.),(6.,6.),(nextafter(6.,7.),6.),(.5,.1)),(.9,1.3)):
        p=cls(.2,length,n,m,3.)
        for r in (.2,.7,1.,nextafter(length,0.),length,nextafter(length,2.),1.4,2.3,3.):
            actual=p.radial(r);expected=oracle(p,r);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if not isfinite(error) or error>1e-13:raise AssertionError(('independent law',cls.__name__,n,m,length,r,error))
            records.append(dict(model=cls.__name__,powers=[n,m],length=length,distance=r,max_scaled_error=error))
    for cls,scale in product((NMPair,SplitNMPair),(1e-200,1e200)):
        p=cls(scale,scale,4.,6.,3*scale);actual=p.radial(.9*scale);expected=oracle(p,.9*scale);error=max(abs(a/b-1) for a,b in zip(actual,expected))
        if error>3e-13:raise AssertionError(('extreme scale',scale,error))
        records.append(dict(model=cls.__name__,scale=scale,max_relative_error=error))
    return records


def audits(args):
    records=[]
    for length,mode in product((.9,1.3,2**(1/6)),('none','energy_shift')):
        p=SplitNMPair(.2,length,4.,6.,3.,mode)
        for index,r in enumerate((.9*length,nextafter(length,0.),nextafter(length,2.),1.3*length)):
            root=args.out/f'audit-split-{length}-{mode}-{index}';root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));data=root/'molecule.data';write_data(data,p,s);commands=['pair_modify shift yes'] if mode=='energy_shift' else [];rows,atoms=reference(root,args.lmp,s,{},commands,.0001,0,data_file=data,pre_commands=(f'pair_style nm/cut/split {p.cutoff}',));native=evaluate(s,(p,));actual_r=abs(s.displacement(0,1)[0])
            if actual_r<length:
                predicted_e,predicted_f=oracle(replace(p,cutoff_mode='none'),actual_r)
                if mode=='energy_shift':predicted_e-=oracle(NMPair(p.epsilon,p.length,p.repulsive,p.attractive,p.cutoff),p.cutoff)[0]
            else:predicted_e=4*p.epsilon*(actual_r**-12-actual_r**-6);predicted_f=24*p.epsilon/actual_r*(2*actual_r**-12-actual_r**-6)
            error=max(abs(predicted_e-rows[0,1]),abs(predicted_f-atoms[0][0,7]))
            if not isfinite(error) or error>4e-12:raise AssertionError(('split convention prediction',root.name,error))
            independent_e,independent_f=oracle(p,actual_r,True);native_error=max(abs(native.energy-independent_e),abs(native.forces[0][0]-independent_f))
            if native_error>3e-13:raise AssertionError(('native split analytic law',native_error))
            (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n');records.append(dict(case=root.name,length=length,distance=actual_r,mode=mode,source_energy=float(rows[0,1]),native_energy=native.energy,source_force=float(atoms[0][0,7]),native_force=native.forces[0][0],source_prediction_error=error,native_independent_error=native_error))
    p=NMPair(repulsive=6.,attractive=6.);r=.91;root=args.out/'audit-equal-powers';root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));data=root/'molecule.data';write_data(data,p,s);rows,atoms=reference(root,args.lmp,s,{},[],.0001,0,data_file=data,pre_commands=(f'pair_style nm/cut {p.cutoff}',));native=evaluate(s,(p,))
    if np.all(np.isfinite(atoms[0][:,7:10])):raise AssertionError('expected undefined source equal-power force')
    (root/'thermo.json').write_text(json.dumps([[float(x) if isfinite(x) else str(x) for x in row] for row in rows])+'\n');records.append(dict(case=root.name,source_forces_nonfinite=True,native_energy=native.energy,native_force=native.forces[0][0],independent=oracle(p,r)));return records


def ensembles(args):
    records=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for base,mode in product(models(),('none','energy_shift','force_shift')):
        p=replace(base,cutoff_mode=mode);label=type(p).__name__+'-'+mode
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    profiles=(('nm',models()[0]),('nm-soft',replace(models()[0],repulsive=4.,attractive=6.)),('nm-small',replace(models()[0],repulsive=.5,attractive=.1)),('split',models()[1]),('split-hard',replace(models()[1],repulsive=9.,attractive=5.)))
    for label,p in profiles:
        modes=('none','energy_shift') if type(p) is NMPair else ('none',)
        for mode in modes:
            current=replace(p,cutoff_mode=mode)
            for bath in ('nve','nvt','npt'):records.append(compare(args,label+'-'+mode,current,bath=bath))
        for index,r in enumerate((.85,1.,p.length,1.4,2.8,p.cutoff)):
            s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));records.append(compare(args,label+'-scan-'+str(index),p,s=s))
    for p,typed,weighted,bath in product(models(),(False,True),(False,True),('nve','nvt','npt')):records.append(compare(args,type(p).__name__,p,bath=bath,typed=typed,weighted=weighted))
    for p in models():
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.7,)*3),types=(1,));records.append(compare(args,type(p).__name__+'-primitive',p,s=s,images=True))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(row['exact_restart'] for row in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
