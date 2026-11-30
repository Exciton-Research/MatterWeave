"""Implicit-solvent dielectric correction: source controls, direct calculus and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import hypot,isfinite
from pathlib import Path
import platform

import numpy as np

from matterweave import (DielectricCorrection,Coulomb,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_dielectric_correction import model,rows,mixture,write_data,system,oracle


def profile(bulk=78.,center=1.375,width=.112):
    return tuple((a,b,bulk,center+c-1.375,width*w/.112,cut) for a,b,_,c,w,cut in rows())


def compare(args,label,coefficients=None,dielectric=78.,bath='static',s=None,special=None,images=False,compose=False,shift=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    coefficients=rows() if coefficients is None else coefficients
    p=mixture(coefficients,dielectric=dielectric,special=special);data=root/'molecule.data';write_data(data,coefficients,s,special)
    pre=['pair_style coul/diel 3.5'];commands=[f'dielectric {dielectric}'];options={};fixes=[]
    if special is not None:pre+=['bond_style harmonic'];commands+=['bond_coeff 1 0 1']
    if compose:
        text=data.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start);data.write_text(text[:start]+text[end:])
        pre[0]='pair_style hybrid/overlay coul/cut 3.5 coul/diel 3.5';commands+=['pair_coeff * * coul/cut']
        commands+=['pair_coeff '+' '.join(map(str,(a,b,'coul/diel',bulk,center,width,cut))) for a,b,bulk,center,width,cut in coefficients]
    if shift:commands+=['pair_modify shift yes']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    weights='special_bonds lj/coul 1 1 1'
    if special is not None:weights='special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul))
    steps=0 if bath=='static' else 12
    thermo,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,fixes=fixes,special=weights,record_cells=True,independent_thermo=True)
    terms=(p,)
    if compose:terms=(Coulomb(3.5,dielectric=dielectric,special_bonds=special),p)
    if images:terms=tuple(PeriodicImages(term) for term in terms)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for bulk,center,width in ((2.,1.3,.2),(78.,1.375,.112),(100.,-.3,.4),(1e-308,1.375,.112)):
        p=DielectricCorrection(bulk,center,width,100.,78.)
        for r in (.2,.5,.9,1.1,1.375,1.8,2.5,3.5,10.,center+400*width):
            if r<=0:continue
            expected=oracle(p,r);actual=(*p.radial(r),p.permittivity(r));error=max(abs(a/b-1) if b else abs(a) for a,b in zip(actual,expected))
            if error>4e-13:raise AssertionError(('independent profile',bulk,r,error))
            records.append(dict(bulk=bulk,center=center,width=width,distance=r,max_relative_error=error))
    for r,q in ((1e-100,1e-200),(46.175,1e200)):
        p=replace(model(),cutoff=100.);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(q,-q));a=evaluate(s,(p,));e,f,_=oracle(p,r,q,-q);error=max(abs(a.energy/e-1),abs(a.forces[1][0]/f-1))
        if error>5e-13:raise AssertionError(('independent charge scaling',r,q,error))
        records.append(dict(case='charge-scaling',distance=r,charge=q,max_relative_error=error))
    return records


def source_audits(args):
    records=[];coefficients=rows(varied_bulk=True);s=system();root=args.out/'audit-last-bulk';root.mkdir(parents=True,exist_ok=True);data=root/'molecule.data';write_data(data,coefficients,s)
    thermo,atoms=reference(root,args.lmp,s,{},['dielectric 78'],.0001,0,data_file=data,pre_commands=['pair_style coul/diel 3.5'])
    parameters={(a,b):(bulk,center,width,cut) for a,b,bulk,center,width,cut in coefficients};forces=np.zeros((4,3));virial=np.zeros((3,3));energy=0.
    for i in range(4):
        for j in range(i+1,4):
            bulk,center,width,cut=parameters[tuple(sorted((s.types[i],s.types[j])))];delta=np.array(s.displacement(i,j));r=hypot(*delta)
            if r>=cut:continue
            # Source stores eps_s as one scalar; the last coefficient row wins.
            e,f,_=oracle(DielectricCorrection(coefficients[-1][2],center,width,cut,78.),r,s.charges[i],s.charges[j]);addition=f*delta/r
            energy+=e;forces[i]+=addition;forces[j]-=addition;virial+=np.outer(delta,addition)
    pressure=virial/s.cell.volume;indices=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));kinetic=sum(s.masses[i]*np.outer(s.velocities[i],s.velocities[i]) for i in range(4))/s.cell.volume
    residual=max(abs(energy-thermo[0,1]),np.max(abs(forces-atoms[0][:,7:10])),max(abs(pressure[a,b]+kinetic[a,b]-thermo[0,5+k]) for k,(a,b) in enumerate(indices)))
    native=evaluate(s,(mixture(coefficients),));difference=max(abs(native.energy-thermo[0,1]),np.max(abs(np.array(native.forces)-atoms[0][:,7:10])))
    if residual>3e-14 or difference<1e-4:raise AssertionError(('last bulk audit',residual,difference))
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');records.append(dict(case='last-bulk',source_bulk=coefficients[-1][2],independent_source_residual=float(residual),native_source_difference=float(difference),native_energy=native.energy,source_energy=float(thermo[0,1])))
    root=args.out/'audit-saturated-tail';root.mkdir(parents=True,exist_ok=True);r=3.5;p=replace(model(),cutoff=4.);s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((12.,)*3),types=(1,2),charges=(.2,-.2));coefficients=tuple((a,b,p.bulk,p.center,p.width,p.cutoff) for a,b,*_ in rows());data=root/'molecule.data';write_data(data,coefficients,s)
    thermo,atoms=reference(root,args.lmp,s,{},['dielectric 78'],.0001,0,data_file=data,pre_commands=['pair_style coul/diel 4'])
    a=evaluate(s,(p,));e,f,_=oracle(p,r,.2,-.2);error=max(abs(a.energy/e-1),abs(a.forces[1][0]/f-1))
    if error>4e-14 or thermo[0,1]!=0.:raise AssertionError(('saturated source tail',error,thermo[0,1],atoms[0][1,7]))
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');records.append(dict(case='saturated-tail',source_energy=float(thermo[0,1]),source_radial_force=float(atoms[0][1,7]),native_energy=a.energy,native_radial_force=a.forces[1][0],independent_native_relative_error=error))
    return records


def ensembles(args):
    records=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for mode,compose in product(('none','energy_shift','force_shift'),(False,True)):
        p=replace(model(),cutoff_mode=mode);terms=(Coulomb(3.5,dielectric=78.),p) if compose else (p,);label=mode+('-coulomb' if compose else '')
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=8,pressure=True,**params,**options));name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.008,.004,.002):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=dt,steps=round(.08/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for bulk,center,width in ((2.,1.3,.2),(5.2,1.375,.112),(78.,1.375,.112),(100.,-.3,.4)):
        coefficients=profile(bulk,center,width);label='bulk-'+str(bulk)
        for dielectric,bath in product((1.,78.),('nve','nvt','npt')):records.append(compare(args,label+'-epsilon-'+str(dielectric),coefficients,dielectric,bath))
        for r in (.4,.9,1.2,1.375,1.8,2.3,3.1,3.3,3.5):
            s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2),charges=(.2,-.2));records.append(compare(args,label+'-scan-'+str(r),coefficients,s=s))
    special=SpecialBonds(((0,1),(1,2),(2,3)),(0.,0.,0.),(.3,.6,.9))
    for compose,weighted,bath in product((False,True),(False,True),('nve','nvt','npt')):records.append(compare(args,('composed' if compose else 'correction')+('-weighted' if weighted else ''),bath=bath,special=special if weighted else None,compose=compose))
    for bulk in (2.,78.):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,),charges=(.2,));records.append(compare(args,'primitive-'+str(bulk),profile(bulk),s=s,images=True))
    records.append(compare(args,'source-shift-ignored',shift=True))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),source_audits=source_audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in records)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
