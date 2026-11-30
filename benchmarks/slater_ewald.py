"""Fused Slater Ewald forces, source erfc arithmetic and charged-cell work."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import erfc,exp,isfinite,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import SlaterEwald,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from matterweave.neighbors import image_pairs,neighbor_pairs
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_slater_ewald import system,real_oracle


def discrepancy(p,s,images=False):
    energy=0.;forces=np.zeros((len(s.ids),3));virial=np.zeros(6)
    pairs=image_pairs(s,p.cutoff) if images else neighbor_pairs(s,p.cutoff,'all')
    for i,j,delta,squared in pairs:
        r=sqrt(squared);delta=np.array(delta);q=s.charges[i]*s.charges[j]/p.dielectric;x=p.alpha*r;t=1/(1+.3275911*x);gaussian=exp(-x*x)
        approximate=t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*gaussian
        difference=approximate-erfc(x);energy+=q*difference/r
        force=q*(difference+(1.12837917-2/sqrt(pi))*x*gaussian)/r**2;addition=force*delta/r
        if i!=j:forces[i]+=addition;forces[j]-=addition
        virial+=np.array([delta[a]*addition[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
    pressure=virial/s.cell.volume;background=-pi*sum(s.charges)**2/(2*p.alpha**2*s.cell.volume*p.dielectric)
    pressure[:3]-=background/s.cell.volume
    return energy,forces,pressure


def compare(args,label,p,bath='static',s=None,images=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    topology={};special='special_bonds lj/coul 1 1 1';commands=[f'pair_style coul/slater/long {p.decay_length} {p.cutoff}','pair_coeff * *',f'dielectric {p.dielectric}','pair_modify table 0','kspace_style ewald 1e-12',f'kspace_modify gewald {p.alpha} kmax/ewald {p.kmax} {p.kmax} {p.kmax}'];options={};fixes=[]
    if p.special_bonds is not None:
        topology={'bonds':tuple((a,b,1) for a,b in p.special_bonds.bonds)};commands=['bond_style harmonic','bond_coeff 1 0 1',*commands];special='special_bonds lj '+' '.join(map(str,p.special_bonds.lj))+' coul '+' '.join(map(str,p.special_bonds.coul))
    if label=='source-shift-ignored':commands+=['pair_modify shift yes']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12;thermo,atoms,cells=reference(root,args.lmp,s,topology,commands,.0001,steps,fixes=fixes,record_cells=True,independent_thermo=True,special=special)
    term=PeriodicImages(p) if images else p;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(term,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7);residual=np.zeros(3);predictions=[]
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);de,df,dp=discrepancy(p,replace(s,positions=a[:,1:4],cell=cell),images)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
        residual=np.maximum(residual,[abs(f.potential_energy-row[1]+de),np.max(abs(f.forces-a[:,7:10]+df)),np.max(abs(np.array(f.pressure_tensor)-row[5:11]+dp))]);predictions.append(dict(energy=de,forces=df.tolist(),pressure=dp.tolist()))
    if max(errors[[0,1,4,6]])>3e-10 or max(residual)>3e-10:raise AssertionError((label,bath,errors,residual))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');(root/'source-predictions.json').write_text(json.dumps(predictions)+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),raw_max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))),independent_residuals=dict(zip(('energy','force','pressure'),map(float,residual))));print(json.dumps(record),flush=True);return record


def independent():
    rows=[]
    for length,alpha,weight,r in product((.2,1.,2.),(.3,.5),(0.,.3,1.),(0.,1e-10,.1,.7,1.5,3.,6.,30.)):
        p=SlaterEwald(length,alpha=alpha);expected=real_oracle(p,r,weight);error=max(abs(a/b-1) if b else abs(a) for a,b in zip(p._real(r,weight),expected))
        if error>2e-12:raise AssertionError(('independent real kernel',length,alpha,weight,r,error))
        rows.append(dict(decay_length=length,alpha=alpha,weight=weight,distance=r,max_relative_error=error))
    p=SlaterEwald(.1,alpha=3.);error=max(abs(a/b-1) for a,b in zip(p._real(3.),real_oracle(p,3.)))
    if error>4e-14:raise AssertionError(('independent real tail',error))
    rows.append(dict(case='real-tail',max_relative_error=error));return rows


def overlap_audit(args):
    root=args.out/'audit-overlap';root.mkdir(parents=True,exist_ok=True);p=SlaterEwald();s=State((0,1),(1.,)*2,((1.,)*3,)*2,((0.,)*3,)*2,Cell((8.,)*3),charges=(.2,-.2));commands=['pair_style coul/slater/long 1 3.5','pair_coeff * *','pair_modify table 0','kspace_style ewald 1e-12','kspace_modify gewald .5 kmax/ewald 9 9 9']
    thermo,atoms=reference(root,args.lmp,s,{},commands,.0001,0);a=evaluate(s,(p,),virial=True)
    if abs(a.energy+.04)>2e-17 or any(v for row in a.forces for v in row) or np.all(np.isfinite(atoms[0][:,7:10])):raise AssertionError('Slater Ewald source-overlap audit')
    (root/'thermo.json').write_text(json.dumps([[float(v) if isfinite(v) else str(v) for v in row] for row in thermo])+'\n');return dict(case='overlap',source_energy=str(thermo[0,1]),source_forces=[[str(v) for v in row] for row in atoms[0][:,7:10]],native_energy=a.energy,native_forces=a.forces,independent_energy_error=abs(a.energy+.04))


def ensembles(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for length in (.2,1.,2.):
        p=SlaterEwald(length,kmax=3)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+str(length)+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.008,.004,.002):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=dt,steps=round(.08/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',length,drifts,ratios))
        refinement.append(dict(decay_length=length,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for length in (.2,1.,2.):
        for dielectric,bath in product((1.,78.),('nve','nvt','npt')):rows.append(compare(args,f'lambda-{length}-epsilon-{dielectric}',SlaterEwald(length,dielectric=dielectric),bath))
        for r in (.2,.5,1.,1.5,2.3,3.3,3.5):
            s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),charges=(.2,-.2));rows.append(compare(args,f'lambda-{length}-scan-{r}',SlaterEwald(length),s=s))
    for label,lj,coul in (('fractional',(0.,)*3,(.3,.6,.9)),('excluded',(1.,)*3,(0.,)*3),('both-zero',(0.,)*3,(0.,)*3)):
        p=SlaterEwald(special_bonds=SpecialBonds(((0,1),(1,2),(2,3)),lj,coul))
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
    for length in (.2,1.,2.):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),charges=(.2,));rows.append(compare(args,'charged-primitive-'+str(length),SlaterEwald(length,neutralizing_background=True),s=s,images=True))
    s=replace(system(),charges=(.3,-.2,.1,-.1));rows.append(compare(args,'charged-background',SlaterEwald(neutralizing_background=True),s=s));rows.append(compare(args,'source-shift-ignored',SlaterEwald()));native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),source_audits=[overlap_audit(args)],native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in rows)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
