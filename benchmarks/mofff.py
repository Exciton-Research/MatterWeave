"""Matched MOF-FF pair/angle laws, independent oracles and source force audits."""

import argparse
from dataclasses import replace
from itertools import product,combinations
import json
from math import hypot,pi,exp,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (DampedBuckingham,MOFFFPairs,CosineBuckinghamAngles,SpecialBonds,Cell,State,evaluate,
    NoseHoover,IsotropicNPT,Langevin)
from matterweave.mofff import _switch,_gaussian
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_mofff import model,system,angle,write_data,decimal_radial,gaussian_series


def source(args,label,p,s,bath='static',angular=None):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);data=root/'molecule.data';write_data(data,s,p,angular)
    fixes=[];options={}
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths));write_data(data,s,p,angular)
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    style='pair_style buck6d/coul/gauss/'+p.method+' '+str(p.smooth)+' '
    if p.method=='long':style+=str(p.coulomb_smooth)+' '
    style+=str(p.cutoff)+' '+str(p.coulomb_cutoff)
    pre=[style]+(['bond_style harmonic','angle_style cosine/buck6d'] if angular else [])
    commands=[]
    if p.method=='long':commands=['kspace_style ewald 1e-12',f'kspace_modify gewald {p.alpha} kmax/ewald {p.kmax} {p.kmax} {p.kmax}']
    special='special_bonds lj/coul 1 1 1'
    if p.special_bonds is not None:special='special_bonds lj '+' '.join(map(str,p.special_bonds.lj))+' coul '+' '.join(map(str,p.special_bonds.coul))
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,pre_commands=pre,data_file=data,fixes=fixes,special=special,record_cells=True,independent_thermo=True)
    terms=(p,angular) if angular else (p,)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=steps,pressure=True,**options))
    return root,rows,atoms,cells,frames,s


def source_long_difference(p,s):
    """Independently predict the source's rounded constant and switched weights."""
    correction=np.zeros((len(s.ids),3));virial=np.zeros(6)
    if p.method!='long':return correction,virial
    rounded=1.12837917-2/sqrt(pi)
    for i,j in combinations(range(len(s.ids)),2):
        delta=np.array(s.displacement(i,j));r=float(np.linalg.norm(delta))
        if not 0<r<p.coulomb_cutoff:continue
        width=p._parameters[s.types[i],s.types[j]][1];weight=p.special_bonds._coul_weights.get((s.ids[i],s.ids[j]),1.) if p.special_bonds else 1.
        switch,_=_switch(r,p.coulomb_cutoff,p.coulomb_smooth);_,force=gaussian_series(width,r)
        extra=(1-weight)*(1-switch)*force+rounded*(p.alpha*exp(-(p.alpha*r)**2)-weight*width*exp(-(width*r)**2))/r*switch
        addition=extra*s.charges[i]*s.charges[j]/p.dielectric*delta/r;correction[i]+=addition;correction[j]-=addition
        virial+=np.array([delta[a]*addition[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
    return correction,virial/s.cell.volume


def compare(args,label,p,s=None,bath='static',angular=None):
    root,rows,atoms,cells,frames,s=source(args,label,p,system() if s is None else s,bath,angular);errors=np.zeros(7);residual=np.zeros(2)
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
        difference,pressure=source_long_difference(p,replace(s,positions=a[:,1:4],cell=cell))
        residual=np.maximum(residual,[np.max(abs(np.array(f.forces)-a[:,7:10]+difference)),np.max(abs(np.array(f.pressure_tensor)-row[5:11]+pressure))])
    if max(errors[[0,1,3,4,6]])>3e-11 or max(residual)>3e-11:raise AssertionError((label,bath,errors,residual))
    if len(frames)>1:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    record=dict(case=root.name,frames=len(frames),exact_restart=len(frames)>1,independent_force_residual=float(residual[0]),independent_pressure_residual=float(residual[1]),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for smooth,damping,sign in product((0.,.7,.99,1.),(.4,1e-100,1e100),(-1.,1.)):
        p=DampedBuckingham(damping=damping,smooth=smooth,amplitude=sign,dispersion=sign*.1)
        for r in (.0001,.2,.9,1.,2.1,2.7,2.999999):
            expected=decimal_radial(p,r);actual=p.radial(r);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if error>8e-15:raise AssertionError(('independent damped spline',error))
            records.append(dict(case='buck6d',smooth=smooth,damping=damping,sign=sign,distance=r,scaled_error=error))
    for a,r in product((0.,.7,1.3),(0.,1e-200,1e-8,.01,.1,.8,2.,3.4)):
        expected=gaussian_series(a,r);actual=_gaussian(a,r);error=max(abs(x-y) for x,y in zip(actual,expected))
        if error>3e-15:raise AssertionError(('Gaussian oracle',error))
        records.append(dict(case='Gaussian',width=a,distance=r,absolute_error=error))
    return records


def audits(args):
    records=[];s=replace(system(),positions=((1.,2.,2.),(2.2,3.,2.),(3.5,2.2,2.),(5.5,6.,6.)),charges=(0.,)*4)
    special=SpecialBonds(((0,1),(1,2)),(0.,0.,1.),(0.,0.,1.));p=replace(model(),special_bonds=special);angular=angle()
    root,rows,atoms,cells,frames,s=source(args,'audit-angle-smoothing',p,s,angular=angular);native=frames[0];delta=np.array(s.positions[0])-s.positions[2];r=np.linalg.norm(delta);pair=p._parameters[s.types[0],s.types[2]][0]
    raw=replace(pair,smooth=1.);value,force=decimal_radial(raw,float(r));switch,slope=_switch(float(r),pair.cutoff,pair.smooth)
    difference=value*slope*(1+1/r);correction=np.zeros((4,3));correction[0]=difference*delta/r;correction[2]=-correction[0]
    residual=float(np.max(abs(atoms[0][:,7:10]-native.forces-correction)))
    pressure=np.array([delta[a]*correction[0,b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])/s.cell.volume
    pressure_residual=float(np.max(abs(rows[0,5:11]-native.pressure_tensor-pressure)))
    if residual>2e-13 or pressure_residual>2e-13 or abs(rows[0,1]-native.potential_energy)>2e-13:raise AssertionError(('source angle smoothing audit',residual,pressure_residual))
    records.append(dict(case=root.name,source_native_force_difference=float(np.max(abs(atoms[0][:,7:10]-native.forces))),independent_force_residual=residual,independent_pressure_residual=pressure_residual,
        source_energy=float(rows[0,1]),native_energy=native.potential_energy,source_force_formula='Fraw*S + Uraw*Sprime/r',native_force_formula='Fraw*S - Uraw*Sprime'))
    # Source Gaussian-long special corrections multiply their force by S,
    # although the corresponding energy correction is outside that switch.
    s=replace(system(),positions=((1.,2.,2.),(3.7,2.2,2.),(2.,3.8,2.),(4.1,3.,2.8)))
    for weight in (0.,.3,.6):
        special=SpecialBonds(((0,1),(1,2)),(1.,0.,1.),(weight,1.,1.));base=model('long',coulomb_smooth=.6)
        p=replace(base,special_bonds=special,coefficients=tuple((a,b,0.,k,0.,d,g,r) for a,b,A,k,C,d,g,r in base.coefficients))
        # Supply a source bond so the same pair has a special-list identity.
        angular=replace(angle(),coefficients=((1,0.,3,.6),),pairs=tuple((a,b,0.,k,0.,d,g,r) for a,b,A,k,C,d,g,r in p.coefficients))
        # Both source bond edges carry the same one-bond Coulomb weight.
        root,rows,atoms,cells,frames,s=source(args,'audit-long-special-'+str(weight),p,s,angular=angular);native=frames[0];correction=np.zeros((4,3))
        correction,pressure=source_long_difference(p,s)
        residual=float(np.max(abs(atoms[0][:,7:10]-native.forces-correction)))
        pressure_residual=float(np.max(abs(rows[0,5:11]-native.pressure_tensor-pressure)))
        if residual>2e-13 or pressure_residual>2e-13:raise AssertionError(('source special smoothing audit',weight,residual,pressure_residual))
        records.append(dict(case=root.name,weight=weight,source_native_force_difference=float(np.max(abs(atoms[0][:,7:10]-native.forces))),independent_force_residual=residual,independent_pressure_residual=pressure_residual,
            source_energy=float(rows[0,1]),native_energy=native.potential_energy))
    return records


def ensembles(args):
    records=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for label,p in (('dsf',model()),('long',model('long',coulomb_smooth=.6)),('angle',angle())):
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls))
                name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=dt,steps=round(.04/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for method,smooth,coul in (('dsf',1.,1.),('dsf',.7,1.),('long',1.,1.),('long',.7,.6)):
        p=model(method,smooth,coul);label=method+'-'+str(smooth)+'-'+str(coul)
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath=bath))
        for r in (.1,.4,1.,2.,2.2,2.7,2.999999,3.199999,3.399999):
            s=State((0,1),(1.,)*2,((2.,2.,2.),(2.+r,2.,2.)),((0.,)*3,)*2,Cell((9.,)*3),types=(1,2),charges=(.2,-.2))
            rows.append(compare(args,label+'-dimer-'+str(r),p,s))
    special=SpecialBonds(((0,1),(1,2)),(0.,0.,1.),(0.,0.,1.))
    for method,smooth,phase in (('dsf',1.,.6),('dsf',.7,.6),('long',1.,.6),('long',.7,pi)):
        p=replace(model(method,smooth),special_bonds=special);angular=replace(angle(smooth),coefficients=((1,.4,3,phase),));label='angle-'+method+'-'+str(smooth)+'-'+str(phase)
        for bath in ('static','nve','nvt','npt'):rows.append(compare(args,label,p,bath=bath,angular=angular))
    native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        independent=independent(),source_audits=audits(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
