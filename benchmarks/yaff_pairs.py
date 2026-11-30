"""YAFF LJ/MM3 switches, Gaussian radii, source erfc arithmetic and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import YAFFPairs,Cell,State,PeriodicImages,SpecialBonds,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from matterweave.neighbors import image_pairs,neighbor_pairs
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_yaff_pairs import model,system,write_data,decimal_vdw,charge_oracle


def discrepancy(p,s,images=False):
    """Source polynomial/rounded Gaussian force minus exact native kernels."""
    energy=0.;forces=np.zeros((len(s.ids),3));virial=np.zeros(6);rounded=1.12837917-2/sqrt(pi)
    pairs=image_pairs(s,p._search_cutoff) if images else neighbor_pairs(s,p._search_cutoff,'all')
    for i,j,delta,squared in pairs:
        r=sqrt(squared);delta=np.array(delta);q=s.charges[i]*s.charges[j]/p.dielectric;_,_,beta,cut,_=p._parameters[s.types[i],s.types[j]]
        de=df=0.
        if r<p.coulomb_cutoff:
            x=p.alpha*r;t=1/(1+.3275911*x);gaussian=exp(-x*x)
            approximate=t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*gaussian
            de=(approximate-erfc(x))/r;df=(approximate-erfc(x)+rounded*x*gaussian)/r**2
        if beta and r<cut:
            weight=p.special_bonds._coul_weights.get((s.ids[i],s.ids[j]),1.) if p.special_bonds else 1.
            df-=weight*rounded*beta*exp(-(beta*r)**2)/r
        energy+=q*de;addition=q*df*delta/r
        if i!=j:forces[i]+=addition;forces[j]-=addition
        virial+=np.array([delta[a]*addition[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
    pressure=virial/s.cell.volume
    # Base source Ewald includes the net-charge background in energy, but
    # omits its volume derivative from global virial.
    background=-pi*sum(s.charges)**2/(2*p.alpha**2*s.cell.volume*p.dielectric)
    pressure[:3]-=background/s.cell.volume
    return energy,forces,pressure


def compare(args,label,p,s=None,bath='static',images=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=system() if s is None else s;options={};fixes=[]
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    data=root/'molecule.data';write_data(data,p,s);style=f'pair_style {p.model}/switch3/coulgauss/long {p.cutoff} {p.coulomb_cutoff} {p.width}'
    pre=[style]+(['bond_style harmonic'] if p.special_bonds is not None else [])
    commands=[f'pair_modify mix {p.mix} table 0 shift '+('yes' if p.energy_shift else 'no'),'kspace_style ewald 1e-12',f'kspace_modify gewald {p.alpha} kmax/ewald {p.kmax} {p.kmax} {p.kmax}']
    special='special_bonds lj/coul 1 1 1' if p.special_bonds is None else 'special_bonds lj '+' '.join(map(str,p.special_bonds.lj))+' coul '+' '.join(map(str,p.special_bonds.coul))
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,fixes=fixes,special=special,record_cells=True,independent_thermo=True)
    potential=PeriodicImages(p) if images else p
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(potential,),dt=.0001,steps=steps,pressure=True,**options))
    errors=np.zeros(7);residual=np.zeros(3);corrections=[]
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box);de,df,dp=discrepancy(p,replace(s,positions=a[:,1:4],cell=cell),images)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
        residual=np.maximum(residual,[abs(f.potential_energy-row[1]+de),np.max(abs(f.forces-a[:,7:10]+df)),np.max(abs(np.array(f.pressure_tensor)-row[5:11]+dp))])
        corrections.append(dict(energy=de,forces=df.tolist(),pressure=dp.tolist()))
    if max(errors[[0,1,4,6]])>3e-10 or max(residual)>3e-10:raise AssertionError((root.name,errors,residual))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n');(root/'source-corrections.json').write_text(json.dumps(corrections)+'\n')
    record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))),independent_residual=dict(zip(('energy','force','pressure'),map(float,residual))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for kind,mix,width in product(('lj','mm3'),('geometric','arithmetic','sixthpower'),(0.,.6,4.)):
        p=model(kind,mix,width)
        for key in ((1,1),(1,2),(2,2)):
            parameters=p._parameters[key]
            for r in (.7,1.,1.6,2.4,2.8,2.999999,3.199999):
                actual=p._vdw(parameters,r);expected=decimal_vdw(p,parameters,r);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
                if error>3e-14:raise AssertionError(('independent dispersion',kind,mix,width,r,error))
                records.append(dict(model=kind,mix=mix,width=width,pair=key,distance=r,scaled_error=error))
            for r,w in product((.01,.7,1.6,2.9,3.1,3.3,3.5),(0.,.3,1.)):
                actual=p._charge(parameters,r,w);expected=charge_oracle(p,parameters,r,w);error=max(abs(a-b) for a,b in zip(actual,expected))
                if error>5e-14:raise AssertionError(('independent Gaussian',r,w,error))
                records.append(dict(model=kind,mix=mix,width=width,pair=key,distance=r,weight=w,absolute_error=error))
    return records


def ensembles(args):
    s=system();x=list(s.positions);x[3]=(4.5,3.,2.8)
    records=[];refinement=[];s=replace(s,cell=Cell((8.,9.,10.)),positions=x)
    for kind,width in product(('lj','mm3'),(0.,.6)):
        p=model(kind,width=width)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls))
                name=f'ensemble-{kind}-{width}-{geometry}-{bath}';continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=dt,steps=round(.04/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',kind,width,drifts,ratios))
        refinement.append(dict(model=kind,width=width,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def boundary_audit(args):
    root=args.out/'audit-image-cutoff-1.7';root.mkdir(parents=True,exist_ok=True)
    p=replace(model(),neutralizing_background=True);s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.7,)*3),charges=(.2,))
    data=root/'molecule.data';write_data(data,p,s)
    rows,atoms=reference(root,args.lmp,s,{},['pair_modify mix geometric table 0','kspace_style ewald 1e-12','kspace_modify gewald .5 kmax/ewald 9 9 9'],.0001,0,data_file=data,
        pre_commands=('pair_style lj/switch3/coulgauss/long 3. 3.4 .6',))
    a=evaluate(s,(PeriodicImages(p),),virial=True);de,df,dp=discrepancy(p,s,True)
    energy_extra=float(rows[0,1]-a.energy-de);pressure_extra=rows[0,5:11]-np.array(a.virial)/s.cell.volume-dp
    r=3.4;x=p.alpha*r;t=1/(1+.3275911*x);g=exp(-x*x)
    e=t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*g
    expected=.2**2*e/r;expected_virial=.2**2*(e+1.12837917*x*g)/r/s.cell.volume
    # One axial image lies just inside the source cutoff after ghost-coordinate
    # subtraction; the native lattice vector lies exactly on the strict cutoff.
    residual=max(abs(energy_extra-expected),abs(max(pressure_extra[:3])-expected_virial),abs(sum(pressure_extra[:3])-expected_virial),max(abs(pressure_extra[3:])))
    if residual>3e-15:raise AssertionError(('strict image-cutoff audit',energy_extra,pressure_extra,expected,expected_virial,residual))
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    return dict(source_energy=float(rows[0,1]),native_energy=a.energy,extra_boundary_image_energy=energy_extra,independent_boundary_energy=expected,
        extra_boundary_pressure=pressure_extra.tolist(),independent_boundary_pressure=expected_virial,independent_residual=float(residual))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for kind in ('lj','mm3'):
        for mix in ('geometric','arithmetic','sixthpower'):
            p=model(kind,mix);label=kind+'-'+mix
            for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath=bath))
            for r in (.7,1.,1.6,2.6,3.1,3.3,3.5):
                s=State((0,1),(1.,)*2,((2.,2.,2.),(2.+r,2.,2.)),((0.,)*3,)*2,Cell((9.,)*3),types=(1,2),charges=(.2,-.2));rows.append(compare(args,label+'-scan-'+str(r),p,s))
        for width in (0.,4.):
            p=replace(model(kind,width=width),energy_shift=True);label=kind+'-width-'+str(width)
            for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath=bath))
        for gammas in ((0.,0.),(0.,.9)):
            base=model(kind);p=replace(base,coefficients=tuple((*row[:4],gamma,row[5]) for row,gamma in zip(base.coefficients,gammas)))
            rows.append(compare(args,kind+'-gamma-'+str(gammas),p))
        base=model(kind);cross=base._parameters[1,2];p=replace(base,coefficients=(*base.coefficients,(1,2,cross[0],cross[1],99.,cross[3])))
        rows.append(compare(args,kind+'-ignored-cross-gamma',p))
        special=SpecialBonds(((0,1),(1,2)),(.2,.4,.7),(.3,.6,.9));rows.append(compare(args,kind+'-molecular',replace(model(kind),special_bonds=special)))
        for q in (0.,.2):
            p=replace(model(kind),neutralizing_background=bool(q));s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),charges=(q,));rows.append(compare(args,kind+'-primitive-'+str(q),p,s,images=True))
    native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),boundary_audit=boundary_audit(args),native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
