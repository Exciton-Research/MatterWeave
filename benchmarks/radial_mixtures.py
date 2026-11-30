"""Typed radial pair tables, hybrid laws and Born/Ewald source controls."""

import argparse
from dataclasses import replace
import json
from math import cos,exp,pi,sin,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (BornMayerHuggins,Buckingham,Cell,Ewald,IsotropicNPT,Morse,NoseHoover,
                        PeriodicImages,RadialMixture,SoftPair,State,Yukawa,evaluate,read_lammps_data)
from matterweave.array_md import periodic_md
from benchmarks.mixed_aspheres import continuation
from benchmarks.native_physics import reference
from benchmarks.longrange_images import correction


def family(name,mode='none'):
    values=[]
    for (a,b),amplitude,cutoff,C,D in zip(((1,1),(1,2),(2,2)),(.4,.6,.5),(2.7,3.2,3.),(.1,.15,.12),(.05,.08,.06)):
        common=dict(cutoff=cutoff,cutoff_mode=mode)
        if name=='morse':p=Morse(amplitude,1.2,1.1,**common)
        elif name=='buck':p=Buckingham(5*amplitude,.4,C,**common)
        elif name=='born':p=BornMayerHuggins(5*amplitude,.4,.8,C,D,**common)
        elif name=='soft':p=SoftPair(amplitude,**common)
        else:p=Yukawa(-amplitude if a!=b else amplitude,.8,**common)
        values.append((a,b,p))
    return RadialMixture(values)


def hybrid(mode):
    return RadialMixture(((1,1,family('morse',mode).pairs[0][2]),(1,2,family('born',mode).pairs[1][2]),
        (1,3,family('buck',mode).pairs[1][2]),(2,2,family('soft',mode).pairs[2][2]),
        (2,3,family('yukawa',mode).pairs[1][2]),(3,3,family('born',mode).pairs[2][2])))


def system(three=False,charged=False):
    types=(1,2,3,1,2,3) if three else (1,2,1,2,1,2)
    return State(range(6),tuple(float(t) for t in types),
        ((1.,2.,3.),(2.2,2.2,3.1),(3.5,2.5,3.2),(1.3,3.5,3.4),(2.6,3.8,3.5),(4.,3.7,3.6)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03),(-.01,-.02,.03),(.02,-.03,-.01),(-.03,.01,.02)),
        Cell((10.,11.,12.),(.4,-.3,.2)),types=types,charges=(1.,-1.,1.,-1.,1.,-1.) if charged else None)


def source_parameters(pair):
    if isinstance(pair,Morse):return 'morse',(pair.depth,pair.alpha,pair.length)
    if isinstance(pair,Buckingham):return 'buck',(pair.amplitude,pair.rho,pair.dispersion)
    if isinstance(pair,BornMayerHuggins):return 'born',(pair.amplitude,pair.rho,pair.sigma,pair.dispersion,pair.repulsion)
    if isinstance(pair,SoftPair):return 'soft',(pair.amplitude,)
    return 'yukawa',(pair.amplitude,)


def radial_reference(p,r):
    if isinstance(p,Morse):
        t=exp(-p.alpha*(r-p.length));return p.depth*(t*t-2*t),2*p.depth*p.alpha*t*(t-1)
    if isinstance(p,Buckingham):
        t=p.amplitude*exp(-r/p.rho);return t-p.dispersion/r**6,t/p.rho-6*p.dispersion/r**7
    if isinstance(p,BornMayerHuggins):
        t=p.amplitude*exp((p.sigma-r)/p.rho)
        return t-p.dispersion/r**6+p.repulsion/r**8,t/p.rho-6*p.dispersion/r**7+8*p.repulsion/r**9
    if isinstance(p,SoftPair):return p.amplitude*(1+cos(pi*r/p.cutoff)),p.amplitude*pi/p.cutoff*sin(pi*r/p.cutoff)
    t=p.amplitude*exp(-p.kappa*r)/r;return t,t*(p.kappa+1/r)


def independent(s,p):
    energy=0.;forces=np.zeros((len(s.ids),3))
    table={(a,b):child for a,b,child in p.pairs}
    table.update({(b,a):child for (a,b),child in tuple(table.items())})
    for i in range(len(s.ids)):
        for j in range(i):
            child=table[s.types[i],s.types[j]]
            delta=np.asarray(s.displacement(i,j));r=float(np.linalg.norm(delta))
            if r>=child.cutoff:continue
            val,force=radial_reference(child,r)
            if child.cutoff_mode!='none':
                edge,edgeforce=radial_reference(child,child.cutoff);val-=edge
                if child.cutoff_mode=='force_shift':val+=(r-child.cutoff)*edgeforce;force-=edgeforce
            energy+=val;addition=force*delta/r;forces[i]+=addition;forces[j]-=addition
    return energy,forces


def compare(args,name,s,p,source_style=None,charged=False,images=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    pair=p.pair if images else p
    mode=pair.pairs[0][2].cutoff_mode
    if charged:
        commands=['pair_style born/coul/long '+str(pair.cutoff)+' 3.5']
    elif source_style:
        commands=['pair_style '+source_style+(' .8' if source_style=='yukawa' else '')+' '+str(pair.cutoff)]
    else:
        commands=['pair_style hybrid morse 3.2 buck 3.2 born 3.2 soft 3.2 yukawa .8 3.2']
    for a,b,child in pair.pairs:
        style,values=source_parameters(child)
        commands.append('pair_coeff '+str(a)+' '+str(b)+(' '+style if not source_style and not charged else '')+
            ' '+' '.join(format(x,'.17g') for x in (*values,child.cutoff)))
    if mode=='energy_shift':commands.append('pair_modify shift yes')
    long_range=Ewald(cutoff=3.5,alpha=.65,kmax=16) if charged else None
    if charged:commands+=['pair_modify table 0','kspace_style ewald 1e-12','kspace_modify gewald .65 kmax/ewald 16 16 16']
    dt,steps=.0001,10
    post=('write_data final.data pair ij',) if source_style else ()
    rows,atoms=reference(root,args.lmp,s,{},commands,dt,steps,post_commands=post)
    potentials=(p,long_range) if charged else (p,)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=potentials,dt=dt,steps=steps,pressure=True))
    raw=np.zeros(5);same=np.zeros(3);oracle=np.zeros(2);corrected=np.zeros(3)
    for f,row,a in zip(frames,rows,atoms):
        raw=np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
        snapshot=replace(s,positions=a[:,1:4],velocities=a[:,4:7])
        actual=evaluate(snapshot,potentials,virial=True)
        kinetic=[sum(m*v[i]*v[j] for m,v in zip(s.masses,snapshot.velocities)) for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
        same=np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.asarray(actual.forces)-a[:,7:10])),
            np.max(abs((np.asarray(actual.virial)+kinetic)/s.cell.volume-row[5:11]))])
        if charged:
            de,df,_,dw=correction(snapshot,long_range)
            corrected=np.maximum(corrected,[abs(actual.energy-row[1]-de),
                np.max(abs(np.asarray(actual.forces)-a[:,7:10]-df)),
                np.max(abs((np.asarray(actual.virial)+kinetic-dw)/s.cell.volume-row[5:11]))])
        if not images:
            energy,forces=independent(snapshot,pair);short=evaluate(snapshot,[pair])
            oracle=np.maximum(oracle,[abs(short.energy-energy),np.max(abs(np.asarray(short.forces)-forces))])
    imported_error=0.
    if source_style:
        data=read_lammps_data(root/'final.data',periodic=s.cell.periodic)
        kwargs=dict(kappa=.8) if source_style=='yukawa' else {}
        imported=RadialMixture(data.radial_pairs(source_style,cutoff_mode=mode,**kwargs))
        imported_model=PeriodicImages(imported) if images else imported
        imported_error=abs(evaluate(data.state,[imported_model]).energy-evaluate(data.state,[p]).energy)
        if imported_error>3e-13:raise AssertionError(('source radial data coefficients',name,imported_error))
    limit=1e-6 if charged else 3e-11
    if max(raw)>limit or max(same)>limit or max(corrected)>3e-11 or max(oracle)>3e-12:
        raise AssertionError(('radial mixture source',name,raw,same,oracle))
    continuation(args.out/(name+'.npz'),frames)
    record=dict(case=name,frames=len(frames),exact_restart=True,images=images,charged=charged,
        source_pairij_import_error=imported_error,**dict(zip(('raw_position','raw_velocity','raw_force','raw_energy','raw_pressure'),map(float,raw))),
        **dict(zip(('same_energy','same_force','same_pressure'),map(float,same))),
        **dict(zip(('corrected_energy','corrected_force','corrected_pressure'),map(float,corrected))),
        analytic_energy_error=float(oracle[0]),analytic_force_error=float(oracle[1]))
    print(json.dumps(record),flush=True);return record


def refinement(args,name,p,three=False):
    s=system(three);drifts=[]
    for dt in (.002,.001,.0005):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            potentials=[p],dt=dt,steps=round(.04/dt),pressure=True))
        energy=lambda f:f.potential_energy+f.kinetic_energy
        drifts.append(max(abs(energy(f)-energy(frames[0])) for f in frames))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.3<r<4.7 for r in ratios):raise AssertionError(('radial mixture refinement',name,drifts,ratios))
    for bath,extra in (('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(temperature=.1,pressure=.001,tdamp=.3,pdamp=.7)))):
        frames=list(periodic_md(s.positions,s.velocities,Cell(s.cell.lengths),masses=s.masses,types=s.types,
            potentials=[p],dt=.0001,steps=10,pressure=True,**extra))
        continuation(args.out/(name+'-'+bath+'.npz'),frames)
    row=dict(case=name,dt=[.002,.001,.0005],duration=.04,max_energy_drifts=drifts,refinement_ratios=ratios,
        nvt_exact_restart=True,npt_exact_restart=True)
    print(json.dumps(row),flush=True);return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    records=[];refinements=[]
    for style in ('morse','buck','born','yukawa','soft','hybrid','born-charged'):
        three=style=='hybrid';charged=style=='born-charged'
        for mode in ('none','energy_shift'):
            p=hybrid(mode) if three else family('born' if charged else style,mode)
            s=system(three,charged)
            for name,cell in (('orthogonal',Cell(s.cell.lengths)),('triclinic',s.cell),
                ('partial',Cell(s.cell.lengths,s.cell.tilts,(True,False,True)))):
                if charged and name=='partial':continue
                records.append(compare(args,style+'-'+mode+'-'+name,replace(s,cell=cell),p,
                    None if three else 'born' if charged else style,charged))
        if not charged:refinements.append(refinement(args,style,hybrid('force_shift') if three else family(style),three))
    one=State((0,),(1.,),((.2,.3,.4),),((.01,.02,-.01),),Cell((2.,)*3))
    for mode in ('none','energy_shift'):
        p=PeriodicImages(RadialMixture(((1,1,BornMayerHuggins(2.,.4,.8,.3,.1,cutoff=2.8,cutoff_mode=mode)),)))
        records.append(compare(args,'primitive-'+mode,one,p,'born',images=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial base KSPACE',
        comparisons=records,energy_refinement=refinements,conventions='Explicit per-type Morse, Buckingham, '
        'Born-Mayer-Huggins, Yukawa and soft pairs retain individual cutoffs and shifts. Three-species hybrid '
        'assignments, signed Yukawa amplitudes, periodic/partial cells, Born plus complete Ewald electrostatics '
        'and primitive Born self images are compared to unchanged source. All ordinary family cases read '
        'source-written final PairIJ coefficients through the finished native importer; source %g coefficient '
        'formatting uses short decimal parameters here. Independent direct energy/force sums verify all five '
        'radial laws. Ewald uses kmax=16 so native cubic and source spherical reciprocal truncation '
        'differences are negligible; both retain the same specified real-space cutoff and alpha. '
        'Raw Born/Ewald differences retain source erfc and Gaussian-prefactor approximations; the '
        'independently accounted residual is recorded separately, without changing native forces. '
        'Six energy refinements and 54 exact NVE/NVT/NPT continuations are present.'),indent=2)+'\n')


if __name__=='__main__':
    main()
