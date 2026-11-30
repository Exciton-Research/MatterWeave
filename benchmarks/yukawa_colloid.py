"""Surface-screened spheres and composed DLVO versus unchanged source."""

import argparse
from dataclasses import replace
import json
from math import exp,pi
from pathlib import Path
import platform

import numpy as np

from matterweave import Colloid,Cell,IsotropicNPT,NoseHoover,PeriodicImages,State,YukawaColloid,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.native_physics import reference
from tests.test_yukawa_colloid import model,system


def write_data(path,s):
    lines=['Surface-screened spheres','',str(len(s.ids))+' atoms',str(max(s.types))+' atom types']
    lines += ['0 '+format(length,'.17g')+' '+axis+'lo '+axis+'hi' for axis,length in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines.append(' '.join(format(x,'.17g') for x in s.cell.tilts)+' xy xz yz')
    lines += ['','Atoms # sphere','']
    for i,(label,m,r,x) in enumerate(zip(s.types,s.masses,s.radii,s.positions),1):
        row=(i,label,2*r,3*m/(4*pi*r**3),*x)
        lines.append(' '.join(format(v,'.17g') if isinstance(v,float) else str(v) for v in row))
    lines += ['','Velocities','']
    for i,(v,w) in enumerate(zip(s.velocities,s.angular_velocities),1):
        lines.append(str(i)+' '+' '.join(format(a,'.17g') for a in (*v,*w)))
    path.write_text('\n'.join(lines)+'\n')


def continuation(path,frames):
    middle=(len(frames)-1)//2
    save_checkpoint(path,frames[middle])
    actual=list(restart(path,steps=len(frames)-1-middle,pressure=True))
    if len(actual)!=len(frames)-middle:raise AssertionError('surface screening restart count')
    for a,b in zip(actual,frames[middle:]):
        for field in ('positions','velocities','forces','angular_velocities','torques'):
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy or a.settings.cell!=b.settings.cell:
            raise AssertionError('surface screening restart thermodynamics')


def colloid(mode):
    return Colloid(((1,1,.3,.25,.8,.8,3.),(1,2,.4,.25,.8,1.2,3.5),(2,2,.5,.25,1.2,1.2,4.)),cutoff_mode=mode)


def commands_for(p,dlvo,images):
    native=p.pair if images else p
    if not dlvo:
        commands=['pair_style yukawa/colloid '+str(native.kappa)+' '+str(native.cutoff)]
        commands+=['pair_coeff '+' '.join(str(x) for x in row) for row in native.coefficients]
    else:
        c=colloid(native.cutoff_mode)
        commands=['pair_style hybrid/overlay colloid '+str(c.cutoff)+' yukawa/colloid '+str(native.kappa)+' '+str(native.cutoff)]
        commands+=['pair_coeff '+str(row[0])+' '+str(row[1])+' colloid '+' '.join(str(x) for x in row[2:]) for row in c.coefficients]
        commands+=['pair_coeff '+str(row[0])+' '+str(row[1])+' yukawa/colloid '+' '.join(str(x) for x in row[2:]) for row in native.coefficients]
    if native.cutoff_mode=='energy_shift':commands.append('pair_modify shift yes')
    return commands


def terms(p,dlvo):
    return (p,colloid(p.cutoff_mode)) if dlvo else (p,)


def compare(args,name,s,p,dlvo=False,images=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    path=root/'sphere.data';write_data(path,s)
    dt,steps=.0001,10
    rows,atoms=reference(root,args.lmp,s,{},commands_for(p,dlvo,images),dt,steps,
        data_file=path,atom_style='sphere',fixes=('unfix integrate','fix integrate all nve/sphere'))
    potentials=terms(p,dlvo)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,
        angular_velocities=s.angular_velocities,potentials=potentials,dt=dt,steps=steps,pressure=True))
    raw=np.zeros(5);same=np.zeros(3)
    for f,row,a in zip(frames,rows,atoms):
        raw=np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
        snapshot=replace(s,positions=a[:,1:4],velocities=a[:,4:7])
        actual=evaluate(snapshot,potentials,virial=True)
        kinetic=[sum(m*v[i]*v[j] for m,v in zip(s.masses,snapshot.velocities))
            for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
        same=np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.asarray(actual.forces)-a[:,7:10])),
            np.max(abs((np.asarray(actual.virial)+kinetic)/s.cell.volume-row[5:11]))])
        np.testing.assert_array_equal(f.angular_velocities,s.angular_velocities)
    if max(raw)>3e-12 or max(same)>3e-12:raise AssertionError(('surface source',name,raw,same))
    continuation(args.out/(name+'.npz'),frames)
    record=dict(case=name,frames=len(frames),dlvo=dlvo,images=images,exact_restart=True,
        **dict(zip(('raw_position','raw_velocity','raw_force','raw_energy','raw_pressure'),map(float,raw))),
        **dict(zip(('same_energy','same_force','same_pressure'),map(float,same))))
    print(json.dumps(record),flush=True);return record


def refinement(args,name,p,dlvo=False,polydisperse=False):
    s=system()
    if polydisperse:s=replace(s,radii=(.4,.6,.45))
    drifts=[]
    for dt in (.002,.001,.0005):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,
            angular_velocities=s.angular_velocities,potentials=terms(p,dlvo),dt=dt,steps=round(.04/dt),pressure=True))
        energy=lambda f:f.potential_energy+f.kinetic_energy
        drifts.append(max(abs(energy(f)-energy(frames[0])) for f in frames))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.5<r<4.5 for r in ratios):raise AssertionError(('surface refinement',name,drifts,ratios))
    for bath,extra in (('nvt',dict(nvt=NoseHoover(.1,.3))),
        ('npt',dict(npt=IsotropicNPT(temperature=.1,pressure=.001,tdamp=.3,pdamp=.7)))):
        frames=list(periodic_md(s.positions,s.velocities,Cell(s.cell.lengths),masses=s.masses,types=s.types,
            radii=s.radii,angular_velocities=s.angular_velocities,potentials=terms(p,dlvo),
            dt=.0001,steps=10,pressure=True,**extra))
        continuation(args.out/(name+'-'+bath+'.npz'),frames)
    row=dict(case=name,polydisperse=polydisperse,dt=[.002,.001,.0005],duration=.04,max_energy_drifts=drifts,
        refinement_ratios=ratios,nvt_exact_restart=True,npt_exact_restart=True)
    print(json.dumps(row),flush=True);return row


def analytic():
    records=[]
    for kappa in (.5,1.3,3.,1e-12,1e-100,1e-300):
        s=State((0,1),(1.,2.),((1.7,0.,0.),(0.,)*3),((0.,)*3,)*2,radii=(.4,.6))
        for mode in ('none','energy_shift','force_shift'):
            if kappa<1e-10 and mode=='none':continue
            p=YukawaColloid(((1,1,.7,3.),),kappa=kappa,cutoff_mode=mode)
            result=evaluate(s,[p])
            if kappa<1e-10:
                energy=.7*1.3 if mode=='energy_shift' else .5*.7*kappa*1.3**2
                force=.7 if mode=='energy_shift' else .7*kappa*1.3
            else:
                force=.7*exp(-kappa*.7);energy=force/kappa
                if mode!='none':energy-=.7/kappa*exp(-kappa*2.)
                if mode=='force_shift':
                    energy-=1.3*.7*exp(-kappa*2.);force-=.7*exp(-kappa*2.)
            error=max(abs(result.energy/energy-1.),abs(result.forces[0][0]/force-1.))
            if error>4e-12:raise AssertionError(('surface analytic',kappa,mode,error))
            records.append(dict(kappa=kappa,cutoff_mode=mode,relative_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    records=[];refinements=[]
    for label,kappa,dlvo in (('weak',.5,False),('medium',1.3,False),('strong',3.,False),('dlvo',1.3,True)):
        for mode in ('none','energy_shift'):
            p=model(mode,kappa)
            for name,cell in (('orthogonal',Cell((10.,11.,12.))),('triclinic',system().cell),
                ('partial',Cell((10.,11.,12.),(.4,-.3,.2),(True,False,True)))):
                records.append(compare(args,label+'-'+mode+'-'+name,replace(system(),cell=cell),p,dlvo))
        refinements.append(refinement(args,label,model(kappa=kappa),dlvo))
    refinements.append(refinement(args,'polydisperse-force-shift',model('force_shift'),False,True))
    one=State((0,),(1.,),((.2,.3,.4),),((.01,.02,-.01),),Cell((2.,)*3),radii=(.4,),angular_velocities=((.1,.2,.3),))
    for mode in ('none','energy_shift'):
        p=PeriodicImages(YukawaColloid(((1,1,.7,2.8),),kappa=1.3,cutoff_mode=mode))
        records.append(compare(args,'primitive-'+mode,one,p,images=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial COLLOID',
        comparisons=records,energy_refinement=refinements,analytic=analytic(),
        conventions='Actual mechanical sphere radii enter A/kappa*exp[-kappa*(r-ri-rj)]. Source uses '
        'type-consistent radii and nve/sphere; native also permits per-particle sizes, checked separately. '
        'Three screening lengths and composed integrated-colloid DLVO forces use explicit pair tables '
        'with none/energy-shift cutoffs, orthogonal/triclinic/partial cells and primitive self images. '
        'Torque-free native spin stays exactly constant. Stable native energy/force shifts retain their '
        'analytic limits through kappa=1e-300. Five refinements and 36 exact NVE/NVT/NPT continuations '
        'compare angular velocities as well as all translational forces and thermodynamic fields.'),indent=2)+'\n')


if __name__=='__main__':
    main()
