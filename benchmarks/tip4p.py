"""Implicit TIP4P source controls, electric work, image cells and restart."""

import argparse
from dataclasses import replace
from itertools import combinations,product
import json
from math import cos,erfc,exp,pi,sin,sqrt
from pathlib import Path
import platform
from functools import lru_cache

import numpy as np

from matterweave import (TIP4PCharges,ElectricField,Coulomb,PPPM,LennardJonesMixture,
    TypedBonds,TypedAngles,Rattle,NoseHoover,IsotropicNPT,Langevin,Cell,SpecialBonds,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_charge_sites import system,model,image_system,image_replica,THETA,WATERS,BONDS


PAIRS=((1,1,.2,.8,4.),(2,2,0.,1.,4.),(3,3,.1,.8,4.),(4,4,.15,.9,4.))
FIELD=(.02,-.01,.03)


@lru_cache(maxsize=64)
def self_coefficients(cell,mesh,order,alpha):
    """Independent source PPPM two-harmonic self-force subtraction."""
    frequencies=[np.fft.fftfreq(n)*n for n in mesh]
    waves=np.meshgrid(*(2*pi*k/l for k,l in zip(frequencies,cell.lengths)),indexing='ij')
    squared=sum(k*k for k in waves);inverse=np.zeros(mesh)
    np.divide(1.,squared,out=inverse,where=squared!=0)
    green=4*pi/cell.volume*inverse*np.exp(-squared/(4*alpha**2));parts=[]
    for a,(k,n) in enumerate(zip(frequencies,mesh)):
        z=k/n;shape=[1,1,1];shape[a]=n
        aliases=sum(np.sinc(z+j)**(2*order) for j in range(-30,31))
        green*=((np.sinc(z)**(2*order))/aliases**2).reshape(shape)
        w=[np.asarray([np.sinc(z+j+shift)**order for j in range(-2,3)]) for shift in (0,1,2)]
        parts.append(tuple(np.sum(w[0]*v,axis=0).reshape(shape) for v in w))
    result=[]
    for a,(n,length) in enumerate(zip(mesh,cell.lengths)):
        for harmonic in (1,2):
            factor=parts[a][harmonic].copy()
            for b in range(3):
                if b!=a:factor=factor*parts[b][0]
            result.append(pi*n/length*harmonic*float(np.sum(green*factor)))
    return tuple(result)


def self_force(s,m):
    sites=m.site_positions(s);coeff=self_coefficients(s.cell,m.electrostatics.mesh,m.electrostatics.order,m.electrostatics.alpha)
    forces=np.zeros((len(s.ids),3))
    for i,(x,q) in enumerate(zip(sites,s.charges)):
        for a,(n,length) in enumerate(zip(m.electrostatics.mesh,s.cell.lengths)):
            z=2*pi*x[a]*n/length
            forces[i,a]=2*q*q*(coeff[2*a]*sin(z)+coeff[2*a+1]*sin(2*z))
    raw=forces.copy()
    for o,a,b in WATERS:
        forces[o]-=m.alpha*raw[o];forces[a]+=m.alpha/2*raw[o];forces[b]+=m.alpha/2*raw[o]
    return forces


def constraints():
    return Rattle(tuple((o,h,1.) for o,a,b in WATERS for h in (a,b))+
        tuple((a,b,2*sin(THETA/2)) for o,a,b in WATERS))


def erfc_difference(s,m):
    """Source minus library erfc real-space errors, projected onto nuclei."""
    sites=replace(s,positions=m.site_positions(s));energy=0.;forces=np.zeros((len(s.ids),3))
    for i,j in combinations(range(len(s.ids)),2):
        delta=np.asarray(sites.displacement(i,j));r=float(np.linalg.norm(delta))
        if r>=m.electrostatics.cutoff:continue
        x=m.electrostatics.alpha*r;t=1./(1.+.3275911*x)
        approximate=t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-x*x)
        difference=approximate-erfc(x);q=s.charges[i]*s.charges[j]
        energy+=q*difference/r
        radial=q*(difference+(1.12837917-2./sqrt(pi))*x*exp(-x*x))/r**2
        addition=radial*delta/r;forces[i]+=addition;forces[j]-=addition
    raw=forces.copy()
    for oxygen,first,second in WATERS:
        forces[oxygen]-=m.alpha*raw[oxygen]
        forces[first]+=m.alpha/2*raw[oxygen];forces[second]+=m.alpha/2*raw[oxygen]
    return energy,forces


def compare(args,*,long=False,lj=False,field=False,rigid=False,tilt=False,bath='nve',differentiation='analytic'):
    name='-'.join(('mesh-'+differentiation if long else 'cut','lj' if lj else 'charge',
        'field' if field else 'free','rigid' if rigid else 'flexible','tilt' if tilt else 'cube',bath))
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system()
    if tilt:s=replace(s,cell=Cell((12.,)*3,(1.,-.5,.8)))
    special=SpecialBonds(BONDS,lj=(0.,)*3,coul=(0.,)*3)
    kernel=PPPM(cutoff=4.5,alpha=.4,mesh=(16,18,20),order=5,differentiation=differentiation,
        special_bonds=special) if long else Coulomb(cutoff=4.5,special_bonds=special)
    charge=model(kernel);models=[charge]
    style=('lj/cut/tip4p/long' if long else 'lj/cut/tip4p/cut') if lj else 'tip4p/cut'
    commands=[f'pair_style {style} 1 2 1 1 .15 '+('4 4.5' if lj else '4.5')]
    if lj:
        commands+=['pair_coeff '+str(a)+' '+str(b)+' '+str(e)+' '+str(z) for a,b,e,z,rc in PAIRS]
        commands+=['pair_modify mix arithmetic shift yes']
        models.append(LennardJonesMixture(PAIRS,mix='arithmetic',special_bonds=special))
    else:commands+=['pair_coeff * *']
    if long:
        commands+=['pair_modify table 0','kspace_style pppm/tip4p 1e-8',
            'kspace_modify gewald .4 mesh 16 18 20 order 5 diff '+('ad' if differentiation=='analytic' else 'ik')]
    commands+=['bond_style harmonic',f'bond_coeff 1 {0 if rigid else 50} 1',
        'angle_style harmonic',f'angle_coeff 1 {0 if rigid else 20} 105']
    if not rigid:
        models.extend((TypedBonds(tuple((*r,1) for r in BONDS),((1,100.,1.),)),
            TypedAngles(tuple((a,o,b,1) for o,a,b in WATERS),((1,40.,THETA),))))
    fixes=[];options={}
    if field:
        models.append(model(ElectricField(FIELD)))
        fixes+=['fix field all efield/tip4p '+' '.join(map(str,FIELD)),'fix_modify field energy yes']
    if rigid:
        options['constraints']=constraints()
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes+=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes+=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    # Source RATTLE must follow both field and integration fixes.
    if rigid:fixes+=['fix constraints all rattle 1e-12 200 0 b 1 a 1']
    topology=dict(bonds=tuple((*r,1) for r in BONDS),angles=tuple((a,o,b,1) for o,a,b in WATERS))
    dt,steps=.0002,12
    rows,atoms,cells=reference(root,args.lmp,s,topology,commands,dt,steps,fixes=fixes,
        special='special_bonds lj/coul 0 0 0',record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=models,dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7);corrected_force=0.;corrected_energy=0.;mesh_corrected=0.
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        source=replace(s,positions=a[:,1:4],cell=cell)
        delta,force=erfc_difference(source,charge) if long else (0.,np.zeros_like(f.forces))
        instantaneous=evaluate(source,models)
        if not rigid:corrected_force=max(corrected_force,float(np.max(abs(np.asarray(instantaneous.forces)-(a[:,7:10]-force)))))
        adjustment=self_force(source,charge) if long and differentiation=='analytic' else np.zeros_like(f.forces)
        if not rigid:mesh_corrected=max(mesh_corrected,float(np.max(abs(np.asarray(instantaneous.forces)-(a[:,7:10]-force+adjustment)))))
        corrected_energy=max(corrected_energy,abs(instantaneous.energy-(t[1]-delta)))
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            0. if rigid else np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    limit=1e-7 if rigid else (2e-5 if long else 2e-10)
    if max(errors[:2])>limit or (not rigid and max(errors)>limit) or mesh_corrected>2e-10 or corrected_energy>2e-10:
        raise AssertionError((name,errors,corrected_force,corrected_energy,mesh_corrected))
    if rigid and (errors[0]>2e-10 or errors[3]>2e-7 or errors[4]>3e-9 or errors[5]>3e-8 or errors[6]>1e-14):
        raise AssertionError(('rigid TIP4P trajectory/impulse control',name,errors))
    continuation(root/'restart.npz',frames)
    result=dict(case=name,long_range=long,rigid=rigid,bath=bath,frames=len(frames),exact_restart=True,
        max_same_state_erfc_corrected_force=corrected_force if not rigid else None,
        max_same_state_erfc_and_mesh_corrected_force=mesh_corrected if not rigid else None,
        max_same_state_erfc_corrected_energy=corrected_energy,
        max_errors=dict(zip(('position','velocity','force' if not rigid else 'force_not_compared','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def images(args):
    s,m=image_system();large,p=image_replica();root=args.out/'primitive-images';root.mkdir(parents=True,exist_ok=True)
    waters=p.waters;topology=dict(bonds=tuple((o,h,1) for o,a,b in waters for h in (a,b)),
        angles=tuple((a,o,b,1) for o,a,b in waters))
    commands=['pair_style tip4p/cut 1 2 1 1 .12 3.6','pair_coeff * *','bond_style harmonic','bond_coeff 1 0 .8',
        'angle_style harmonic','angle_coeff 1 0 90']
    rows,atoms,cells=reference(root,args.lmp,large,topology,commands,.0002,0,
        special='special_bonds lj/coul 0 0 0',record_cells=True)
    actual=evaluate(s,(m,),virial=True);count=len(large.ids)//3
    energy=abs(actual.energy-rows[0,1]/count);force=float(np.max(abs(np.asarray(actual.forces)-atoms[0][:3,7:10])))
    pressure=max(abs(v/s.cell.volume-w) for v,w in zip(actual.virial,rows[0,5:11]))
    if max(energy,force,pressure)>1e-12:raise AssertionError(('TIP4P image source',energy,force,pressure))
    result=dict(case='primitive-images',source_particles=len(large.ids),native_particles=3,
        max_energy=energy,max_force=force,max_pressure=pressure,frames=1)
    print(json.dumps(result),flush=True);return result


def independent():
    s=system();m=model(ElectricField(FIELD,virial_mode='position'));alpha=.15/cos(THETA/2)
    sites=np.asarray(s.positions).copy();forces=np.asarray(s.charges)[:,None]*FIELD
    for o,a,b in WATERS:
        sites[o]=(1-alpha)*np.asarray(s.positions[o])+alpha/2*(np.asarray(s.positions[a])+s.positions[b])
        forces[o]=(1-alpha)*s.charges[o]*np.asarray(FIELD)
        forces[a]+=alpha/2*s.charges[o]*np.asarray(FIELD);forces[b]+=alpha/2*s.charges[o]*np.asarray(FIELD)
    energy=-float(np.sum(np.asarray(s.charges)[:,None]*sites*FIELD));actual=evaluate(s,(m,),virial=True)
    expected_torque=np.cross(np.sum(np.asarray(s.charges)[:,None]*sites,axis=0),FIELD)
    torque=np.sum(np.cross(s.positions,actual.forces),axis=0)
    errors=dict(energy=abs(actual.energy-energy),force=float(np.max(abs(np.asarray(actual.forces)-forces))),
        torque=float(np.max(abs(torque-expected_torque))))
    if max(errors.values())>2e-15:raise AssertionError(('TIP4P electric work',errors))
    return errors


def native_runs(args):
    records=[];refinement=[];s=system()
    for rigid in (False,True):
        for long in (False,True):
            special=SpecialBonds(BONDS,lj=(0.,)*3,coul=(0.,)*3)
            kernel=PPPM(cutoff=4.5,alpha=.4,mesh=(8,10,12),order=5,special_bonds=special) if long else Coulomb(cutoff=4.5,special_bonds=special)
            potentials=(model(kernel),model(ElectricField(FIELD)))
            extra=dict(constraints=constraints()) if rigid else {}
            for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*8)),
                    ('body',dict(semiaxes=((.2,.3,.4),)*8,angular_momenta=((.01,.02,.03),)*8))):
                baths=[('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,81)))]
                if not rigid:baths.append(('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))))
                for bath,control in baths:
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                        potentials=potentials,dt=.0002,steps=8,pressure=True,**geometry,**control,**extra))
                    name=f'ensemble-{rigid}-{long}-{kind}-{bath}'
                    continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
            drifts=[]
            for dt in (.004,.002,.001):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    potentials=potentials,dt=dt,steps=round(.08/dt),**extra))
                energies=[f.potential_energy+f.kinetic_energy for f in frames]
                drifts.append(max(abs(e-energies[0]) for e in energies))
            ratios=[a/b for a,b in zip(drifts,drifts[1:])]
            if not all(3.4<r<4.6 for r in ratios):raise AssertionError(('TIP4P energy refinement',rigid,long,drifts,ratios))
            refinement.append(dict(rigid=rigid,long_range=long,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);parser.add_argument('--quick',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    cases=[dict(lj=False),dict(lj=True),dict(lj=True,field=True),dict(lj=True,long=True),
        dict(lj=True,long=True,differentiation='ik'),dict(lj=True,long=True,tilt=True,differentiation='ik'),
        dict(lj=True,long=True,field=True),dict(lj=True,field=True,rigid=True),dict(lj=True,long=True,field=True,rigid=True)]
    for case in cases:
        for bath in (('nve',) if args.quick else (('nve','nvt') if case.get('tilt') or case.get('rigid') else ('nve','nvt','npt'))):
            rows.append(compare(args,**case,bath=bath))
    image=images(args);ensembles,refinement=([],[]) if args.quick else native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows+[image],analytic_field=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=len(rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows)+1,exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
