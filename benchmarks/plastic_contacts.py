"""EPA source trajectories, cyclic loading, independent plastic work and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (Cell,State,evaluate,velocity_verlet,GranularContact,UniformField,
    LinearPlasticContact,NonlinearPlasticContact,LinearPlasticPlane,NonlinearPlasticPlane,NoseHoover,AxisNPT,Langevin)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.sphere_contacts import reference,modular_law


def continuation(path,frames):
    mid=(len(frames)-1)//2;save_checkpoint(path,frames[mid])
    actual=list(restart(path,steps=len(frames)-1-mid,pressure=True))
    if len(actual)!=len(frames)-mid:raise AssertionError('plastic continuation frame count')
    for a,b in zip(actual,frames[mid:]):
        for name in ('positions','velocities','forces','angular_velocities','torques'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if (a.contact_history!=b.contact_history or a.pressure_tensor!=b.pressure_tensor or
            a.potential_energy!=b.potential_energy or a.extended_energy!=b.extended_energy or a.settings.cell!=b.settings.cell):
            raise AssertionError('plastic continuation state')


def errors(frames,thermo,atoms):
    maximum=np.zeros(7)
    for f,t,a in zip(frames,thermo,atoms):
        maximum=np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),np.max(abs(f.angular_velocities-a[:,10:13])),
            np.max(abs(f.torques-a[:,13:16])),abs(f.kinetic_energy-t[1]-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[4:10]))])
    if max(maximum)>2e-8:raise AssertionError(('EPA source trajectory',maximum))
    return dict(zip(('position','velocity','force','angular_velocity','torque','kinetic_energy','pressure'),map(float,maximum)))


def compare(args,name,state,p,*,steps=80,dt=.0001,wall=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    terms=[p];fixes=()
    source_pair=p
    if wall:
        axis='xyz'.index(p.axis);sgn=1 if p.side=='lower' else -1
        acceleration=tuple(-sgn if a==axis else 0. for a in range(3))
        terms.append(UniformField(acceleration=acceleration))
        limits=str(p.position)+' NULL' if sgn==1 else 'NULL '+str(p.position)
        fixes=('fix load all gravity 1 vector '+' '.join(map(str,acceleration)),
            'fix plane all wall/gran granular '+modular_law(p)+' '+p.axis+'plane '+limits)
        source_pair=GranularContact()
    thermo,atoms=reference(root,args.lmp,state,source_pair,dt,steps,extra_fixes=fixes)
    frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,radii=state.radii,
        angular_velocities=state.angular_velocities,potentials=terms,dt=dt,steps=steps,pressure=True))
    maximum=errors(frames,thermo,atoms)
    continuation(args.out/(name+'.npz'),frames)
    row=dict(case=name,frames=len(frames),particles=len(state.ids),max_errors=maximum,exact_restart=True,
        peak_contacts=max(len(f.contact_history) for f in frames))
    print(json.dumps(row),flush=True);return row


def cyclic(args,name,p):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=State((0,1),(1.,2.),((2.,2.,2.),(3.,2.,2.)),((0.,)*3,)*2,Cell((8.,)*3),radii=(.4,.6))
    dt,steps=.00025,800
    fixes=('unfix integrate','group driven id 2',
        'variable dx equal "-0.06*(1-cos(2*PI*time/0.2))"',
        'variable vx equal "-0.06*(2*PI/0.2)*sin(2*PI*time/0.2)"',
        'fix move driven move variable v_dx NULL NULL v_vx NULL NULL')
    thermo,atoms=reference(root,args.lmp,s,p,dt,steps,extra_fixes=fixes)
    maximum=0.;history=();forces=[];overlaps=[]
    for index,a in enumerate(atoms):
        snapshot=replace(s,positions=a[:,1:4],velocities=a[:,4:7],contact_history=history)
        result=evaluate(snapshot,[p],virial=True,contact_dt=dt if index else 0.)
        history=result.contact_history
        maximum=max(maximum,float(np.max(abs(np.asarray(result.forces)-a[:,7:10]))))
        forces.append(a[1,7]);overlaps.append(1.-(a[1,1]-a[0,1]))
    if maximum>1e-9:raise AssertionError(('EPA cyclic source force',name,maximum))
    peak=max(overlaps);m=getattr(p,'loading_exponent',1.)
    if hasattr(p,'plastic_fraction'):
        fraction=p.plastic_fraction
        k1=p.normal_stiffness*.24**(2-m)
        recover=(1-(m+1)*fraction+m*fraction**(1+1/m))/(1-fraction)
    else:
        k1=p.normal_stiffness;recover=k1/p.unloading_stiffness
    exact=k1*peak**(m+1)/(m+1)*(1-recover)
    measured=sum(.5*(a+b)*(y-x) for a,b,x,y in zip(forces,forces[1:],overlaps,overlaps[1:]))
    if abs(measured-exact)>1e-5:raise AssertionError(('EPA independent plastic work',name,measured,exact))
    row=dict(case=name,frames=len(atoms),max_source_force_difference=maximum,peak_overlap=peak,
        exact_plastic_work=exact,source_integrated_work=measured,work_error=abs(measured-exact),contact_reset=not history)
    if history:raise AssertionError('EPA cycle did not reset at separation')
    print(json.dumps(row),flush=True);return row


def restitution():
    s=State((0,1),(1.,2.),((2.,2.,2.),(3.,2.,2.)),((.4,0.,0.),(-.2,0.,0.)),radii=(.4,.6))
    result=[]
    for name,p in (('linear',LinearPlasticContact(normal_stiffness=100.,unloading_stiffness=200.,plastic_range=0.,
            adhesive_stiffness=0.,tangential_stiffness=0.)),
            ('nonlinear',NonlinearPlasticContact(young_modulus=1000.,plastic_fraction=.4,
                adhesive_stiffness=0.,tangential_stiffness=0.))):
        if name=='linear':exact=sqrt(.5)
        else:
            m=p.loading_exponent;q=p.plastic_fraction
            exact=sqrt((1-(m+1)*q+m*q**(1+1/m))/(1-q))
        series=[]
        for dt in (.0004,.0002,.0001):
            end=list(velocity_verlet(s,[p],dt,round(.8/dt)))[-1][0]
            actual=(end.velocities[1][0]-end.velocities[0][0])/.6
            series.append(dict(dt=dt,restitution=actual,error=abs(actual-exact)))
        if series[-1]['error']>3e-4 or series[-1]['error']>series[0]['error']/2:
            raise AssertionError(('EPA independent restitution',name,exact,series))
        result.append(dict(model=name,exact_restitution=exact,refinement=series))
    return result


def ensembles(args,state):
    rows=[]
    for name,p in (('linear',LinearPlasticContact(normal_stiffness=1000.,unloading_stiffness=5000.)),
            ('nonlinear',NonlinearPlasticContact(young_modulus=1000.))):
        p=replace(p,friction=.3,tangential_damping=.1,rolling=(10.,.1,.2),twisting='marshall')
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('y','z'),couple='yz'))),
                ('langevin',dict(thermostat=Langevin(.1,.3,81,omega=True)))):
            frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,radii=state.radii,
                angular_velocities=state.angular_velocities,potentials=[p],dt=.0001,steps=20,pressure=True,**options))
            continuation(args.out/(name+'-'+bath+'.npz'),frames)
            rows.append(dict(model=name,bath=bath,frames=len(frames),exact_restart=True))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    pair=State((0,1),(1.,2.),((2.,2.,2.),(2.999,2.01,2.005)),((.4,.1,.05),(-.2,-.1,-.05)),
        Cell((8.,)*3),radii=(.4,.6),angular_velocities=((.1,.2,.3),(-.2,.1,-.3)))
    rows=[]
    for name,cls in (('linear',LinearPlasticContact),('nonlinear',NonlinearPlasticContact)):
        for tangential,damping in product(('linear_history','mindlin'),('none','velocity','mass_velocity','viscoelastic')):
            options=dict(tangential=tangential,damping=damping,normal_damping=4.,tangential_stiffness=300.,
                tangential_damping=.5,friction=.4,rolling=(20.,.2,.04),twisting='marshall',cohesion_force=.02)
            if name=='linear':p=cls(normal_stiffness=1000.,unloading_stiffness=5000.,**options)
            else:p=cls(young_modulus=1000.,**options)
            rows.append(compare(args,name+'-'+tangential+'-'+damping,pair,p))
        p=cls(**(dict(normal_stiffness=100.,unloading_stiffness=200.,plastic_range=0.) if name=='linear'
            else dict(young_modulus=1000.)),adhesive_stiffness=30.,tangential_stiffness=0.)
        impact=replace(pair,positions=((2.,2.,2.),(3.,2.,2.)),velocities=((.4,0.,0.),(-.2,0.,0.)),angular_velocities=((0.,)*3,)*2)
        rows.append(compare(args,name+'-adhesive-impact',impact,p,steps=1000,dt=.0005))
    for face,kind in product(('xlo','xhi','ylo','yhi','zlo','zhi'),('linear','nonlinear')):
        axis='xyz'.index(face[0]);sign=1 if face.endswith('lo') else -1;position=1. if sign==1 else 7.
        periodic=[True]*3;periodic[axis]=False
        x=[3.]*3;x[axis]=position+sign*.499
        v=tuple(-sign*.1 if a==axis else .1 for a in range(3))
        s=State((0,),(1.,),(x,),(v,),Cell((8.,)*3,periodic=periodic),radii=(.5,),angular_velocities=((.1,.2,.3),))
        options=dict(axis=face[0],side='lower' if sign==1 else 'upper',position=position,normal_damping=2.,
            tangential_stiffness=300.,tangential_damping=.3,friction=.4,rolling=(10.,.1,.03),twisting='marshall')
        p=(LinearPlasticPlane(normal_stiffness=1000.,unloading_stiffness=5000.,**options) if kind=='linear'
            else NonlinearPlasticPlane(young_modulus=1000.,**options))
        rows.append(compare(args,kind+'-plane-'+face,s,p,wall=True))
    cycles=[cyclic(args,'linear-cycle',LinearPlasticContact(normal_stiffness=100.,unloading_stiffness=200.,
        plastic_range=0.,adhesive_stiffness=0.,tangential_stiffness=0.)),
        cyclic(args,'nonlinear-cycle',NonlinearPlasticContact(young_modulus=1000.,plastic_fraction=.4,
            adhesive_stiffness=0.,tangential_stiffness=0.))]
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=rows,cyclic_loading=cycles,
        restitution=restitution(),ensembles=ensembles(args,pair),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial GRANULAR',
        conventions='Source EPA/linear and EPA/nonlinear normal forces, maximum-overlap memory and source '
        'nonlinear contact radius sqrt(2*delta_p*Reff). Source force/work comparisons cover compression '
        'with friction and complete adhesive normal impacts without friction. Native uses a nonnegative '
        'magnitude of critical friction loading where source EPA can return a negative limit on tensile '
        'unloading; such tangential source behavior is not copied. Contact energy is a native frozen-memory '
        'branch integral, not a conserved state function during plastic loading. Source reports zero '
        'pair energy. Cyclic work and frictionless restitution are independently analytic; maximum '
        'overlap updates only during force advancement and resets at separation.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
