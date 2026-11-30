"""MDR source comparisons, independent contact integrals and complete restarts."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import pi,sqrt,sin,cos
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,State,MDRContact,NoseHoover,AxisNPT,Langevin,evaluate,velocity_verlet
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.mdr import _nonadhesive,PROPERTIES
from benchmarks.sphere_contacts import reference


def pair():
    return State((0,1),(1.,2.),((2.,2.,2.),(3.001,2.,2.)),((.5,.15,.03),(-.25,-.1,0.)),
        Cell((8.,)*3),radii=(.4,.6),angular_velocities=((.1,.2,.3),(-.2,.1,-.3)))


def material(**kwargs):
    return MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,tangential_stiffness=50.,
        tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),**kwargs)


def continuation(path,frames,mid=None):
    mid=(len(frames)-1)//2 if mid is None else mid
    save_checkpoint(path,frames[mid])
    actual=list(restart(path,steps=len(frames)-1-mid,pressure=True))
    if len(actual)!=len(frames)-mid:raise AssertionError('MDR restart frame count')
    for a,b in zip(actual,frames[mid:]):
        for name in ('positions','velocities','forces','radii','angular_velocities','torques','quaternions','angular_momenta','charges','charge_velocities'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if (a.contact_history!=b.contact_history or a.pressure_tensor!=b.pressure_tensor or
            a.potential_energy!=b.potential_energy or a.settings.cell!=b.settings.cell or
            a.extended_energy!=b.extended_energy or a.charge_kinetic_energy!=b.charge_kinetic_energy):raise AssertionError('MDR restart memory')


def compare(args,name,state,model,steps=200,dt=.0002,source_model=None,strict=True,checkpoint=True,source_geometry="separate primitive facets"):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    thermo,atoms=reference(root,args.lmp,state,model if source_model is None else source_model,dt,steps)
    frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,radii=state.radii,
        angular_velocities=state.angular_velocities,potentials=(model,),dt=dt,steps=steps,pressure=True))
    keys=('position','velocity','force','angular_velocity','torque','radius','pressure','particle_properties')
    error=np.zeros(len(keys))
    for frame,t,a in zip(frames,thermo,atoms):
        values=[np.max(abs(getattr(frame,field)-a[:,start:start+3])) for field,start in
            (('positions',1),('velocities',4),('forces',7),('angular_velocities',10),('torques',13))]
        properties=np.array([[dict(zip(PROPERTIES,row[3:21]))[key] for key in PROPERTIES]
            for row in frame.contact_history if row[1]==row[2]])
        error=np.maximum(error,values+[np.max(abs(frame.radii-a[:,16])),
            np.max(abs(np.asarray(frame.pressure_tensor)-t[4:10])),np.max(abs(properties-a[:,17:]))])
    if not np.isfinite(error).all():raise AssertionError((name,'nonfinite source comparison'))
    if strict and max(error)>1e-8:raise AssertionError((name,dict(zip(keys,error))))
    if checkpoint:continuation(args.out/(name+'.npz'),frames)
    row=dict(case=name,frames=len(frames),max_errors=dict(zip(keys,map(float,error))),exact_restart=True,
        radius_growth=float(max(np.max(f.radii-np.array(state.radii)) for f in frames)),
        peak_pair_contacts=max(sum(r[1]!=r[2] for r in f.contact_history) for f in frames))
    if not checkpoint:row.pop('exact_restart')
    if not strict:row['source_comparison']='observed arithmetic audit'
    if source_model is not None:row['source_geometry']=source_geometry
    print(json.dumps(row),flush=True)
    return row


def cyclic(args,name,model,*,wall=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    period,dt,steps=.2,.00025,800
    if wall:
        s=State((0,),(1.,),((2.,2.,.501),),((0.,)*3,),Cell((8.,)*3,periodic=(True,True,False)),radii=(.5,))
        driven,axis='1','z'
    else:
        s=replace(pair(),velocities=((0.,)*3,)*2,angular_velocities=((0.,)*3,)*2)
        driven,axis='2','x'
    displacement='-0.06*(1-cos(2*PI*time/0.2))'
    velocity='-0.06*(2*PI/0.2)*sin(2*PI*time/0.2)'
    coordinates=['NULL']*3;rates=['NULL']*3
    coordinates['xyz'.index(axis)]='v_disp';rates['xyz'.index(axis)]='v_speed'
    fixes=('unfix integrate','group driven id '+driven,
        'variable disp equal "'+displacement+'"','variable speed equal "'+velocity+'"',
        'fix drive driven move variable '+' '.join(coordinates+rates))
    thermo,atoms=reference(root,args.lmp,s,model,dt,steps,extra_fixes=fixes)
    state=s;error=np.zeros(3);minimum=0.;maximum=0.;trace=[]
    for step,a in enumerate(atoms):
        state=replace(state,positions=a[:,1:4],velocities=a[:,4:7],step=step)
        result=evaluate(state,(model,),virial=True,contact_dt=dt if step else 0.)
        state=replace(state,radii=result.updated_radii,contact_history=result.contact_history)
        properties=np.array([list(model.particle_properties(state)[pid].values()) for pid in state.ids])
        error=np.maximum(error,[np.max(abs(np.array(result.forces)-a[:,7:10])),
            np.max(abs(np.array(state.radii)-a[:,16])),np.max(abs(properties-a[:,17:]))])
        component='xyz'.index(axis);fn=result.forces[-1][component]
        minimum=min(minimum,fn);maximum=max(maximum,fn)
        if step%10==0:trace.append(dict(step=step,force=fn,radii=state.radii))
    if max(error)>2e-8:raise AssertionError((name,error))
    (root/'native-cycle.json').write_text(json.dumps(trace,indent=2)+'\n')
    row=dict(case=name,frames=len(atoms),max_errors=dict(zip(('force','radius','particle_properties'),map(float,error))),
        minimum_force=minimum,maximum_force=maximum,final_pair_contacts=sum(r[1]!=r[2] for r in state.contact_history))
    print(json.dumps(row),flush=True)
    return row


def analytic():
    # Independently integrate the one-dimensional elastic foundation. This
    # uses its distributed spring law rather than the integrated force formula.
    results=[]
    for A,B,E,fraction in ((2.,1.,1000.,.03),(1.2,.7,43.,.2),(.6,.4,21.,.49)):
        displacement=A*fraction
        radius=B*sqrt(fraction*(1-fraction))
        n=16384
        samples=[]
        for index in range(n+1):
            x=radius*index/n
            height=A*x*x/(B*(B*.5+sqrt(B*B*.25-x*x)))
            samples.append(displacement-height)
        integrated=2*E*(radius/(3*n))*(samples[0]+samples[-1]+4*sum(samples[1:-1:2])+2*sum(samples[2:-1:2]))
        exact=_nonadhesive(displacement,A,B,E)
        error=abs(integrated-exact)
        if error>2e-8:raise AssertionError(('independent elastic foundation',error))
        results.append(dict(A=A,B=B,modulus=E,displacement=displacement,foundation_force=integrated,
            native_force=exact,absolute_error=error))
    return results


def elastic_refinement():
    # Equal spheres have delta/2 on each side. Integrating the elliptical
    # foundation gives this independent primitive of the force. MDR itself
    # intentionally reports no conservative energy for its plastic model.
    from math import acos,fsum
    m=MDRContact(young=1000.,yield_stress=1e8)
    radius=.5
    s=State((0,1),(1.,)*2,((2.,2.,2.),(2.99,2.,2.)),((.3,0.,0.),(-.3,0.,0.)),radii=(radius,)*2)
    def work(delta):
        if delta <= 0.:return 0.
        phi=acos(1.-delta/(4.*radius))
        return 8.*m.modulus*radius**3*fsum((sin(phi),-phi*cos(phi),-sin(phi)**3/3.))
    initial=s.kinetic_energy+work(.01)
    rows=[]
    for dt in (.001,.0005,.00025):
        drift=0.
        for state,result in velocity_verlet(s,(m,),dt,round(.12/dt)):
            delta=2.*radius-hypot_distance(state.positions)
            drift=max(drift,abs(state.kinetic_energy+work(delta)-initial))
        rows.append(dict(dt=dt,max_independent_energy_error=drift))
    ratios=[a['max_independent_energy_error']/b['max_independent_energy_error'] for a,b in zip(rows,rows[1:])]
    if not all(3.8 < value < 4.2 for value in ratios):raise AssertionError(('elastic MDR refinement',ratios))
    return dict(runs=rows,ratios=ratios)


def hypot_distance(positions):
    return sqrt(sum((a-b)**2 for a,b in zip(*positions)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for damping,gamma,law in product((1,2),(0.,.01),('linear_history','mindlin')):
        m=material(damping_type=damping,surface_energy=gamma,tangential=law)
        results.append(compare(args,f'pair-d{damping}-g{gamma}-{law}',pair(),m,steps=300))
    results.append(compare(args,'elastic-pair',pair(),replace(material(),yield_stress=1e8),steps=300))
    wall=(('z',0.,'lower',None,(0.,)*3),)
    secondary=State((0,1),(1.,)*2,((2.,2.,.51),(3.001,2.,.51)),((0.,0.,-.8),)*2,
        Cell((8.,)*3,periodic=(True,True,False)),radii=(.5,)*2)
    for trigger in (.5,1.):
        m=MDRContact(young=1000.,yield_stress=2.,bulk_trigger=trigger,walls=wall)
        results.append(compare(args,'secondary-bulk-'+str(trigger),secondary,m,steps=400))
    six=tuple((axis,position,side,None,(0.,)*3) for axis in 'xyz' for position,side in ((3.53,'lower'),(4.47,'upper')))
    confined=State((0,),(1.,),((4.,4.,4.),),((.1,.12,.07),),Cell((8.,)*3,periodic=(False,)*3),
        radii=(.5,),angular_velocities=((.1,.2,.3),))
    results.append(compare(args,'six-wall-confinement',confined,material(bulk_trigger=.99,walls=six),steps=200))
    screened=State((0,1,2),(1.,)*3,((2.,2.,2.),(2.45,2.02,2.),(2.9,2.,2.)),
        ((.1,0.,0.),(0.,)*3,(-.1,0.,0.)),Cell((8.,)*3),radii=(.5,)*3)
    for plastic in (False,True):
        m=MDRContact(young=1000.,yield_stress=20. if plastic else 1e8)
        results.append(compare(args,'screened-'+str(plastic),screened,m,steps=100))
    winding=replace(screened,positions=((.2,2.,2.),(1.2,2.,2.),(2.2,2.,2.)),
        velocities=((0.,)*3,)*3,cell=Cell((3.,8.,8.)),radii=(.6,)*3)
    results.append(compare(args,'periodic-winding',winding,MDRContact(young=1000.,yield_stress=1e8),steps=100))
    coherent=replace(screened,positions=((.1,2.,2.),(7.65,2.02,2.),(7.2,2.,2.)))
    results.append(compare(args,'periodic-screened',coherent,MDRContact(young=1000.,yield_stress=1e8),steps=100))
    cycles=[]
    for plastic,gamma in product((False,True),(0.,.01)):
        m=MDRContact(young=1000.,yield_stress=3. if plastic else 1e8,surface_energy=gamma)
        cycles.append(cyclic(args,f'cycle-plastic{plastic}-g{gamma}',m))
    cycles.append(cyclic(args,'cycle-wall-adhesion',MDRContact(young=1000.,yield_stress=3.,surface_energy=.01,walls=wall),wall=True))
    restarts=0
    for damping,law,control in product((1,2),('linear_history','mindlin'),range(4)):
        controls=({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,77,omega=True)),
            dict(npt=AxisNPT(.1,.001,.3,1.)))[control]
        s=pair();m=material(damping_type=damping,tangential=law,surface_energy=.01)
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
            angular_velocities=s.angular_velocities,potentials=(m,),dt=.0001,steps=100,pressure=True,**controls))
        for mid in (14,65):
            continuation(args.out/f'restart-{damping}-{law}-{control}-{mid}.npz',frames,mid);restarts+=1
    summary=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_trajectories=results,source_cycles=cycles,analytic_foundation=analytic(),elastic_refinement=elastic_refinement(),
        exact_continuations=restarts+len(results))
    (args.out/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(complete=True,exact_continuations=summary['exact_continuations'])),flush=True)


if __name__=='__main__':main()
