"""Specular boundaries: matched interacting trajectories and billiard oracles."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import ReflectingWalls,ThermalWalls,State,Cell,Morse,LennardJones,NoseHoover,AxisNPT,UniformField
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference


def source_boundary(p,group='all'):
    if type(p) is not ThermalWalls:
        return f'fix reflection {group} wall/reflect '+' '.join(f'{face} {position:.17g}' for face,position in p.walls)+' units box'
    method = 'ccl' if p.method == 'cll' else p.method
    params = f'{p.temperature:.17g} '+' '.join(f'{v:.17g}' for v in p.velocity)
    if p.method != 'diffusive':
        accom = p.accommodation if p.method == 'cll' else (p.accommodation,)
        params += ' '+' '.join(f'{v:.17g}' for v in accom)
    return f'fix reflection {group} wall/reflect/stochastic {method} {p.seed} '+\
           ' '.join(f'{face} {position:.17g} {params}' for face,position in p.walls)+' units box'


def configuration(face,mode='single',selected=False):
    axis = 'xyz'.index(face[0])
    low = face.endswith('lo')
    plane,sign = (1.,1.) if low else (7.,-1.)
    x = np.random.default_rng(419).uniform(2.,5.,(5,3))
    v = np.random.default_rng(821).normal(0.,.1,(5,3))
    for i in range(5):
        x[i,axis] = plane+sign*(i+1)*1e-6
        v[i,axis] = -sign*(.1+.02*i)
    periodic = [True]*3
    periodic[axis] = False
    p = ReflectingWalls(((face,plane),),particles=(0,2,4) if selected else None,mode=mode)
    return State(range(5),[1.]*5,x,v,Cell((8.,)*3,periodic=periodic)),p


def compare(name,state,p,lmp,out,bath='nve',steps=6,fluid=False):
    if fluid:
        model = LennardJones(cutoff=2.5)
        terms,options = [p],dict(model=model)
        commands = ['pair_style lj/cut 2.5','pair_coeff * * 1 1','pair_modify shift yes']
    else:
        model = Morse(depth=.1,alpha=1.,length=1.,cutoff=2.5,cutoff_mode='energy_shift')
        terms,options = [model,p],{}
        commands = ['pair_style morse 2.5','pair_coeff * * .1 1 1','pair_modify shift yes']
    if bath == 'nvt':
        options['nvt'] = NoseHoover(.2,.2)
    elif bath == 'npt':
        options['npt'] = AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
                             potentials=terms,dt=.0001,steps=steps,pressure=True,**options))
    group = 'all'
    if p.particles is not None:
        group = 'selected'
        commands += ['group selected id '+' '.join(str(i+1) for i in p.particles)]
    commands += [source_boundary(p,group)]
    fixes = []
    if bath == 'nvt':
        fixes = ['unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1','fix_modify integrate temp full']
    elif bath == 'npt':
        fixes = ['unfix integrate','fix integrate all npt temp .2 .2 .2 x .001 .001 1 y .001 .001 1 couple xy mtk no tchain 1 pchain 1 fixedpoint 0 0 0',
                 'fix_modify integrate temp full press tensor']
    with TemporaryDirectory() as tmp:
        thermo,atoms,boxes = reference(Path(tmp),lmp,state,{},commands,.0001,steps,fixes=fixes,record_boxes=True,independent_thermo=True)
    maximum = np.zeros(7)
    for f,row,snapshot,box in zip(frames,thermo,atoms,boxes):
        maximum = np.maximum(maximum,[np.max(abs(f.positions-snapshot[:,1:4])),np.max(abs(f.velocities-snapshot[:,4:7])),
            np.max(abs(f.forces-snapshot[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(f.settings.box-box))])
    if max(maximum) > 1e-9:
        raise AssertionError((name,maximum))
    middle = steps//2
    checkpoint = out/(name+'.npz')
    save_checkpoint(checkpoint,frames[middle])
    for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
        for key in ('positions','velocities','forces','npt_rates'):
            if getattr(a,key) is not None:
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        if a.potential_energy != b.potential_energy or a.extended_energy != b.extended_energy:
            raise AssertionError('inexact reflecting continuation')
    result = dict(case=name,mode=p.mode,particles=len(state.ids),frames=len(frames),exact_restart=True,
        **{key:float(value) for key,value in zip(('max_position','max_velocity','max_force','max_energy',
                    'max_kinetic_energy','max_pressure','max_cell'),maximum)})
    print(json.dumps(result),flush=True)
    return result


def billiard():
    p = ReflectingWalls((('xlo',0.),('xhi',1.)),mode='fold')
    frames = list(periodic_md([(.1234,2.,2.)],[(7.3,0.,0.)],Cell((8.,)*3,periodic=(False,True,True)),
                             potentials=[p],dt=.37,steps=100))
    maximum = max(abs(f.positions[0,0]-(1.-abs((.1234+7.3*.37*f.step)%2.-1.))) for f in frames)
    kinetic = max(abs(f.kinetic_energy-frames[0].kinetic_energy) for f in frames)
    if maximum > 3e-13 or kinetic != 0.:
        raise AssertionError('free billiard oracle')
    # Multiple collision phases expose the first-order collision splitting
    # error of the source primitive algorithm under a smooth body force.
    collision_times = np.linspace(.17,.27,37)+.000137
    x = [(2.+i*.01,3.,.4*t+.05*t*t) for i,t in enumerate(collision_times)]
    v = [(0.,0.,-.4)]*len(x)
    energy_errors = []
    for dt in (.004,.002,.001):
        p = ReflectingWalls((('zlo',0.),))
        terms = [p,UniformField(acceleration=(0.,0.,-.1))]
        fs = list(periodic_md(x,v,Cell((8.,)*3,periodic=(True,True,False)),potentials=terms,dt=dt,steps=round(.4/dt)))
        # Each independent particle has the same exact energy before/after
        # its single elastic impact. Observe the primitive method's error.
        last = fs[-1]
        expected = .5*.4**2+.1*np.array([row[2] for row in x])
        actual = .5*np.sum(last.velocities**2,axis=1)+.1*last.positions[:,2]
        error = float(np.sqrt(np.mean((actual-expected)**2)))
        if error > .1*dt:
            raise AssertionError('primitive splitting energy bound')
        energy_errors.append(error)
    return dict(frames=len(frames),max_position_error=float(maximum),max_kinetic_energy_error=float(kinetic),
        splitting_timesteps=[.004,.002,.001],rms_accelerated_collision_energy_error=energy_errors,
        convention='Fold mode checks exact free-particle billiards over many crossings. Single mode mirrors after drift before force evaluation, like the source primitive splitting algorithm; smooth-force collision energy is only first order in timestep. Reflection supplies no continuous force or virial.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for face in ('xlo','xhi','ylo','yhi','zlo','zhi'):
        for mode in ('single','fold'):
            state,p = configuration(face,mode)
            for bath in (('nve','nvt','npt') if face.startswith('z') else ('nve','nvt')):
                results.append(compare(face+'-'+mode+'-'+bath,state,p,args.lmp,args.out,bath=bath))
        state,p = configuration(face,selected=True)
        results.append(compare(face+'-selected',state,p,args.lmp,args.out))
    for mode in ('single','fold'):
        p = ReflectingWalls(tuple((axis+side,value) for axis in 'xyz' for side,value in (('lo',1.),('hi',7.))),mode=mode)
        state = State(range(2),(1.,1.),((1.000001,)*3,(6.999999,)*3),((-.1,-.2,-.3),(.3,.2,.1)),Cell((8.,)*3,periodic=(False,)*3))
        results.append(compare('corner-'+mode,state,p,args.lmp,args.out))
        x = [(1.2*(i+.5),1.2*(j+.5),1.000001+1.2*k) for i in range(8) for j in range(8) for k in range(4)]
        v = np.random.default_rng(419).normal(0.,.05,(len(x),3))
        v[::4,2] = -.1
        state = State(range(len(x)),[1.]*len(x),x,v,Cell((9.6,9.6,8.),periodic=(True,True,False)))
        p = ReflectingWalls((('zlo',1.),('zhi',7.)),mode=mode)
        for bath in ('nve','npt'):
            results.append(compare('fluid-256-'+mode+'-'+bath,state,p,args.lmp,args.out,bath=bath,fluid=True))
    for walls,tag in (((('xlo',2.),('xhi',3.)),'lo-hi'),((('xhi',3.),('xlo',2.)),'hi-lo')):
        state = State((0,),(1.,),((4.3,3.,3.),),((.1,0.,0.),),Cell((8.,)*3,periodic=(False,True,True)))
        results.append(compare('single-overshoot-order-'+tag,state,ReflectingWalls(walls),args.lmp,args.out,steps=1))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,billiard=billiard(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial',
        conventions='Source single-pass specular reflection occurs after drift before new forces. All faces, selections, corners, both face orders for large overshoot, NVE/NVT/selected xy NPT and four 256-particle LJ fluid runs. Fold mode comparisons have one crossing; its multiple crossings use an independent analytic billiard oracle. Reflection acts on centers and preserves tangential velocities; no continuous wall pressure is added. Partial xy MTK is off; independent thermo computes measure completed velocities.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
