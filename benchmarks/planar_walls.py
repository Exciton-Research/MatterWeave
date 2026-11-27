"""Six analytic planar walls: matched source force/work and confinement runs."""

import argparse
from dataclasses import replace
import json
from math import pi
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import PlanarWall,State,Cell,evaluate,NoseHoover,AxisNPT,LennardJones,UniformField,TriclinicNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference


METHODS = ('lj93','lj126','lj1043','harmonic','morse','colloid')


def configuration(face,method,**options):
    axis = 'xyz'.index(face[0])
    normal = 1. if face.endswith('lo') else -1.
    position = .25 if normal > 0 else 7.75
    x = np.random.default_rng(419).uniform(2.,5.,(5,3))
    for row,distance in zip(x,(.8,1.1,1.7,2.499,2.6)):
        row[axis] = position+normal*distance
    periodic = [True]*3
    periodic[axis] = options.get('allow_periodic',False)
    s = State(range(5),[1.]*5,x,np.zeros_like(x),Cell((8.,)*3,periodic=periodic),
              radii=(.15,.2,.25,.3,.35) if method == 'colloid' else None)
    return s,PlanarWall(face=face,position=position,method=method,epsilon=.3,sigma=.5,
                       alpha=1.3,length=.9,cutoff=2.5,**options)


def sphere_data(path,state):
    with path.open('w') as stream:
        print('Planar colloid wall reference\n',file=stream)
        print(len(state.ids),'atoms\n1 atom types\n',file=stream)
        for axis,length in zip('xyz',state.cell.lengths):
            print(f'0 {length:.17g} {axis}lo {axis}hi',file=stream)
        print('\nAtoms # sphere\n',file=stream)
        for i,(mass,radius,x) in enumerate(zip(state.masses,state.radii,state.positions),1):
            density = mass/(4*pi/3*radius**3)
            print(i,1,2*radius,density,*(f'{v:.17g}' for v in x),file=stream)
        print('\nVelocities\n',file=stream)
        for i,v in enumerate(state.velocities,1):
            print(i,*(f'{a:.17g}' for a in v),0,0,0,file=stream)


def source(state,wall,lmp,steps,bath):
    commands = ['pair_style zero 2.5','pair_coeff * *']
    group = 'all'
    if wall.particles is not None:
        group = 'confined'
        ids = [str(i+1) for i,pid in enumerate(state.ids) if pid in wall.particles]
        commands += ['group confined id '+' '.join(ids)]
    params = (f'{wall.epsilon} {wall.alpha} {wall.length} {wall.cutoff}' if wall.method == 'morse' else
              f'{wall.epsilon} {wall.sigma} {wall.cutoff}')
    commands += [f'fix boundary {group} wall/{wall.method} {wall.face} {wall.position} {params} units box pbc '+
                 ('yes' if wall.allow_periodic else 'no'),'fix_modify boundary energy yes virial yes']
    fixes = []
    if bath == 'nvt':
        fixes = ['unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1',
                 'fix_modify integrate temp full']
    elif bath == 'npt':
        fixes = ['unfix integrate','fix integrate all npt temp .2 .2 .2 x .001 .001 1 y .001 .001 1 couple xy mtk no tchain 1 pchain 1 fixedpoint 0 0 0',
                 'fix_modify integrate temp full press tensor']
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_file = None
        if state.radii is not None:
            data_file = root/'spheres.data'
            sphere_data(data_file,state)
        return reference(root,lmp,state,{},commands,.0001,steps,fixes=fixes,record_boxes=True,
                         independent_thermo=True,data_file=data_file,atom_style='sphere' if data_file else 'full')


def compare(name,state,wall,lmp,out,steps=0,bath='nve'):
    options = dict(nvt=NoseHoover(.2,.2)) if bath == 'nvt' else (
        dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False)) if bath == 'npt' else {})
    finite = dict(radii=state.radii) if state.radii is not None else {}
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,potentials=[wall],
                             dt=.0001,steps=steps,pressure=True,**options,**finite))
    thermo,atoms,boxes = source(state,wall,lmp,steps,bath)
    maximum = np.zeros(7)
    for frame,row,snapshot,box in zip(frames,thermo,atoms,boxes):
        maximum = np.maximum(maximum,[np.max(abs(frame.positions-snapshot[:,1:4])),
            np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.forces-snapshot[:,7:10])),
            abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),
            np.max(abs(np.array(frame.pressure_tensor)-row[5:11])),np.max(abs(frame.settings.box-box))])
    if max(maximum) > 1e-10:
        raise AssertionError((name,maximum))
    exact = None
    if steps:
        middle = steps//2
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[middle])
        for a,b in zip(restart(checkpoint,steps=steps-middle,pressure=True),frames[middle:]):
            for key in ('positions','velocities','forces','npt_rates','angular_velocities'):
                if getattr(a,key) is not None:
                    np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            if a.potential_energy != b.potential_energy or a.pressure_tensor != b.pressure_tensor or a.extended_energy != b.extended_energy:
                raise AssertionError('inexact continuation')
        exact = True
    result = dict(case=name,method=wall.method,face=wall.face,particles=len(state.ids),frames=len(frames),
        **{key:float(value) for key,value in zip(('max_position','max_velocity','max_force','max_energy',
                    'max_kinetic_energy','max_pressure','max_cell'),maximum)},exact_restart=exact)
    print(json.dumps(result),flush=True)
    return result


def channel(lmp,out,npt):
    positions = [(1.2*(i+.5),1.2*(j+.5),1.2*(k+1)) for i in range(8) for j in range(8) for k in range(4)]
    velocities = np.random.default_rng(941).normal(0.,.2,(len(positions),3))
    state = State(range(len(positions)),[1.]*len(positions),positions,velocities,
                  Cell((9.6,9.6,6.),periodic=(True,True,False)))
    walls = [PlanarWall(face=face,position=p,method='lj93',epsilon=.3,sigma=.8) for face,p in (('zlo',0.),('zhi',6.))]
    bath = dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False)) if npt else {}
    frames = list(periodic_md(positions,velocities,state.cell,model=LennardJones(cutoff=2.5),
                             potentials=walls,dt=.0001,steps=6,pressure=True,**bath))
    commands = ['pair_style lj/cut 2.5','pair_coeff * * 1 1','pair_modify shift yes',
                'fix walls all wall/lj93 zlo 0 .3 .8 2.5 zhi 6 .3 .8 2.5 units box',
                'fix_modify walls energy yes virial yes']
    fixes = (['unfix integrate','fix integrate all npt temp .2 .2 .2 x .001 .001 1 y .001 .001 1 couple xy mtk no tchain 1 pchain 1 fixedpoint 0 0 0',
              'fix_modify integrate temp full press tensor'] if npt else [])
    with TemporaryDirectory() as tmp:
        thermo,atoms,boxes = reference(Path(tmp),lmp,state,{},commands,.0001,6,fixes=fixes,record_boxes=True,independent_thermo=True)
    maximum = np.zeros(7)
    for f,row,snapshot,box in zip(frames,thermo,atoms,boxes):
        maximum = np.maximum(maximum,[np.max(abs(f.positions-snapshot[:,1:4])),np.max(abs(f.velocities-snapshot[:,4:7])),
            np.max(abs(f.forces-snapshot[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(f.settings.box-box))])
    if max(maximum) > 1e-9:
        raise AssertionError('confined fluid '+str(maximum))
    name = 'confined-fluid-256-'+('npt' if npt else 'nve')
    checkpoint = out/(name+'.npz')
    save_checkpoint(checkpoint,frames[3])
    for a,b in zip(restart(checkpoint,steps=3,pressure=True),frames[3:]):
        for key in ('positions','velocities','forces','npt_rates'):
            if getattr(a,key) is not None:
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        if a.potential_energy != b.potential_energy or a.extended_energy != b.extended_energy:
            raise AssertionError('confined-fluid continuation')
    result = dict(case=name,method='lj93',face='zlo+zhi',particles=len(positions),frames=len(frames),
        **{key:float(value) for key,value in zip(('max_position','max_velocity','max_force','max_energy',
                    'max_kinetic_energy','max_pressure','max_cell'),maximum)},exact_restart=True)
    print(json.dumps(result),flush=True)
    return result


def point_cell_work():
    x,v = [(2.,3.,4.),(3.,4.,5.)],[(.2,.1,.1),(-.1,.1,-.2)]
    records = []
    for term in (UniformField(force=(.01,.02,.03),virial_mode='position'),
                 PlanarWall(face='zhi',position=6.,method='harmonic',epsilon=.1,
                            virial_mode='position',allow_periodic=True)):
        errors = []
        for dt in (.004,.002,.001):
            frames = list(periodic_md(x,v,Cell((8.,9.,10.)),potentials=[term],
                npt=TriclinicNPT(.5,.001,.2,1.),dt=dt,steps=round(.1/dt)))
            errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
        ratios = [errors[i]/errors[i+1] for i in range(2)]
        if min(ratios) < 3.8:
            raise AssertionError('noncentral point work '+str(errors))
        records.append(dict(model=type(term).__name__,timesteps=[.004,.002,.001],max_energy_error=errors,refinement_ratios=ratios))
    term = UniformField(force=(0.,0.,.05),virial_mode='position')
    frames = list(periodic_md(x,np.zeros((2,3)),Cell((8.,9.,10.)),potentials=[term],
        npt=TriclinicNPT(.5,0.,.2,1.,mtk=False),dt=.0001,steps=5))
    if any(any(frame.npt_rates[4:7]) for frame in frames):
        raise AssertionError('lab z force produced workless shear')
    return dict(energy_convergence=records,zero_shear_under_lab_z_force=True,
        convention='For h_dot=G*h, the cell work of upper-triangular G_ab uses W_ba. Point integration now retains the independently supplied lower virial, like the finite-body integrator. Reported upper pressure components are unchanged. Tests also check QTPIE, relative QEq and ReaxFF field responses and exact tri/stress checkpoint continuation.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True,help='unmodified serial reference with COLLOID')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for method in METHODS:
        for face in ('xlo','xhi','ylo','yhi','zlo','zhi'):
            s,p = configuration(face,method)
            results.append(compare(method+'-'+face,s,p,args.lmp,args.out))
        s,p = configuration('zlo',method,particles=(0,2,4))
        results.append(compare(method+'-selected',s,p,args.lmp,args.out))
        s,p = configuration('zlo',method,allow_periodic=True)
        results.append(compare(method+'-periodic-override',s,p,args.lmp,args.out))
        moved = replace(s,positions=np.array(s.positions)+np.array((8.,-8.,8.)))
        results.append(compare(method+'-translated-periodic-image',moved,p,args.lmp,args.out))
        s,p = configuration('zlo',method)
        s = replace(s,velocities=np.random.default_rng(821).normal(0.,.1,(5,3)))
        for bath in (('nve',) if method == 'colloid' else ('nve','nvt','npt')):
            results.append(compare(method+'-'+bath,s,p,args.lmp,args.out,6,bath=bath))
    results += [channel(args.lmp,args.out,npt) for npt in (False,True)]
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,
        point_cell_work=point_cell_work(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial base/COLLOID',
        conventions='Unmodified reference. All six analytic wall laws and all six Cartesian faces, selected particle IDs and periodic-normal override. Compare the source default shifted energy and wall-distance traction virial. Separate source thermo computes measure completed velocities rather than the piston intermediate cache. Native coordinate-work virials and stable force-shift endpoints are independently tested, not described as source wall-traction comparisons. Colloid radii enter both interaction and per-particle cutoff energy shift; source sphere data retain each native mass through density. MTK is disabled for the selected/coupled xy pressure trajectories to match the source equations; z is nonperiodic and its wall remains fixed.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
