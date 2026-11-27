"""Modular sphere/plane resistance versus LAMMPS and exact spin oscillators."""

import argparse
from itertools import product
import json
from math import sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import GranularSDS,GranularSDSPlane,GranularContact,State,Cell,UniformField,evaluate,velocity_verlet
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.sphere_contacts import reference,compare,modular_law


def plane_case(args,face,method,tangential,*,material=None,damping='viscoelastic',jkr=False):
    axis = 'xyz'.index(face[0])
    sign = 1. if face.endswith('lo') else -1.
    position = 1. if sign == 1. else 7.
    x = [3.,3.,3.]
    x[axis] = position+sign*.499
    periodic = [True]*3
    periodic[axis] = False
    acceleration = tuple(-sign if a == axis else 0. for a in range(3))
    velocity = tuple(0. if a == axis else .15 for a in range(3))
    conveyor = tuple(.1 if a == (axis+1)%3 else 0. for a in range(3))
    options = dict(axis=face[0],position=position,side='lower' if sign == 1. else 'upper',
        normal_damping=20.,damping=damping,
        tangential_stiffness=300.,tangential_damping=.5,tangential=tangential,friction=.4,
        rolling=(20.,.2,.04),twisting='marshall',wall_velocity=conveyor)
    if material is None:
        p = GranularSDSPlane(normal_stiffness=1000.,method=method,**options)
    else:
        from matterweave import MaterialPlane,JKRPlane
        p = (JKRPlane if jkr else MaterialPlane)(**material,**options)
    s = State((0,),(1.,),(tuple(x),),(velocity,),Cell((8.,)*3,periodic=periodic),
              radii=(.5,),angular_velocities=((.3,-.2,.4),))
    limits = f'{position:.17g} NULL' if sign == 1. else f'NULL {position:.17g}'
    fixes = ['fix gravity all gravity 1 vector '+' '.join(str(v) for v in acceleration),
        f'fix plane all wall/gran granular {modular_law(p)} {face[0]}plane {limits} '+
        'shear '+'xyz'[(axis+1)%3]+' .1']
    dt,steps = .0002,100
    with TemporaryDirectory() as tmp:
        thermo,snapshots = reference(Path(tmp),args.lmp,s,GranularContact(),dt,steps,extra_fixes=fixes)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
        angular_velocities=s.angular_velocities,potentials=[p,UniformField(acceleration=acceleration)],
        dt=dt,steps=steps,pressure=True))
    errors = np.zeros(7)
    for f,t,a in zip(frames,thermo,snapshots):
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),np.max(abs(f.angular_velocities-a[:,10:13])),
            np.max(abs(f.torques-a[:,13:16])),abs(f.kinetic_energy-t[1]-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[4:10]))])
    if np.max(errors) > 1e-8:
        raise AssertionError((face,method,tangential,errors))
    name = f'plane-{face}-{method}-{tangential}'
    if material is not None:
        name += '-'+('jkr' if jkr else 'dmt' if p.surface_energy else 'material')+'-'+damping
    path = args.out/(name+'.npz')
    save_checkpoint(path,frames[40])
    for a,b in zip(restart(path,steps=60,pressure=True),frames[40:]):
        for key in ('positions','velocities','forces','angular_velocities','torques'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        assert a.contact_history == b.contact_history
    result = dict(case=name,particles=1,frames=len(frames),exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_angular_velocity','max_torque',
                    'max_total_kinetic_energy','max_pressure_tensor'),map(float,errors))))
    print(json.dumps(result),flush=True)
    return result


def oscillators():
    state = State((7,19),(1.,2.),((2.,2.,2.),(2.9,2.,2.)),((0.,)*3,)*2,
        radii=(.5,.5),angular_velocities=((.2,.3,.4),(0.,)*3))
    p = GranularSDS(normal_stiffness=100.,tangential_stiffness=0.,rolling=(20.,0.,100.),twisting=(3.,0.,100.))
    initial = evaluate(state,[p])
    terms = [p]+[UniformField(force=tuple(-v for v in force),particles=(pid,))
                 for pid,force in zip(state.ids,initial.forces)]
    inverse = sum(1./i for i in state.moments_of_inertia)
    frequencies = (sqrt(3.*inverse),sqrt(20.*.25**2*inverse),sqrt(20.*.25**2*inverse))
    initial_energy = evaluate(state,terms).energy+state.kinetic_energy
    momentum = np.sum(np.asarray(state.angular_velocities)*np.asarray(state.moments_of_inertia)[:,None],axis=0)
    measurements = []
    for dt in (.004,.002,.001):
        frames = list(velocity_verlet(state,terms,dt,round(.4/dt)))
        maximum_energy,maximum_momentum,maximum_velocity = 0.,0.,0.
        for s,r in frames:
            exact = np.asarray(state.angular_velocities[0])*np.cos(np.asarray(frequencies)*s.step*dt)
            relative = np.asarray(s.angular_velocities[0])-s.angular_velocities[1]
            maximum_velocity = max(maximum_velocity,float(np.max(abs(relative-exact))))
            maximum_energy = max(maximum_energy,abs(s.kinetic_energy+r.energy-initial_energy))
            actual = np.sum(np.asarray(s.angular_velocities)*np.asarray(s.moments_of_inertia)[:,None],axis=0)
            maximum_momentum = max(maximum_momentum,float(np.max(abs(actual-momentum))))
        measurements.append(dict(dt=dt,frames=len(frames),max_relative_spin_error=maximum_velocity,
            max_mechanical_energy_error=maximum_energy,max_spin_momentum_error=maximum_momentum))
    if not (measurements[-1]['max_relative_spin_error'] < measurements[0]['max_relative_spin_error']/14.
            and measurements[-1]['max_mechanical_energy_error'] < measurements[0]['max_mechanical_energy_error']/14.
            and max(m['max_spin_momentum_error'] for m in measurements) < 1e-14):
        raise AssertionError(measurements)
    return dict(frequencies=frequencies,measurements=measurements,
        convention='Fixed pair centers held by exact opposing external forces; uncapped undamped rotational springs. Relative spin follows independent cosine oscillators. Mechanical energy includes native stored spring energies; total spin momentum is conserved.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    pair = State(range(2),(.8,2.),((2.,2.,2.),(3.,2.1,2.05)),((.5,.3,.1),(-.25,-.1,0.)),Cell((8.,)*3),
        radii=(.45,.56),angular_velocities=((.1,.2,.3),(-.2,.1,-.3)))
    rng = np.random.default_rng(812)
    sites = np.array([(i,j,k) for i in range(4) for j in range(4) for k in range(4)])
    dense = State(range(len(sites)),rng.uniform(.8,2.,len(sites)),
        (sites+.25)*.96+rng.uniform(-.025,.025,sites.shape),rng.normal(0.,.08,sites.shape),Cell((3.84,)*3),
        radii=rng.uniform(.46,.55,len(sites)),angular_velocities=rng.normal(0.,.2,sites.shape))
    records = []
    for method,tangential,damping,twisting in product(('hooke','hertz'),('linear_history','mindlin'),
            ('none','velocity','mass_velocity','viscoelastic'),((10.,.2,.03),'marshall')):
        tag = 'sds' if isinstance(twisting,tuple) else twisting
        p = GranularSDS(normal_stiffness=1000.,normal_damping=4.,tangential_stiffness=300.,
            tangential_damping=.5,friction=.4,method=method,tangential=tangential,damping=damping,
            rolling=(20.,.2,.04),twisting=twisting,limit_damping=True)
        name = f'{method}-{tangential}-{damping}-{tag}'
        for system,state,dt,steps in (('impact',pair,.0005,200),('dense',dense,.0002,60)):
            record = compare(args,name+'-'+system,state,p,dt,steps)
            record.pop('native_seconds')
            records.append(record)
    for face,method,tangential in product(('xlo','xhi','ylo','yhi','zlo','zhi'),('hooke','hertz'),('linear_history','mindlin')):
        records.append(plane_case(args,face,method,tangential))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        analytic=oscillators(),reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial GRANULAR',
        conventions='Native modular contacts, matched to pair granular and wall/gran granular without synchronized_verlet. Sliding memory changes sign under pair reversal; rolling vector and twist scalar do not. Native energy is stored elastic energy, whereas the reference reports zero contact energy. Damping/slider forces are not conservative. The native k=0 dashpot limit avoids source division by zero and is independently tested.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
