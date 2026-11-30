"""Gyration restraints: independent derivatives, ranges and saved targets."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import fsum,hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,GyrationSpring,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return replace(system(),masses=(1.,2.,3.,4.),cell=Cell((8.,9.,10.)))


def literal(s,stiffness,target,particles=None):
    with localcontext() as context:
        context.prec=100;D=Decimal;chosen=set(s.ids if particles is None else particles);indices=tuple(i for i,pid in enumerate(s.ids) if pid in chosen);forces=[(0.,)*3]*len(s.ids)
        if not indices:return 0.,0.,tuple(forces)
        mass=sum(D(s.masses[i]) for i in indices);center=tuple(sum(D(s.masses[i])*D(s.positions[i][k]) for i in indices)/mass for k in range(3));rows=tuple(tuple(D(v)-c for v,c in zip(s.positions[i],center)) for i in indices);radius=(sum(D(s.masses[i])*sum(v*v for v in row) for i,row in zip(indices,rows))/mass).sqrt();delta=radius-D(target);energy=D(stiffness)*delta*delta
        if radius:
            for i,row in zip(indices,rows):forces[i]=tuple(float(-2*D(stiffness)*delta*D(s.masses[i])*v/(mass*radius)) for v in row)
        return float(radius),float(energy),tuple(forces)


class GyrationSpringPhysics(TestCase):
    def test_100_digit_radius_energy_force_and_signed_parameters(self):
        s=fixture()
        for stiffness,target,particles in product((0.,.4,-.4),(0.,.8,-.8),(None,s.ids[::2],(),(s.ids[1],))):
            model=GyrationSpring(stiffness,target,particles);actual=evaluate(s,(model,),virial=True);radius,energy,forces=literal(s,stiffness,target,particles);self.assertAlmostEqual(model.radius(s),radius,delta=4e-16);self.assertAlmostEqual(actual.energy,energy,delta=9e-16);self.assertEqual(actual.virial,(0.,)*6)
            for row,expected in zip(actual.forces,forces):
                for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=5e-16)

    def test_cartesian_and_all_affine_energy_derivatives_and_relaxation(self):
        s=fixture();model=GyrationSpring(.4,.6,virial_mode='position');actual=evaluate(s,(model,),virial=True);h=1e-6
        for i,k in product(range(4),range(3)):
            values=[]
            for sign in (-1,1):
                rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(model,)).energy)
            self.assertAlmostEqual(actual.forces[i][k],-(values[1]-values[0])/(2*h),delta=3e-10)
        upper={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for a,b in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in s.positions)),(model,)).energy)
            index=upper.get((a,b),upper.get((b,a)));self.assertAlmostEqual(actual.virial[index],-(values[1]-values[0])/(2*h),delta=5e-10)
        from matterweave.minimization import minimize,MinimizationSettings
        relaxed=minimize(s,(model,),MinimizationSettings(ftol=1e-11,maxiter=400));self.assertTrue(relaxed.converged);self.assertLess(relaxed.evaluation.energy,1e-20)

    def test_translation_rotation_permutation_shapes_and_zero_net_force_torque(self):
        s=fixture();model=GyrationSpring(.4,.7);expected=evaluate(s,(model,));order=(2,0,3,1);result=evaluate(permuted(s,order),(model,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,tuple(expected.forces[i] for i in order))
        shifted=replace(s,positions=tuple((x+16.,y-32.,z+64.) for x,y,z in s.positions));self.assertAlmostEqual(evaluate(shifted,(model,)).energy,expected.energy,delta=2e-14)
        rotated=replace(s,positions=tuple((-y,x,z) for x,y,z in s.positions));result=evaluate(rotated,(model,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,tuple((-y,x,z) for x,y,z in expected.forces))
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
            result=evaluate(replace(s,**geometry),(model,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,expected.forces)
            if result.torques is not None:self.assertEqual(result.torques,((0.,)*3,)*4)
        for k in range(3):self.assertAlmostEqual(fsum(row[k] for row in expected.forces),0.,delta=5e-16)
        for a,b in ((1,2),(2,0),(0,1)):self.assertAlmostEqual(fsum(r[a]*f[b]-r[b]*f[a] for r,f in zip(s.positions,expected.forces)),0.,delta=8e-16)

    def test_factored_weighted_squares_prefactors_mass_and_small_local_coordinates(self):
        for length,stiffness in ((1e-200,1e200),(1e200,1e-200),(1.1,1e308)):
            s=State((0,1),(1.,)*2,((-length,0.,0.),(length,0.,0.)),((0.,)*3,)*2);model=GyrationSpring(stiffness,length/2);radius,energy,forces=literal(s,stiffness,length/2);actual=evaluate(s,(model,));self.assertAlmostEqual(model.radius(s)/radius,1.,delta=3e-16);self.assertAlmostEqual(actual.energy/energy,1.,delta=4e-16)
            for row,target in zip(actual.forces,forces):self.assertAlmostEqual(row[0]/target[0],1.,delta=4e-16)
        s=State((0,1),(1e308,)*2,((-1.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2);self.assertEqual(GyrationSpring(1.,.5).radius(s),1.);self.assertEqual(evaluate(s,(GyrationSpring(1.,.5),)).forces,((.5,0.,0.),(-.5,0.,0.)))
        s=State((0,1),(1e-300,1e300),((1e300,0.,0.),(0.,)*3),((0.,)*3,)*2);self.assertEqual(GyrationSpring(1.,.5).radius(s),1.);self.assertEqual(evaluate(s,(GyrationSpring(1.,.5),)).forces,((-1e-300,0.,0.),(1e-300,0.,0.)))
        origin=float(2**45);s=State((0,1),(1.,3.),((origin,0.,0.),(origin+1.,0.,0.)),((0.,)*3,)*2);model=GyrationSpring(.4,.2);radius,energy,forces=literal(s,.4,.2);self.assertEqual(model.radius(s),radius);self.assertAlmostEqual(evaluate(s,(model,)).energy,energy,delta=1e-17)
        s=replace(s,masses=(1.,1.),positions=((-1e-320,0.,0.),(1e-320,0.,0.)));self.assertEqual(GyrationSpring(1.,0.).radius(s),1e-320)

    def test_capture_current_masses_empty_and_coincident_conventions(self):
        s=fixture();model=GyrationSpring.from_state(s,stiffness=.4,particles=s.ids[::2]);self.assertEqual(evaluate(s,(model,)).energy,0.);self.assertEqual(model.particles,s.ids[::2]);self.assertNotEqual(model.radius(replace(s,masses=(10.,2.,3.,4.))),model.target_radius)
        for current in (replace(s,positions=((1.,2.,3.),)*4),):
            result=evaluate(current,(GyrationSpring(.4,2.),));self.assertEqual(result.energy,1.6);self.assertEqual(result.forces,((0.,)*3,)*4)
        self.assertEqual(evaluate(s,(GyrationSpring(.4,2.,()),)).energy,0.)
        missing=State(s.ids[:2],s.masses[:2],s.positions[:2],s.velocities[:2])
        with self.assertRaises(ValueError):evaluate(missing,(model,))
        extra=State((*s.ids,99),(*s.masses,1.),(*s.positions,(1.,1.,1.)),(*s.velocities,(0.,)*3));self.assertEqual(evaluate(extra,(model,)).forces[-1],(0.,)*3)
        huge=State((0,1),(1.,)*2,((-1e308,0.,0.),(1e308,0.,0.)),((0.,)*3,)*2);self.assertEqual(evaluate(huge,(GyrationSpring(0.,1.),)).energy,0.)

    def test_json_capture_explicit_target_and_serialized_spec(self):
        from matterweave.runfile import read_run
        s=fixture()
        for dictionary,target in product((False,True),('omitted',None,.5)):
            with TemporaryDirectory() as tmp:
                params=dict(stiffness=.4,particles=(0,2),virial_mode='position')
                if target!='omitted':params['target_radius']=target
                entries=dict(gyration_spring=params) if dictionary else [dict(params,style='gyration_spring')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)));run=read_run(path);path.unlink();model=run.potentials[0];self.assertEqual(model,potential_from_spec(json.loads(json.dumps(potential_spec(model)))))
                if target in ('omitted',None):self.assertEqual(evaluate(run.state,(model,)).energy,0.)
                else:self.assertEqual(model.target_radius,.5)

    def test_invalid_parameters_missing_members_and_bounded_iterators(self):
        for values in (dict(stiffness=float('nan')),dict(target_radius=float('inf')),dict(particles=(1,1)),dict(particles=(True,)),dict(particles='bad'),dict(virial_mode='bad'),dict(max_atoms=0)):
            arguments=dict(stiffness=.4,target_radius=.5);arguments.update(values)
            with self.assertRaises(ValueError):GyrationSpring(**arguments)
        count=[]
        def endless():
            for i in range(100):count.append(i);yield i
        with self.assertRaises(ValueError):GyrationSpring(.4,.5,endless(),max_atoms=3)
        self.assertEqual(len(count),4)
        with self.assertRaises(ValueError):evaluate(fixture(),(GyrationSpring(.4,.5,(99,)),))
        with self.assertRaises(ValueError):GyrationSpring.from_state(fixture(),stiffness=.4,max_atoms=3)


@skipUnless(np is not None,'requires arrays extra')
class GyrationSpringContinuation(TestCase):
    def test_all_ensembles_and_shapes_preserve_target_and_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();model=GyrationSpring.from_state(s,stiffness=.1,virial_mode='position')
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_staged_json_target_survives_deleted_input_and_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(stiffness=.1,virial_mode='position');entries=dict(gyration_spring=params) if dictionary else [dict(params,style='gyration_spring')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);target=run.potentials[0].target_radius;path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
                for a,b in zip(after,frames[2:]):self.assertEqual(a.settings.potentials[0].target_radius,target);np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.extended_energy,b.extended_energy)
