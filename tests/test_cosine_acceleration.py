"""Nonconservative cosine drive, exact motion and serialized continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,fsum,pi,sin,ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,CosineAcceleration,evaluate,velocity_verlet
from matterweave.native import potential_spec,potential_from_spec
from tests.test_cosine_flow import cosine
from tests.test_heat_exchange import fixture
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def literal(s,p):
    with localcontext() as context:
        context.prec=100;D=Decimal;selected=set(s.ids if p.particles is None else p.particles)
        return tuple((float(D(m)*D(p.amplitude)*cosine(row[2],s.cell.lengths[2])),0.,0.) if pid in selected else (0.,)*3 for pid,m,row in zip(s.ids,s.masses,s.positions))


class CosineAccelerationPhysics(TestCase):
    def test_100_digit_forces_signed_amplitudes_groups_and_shapes(self):
        s=fixture()
        for amplitude,ids in product((-.1,0.,.1),(None,(0,2),())):
            p=CosineAcceleration(amplitude,particles=ids);actual=evaluate(s,(p,),virial=True);expected=literal(s,p);self.assertEqual(actual.energy,0.);self.assertEqual(actual.virial,(0.,)*6)
            for row,target in zip(actual.forces,expected):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=8e-17)
            self.assertEqual(p.total_force(s),(fsum(row[0] for row in actual.forces),0.,0.))
            for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                result=evaluate(replace(s,**geometry),(p,));self.assertEqual(result.forces,actual.forces)
                if result.torques is not None:self.assertEqual(result.torques,((0.,)*3,)*4)

    def test_closed_acceleration_mass_scaling_and_nonzero_loop_work(self):
        s=State((0,1),(1.,3.),((1.,1.,0.),(1.,1.,4.)),((0.,)*3,)*2,Cell((8.,)*3));p=CosineAcceleration(.5);self.assertEqual(evaluate(s,(p,)).forces,((.5,0.,0.),(-1.5,0.,0.)));self.assertEqual(p.total_force(s),(-1.,0.,0.))
        bottom=State((0,),(2.,),((0.,0.,0.),),((0.,)*3,),Cell((8.,)*3));top=replace(bottom,positions=((1.,0.,4.),));work=evaluate(bottom,(p,)).forces[0][0]-evaluate(top,(p,)).forces[0][0];self.assertEqual(work,2.);self.assertEqual(evaluate(bottom,(p,)).energy,evaluate(top,(p,)).energy)

    def test_closed_constant_phase_velocity_verlet_motion(self):
        s=State((0,1),(1.,3.),((1.,1.,0.),(1.,1.,4.)),((.1,0.,0.),(-.2,0.,0.)),Cell((8.,)*3));p=CosineAcceleration(.5);dt=.01;steps=100;final=list(velocity_verlet(s,(p,),dt,steps))[-1][0]
        for i,acceleration in enumerate((.5,-.5)):
            expected=s.positions[i][0]+s.velocities[i][0]+.5*acceleration;self.assertAlmostEqual(final.positions[i][0],expected,delta=steps*ulp(2.));self.assertAlmostEqual(final.velocities[i][0],s.velocities[i][0]+acceleration,delta=2*steps*ulp(1.))

    def test_moving_phase_closed_solution_second_order_and_no_minimization(self):
        from matterweave.minimization import minimize,MinimizationSettings
        s=State((0,),(1.,),((1.,1.,2.),),((.1,0.,.3),),Cell((8.,)*3));p=CosineAcceleration(.2);omega=2*pi*.3/8;phase=pi/2;expected_x=1.+.1+.2*(cos(phase)-cos(phase+omega)-omega*sin(phase))/omega**2;expected_v=.1+.2*(sin(phase+omega)-sin(phase))/omega;errors=[]
        for dt,steps in ((.01,100),(.005,200),(.0025,400)):
            final=list(velocity_verlet(s,(p,),dt,steps))[-1][0];errors.append(max(abs(final.positions[0][0]-expected_x),abs(final.velocities[0][0]-expected_v)))
        self.assertGreater(errors[0]/errors[1],3.9);self.assertGreater(errors[1]/errors[2],3.9)
        with self.assertRaises(ValueError):minimize(s,(p,),MinimizationSettings())

    def test_position_force_moment_order_phase_periods_and_permutation(self):
        s=fixture();p=CosineAcceleration(.1,virial_mode='position');actual=evaluate(s,(p,),virial=True)
        # Sum the rounded physical products accurately on every interpreter;
        # builtin sum has different rounding across supported Python versions.
        moment=tuple(fsum(row[k]*force[0] for row,force in zip(s.positions,actual.forces)) for k in range(3))
        self.assertEqual(actual.virial,(moment[0],0.,0.,0.,0.,0.));self.assertEqual(actual.virial_lower,(moment[1],moment[2],0.));order=(2,0,3,1);other=evaluate(permuted(s,order),(p,),virial=True);self.assertEqual(other.forces,tuple(actual.forces[i] for i in order));self.assertEqual(other.virial,actual.virial)
        s=State((0,1),(1.,)*2,((1.,1.,0.),(1.,1.,4.)),((0.,)*3,)*2,Cell((8.,)*3));wound=replace(s,positions=((1.,1.,8*2**40),(1.,1.,8*2**40+4.)));self.assertEqual(evaluate(s,(p,)).forces,evaluate(wound,(p,)).forces)

    def test_json_spec_both_forms_validation_and_minimum_guard(self):
        from matterweave.runfile import read_run
        s=fixture();p=CosineAcceleration(.1,particles=(0,2),virial_mode='position');self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(amplitude=.1,particles=(0,2));entries=dict(cosine_acceleration=params) if dictionary else [dict(params,style='cosine_acceleration')];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,steps=2);path=Path(tmp)/'run.json';path.write_text(json.dumps(data));run=read_run(path);self.assertEqual(run.potentials[0],CosineAcceleration(.1,particles=(0,2)));data['minimize']=dict(ftol=1e-8);path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):read_run(path)
        for params in (dict(amplitude=True),dict(amplitude=float('nan')),dict(particles=(0,0)),dict(virial_mode='bad'),dict(max_atoms=0)):
            args=dict(amplitude=.1);args.update(params)
            with self.assertRaises(ValueError):CosineAcceleration(**args)
        for current,model in ((replace(s,cell=None),p),(s,CosineAcceleration(.1,particles=(99,))),(s,CosineAcceleration(.1,max_atoms=3))):
            with self.assertRaises(ValueError):evaluate(current,(model,))
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):CosineAcceleration(.1,particles=values(),max_atoms=3)
        self.assertEqual(len(seen),4)

    def test_dimensional_force_products_and_huge_phase(self):
        s=State((0,),(1e308,),((.01,.01,1.5),),((0.,)*3,),Cell((8.,)*3));p=CosineAcceleration(1e-300);actual=evaluate(s,(p,));expected=literal(s,p);self.assertAlmostEqual(actual.forces[0][0]/expected[0][0],1.,delta=5e-16)
        s=replace(s,masses=(1.,),positions=((.01,.01,5e307),),cell=Cell((.1,.1,1e308)));self.assertEqual(evaluate(s,(CosineAcceleration(.1),)).forces,((-.1,0.,0.),));self.assertEqual(evaluate(s,(CosineAcceleration(0.),)).forces,((0.,)*3,))


@skipUnless(np is not None,'requires arrays extra')
class CosineAccelerationContinuation(TestCase):
    def test_all_ensembles_and_shapes_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();model=CosineAcceleration(.1,particles=(0,2),virial_mode='position')
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,85)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_staged_json_deleted_source_and_checkpoint_continue_exactly(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        with TemporaryDirectory() as tmp:
            params=dict(amplitude=.1,particles=(0,2));path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[dict(params,style='cosine_acceleration')],dt=.0001,stages=[dict(name='drive',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.potentials[0],CosineAcceleration(**params))
