"""Independent position tethers, directional work and fixed-reference restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,ParticleSprings,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return replace(system(),masses=(1.,2.,3.,4.),cell=Cell((8.,9.,10.)))


def moved(s):return replace(s,positions=tuple((x+.1*(i+1),y-.2,z+.3) for i,(x,y,z) in enumerate(s.positions)))


def literal(initial,current,stiffness,direction='xyz',particles=None):
    with localcontext() as context:
        context.prec=100;D=Decimal;chosen=set(initial.ids if particles is None else particles);lookup={pid:i for i,pid in enumerate(initial.ids)};forces=[];energy=D(0)
        for pid,row in zip(current.ids,current.positions):
            delta=tuple(D(v)-D(before) if axis in direction and pid in chosen else D(0) for axis,v,before in zip('xyz',row,initial.positions[lookup[pid]]));energy+=D(stiffness)*sum(v*v for v in delta)/2;forces.append(tuple(float(-D(stiffness)*v) for v in delta))
        return float(energy),tuple(forces)


class ParticleSpringPhysics(TestCase):
    def test_100_digit_all_directions_groups_energy_and_forces(self):
        s=fixture();current=moved(s)
        for stiffness,direction,particles in product((0.,.4,2.),('xyz','xy','xz','yz','x','y','z'),(None,s.ids[::2],(),(s.ids[1],))):
            model=ParticleSprings.from_state(s,stiffness=stiffness,direction=direction,particles=particles);result=evaluate(current,(model,),virial=True);energy,forces=literal(s,current,stiffness,direction,particles);self.assertAlmostEqual(result.energy,energy,delta=4e-16);self.assertEqual(result.forces,forces);self.assertEqual(result.virial,(0.,)*6);self.assertEqual(evaluate(s,(model,)).energy,0.)

    def test_all_cartesian_and_nine_affine_gradients_and_known_minimum(self):
        s=fixture();current=moved(s);h=1e-6
        for direction in ('xyz','xy','xz','yz','x','y','z'):
            model=ParticleSprings.from_state(s,stiffness=.4,direction=direction,virial_mode='position');actual=evaluate(current,(model,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in current.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(current,positions=rows),(model,)).energy)
                self.assertAlmostEqual(actual.forces[i][k],-(values[1]-values[0])/(2*h),delta=1e-10)
            upper={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5};lower={(1,0):0,(2,0):1,(2,1):2}
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(current,positions=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in current.positions)),(model,)).energy)
                value=actual.virial[upper[a,b]] if (a,b) in upper else actual.virial_lower[lower[a,b]];self.assertAlmostEqual(value,-(values[1]-values[0])/(2*h),delta=3e-10)
        from matterweave.minimization import minimize,MinimizationSettings
        model=ParticleSprings.from_state(s,stiffness=.4,direction='xy');relaxed=minimize(current,(model,),MinimizationSettings(ftol=1e-11,maxiter=400));self.assertTrue(relaxed.converged);self.assertLess(relaxed.evaluation.energy,1e-20);self.assertEqual(tuple(row[2] for row in relaxed.state.positions),tuple(row[2] for row in current.positions))

    def test_mass_shape_and_order_independence_extra_and_missing_members(self):
        s=fixture();current=moved(s);model=ParticleSprings.from_state(s,stiffness=.4);expected=evaluate(current,(model,));order=(2,0,3,1);result=evaluate(permuted(current,order),(model,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,tuple(expected.forces[i] for i in order));self.assertEqual(evaluate(replace(current,masses=(4.,3.,2.,1.)),(model,)),expected)
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
            result=evaluate(replace(current,**geometry),(model,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,expected.forces)
            if result.torques is not None:self.assertEqual(result.torques,((0.,)*3,)*4)
        extra=State((*current.ids,99),(*current.masses,1.),(*current.positions,(1.,1.,1.)),(*current.velocities,(0.,)*3));self.assertEqual(evaluate(extra,(model,)).forces,(*expected.forces,(0.,)*3))
        with self.assertRaises(ValueError):evaluate(State(s.ids[:2],s.masses[:2],s.positions[:2],s.velocities[:2]),(model,))
        self.assertEqual(evaluate(current,(ParticleSprings.from_state(s,stiffness=.4,particles=()),)).energy,0.)

    def test_factored_energy_ranges_inactive_axes_and_zero_stiffness(self):
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,))
        for stiffness,length in ((1e200,1e-200),(1e-200,1e200),(1.7e308,.9)):
            model=ParticleSprings.from_state(s,stiffness=stiffness);current=replace(s,positions=((length,0.,0.),));energy,forces=literal(s,current,stiffness);actual=evaluate(current,(model,));self.assertAlmostEqual(actual.energy/energy,1.,delta=4e-16);self.assertEqual(actual.forces,forces)
        s=replace(s,positions=((-1e308,0.,0.),));current=replace(s,positions=((1e308,1.,0.),));model=ParticleSprings.from_state(s,stiffness=1.,direction='y');self.assertEqual(evaluate(current,(model,)).energy,.5);self.assertEqual(evaluate(current,(ParticleSprings.from_state(s,stiffness=0.),)).energy,0.)

    def test_json_capture_both_forms_and_explicit_references_survive_deleted_file(self):
        from matterweave.runfile import read_run
        s=fixture()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(stiffness=.4,particles=(0,2),direction='xz',virial_mode='position');entries=dict(particle_springs=params) if dictionary else [dict(params,style='particle_springs')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)));run=read_run(path);path.unlink();model=run.potentials[0];self.assertEqual(evaluate(run.state,(model,)).energy,0.);self.assertEqual(model,potential_from_spec(json.loads(json.dumps(potential_spec(model)))));self.assertNotIn('particles',potential_spec(model))

    def test_invalid_and_bounded_reference_rows_groups_and_parameters(self):
        s=fixture();model=ParticleSprings.from_state(s,stiffness=.4)
        for values in (dict(stiffness=-1.),dict(stiffness=float('nan')),dict(direction='yx'),dict(virial_mode='bad'),dict(max_atoms=0),dict(max_atoms=1),dict(reference_positions=((0,1.,2.),)),dict(reference_positions=((True,0.,0.,0.),)),dict(reference_positions=((0,0.,0.,float('inf')),)),dict(reference_positions=((0,0.,0.,0.),)*2)):
            with self.assertRaises(ValueError):replace(model,**values)
        for particles in ((99,),(0,0),(True,)):
            with self.assertRaises(ValueError):ParticleSprings.from_state(s,stiffness=.4,particles=particles)
        seen=[]
        def rows():
            for i in range(100):seen.append(i);yield (i,0.,0.,0.)
        with self.assertRaises(ValueError):ParticleSprings(.4,rows(),max_atoms=3)
        self.assertEqual(len(seen),4)
        seen=[]
        def columns():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):ParticleSprings(.4,(columns(),))
        self.assertEqual(len(seen),5)


@skipUnless(np is not None,'requires arrays extra')
class ParticleSpringContinuation(TestCase):
    def test_all_ensembles_and_shapes_retain_reference_and_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();model=ParticleSprings.from_state(s,stiffness=.1,direction='xz',virial_mode='position')
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_staged_json_reference_survives_deleted_input_and_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(stiffness=.1,direction='yz',virial_mode='position');entries=dict(particle_springs=params) if dictionary else [dict(params,style='particle_springs')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);reference=run.potentials[0].reference_positions;path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
                for a,b in zip(after,frames[2:]):self.assertEqual(a.settings.potentials[0].reference_positions,reference);np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.extended_energy,b.extended_energy)
