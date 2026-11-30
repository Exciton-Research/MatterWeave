#!/usr/bin/env python3
"""Recenter geometry, force phase, source bounds and complete continuation."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,Recenter,ParticleSprings,ReflectingWalls,Rattle,
    MinimizationSettings,minimize,MovingRegion,BlockRegion)
from matterweave.core import velocity_verlet
from matterweave.native import potential_spec,potential_from_spec
from tests.test_projected_minimization import system

try:
    import numpy as np
except ImportError:
    np=None


def center(state,ids):
    rows=[i for i,pid in enumerate(state.ids) if pid in ids];mass=sum(Fraction(state.masses[i]) for i in rows)
    return tuple(float(sum(Fraction(state.masses[i])*Fraction(state.positions[i][k]) for i in rows)/mass) for k in range(3))


class CenterCoordinates(TestCase):
    def test_group_center_shift_group_masks_and_snapshot_fields(self):
        for shape in ('point','sphere','body','mixed'):
            reference,state,_=system(shape);model=Recenter((2.7,3.2,None),particles=(0,2));response=model.response(state);after=response.state
            self.assertAlmostEqual(center(after,(0,2))[0],2.7,places=14);self.assertAlmostEqual(center(after,(0,2))[1],3.2,places=14);self.assertEqual(after.positions[1],state.positions[1]);self.assertEqual(after.positions[3],state.positions[3]);self.assertEqual(after.velocities,state.velocities);self.assertEqual(after.angular_velocities,state.angular_velocities);self.assertEqual(after.angular_momenta,state.angular_momenta);self.assertEqual(after.quaternions,state.quaternions);self.assertEqual(after.removed_dof,state.removed_dof)
            for k,(a,b) in enumerate(zip(after.positions[0],after.positions[2])):self.assertAlmostEqual(a-b,state.positions[0][k]-state.positions[2][k],delta=2e-15)
            moved=Recenter((2.7,None,None),particles=(0,2),shift_particles=(1,3)).response(state);self.assertEqual(moved.state.positions[0],state.positions[0]);self.assertNotEqual(moved.state.positions[1],state.positions[1]);self.assertEqual(moved.shifted_ids,(1,3))

    def test_fraction_uses_triclinic_bounds_and_initial_targets_are_captured(self):
        state=State((0,1),(1.,3.),((1.,2.,3.),(3.,4.,2.)),((0.,)*3,)*2,Cell((8.,9.,10.),(.6,-.4,.3)));model=Recenter((.2,.7,None),units='fraction');after=model.apply(state);self.assertAlmostEqual(center(after,(0,1))[0],1.4,places=14);self.assertAlmostEqual(center(after,(0,1))[1],6.51,places=14);self.assertEqual(tuple(row[2] for row in after.positions),(3.,2.))
        model=Recenter.from_state(state,target=('initial',3.2,None));shifted=replace(state,positions=tuple((x+2,y+1,z) for x,y,z in state.positions));after=model.apply(shifted);self.assertAlmostEqual(center(after,(0,1))[0],2.5,places=14);self.assertAlmostEqual(center(after,(0,1))[1],3.2,places=14);self.assertEqual(potential_from_spec(potential_spec(model)),model)
        after=Recenter((2.,3.,None),units='lattice',lattice_spacing=(.5,2.,1.)).apply(state);self.assertAlmostEqual(center(after,(0,1))[0],1.,places=14);self.assertAlmostEqual(center(after,(0,1))[1],6.,places=14)

    def test_after_drift_before_new_force_with_closed_kicks(self):
        reference=State((0,),(2.,),((0.,0.,0.),),((.3,0.,0.),));state=replace(reference,positions=((1.,0.,0.),));spring=ParticleSprings.from_state(reference,stiffness=.7);dt=.01;frames=list(velocity_verlet(state,[spring,Recenter((2.,None,None))],dt,5))
        self.assertEqual(frames[0][0],state)
        for n,(after,out) in enumerate(frames[1:],1):
            self.assertEqual(after.positions,((2.,0.,0.),));self.assertEqual(out.forces,((-1.4,0.,0.),));expected=.3-.7*dt*(1.+2.)/(2*2.)-(n-1)*dt*.7*2./2.;self.assertAlmostEqual(after.velocities[0][0],expected,places=15);self.assertAlmostEqual(out.energy,1.4,places=15)

    def test_order_with_other_coordinate_operations_and_empty_shift_group(self):
        state=State((0,),(1.,),((.1,0.,0.),),((-1.,0.,0.),));wall=ReflectingWalls((('xlo',0.),));control=Recenter((-.25,None,None));a=list(velocity_verlet(state,[control,wall],.2,1))[-1][0];b=list(velocity_verlet(state,[wall,control],.2,1))[-1][0];self.assertEqual(a.positions,((.25,0.,0.),));self.assertEqual(b.positions,((-.25,0.,0.),));self.assertEqual(a.velocities,b.velocities)
        response=Recenter((2.,None,None),shift_particles=()).response(state);self.assertIs(response.state,state);self.assertAlmostEqual(response.displacement[0],1.9);self.assertEqual(response.shifted_ids,())

    def test_dimensional_mass_center_and_displacement_norm(self):
        state=State((0,1),(1e308,1e308),((1.,0.,0.),(3.,0.,0.)),((0.,)*3,)*2);response=Recenter((0.,None,None)).response(state);self.assertEqual(response.center,(2.,0.,0.));self.assertEqual(response.state.positions,((-1.,0.,0.),(1.,0.,0.)))
        state=State((0,1),(1e-100,1e308),((1e308,0.,0.),(0.,0.,0.)),((0.,)*3,)*2);response=Recenter((0.,None,None),shift_particles=()).response(state);self.assertAlmostEqual(response.center[0]/1e-100,1.,places=14)
        state=State((0,),(1.,),((1e200,0.,0.),),((0.,)*3,));self.assertEqual(Recenter((0.,None,None)).response(state).distance,1e200)

    def test_validation_model_guards_and_initial_json_capture(self):
        for params in (dict(target=(1.,2.)),dict(target=(True,0.,0.)),dict(target=('initial',None,None)),dict(target=(0.,)*3,units='bad'),dict(target=(0.,)*3,lattice_spacing=(0.,1.,1.))):
            with self.assertRaises(ValueError):Recenter(**params)
        state=State((0,1),(1.,2.),((1.,2.,3.),(2.,2.,3.)),((0.,)*3,)*2,Cell((8.,)*3));control=Recenter((0.,None,None))
        with self.assertRaises(ValueError):minimize(state,[control],MinimizationSettings())
        with self.assertRaises(ValueError):list(velocity_verlet(state,[control],.001,1,constraints=Rattle(((0,1,1.),))))
        with TemporaryDirectory() as tmp:
            from matterweave.runfile import read_run
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,box=state.cell.lengths,potentials=[dict(style='recenter',target=['initial',None,None])],steps=0)));run=read_run(path);self.assertAlmostEqual(run.potentials[0].reference_center[0],5/3,places=14)


@skipUnless(np is not None,'requires arrays extra')
class CenterTrajectories(TestCase):
    def test_array_force_phase_matches_scalar_and_inherited_reflections(self):
        from matterweave.array_md import periodic_md
        reference=State((0,1),(1.,3.),((1.,2.,3.),(2.5,2.,3.)),((.1,.2,.3),(-.1,-.2,-.3)),Cell((8.,)*3));state=replace(reference,positions=((1.1,2.,3.),(2.4,2.,3.)));models=[ParticleSprings.from_state(reference,stiffness=.7),Recenter((2.,None,3.))];scalar=list(velocity_verlet(state,models,.001,8,virial=True));array=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,potentials=models,dt=.001,steps=8,pressure=True))
        for (a,out),b in zip(scalar,array):np.testing.assert_allclose(a.positions,b.positions,rtol=0,atol=2e-15);np.testing.assert_allclose(a.velocities,b.velocities,rtol=0,atol=2e-15);np.testing.assert_allclose(out.forces,b.forces,rtol=0,atol=2e-15)

    def test_array_reflection_order_matches_scalar(self):
        from matterweave.array_md import periodic_md
        state=State((0,),(1.,),((.1,1.,1.),),((-1.,0.,0.),),Cell((8.,)*3,periodic=(False,True,True)));wall=ReflectingWalls((('xlo',0.),));control=Recenter((-.25,None,None))
        for models in ([control,wall],[wall,control]):
            scalar=list(velocity_verlet(state,models,.2,1))[-1][0];array=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,potentials=models,dt=.2,steps=1))[-1];np.testing.assert_array_equal(array.positions,scalar.positions);np.testing.assert_array_equal(array.velocities,scalar.velocities)

    def test_non_aligned_protocol_absolute_region_phase_and_exact_tail(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        state=State((0,1),(1.,2.),((1.,2.,3.),(2.,2.,3.)),((.01,0.,0.),(-.01,0.,0.)),Cell((8.,)*3));region=MovingRegion(BlockRegion((.5,1.5,1.,3.,2.,4.)),displacement=('.2*s',0.,0.));model=Recenter((1.2,None,None),region=region)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,box=state.cell.lengths,potentials=[potential_spec(model)],dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));first=list(velocity_verlet(state,[model],.001,5));second=list(velocity_verlet(first[-1][0],[model],.002,7));expected=first+second;self.assertEqual(len(expected),len(frames))
            for (a,out),b in zip(expected,frames):np.testing.assert_allclose(a.positions,b.positions,rtol=0,atol=2e-15);np.testing.assert_array_equal(a.velocities,b.velocities)
            saved=Path(tmp)/'phase.npz';save_checkpoint(saved,frames[7]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[7:]))
            for a,b in zip(after,frames[7:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
