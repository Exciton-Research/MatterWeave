"""Absolute-step alchemical paths, held updates and complete physical restart."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ActivationSchedule,SoftCoreLennardJones,SoftCoreClass2LennardJones,
    SoftCoreCharmmLennardJones,SoftCoreCoulomb,SoftCoreEwaldReal,SoftCoreMorse,
    GapsysCoulomb,GapsysLennardJones,GapsysClass2LennardJones,RadialMixture,
    PeriodicImages,State,evaluate)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system
from tests.test_charge_sites import model as water_model
from tests.test_softcore_lj import continuation,oracle

try:
    import numpy as np
except ImportError:
    np=None


POINTS=((0,.2),(4,.8),(7,.4),(12,1.))


def models():
    return [SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5),SoftCoreClass2LennardJones(.2,1.1,.3,cutoff=3.5),SoftCoreCharmmLennardJones(.2,1.1,.3,cutoff=3.5),SoftCoreCoulomb(.3,softness=.5,cutoff=3.5),SoftCoreEwaldReal(.3,softness=.5,screening=.8,cutoff=3.5),SoftCoreMorse(activation=.3,cutoff=3.5),GapsysCoulomb(.3,cutoff=3.5),GapsysLennardJones(activation=.3,cutoff=3.5),GapsysClass2LennardJones(activation=.3,cutoff=3.5)]


class ActivationPath(TestCase):
    def test_exact_integer_interpolation_update_grid_endpoints_and_invalid(self):
        p=SoftCoreLennardJones();s=ActivationSchedule(p,POINTS)
        for step,expected in ((0,.2),(2,float((Fraction(.2)+Fraction(.8))/2)),(4,.8),(7,.4),(12,1.),(99,1.)):self.assertEqual(s.activation_at(step),expected)
        for every,after in product((0,1,3),(False,True)):
            p=ActivationSchedule(SoftCoreLennardJones(),((0,0.),(100,1.)),every,after)
            for step in range(16):
                update=0 if not every else step//every*every if not after or every==1 else max([0]+[n for n in range(4,step+1,3)])
                self.assertEqual(p.activation_at(step),float(Fraction(update,100)))
                self.assertEqual(replace(p,step_offset=5).activation_at(step),p.activation_at(step+5))
        huge=2**63-1;p=ActivationSchedule(SoftCoreLennardJones(),((0,0.),(huge,1.)));self.assertEqual(p.activation_at(huge-1),float(Fraction(huge-1,huge)))
        for options in (dict(points=()),dict(points=((1,.3),)),dict(points=((0,.3),(0,.4))),dict(points=((0,-.1),)),dict(points=((0,1.1),)),dict(points=((0,True),)),dict(points=((0,.3),),every=-1),dict(points=((0,.3),),every=True),dict(points=((0,.3),),after=1),dict(points=((0,.3),),step_offset=-1)):
            with self.assertRaises(ValueError):ActivationSchedule(SoftCoreLennardJones(),**options)
        with self.assertRaises(ValueError):p.activation_at(True)
        with self.assertRaises(ValueError):replace(p,step_offset=1).activation_at(huge)

    def test_recursive_models_are_immutable_and_specs_are_complete(self):
        children=models();children.extend((RadialMixture(((1,1,children[0]),)),PeriodicImages(children[0]),water_model(children[4])))
        for p in children:
            original=potential_spec(p);s=ActivationSchedule(p,POINTS);changed=s.model_at(4);self.assertEqual(potential_spec(p),original);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(s)))),s)
            leaf=changed.electrostatics if hasattr(changed,'electrostatics') else changed.pair if hasattr(changed,'pair') else changed
            if isinstance(leaf,RadialMixture):self.assertEqual(leaf.pairs[0][2].activation,.8)
            else:self.assertEqual(leaf.activation,.8)
        with self.assertRaises(ValueError):ActivationSchedule(children[0],((0,.3),),after=None)
        from matterweave import Morse
        with self.assertRaises(ValueError):ActivationSchedule(Morse(),POINTS)

    def test_independent_pair_law_force_work_and_time_parameter_changes(self):
        from matterweave import Cell,energy_perturbation
        p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5);path=ActivationSchedule(p,((0,.2),(4,.8)));s=State((0,1),(1.,2.),((0.,0.,0.),(1.2,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3));h=1e-6
        for step,lam in ((0,.2),(2,float((Fraction(.2)+Fraction(.8))/2)),(4,.8)):
            current=replace(s,step=step);actual=evaluate(current,[path],virial=True);energy,force,*_=oracle(replace(p,activation=lam),1.2);self.assertAlmostEqual(actual.energy,energy,delta=3e-16);self.assertAlmostEqual(actual.forces[1][0],force,delta=3e-16);self.assertAlmostEqual(actual.virial[0],1.2*force,delta=3e-16)
            plus=replace(current,positions=((0.,0.,0.),(1.2+h,0.,0.)));minus=replace(current,positions=((0.,0.,0.),(1.2-h,0.,0.)));self.assertAlmostEqual(force,-(evaluate(plus,[path]).energy-evaluate(minus,[path]).energy)/(2*h),delta=3e-10)
        work=energy_perturbation(s,[path.model_at(0)],[path.model_at(4)],temperature=1.);self.assertEqual(work.delta_energy,evaluate(replace(s,step=4),[path]).energy-evaluate(s,[path]).energy)

    def test_runfile_forms_hold_embedded_paths_after_input_deletion(self):
        from matterweave.runfile import read_run
        s=system()
        for mapping,after in product((False,True),(False,True)):
            p=ActivationSchedule(models()[0],POINTS,every=3,after=after);spec=potential_spec(p);style=spec.pop('style');entries={style:spec} if mapping else [dict(spec,style=style)]
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,steps=8)));run=read_run(path);path.unlink();self.assertEqual(run.potentials,(p,))


@skipUnless(np is not None,'NumPy is optional')
class ActivationDynamics(TestCase):
    def test_point_sphere_body_baths_and_held_force_phase(self):
        from matterweave import NoseHoover,Langevin,IsotropicNPT
        from matterweave.array_md import periodic_md
        s=system()
        for shape,bath,after in product(('point','sphere','body'),('nve','nvt','npt','langevin'),(False,True)):
            p=ActivationSchedule(models()[0],POINTS,every=3,after=after);geometry=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};control=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,179)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.001,steps=9,pressure=True,**geometry,**control))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=5)
        from tests.test_charge_sites import system as water_system
        for wrapped in (water_model(models()[4]),PeriodicImages(models()[0]),RadialMixture(((1,1,models()[0]),))):
            s=water_system() if hasattr(wrapped,'electrostatics') else replace(system(),types=(1,)*4);p=ActivationSchedule(wrapped,POINTS,every=3,after=True);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[p],dt=.001,steps=8,pressure=True))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=5)

    def test_protocol_absolute_step_clock_after_deleted_input(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=system()
        for body,after in product((False,True),(False,True)):
            p=ActivationSchedule(models()[0],POINTS,every=3,after=after);data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p)],dt=.001,stages=[dict(name='a',steps=5),dict(name='b',steps=7,dt=.002)])
            if body:data.update(semiaxes=[(.1,.2,.3)]*4,angular_momenta=[(.001,.002,.003)]*4)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'input.json';path.write_text(json.dumps(data));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=4,protocol=True)
                for f in frames:self.assertEqual(f.settings.potentials[0].activation_at(f.step-f.settings.potentials[0].step_offset),p.activation_at(f.step))
