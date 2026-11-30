"""Bare molecular charge corrections, full-solver composition and image topology."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CoulombExclusions,Ewald,State,Cell,SpecialBonds,ImageSpecialBonds,PeriodicImages,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def special():return SpecialBonds(((0,1),(1,2),(2,3)),(0.,)*3,(.2,.4,.6))


def model():return CoulombExclusions(2.,special())


class ExclusionPhysics(TestCase):
    def test_independent_pair_work_zero_limits_and_extreme_products(self):
        for r,charge,weight in ((1.1,.2,0.),(4.5,.3,.4),(1e-200,1e-200,0.),(1e100,1e180,.2)):
            s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(charge,-charge));p=CoulombExclusions(2.,SpecialBonds(((0,1),),(0.,)*3,(weight,)*3));a=evaluate(s,(p,),virial=True)
            with localcontext() as ctx:
                ctx.prec=100;q,x,w,d=map(Decimal,(charge,r,weight,2.));energy=-(w-1)*q*q/d/x;force=energy/x
            self.assertAlmostEqual(a.energy/float(energy),1.,delta=5e-13);self.assertAlmostEqual(a.forces[1][0]/float(force),1.,delta=5e-13)
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        self.assertEqual(evaluate(s,(CoulombExclusions(1.,SpecialBonds(((0,1),),(0.,)*3,(0.,)*3)),)).energy,0.)
        self.assertEqual(evaluate(replace(s,charges=(.2,-.2)),(CoulombExclusions(),)).energy,0.)
        with self.assertRaises(ValueError):evaluate(replace(s,charges=(.2,-.2)),(CoulombExclusions(1.,SpecialBonds(((0,1),),(0.,)*3,(0.,)*3)),))
        with self.assertRaises(ValueError):CoulombExclusions(True)

    def test_cartesian_and_nine_cell_derivatives_and_point_ewald_identity(self):
        s=system();p=model();a=evaluate(s,(p,),virial=True);h=2e-6
        for i,axis in product(range(4),range(3)):
            values=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-10)
        dielectric_tests.DielectricPhysics.affine(self,p,s,a)
        # Some molecular pairs lie outside the real-space cutoff. The complete
        # correction must still reproduce Ewald's explicit molecular energy.
        base=Ewald(cutoff=1.4,kmax=3,dielectric=2.);combined=evaluate(s,(base,p),virial=True);native=evaluate(s,(replace(base,special_bonds=p.special_bonds),),virial=True)
        self.assertAlmostEqual(combined.energy,native.energy,delta=3e-17)
        for x,y in zip(sum(combined.forces,()),sum(native.forces,())):self.assertAlmostEqual(x,y,delta=2e-17)
        for x,y in zip(combined.virial,native.virial):self.assertAlmostEqual(x,y,delta=3e-17)

    def test_translated_pairs_self_image_work_and_serialization(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),charges=(.2,));topology=ImageSpecialBonds(((0,0,1,0,0),),(0.,)*3,(0.,)*3);p=PeriodicImages(CoulombExclusions(),image_special_bonds=topology);a=evaluate(s,(p,),virial=True)
        self.assertAlmostEqual(a.energy,-.04/1.73*(1+.5+1/3),delta=2e-17);self.assertEqual(a.forces,((0.,)*3,));self.assertAlmostEqual(a.virial[0],a.energy,delta=2e-17);dielectric_tests.DielectricPhysics.affine(self,p,s,a)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        p=model();self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        # The correction depends on the Coulomb weights alone.
        other=replace(p,special_bonds=SpecialBonds(p.special_bonds.bonds,(1.,)*3,p.special_bonds.coul));self.assertEqual(evaluate(system(),(p,),virial=True),evaluate(system(),(other,),virial=True))


@skipUnless(np is not None,'requires arrays extra')
class ExclusionRuns(TestCase):
    def test_numpy_scalar_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=CoulombExclusions(np.float32(2.),special())
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                    ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','charges','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_json_forms_explicit_topology_and_continued_protocol(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);s=system();params=dict(dielectric=2.);entries=dict(coulomb_exclusions=params) if dictionary else [dict(params,style='coulomb_exclusions')]
                source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,box=s.cell.lengths,charges=s.charges,potentials=entries,special_bonds=dict(bonds=special().bonds,lj=[0.,0.,0.],coul=[.2,.4,.6]),dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
