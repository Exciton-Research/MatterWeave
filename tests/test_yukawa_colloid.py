"""Surface-screened forces, small-kappa limits, size dependence and restart."""

from dataclasses import replace
from itertools import product
import json
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,PeriodicImages,SpecialBonds,State,YukawaColloid,evaluate
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def model(mode='none',kappa=1.3):
    return YukawaColloid(((1,1,.3,3.),(1,2,.7,3.5),(2,2,.4,4.)),kappa=kappa,cutoff_mode=mode)


def system():
    return State(range(3),(1.,2.,1.),((1.,2.,3.),(2.5,2.2,3.1),(3.8,2.5,3.2)),
        ((.1,-.05,.02),(-.1,.03,.04),(.02,.01,-.05)),Cell((10.,11.,12.),(.4,-.3,.2)),
        types=(1,2,1),radii=(.4,.6,.4),angular_velocities=((.1,.2,.3),)*3)


class SurfaceScreening(TestCase):
    def test_analytic_surface_force_and_small_screening_limits(self):
        s=State((0,1),(1.,2.),((1.7,0.,0.),(0.,)*3),((0.,)*3,)*2,radii=(.4,.6))
        p=YukawaColloid(((1,1,.7,3.),),kappa=1.3)
        actual=evaluate(s,[p],virial=True)
        force=.7*exp(-1.3*.7)
        self.assertAlmostEqual(actual.energy,force/1.3,delta=2e-16)
        self.assertAlmostEqual(actual.forces[0][0],force,delta=2e-16)
        self.assertAlmostEqual(actual.virial[0],1.7*force,delta=2e-16)
        for kappa in (1e-12,1e-100,1e-300):
            shifted=evaluate(s,[replace(p,kappa=kappa,cutoff_mode='energy_shift')])
            self.assertAlmostEqual(shifted.energy,.7*1.3,delta=4e-12)
            self.assertAlmostEqual(shifted.forces[0][0],.7,delta=2e-12)
            smooth=evaluate(s,[replace(p,kappa=kappa,cutoff_mode='force_shift')])
            self.assertAlmostEqual(smooth.energy/(.5*.7*kappa*1.3**2),1.,delta=4e-12)
            self.assertAlmostEqual(smooth.forces[0][0]/(.7*kappa*1.3),1.,delta=4e-12)

    def test_cartesian_affine_gradients_cutoffs_and_polydispersity(self):
        s=system();h=1e-6
        for mode in ('none','energy_shift','force_shift'):
            p=model(mode);actual=evaluate(s,[p],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            for i,axis in product(range(3),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(values[1]-values[0])/(2*h),delta=3e-10)
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):
                    x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
                    values.append(evaluate(replace(s,positions=x,cell=None),[p]).energy)
                self.assertAlmostEqual(actual.virial[index],-(values[1]-values[0])/(2*h),delta=4e-10)
            changed=evaluate(replace(s,radii=(.4,.6,.5)),[p])
            self.assertNotEqual(changed.energy,actual.energy)
        s=State((0,1),(1.,1.),((3.-1e-8,0.,0.),(0.,)*3),((0.,)*3,)*2,radii=(.4,.6))
        result=evaluate(s,[YukawaColloid(((1,1,.7,3.),),cutoff_mode='force_shift')])
        self.assertLess(abs(result.energy),1e-15)
        self.assertLess(abs(result.forces[0][0]),1e-8)

    def test_molecular_weights_self_images_and_invalid_state(self):
        s=system();p=model()
        weighted=replace(p,special_bonds=SpecialBonds(((0,1),(1,2)),(.5,.3,1.)))
        self.assertLess(evaluate(s,[weighted]).energy,evaluate(s,[p]).energy)
        one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3),radii=(.4,))
        pair=YukawaColloid(((1,1,.7,2.8),),kappa=1.3)
        actual=evaluate(one,[PeriodicImages(pair)],virial=True)
        expected=3*.7/1.3*exp(-1.3*(2.-.8))
        self.assertAlmostEqual(actual.energy,expected,delta=3e-16)
        self.assertEqual(actual.forces,((0.,)*3,))
        with self.assertRaisesRegex(ValueError,'radii'):
            evaluate(replace(s,radii=None,angular_velocities=None),[p])
        with self.assertRaisesRegex(ValueError,'overlapping centers'):
            evaluate(replace(s,positions=((0.,)*3,)*3),[p])
        for params in (dict(kappa=0.),dict(kappa=-1.),dict(kappa=True),dict(coefficients=()),
            dict(coefficients=((1,1,.2,0.),)),dict(coefficients=((1,1,float('inf'),3.),)),
            dict(coefficients=((1,1,.2,3.),)*2),dict(cutoff_mode='unknown')):
            with self.assertRaises(ValueError):replace(p,**params)

    @skipUnless(np is not None,'requires arrays extra')
    def test_sphere_import_and_protocol_restart(self):
        from matterweave import read_lammps_data
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'system.data';source=root/'run.json'
            data.write_text('Surface screening\n\n2 atoms\n1 atom types\n0 8 xlo xhi\n0 9 ylo yhi\n0 10 zlo zhi\n'
                '\nPair Coeffs # yukawa/colloid\n\n1 .7 3\n\nAtoms # sphere\n\n'
                '1 1 .8 1 1 2 3\n2 1 1.2 1 2.7 2 3\n')
            self.assertEqual(read_lammps_data(data).pair_coefficients('yukawa/colloid'),((1,1,.7,3.),))
            source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),dt=.0001,
                potentials=[dict(style='yukawa_colloid',kappa=1.3,lammps_coefficients='yukawa/colloid')],
                stages=[dict(name='free',steps=3),dict(name='thermal',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            frames=list(run_protocol(read_run(source),pressure=True))
            checkpoint=root/'restart.npz';save_checkpoint(checkpoint,frames[2]);data.unlink();source.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                for name in ('positions','velocities','forces','angular_velocities'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__=='__main__':
    import unittest
    unittest.main()
