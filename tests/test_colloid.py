"""Integrated sphere pair laws, far-field limits, images and finite-body state."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,Colloid,LennardJones,PeriodicImages,SpecialBonds,State,evaluate
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def model(mode='none'):
    return Colloid(((1,1,2.,.35,0.,0.,3.),(1,2,.7,.3,0.,1.2,3.5),
        (2,2,.4,.3,1.2,1.2,4.)),cutoff_mode=mode)


def system():
    return State(range(3),(1.,2.,1.),((1.,2.,3.),(2.5,2.2,3.1),(3.8,2.5,3.2)),
        ((.1,-.05,.02),(-.1,.03,.04),(.02,.01,-.05)),Cell((10.,11.,12.),(.4,-.3,.2)),types=(1,2,2))


class ColloidInteractions(TestCase):
    def test_point_lj_and_far_field_volume_limits(self):
        p=Colloid(((1,1,144.,.7,0.,0.,4.),),cutoff_mode='energy_shift')
        s=State((0,1),(1.,1.),((1.3,0.,0.),(0.,)*3),((0.,)*3,)*2)
        actual=evaluate(s,[p],virial=True)
        expected=evaluate(s,[LennardJones(epsilon=1.,sigma=.7,cutoff=4.)],virial=True)
        self.assertAlmostEqual(actual.energy,expected.energy,delta=2e-16)
        self.assertAlmostEqual(actual.forces[0][0],expected.forces[0][0],delta=2e-15)
        r=1e6
        for diameter in (.8,1.2):
            for other in (0.,1.6):
                coefficients=((1,1,2.,.3,diameter,diameter,2*r),
                    (1,2,2.,.3,diameter,other,2*r),(2,2,2.,.3,other,other,2*r))
                large=replace(s,positions=((r,0.,0.),(0.,)*3),types=(1,2))
                result=evaluate(large,[Colloid(coefficients)])
                a,b=diameter/2,other/2
                leading=(-16/9*2*a**3*b**3/r**6 if b else -2/9*2*a**3*.3**3/r**6)
                self.assertAlmostEqual(result.energy/leading,1.,delta=3e-11)
                self.assertAlmostEqual(result.forces[0][0]/(6*leading/r),1.,delta=3e-11)

    def test_cartesian_affine_gradients_and_cutoff_modes(self):
        s=system();h=2e-5
        for mode in ('none','energy_shift','force_shift'):
            p=model(mode);actual=evaluate(s,[p],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            for i,axis in product(range(3),range(3)):
                values=[]
                for sign in (-2,-1,1,2):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                derivative=(values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
                self.assertAlmostEqual(actual.forces[i][axis],-derivative,delta=3e-10)
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-2,-1,1,2):
                    x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
                    values.append(evaluate(replace(s,positions=x,cell=None),[p]).energy)
                derivative=(values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
                self.assertAlmostEqual(actual.virial[index],-derivative,delta=4e-10)
        for mode in ('energy_shift','force_shift'):
            p=Colloid(((1,1,.7,.3,1.2,1.2,4.),),cutoff_mode=mode)
            s=State((0,1),(1.,1.),((4.-1e-8,0.,0.),(0.,)*3),((0.,)*3,)*2)
            self.assertAlmostEqual(evaluate(s,[p]).energy,0.,delta=1e-12)
            if mode=='force_shift':self.assertAlmostEqual(evaluate(s,[p]).forces[0][0],0.,delta=1e-12)

    def test_fixed_interaction_diameters_exclusions_and_periodic_images(self):
        s=system();p=model()
        bodies=replace(s,radii=(.1,.2,.3),angular_velocities=((.1,.2,.3),)*3)
        first,second=evaluate(s,[p],virial=True),evaluate(bodies,[p],virial=True)
        for name in ('energy','forces','virial'):self.assertEqual(getattr(first,name),getattr(second,name))
        self.assertEqual(second.torques,((0.,)*3,)*3)
        excluded=replace(p,special_bonds=SpecialBonds(((0,1),),(0.,1.,1.)))
        first=evaluate(s,[excluded]);second=evaluate(s,[p])
        self.assertNotEqual(first.energy,second.energy)
        image=PeriodicImages(Colloid(((1,1,.7,.3,.8,.8,2.8),)))
        one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3))
        value=evaluate(one,[image],virial=True)
        self.assertEqual(value.forces,((0.,)*3,))
        pair=State((0,1),(1.,1.),((0.,)*3,(2.,0.,0.)),((0.,)*3,)*2)
        expected=3*evaluate(pair,[image.pair]).energy
        self.assertAlmostEqual(value.energy,expected,delta=1e-16)
        self.assertNotEqual(value.virial,(0.,)*6)

    def test_invalid_pairs_diameters_overlap_and_missing_types(self):
        for coefficients in ((),((1,1,.2,.3,.8,1.,3.),),
            ((1,1,.2,.3,.8,.8,.7),),((1,1,.2,0.,.8,.8,3.),),
            ((1,1,.2,.3,-.8,.8,3.),),((1,1,float('nan'),.3,.8,.8,3.),),
            ((1,1,.2,.3,.8,.8,3.),)*2):
            with self.assertRaises(ValueError):Colloid(coefficients)
        s=replace(system(),positions=((1.,)*3,)*3)
        with self.assertRaisesRegex(ValueError,'overlap'):evaluate(s,[model()])
        with self.assertRaisesRegex(ValueError,'explicit coefficients'):
            evaluate(system(),[Colloid(((1,1,.2,.3,.8,.8,3.),))])
        zero=Colloid(((1,1,0.,.3,.8,.8,3.),))
        self.assertEqual(evaluate(replace(s,types=(1,1,1)),[zero]).energy,0.)

    @skipUnless(np is not None,'requires arrays extra')
    def test_explicit_pairij_coefficient_import(self):
        from matterweave import read_lammps_data
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'system.data';source=root/'run.json'
            data.write_text('Colloid pair table\n\n3 atoms\n2 atom types\n'
                '0 10 xlo xhi\n0 11 ylo yhi\n0 12 zlo zhi\n\nMasses\n\n1 1\n2 2\n'
                '\nPairIJ Coeffs # colloid\n\n1 1 2 .35 0 0 3\n1 2 .7 .3 0 1.2 3.5\n2 2 .4 .3 1.2 1.2 4\n'
                '\nAtoms # atomic\n\n1 1 1 2 3\n2 2 2.5 2.2 3.1\n3 2 3.8 2.5 3.2\n')
            self.assertEqual(read_lammps_data(data).pair_coefficients('colloid'),model().coefficients)
            source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),dt=.0001,steps=2,
                potentials=[dict(style='colloid',lammps_coefficients='colloid')],special_bonds=dict(lj=[0,1,1],bonds=[[0,1]]))))
            run=read_run(source)
            self.assertEqual(run.potentials[0].coefficients,model().coefficients)
            expected=replace(model(),special_bonds=SpecialBonds(((0,1),),(0.,1.,1.)))
            self.assertEqual(evaluate(run.state,run.potentials),evaluate(run.state,[expected]))

    @skipUnless(np is not None,'requires arrays extra')
    def test_sphere_and_point_protocols_restart_without_input(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        for sphere in (False,True):
            s=system()
            with TemporaryDirectory() as tmp:
                root=Path(tmp);source=root/'run.json'
                fields=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                    types=s.types,box=s.cell.lengths,potentials=[potential_spec(model())],dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='thermal',steps=3,nvt=dict(temperature=.1,tdamp=.3))])
                if sphere:fields.update(radii=[.1,.6,.6],angular_velocities=[[.1,.2,.3]]*3)
                source.write_text(json.dumps(fields))
                frames=list(run_protocol(read_run(source),pressure=True))
                checkpoint=root/'restart.npz';save_checkpoint(checkpoint,frames[2]);source.unlink()
                for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','angular_velocities'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__=='__main__':
    import unittest
    unittest.main()
