"""Analytic bending laws, conservative derivatives and typed import/restart."""

from dataclasses import replace
from itertools import product
import json
from math import acos,cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,CosineSquaredAngles,CosineDeltaAngles,FourierAngles,State,evaluate,
                        read_lammps_data)
from matterweave.native import potential_from_spec,potential_spec,validate_topology

try:
    import numpy as np
except ImportError:
    np = None


def models():
    angles=((0,1,2,1),(3,2,1,2))
    return (CosineSquaredAngles(angles,((1,.7,1.8),(2,.4,2.2))),
        CosineDeltaAngles(angles,((1,.7,1.8),(2,.4,2.2))),
        FourierAngles(angles,((1,.7,.3,-.4,.6),(2,.4,.5,.2,-.3))))


def system():
    return State(range(4),(1.,2.,1.,2.),((1.,1.8,1.1),(1.1,1.,1.),(2.2,1.1,1.),(2.4,1.9,1.7)),
        ((.1,0.,0.),(0.,.1,0.),(0.,0.,.1),(-.1,0.,0.)),Cell((8.,9.,10.),(.4,-.3,.2)),types=(1,2,1,2))


class MolecularAngles(TestCase):
    def test_analytic_angular_energies_and_torques(self):
        for theta in (.1,.8,1.7,3.0):
            s=State(range(3),(1.,)*3,((1.3,0.,0.),(0.,)*3,(.8*cos(theta),.8*sin(theta),0.)),((0.,)*3,)*3)
            laws=((CosineSquaredAngles,((1,.7,1.8),),.7*(cos(theta)-cos(1.8))**2,
                   -1.4*(cos(theta)-cos(1.8))*sin(theta)),
                (CosineDeltaAngles,((1,.7,1.8),),.7*(1-cos(theta-1.8)),.7*sin(theta-1.8)),
                (FourierAngles,((1,.7,.3,-.4,.6),),.7*(.3-.4*cos(theta)+.6*cos(2*theta)),
                   .7*(.4*sin(theta)-1.2*sin(2*theta))))
            for cls,coefficients,energy,slope in laws:
                result=evaluate(s,[cls(((0,1,2,1),),coefficients)],virial=True)
                self.assertAlmostEqual(result.energy,energy,delta=5e-16)
                self.assertAlmostEqual(result.forces[0][1],slope/1.3,delta=3e-15)
                self.assertAlmostEqual(result.forces[2][0],slope*sin(theta)/.8,delta=3e-15)
                self.assertAlmostEqual(result.forces[2][1],-slope*cos(theta)/.8,delta=3e-15)
                for axis in range(3):self.assertAlmostEqual(sum(row[axis] for row in result.forces),0.,delta=1e-15)

    def test_cartesian_and_affine_gradients_and_serialization(self):
        s=replace(system(),cell=None)
        h=1e-6
        for model in models():
            actual=evaluate(s,[model],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    positions=[list(row) for row in s.positions];positions[i][axis]+=sign*h
                    values.append(evaluate(replace(s,positions=positions),[model]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-10)
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):
                    positions=[tuple(x+sign*h*row[a] if axis==b else x for axis,x in enumerate(row)) for row in s.positions]
                    values.append(evaluate(replace(s,positions=positions),[model]).energy)
                self.assertAlmostEqual(actual.virial[index],-(values[1]-values[0])/(2*h),delta=5e-10)

    def test_periodic_images_arbitrary_ids_and_collinear_limits(self):
        s=system()
        wrapped=replace(s,positions=[tuple(a+b for a,b in zip(row,s.cell.cartesian((i-1,2-i,i%2))))
                                    for i,row in enumerate(s.positions)])
        ids=(100,-4,18,9)
        for model in models():
            mapped=replace(model,angles=[tuple(ids[i] for i in row[:-1])+(row[-1],) for row in model.angles])
            self.assertEqual(evaluate(replace(s,ids=ids),[mapped]),evaluate(s,[model]))
            first,second=evaluate(s,[model],virial=True),evaluate(wrapped,[model],virial=True)
            self.assertAlmostEqual(first.energy,second.energy,delta=4e-14)
            for a,b in zip(first.forces,second.forces):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=4e-14)
        for theta in (0.,pi):
            linear=State(range(3),(1.,)*3,((1.,0.,0.),(0.,)*3,((1. if theta==0. else -1.),0.,0.)),((0.,)*3,)*3)
            for cls in (CosineSquaredAngles,CosineDeltaAngles):
                for target in (0.,pi):
                    result=evaluate(linear,[cls(((0,1,2,1),),((1,.7,target),))])
                    self.assertEqual(result.forces,((0.,)*3,)*3)
            self.assertEqual(evaluate(linear,[FourierAngles(((0,1,2,1),),((1,.7,.2,.3,.4),))]).forces,((0.,)*3,)*3)
            with self.assertRaisesRegex(ValueError,'collinear'):
                evaluate(linear,[CosineDeltaAngles(((0,1,2,1),),((1,.7,1.8),))])
        # Below the source sine clamp, the native law still differentiates its energy.
        theta=1e-4
        near=replace(linear,positions=((1.,0.,0.),(0.,)*3,(cos(theta),sin(theta),0.)))
        model=CosineDeltaAngles(((0,1,2,1),),((1,.7,1.8),))
        self.assertAlmostEqual(evaluate(near,[model]).forces[0][1],.7*sin(theta-1.8),delta=3e-15)

    def test_invalid_coefficients_topology_and_zero_arms(self):
        for original in models():
            for angles in (((0,1,1,1),),((0,1,2,3),),((0,1,2,1),(2,1,0,2)),((0,True,2,1),)):
                with self.assertRaises(ValueError):replace(original,angles=angles)
            for coefficients in ((original.coefficients[0],)*2,((1,-1.,*original.coefficients[0][2:]),),
                ((1,float('nan'),*original.coefficients[0][2:]),),((1,True,*original.coefficients[0][2:]),),((1,.2),)):
                with self.assertRaises(ValueError):replace(original,coefficients=coefficients)
            with self.assertRaises(ValueError):evaluate(replace(system(),positions=((1.,)*3,)*4),[original])
            validate_topology(replace(original,angles=((0,1,2,1),),coefficients=original.coefficients+(tuple([9]+list(original.coefficients[0][1:])),)),4)
        for target in (-.1,pi+.1):
            for cls in (CosineSquaredAngles,CosineDeltaAngles):
                with self.assertRaises(ValueError):cls(((0,1,2,1),),((1,.2,target),))

    def test_constrained_analytic_angle_minima(self):
        from matterweave import MinimizationSettings,Rattle,minimize
        theta=.8
        s=State(range(3),(1.,2.,1.),((1.3,0.,0.),(0.,)*3,(.8*cos(theta),.8*sin(theta),0.)),((0.,)*3,)*3)
        constraints=Rattle(((0,1,1.3),(1,2,.8)),tolerance=1e-13)
        for cls,coefficients,target,energy in (
            (CosineSquaredAngles,((1,.7,1.8),),1.8,0.),
            (CosineDeltaAngles,((1,.7,1.8),),1.8,0.),
            (FourierAngles,((1,.7,.3,-.4,.6),),acos(1/6),.7*(.3-.4/6+.6*(2/36-1)))):
            result=minimize(s,[cls(((0,1,2,1),),coefficients)],MinimizationSettings(ftol=1e-8),constraints=constraints)
            self.assertTrue(result.converged,result.reason)
            self.assertAlmostEqual(result.evaluation.energy,energy,delta=2e-14)
            a,b=result.state.displacement(0,1),result.state.displacement(2,1)
            actual=acos(sum(x*y for x,y in zip(a,b))/(1.3*.8))
            self.assertAlmostEqual(actual,target,delta=3e-8)

    @skipUnless(np is not None,'requires arrays extra')
    def test_coefficient_import_and_embedded_protocol_continuation(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        for style,source,coeff in (('cosine_squared_angles','cosine/squared','1 .7 103'),
                ('cosine_delta_angles','cosine/delta','1 .7 103'),('fourier_angles','fourier','1 .7 .3 -.4 .6')):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';runfile=root/'run.json'
                data.write_text('Imported angles\n\n3 atoms\n1 angles\n1 atom types\n1 angle types\n'
                    '0 8 xlo xhi\n0 9 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n'
                    '\nAngle Coeffs # '+source+'\n\n'+coeff+'\n\nAtoms # full\n\n'
                    '1 1 1 0 1 1.8 1.1\n2 1 1 0 1.1 1 1\n3 1 1 0 2.2 1.1 1\n\nAngles\n\n1 1 1 2 3\n')
                runfile.write_text(json.dumps(dict(version=1,system=dict(file=data.name),dt=.001,
                    potentials=[dict(style=style,topology='system',lammps_coefficients=source)],
                    stages=[dict(name='free',steps=3),dict(name='thermal',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                imported=read_lammps_data(data).typed_coefficients('Angles',source)
                if source!='fourier':self.assertAlmostEqual(imported[0][2],103*pi/180,delta=1e-15)
                else:self.assertEqual(imported,((1,.7,.3,-.4,.6),))
                wrong=json.loads(runfile.read_text())
                wrong['potentials'][0]['lammps_coefficients']='harmonic'
                runfile.write_text(json.dumps(wrong))
                with self.assertRaisesRegex(ValueError,'must match'):read_run(runfile)
                wrong['potentials'][0]['lammps_coefficients']=source
                runfile.write_text(json.dumps(wrong))
                frames=list(run_protocol(read_run(runfile),pressure=True))
                checkpoint=root/'restart.npz';save_checkpoint(checkpoint,frames[2])
                data.unlink();runfile.unlink()
                for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__=='__main__':
    import unittest
    unittest.main()
