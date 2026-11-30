"""Periodic improper torsions, inversion geometry and conservative gradients."""

from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (CVFFImpropers,UmbrellaImpropers,FourierImpropers,Cell,State,evaluate,
    Rattle,MinimizationSettings,minimize,read_lammps_data)
from matterweave.native import potential_from_spec,potential_spec,validate_topology

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State(range(5),(1.,2.,1.,2.,1.5),((2.,2.,2.),(3.1,2.1,2.2),(1.8,3.2,2.1),
        (1.3,1.2,2.8),(3.4,2.7,3.1)),((.01,.02,.03),(-.02,.01,.01),(.03,-.02,.01),
        (-.01,.02,-.03),(.02,-.01,.03)),Cell((8.,9.,10.),(.4,-.3,.2)),types=(1,2,1,2,1))


def models():
    groups=((0,1,2,3,1),(4,3,2,1,2))
    return (CVFFImpropers(groups,((1,.7,-1,2),(2,.4,1,5))),
        UmbrellaImpropers(groups,((1,.7,.3),(2,.4,0.))),
        FourierImpropers(groups,((1,.7,.2,-.4,.6,0),(2,.4,.5,.2,-.3,1))))


def inversion_state(omega):
    return State(range(4),(1.,)*4,((0.,)*3,(1.,0.,0.),(0.,1.,0.),
        (-cos(omega)/sqrt(2),-cos(omega)/sqrt(2),sin(omega))),((0.,)*3,)*4)


class MolecularImpropers(TestCase):
    def test_independent_cvff_energies_and_angular_forces_all_multiplicities(self):
        for phi,sign,n in product((.1,.7,1.8,2.9),(-1,1),range(7)):
            s=State(range(4),(1.,)*4,((0.,1.,0.),(0.,)*3,(1.3,0.,0.),
                (1.3,cos(phi),sin(phi))),((0.,)*3,)*4)
            p=CVFFImpropers(((0,1,2,3,1),),((1,.7,sign,n),))
            result=evaluate(s,[p],virial=True)
            self.assertAlmostEqual(result.energy,.7*(1+sign*cos(n*phi)),delta=2e-15)
            torque=cos(phi)*result.forces[3][2]-sin(phi)*result.forces[3][1]
            self.assertAlmostEqual(torque,.7*sign*n*sin(n*phi),delta=3e-15)

    def test_independent_inversion_energies_torques_and_all_axes(self):
        for omega in (.1,.7,1.4,1.8,2.7):
            s=inversion_state(omega);direction=(sin(omega)/sqrt(2),sin(omega)/sqrt(2),cos(omega))
            for target in (0.,.4,pi/2,2.4):
                p=UmbrellaImpropers(((0,1,2,3,1),),((1,.7,target),))
                energy=.7*(1-cos(omega)) if target==0 else .35*((cos(omega)-cos(target))/sin(target))**2
                slope=.7*sin(omega) if target==0 else -.7*(cos(omega)-cos(target))*sin(omega)/sin(target)**2
                actual=evaluate(s,[p]);self.assertAlmostEqual(actual.energy,energy,delta=8e-16*max(1.,abs(energy)))
                self.assertAlmostEqual(sum(a*b for a,b in zip(actual.forces[3],direction)),-slope,delta=8e-16*max(1.,abs(slope)))
            p=FourierImpropers(((0,1,2,3,1),),((1,.7,.2,-.4,.6,0),))
            actual=evaluate(s,[p]);energy=.7*(.2-.4*cos(omega)+.6*cos(2*omega))
            slope=.7*(.4*sin(omega)-1.2*sin(2*omega))
            self.assertAlmostEqual(actual.energy,energy,delta=1e-15)
            self.assertAlmostEqual(sum(a*b for a,b in zip(actual.forces[3],direction)),-slope,delta=2e-15)
        s=system();single=FourierImpropers(((0,1,2,3,1),),((1,.7,.2,-.4,.6,0),))
        all_axes=replace(single,coefficients=((1,.7,.2,-.4,.6),))
        pieces=[replace(single,impropers=((*row,1),)) for row in ((0,1,2,3),(0,3,1,2),(0,2,3,1))]
        first,second=evaluate(s,[all_axes],virial=True),evaluate(s,pieces,virial=True)
        self.assertAlmostEqual(first.energy,second.energy,delta=2e-16)
        for a,b in zip(first.forces,second.forces):
            for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=8e-16*max(1.,abs(x)))

    def test_cartesian_nine_affine_derivatives_and_registration(self):
        s=replace(system(),cell=None);h=2e-6
        for p in models():
            actual=evaluate(s,[p],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            validate_topology(p,5)
            for i,axis in product(range(5),range(3)):
                values=[]
                for sign in (-2,-1,1,2):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                slope=(values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
                self.assertAlmostEqual(actual.forces[i][axis],-slope,delta=2e-9)
            indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-2,-1,1,2):
                    x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                slope=(values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
                self.assertAlmostEqual(actual.virial[indices[min(a,b),max(a,b)]],-slope,delta=4e-9)

    def test_ids_images_and_improper_center_order(self):
        s=system();ids=(100,-4,18,9,27)
        wrapped=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i-1,2-i,i%2)))) for i,row in enumerate(s.positions)))
        for p in models():
            named=replace(p,impropers=tuple(tuple(ids[i] for i in row[:-1])+(row[-1],) for row in p.impropers))
            self.assertEqual(evaluate(replace(s,ids=ids),[named]),evaluate(s,[p]))
            first,second=evaluate(s,[p],virial=True),evaluate(wrapped,[p],virial=True)
            self.assertAlmostEqual(first.energy,second.energy,delta=2e-13)
            for a,b in zip(first.forces,second.forces):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=6e-13)
        p=models()[1];self.assertEqual(p.impropers[1][:4],(4,3,2,1))
        p=replace(p,impropers=(p.impropers[0],))
        same=replace(p,impropers=((0,2,1,3,1),))
        self.assertEqual(evaluate(s,[p]),evaluate(s,[same]))
        reversed_center=replace(p,impropers=((3,2,1,0,1),))
        self.assertNotEqual(evaluate(s,[p]).energy,evaluate(s,[reversed_center]).energy)

    def test_constant_limits_smooth_even_forms_and_rejected_cusps(self):
        line=State(range(4),(1.,)*4,((0.,)*3,(1.,0.,0.),(2.,0.,0.),(3.,0.,0.)),((0.,)*3,)*4)
        for sign in (-1,1):
            p=CVFFImpropers(((0,1,2,3,1),),((1,.7,sign,0),))
            self.assertEqual(evaluate(line,[p]).energy,.7*(1+sign))
            self.assertEqual(evaluate(line,[p]).forces,((0.,)*3,)*4)
        self.assertEqual(evaluate(line,[FourierImpropers(((0,1,2,3,1),),((1,.7,.2,0.,0.),))]).energy,.7*.2*3)
        for cls,coeff in ((UmbrellaImpropers,(1,0.,.4)),(FourierImpropers,(1,0.,.2,.3,.4,1))):
            self.assertEqual(evaluate(line,[cls(((0,1,2,3,1),),(coeff,))]).forces,((0.,)*3,)*4)
        perpendicular=replace(line,positions=((0.,)*3,(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)))
        for p in (UmbrellaImpropers(((0,1,2,3,1),),((1,.7,pi/2),)),
                FourierImpropers(((0,1,2,3,1),),((1,.7,.2,0.,.6,0),))):
            self.assertEqual(evaluate(perpendicular,[p]).forces,((0.,)*3,)*4)
        cusp=UmbrellaImpropers(((0,1,2,3,1),),((1,.7,0.),))
        for s in (perpendicular,replace(perpendicular,positions=perpendicular.positions[:3]+((1.,-1.,0.),))):
            with self.assertRaisesRegex(ValueError,'hemisphere|cusp'):evaluate(s,[cusp])
        # The conservative derivative remains finite below the source sine clamp.
        omega=pi/2-1e-5;s=inversion_state(omega);actual=evaluate(s,[cusp])
        direction=(sin(omega)/sqrt(2),sin(omega)/sqrt(2),cos(omega))
        self.assertAlmostEqual(sum(a*b for a,b in zip(actual.forces[3],direction)),-.7*sin(omega),delta=3e-15)
        with self.assertRaisesRegex(ValueError,'plane'):evaluate(line,[cusp])

    def test_invalid_coefficients_topology_and_singular_target(self):
        for p in models():
            for topology in (((0,1,1,3,1),),((0,True,2,3,1),),((0,1,2,3,9),),
                    (p.impropers[0],p.impropers[0])):
                with self.assertRaises(ValueError):replace(p,impropers=topology)
            for row in ((1,-.1,*p.coefficients[0][2:]),(1,True,*p.coefficients[0][2:]),
                    (1,float('nan'),*p.coefficients[0][2:]),(1,.3)):
                with self.assertRaises(ValueError):replace(p,coefficients=(row,))
            with self.assertRaises(ValueError):evaluate(replace(system(),ids=(7,8,9,10,11)),[p])
        for row in ((1,.7,0,2),(1,.7,-1,7),(1,.7,-1,2.),(1,.7,True,2)):
            with self.assertRaises(ValueError):CVFFImpropers(((0,1,2,3,1),),(row,))
        for target in (-.1,pi,pi+.1,1e-300):
            with self.assertRaises(ValueError):UmbrellaImpropers(((0,1,2,3,1),),((1,.7,target),))
        with self.assertRaises(ValueError):FourierImpropers(((0,1,2,3,1),),((1,.7,.2,.3,.4,2),))

    def test_constrained_inversion_minimum(self):
        s=inversion_state(.7);p=UmbrellaImpropers(((0,1,2,3,1),),((1,.7,.4),))
        constraints=Rattle(((0,1,1.),(0,2,1.),(0,3,1.),(1,2,sqrt(2))),tolerance=1e-13)
        result=minimize(s,[p],MinimizationSettings(ftol=1e-8),constraints=constraints)
        self.assertTrue(result.converged,result.reason)
        self.assertAlmostEqual(result.evaluation.energy,0.,delta=2e-15)

    @skipUnless(np is not None,'requires arrays extra')
    def test_typed_import_deleted_files_and_protocol_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for style,source,coeff in (('cvff_impropers','cvff','1 .7 -1 5'),
                ('umbrella_impropers','umbrella','1 .7 25'),('fourier_impropers','fourier','1 .7 .2 -.4 .6 1')):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';path=root/'run.json'
                data.write_text('Typed improper input\n\n4 atoms\n1 impropers\n1 atom types\n1 improper types\n'
                    '0 8 xlo xhi\n0 9 ylo yhi\n0 10 zlo zhi\n\nImproper Type Labels\n\n1 inversion\n'
                    '\nMasses\n\n1 1\n\nImproper Coeffs # '+source+'\n\n'+coeff+'\n\nAtoms # full\n\n'
                    '1 1 1 0 2 2 2\n2 1 1 0 3.1 2.1 2.2\n3 1 1 0 1.8 3.2 2.1\n4 1 1 0 1.3 1.2 2.8\n'
                    '\nImpropers\n\n1 inversion 1 2 3 4\n')
                spec=dict(version=1,system=dict(file=data.name),dt=.001,potentials=[dict(style=style,
                    topology=dict(types=['inversion']),lammps_coefficients=source)],
                    stages=[dict(name='free',steps=3),dict(name='warm',steps=3,nvt=dict(temperature=.1,tdamp=.3))])
                path.write_text(json.dumps(spec));run=read_run(path)
                converted=read_lammps_data(data).typed_coefficients('Impropers',source)
                if source=='umbrella':self.assertAlmostEqual(converted[0][2],25*pi/180,delta=1e-15)
                if source=='cvff':self.assertEqual(converted,((1,.7,-1,5),))
                wrong=json.loads(path.read_text());wrong['potentials'][0]['lammps_coefficients']='harmonic'
                path.write_text(json.dumps(wrong))
                with self.assertRaisesRegex(ValueError,'must match'):read_run(path)
                frames=list(run_protocol(run,pressure=True));checkpoint=root/'saved.npz';save_checkpoint(checkpoint,frames[2])
                data.unlink();path.unlink();actual=list(restart(checkpoint,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-2)
                for a,b in zip(actual,frames[2:]):
                    for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.extended_energy,b.extended_energy)


if __name__=='__main__':
    import unittest
    unittest.main()
