"""Ordered cross-coupling, independent work, collinear limits and persistence."""

from dataclasses import replace
from itertools import product
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CrossAngles,Class2Angles,Cell,evaluate,read_lammps_data,NoseHoover,IsotropicNPT,Langevin
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_angle_extensions import system
from tests.test_gaussian_angles import write_data as gaussian_data,model as gaussian_model

try:
    import numpy as np
except ImportError:
    np=None


def model():return CrossAngles(((0,1,2,1),),((1,.4,.2,-.3,1.,1.3,.8),))


def write_data(path,p,s=None):
    gaussian_data(path,gaussian_model(),s);values=list(p.coefficients[0]);values[-1]*=180/pi
    text=path.read_text();start=text.index('Angle Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'Angle Coeffs # cross\n\n'+' '.join(format(v,'.17g') for v in values)+text[end:]
    a,b,c,label=p.angles[0]
    text=text.replace('\n1 1 1 2 3\n',f'\n1 {label} {a+1} {b+1} {c+1}\n')
    path.write_text(text.replace('Gaussian angle import','Bond-angle cross import',1))


class CrossAnglePhysics(TestCase):
    def test_class2_identity_analytic_energy_and_isotropic_work(self):
        for ss,left,right in ((.4,.2,-.3),(0.,.2,-.3),(.4,0.,0.),(-.4,-.2,.3)):
            p=replace(model(),coefficients=((1,ss,left,right,1.,1.3,.8),))
            q=Class2Angles(p.angles,((1,.8,0.,0.,0.),),bond_bond=((1,ss,1.,1.3),),bond_angle=((1,left,right,1.,1.3),))
            s=system();a,b=evaluate(s,(p,),virial=True),evaluate(s,(q,),virial=True)
            self.assertAlmostEqual(a.energy,-.01*ss+(.1*left-.1*right)*.3,delta=5e-16)
            self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
            for x,y in zip(a.forces,b.forces):
                for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=3e-15)
            work=ss*(1.1*(-.1)+1.2*.1)+(left*1.1+right*1.2)*.3
            self.assertAlmostEqual(sum(a.virial[:3]),-work,delta=8e-16)

    def test_cartesian_and_all_nine_affine_derivatives(self):
        p=model();s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6;a=evaluate(s,(p,),virial=True)
        for i,axis in product(range(3),range(3)):
            energies=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                energies.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-10)
        index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            energies=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=2e-10)

    def test_endpoint_order_winding_and_collinear_radial_limits(self):
        p=model();s=system();a=evaluate(s,(p,),virial=True)
        reverse=CrossAngles(((2,1,0,1),),((1,.4,-.3,.2,1.3,1.,.8),))
        b=evaluate(s,(reverse,),virial=True)
        self.assertAlmostEqual(a.energy,b.energy,delta=2e-17)
        for x,y in zip(a.forces,b.forces):
            for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=3e-17)
        shift=s.cell.cartesian((2,-1,3));x=(tuple(v+w for v,w in zip(s.positions[0],shift)),*s.positions[1:])
        self.assertAlmostEqual(evaluate(replace(s,positions=x),(p,)).energy,a.energy,delta=3e-16)
        collinear=replace(s,positions=((1.1,0.,0.),(0.,)*3,(1.2,0.,0.)))
        with self.assertRaisesRegex(ValueError,'collinear'):evaluate(collinear,(p,))
        radial=replace(p,coefficients=((1,.4,0.,0.,1.,1.3,.8),))
        result=evaluate(collinear,(radial,))
        self.assertAlmostEqual(result.energy,-.004,delta=2e-17)
        self.assertAlmostEqual(result.forces[0][0],.04,delta=5e-17)
        self.assertAlmostEqual(result.forces[2][0],-.04,delta=5e-17)

    def test_source_units_registration_and_invalid_rows(self):
        p=model()
        with TemporaryDirectory() as tmp:
            data=Path(tmp)/'molecule.data';write_data(data,p)
            rows=read_lammps_data(data).typed_coefficients('Angles','cross')
            for a,b in zip(rows[0],p.coefficients[0]):self.assertAlmostEqual(a,b,delta=3e-16)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with self.assertRaises(ValueError):replace(p,coefficients=((1,.4,.2),))
        with self.assertRaises(ValueError):replace(p,angles=((0,1,2,1),(2,1,0,1)))


@skipUnless(np is not None,'requires arrays extra')
class CrossAngleRuns(TestCase):
    def test_four_baths_point_sphere_body_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        p,s=model(),system()
        with TemporaryDirectory() as tmp:
            for geometry,control in product(({},dict(radii=(.2,)*3),dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)),
                    ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.0002,steps=8,pressure=True,**geometry,**control))
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_imported_protocol_both_forms_after_deletion(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';write_data(data,model())
                params=dict(topology='system',lammps_coefficients='cross')
                entries=dict(cross_angles=params) if dictionary else [dict(params,style='cross_angles')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
