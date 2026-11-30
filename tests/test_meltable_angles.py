"""Two-state bending, exact soft minimum, endpoint precision and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MeltableWormlikeAngles,Cell,CosineAngles,evaluate,read_lammps_data,
    NoseHoover,IsotropicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_angle_extensions import system
from tests.test_gaussian_angles import write_data as write_gaussian

try:
    import numpy as np
except ImportError:
    np=None


def model():return MeltableWormlikeAngles(((0,1,2,1),),((1,4.,.8,2.5,.7),))


def write_data(path,p,s=None):
    # Reuse the molecular geometry writer, then replace only its coefficient section.
    from tests.test_gaussian_angles import model as gaussian
    write_gaussian(path,gaussian(),s)
    text=path.read_text();start=text.index('Angle Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'Angle Coeffs # mwlc\n\n'+' '.join(map(str,p.coefficients[0]))+text[end:]
    path.write_text(text)


def decimal_reference(p,x):
    with localcontext() as ctx:
        ctx.prec=90;ctx.Emin=-9999999;ctx.Emax=9999999
        _,k1,k2,mu,temp=p.coefficients[0]
        a,b,m,t,v=map(Decimal.from_float,map(float,(k1,k2,mu,temp,x)))
        t*=Decimal.from_float(float(p.boltzmann))
        q=(-a*v/t).exp();qm=(-(m+b*v)/t).exp();q0=1+(-m/t).exp()
        return float(-t*((q+qm)/q0).ln()),float((a*q+b*qm)/(q+qm))


class MeltableBending(TestCase):
    def test_decimal_partition_sums_and_low_temperature_extremes(self):
        for mu,temp in ((2.5,.7),(-2.5,.7),(0.,1.),(1000.,.01),(-1000.,.01)):
            p=replace(model(),coefficients=((1,4.,.8,mu,temp),))
            for x in (0.,.1,.5,1.,2.):
                c=x-1.;s=max(0.,1-c*c)**.5
                actual=p._terms[0].radial(c,s);expected=decimal_reference(p,x)
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,delta=3e-14*max(1.,abs(b)))
        p=MeltableWormlikeAngles(((0,1,2,1),),((1,10000.,8000.,1000.,1.),))
        a,b=p._terms[0].radial(0.,1.),decimal_reference(p,1.)
        for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=2e-12)

    def test_equal_stiffness_cosine_identity_and_resolved_extended_endpoint(self):
        for mu in (-1000.,0.,1000.):
            p=replace(model(),coefficients=((1,3.4,3.4,mu,.01),))
            a,b=evaluate(system(),(p,),virial=True),evaluate(system(),(CosineAngles(((0,1,2),),3.4),),virial=True)
            self.assertAlmostEqual(a.energy,b.energy,delta=2e-15)
            for x,y in zip(a.forces,b.forces):
                for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=2e-15)
            energy,derivative=p._terms[0].radial(-1.,1e-12)
            self.assertAlmostEqual(energy/(3.4e-24/2),1.,delta=3e-16)
            self.assertEqual(derivative,3.4)
            self.assertEqual(p._terms[0].radial(-1.,0.)[0],0.)
        for options in (dict(boltzmann=0.),dict(coefficients=((1,4.,.8,2.5,0.),)),dict(coefficients=((1,4.,.8,2.5,-1.),))):
            with self.assertRaises(ValueError):replace(model(),**options)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model())))),model())

    def test_cartesian_all_affine_derivatives(self):
        p=model();s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6;a=evaluate(s,(p,),virial=True)
        for i,axis in product(range(3),range(3)):
            energies=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                energies.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-9)
        index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            energies=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=2e-9)


@skipUnless(np is not None,'requires arrays extra')
class MeltableRuns(TestCase):
    def test_four_baths_point_sphere_body_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s,p=system(),model()
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*3),dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                        potentials=(p,),dt=.0002,steps=8,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_source_coefficients_and_deleted_input_protocol_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';write_data(data,model())
                self.assertEqual(read_lammps_data(data).typed_coefficients('Angles','mwlc'),model().coefficients)
                params=dict(topology='system',lammps_coefficients='mwlc',boltzmann=.5)
                entries=dict(meltable_wormlike_angles=params) if dictionary else [dict(params,style='meltable_wormlike_angles')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials[0],replace(model(),boltzmann=.5))
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=root/'state.npz';save_checkpoint(checkpoint,frames[2])
                for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
