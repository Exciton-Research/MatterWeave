"""Gaussian angular mixtures, stable logarithms, analytic forces and persistence."""

from dataclasses import replace
from decimal import Decimal, localcontext
from itertools import product
import json
from math import cos, log, pi, sin, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import (GaussianAngles, HarmonicAngles, Cell, State, evaluate,
    read_lammps_data, NoseHoover, IsotropicNPT, Langevin)
from matterweave.cell_basis import canonical_cell, rotate
from matterweave.native import potential_spec, potential_from_spec
from tests.test_angle_extensions import system

try:
    import numpy as np
except ImportError:
    np = None


def model():
    return GaussianAngles(((0,1,2,1),),((1,.4,((.0128,.375,80*pi/180),(.073,.148,123*pi/180))),))


def write_data(path, p, s=None):
    s=system() if s is None else s
    _,temperature,components=p.coefficients[0]
    values=(temperature,len(components),*(v for a,w,t in components for v in (a,w,t*180/pi)))
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    path.write_text('Gaussian angle import\n\n3 atoms\n2 atom types\n1 angles\n1 angle types\n'
        '0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n2 2\n\n'
        'Angle Coeffs # gaussian\n\n1 '+' '.join(format(v,'.17g') for v in values)+
        '\n\nAtoms # full\n\n'+atoms+'\n\nVelocities\n\n'+velocities+'\n\nAngles\n\n1 1 1 2 3\n')


def decimal_reference(p,theta):
    with localcontext() as ctx:
        ctx.prec=90;ctx.Emin=-9999999
        _,temperature,components=p.coefficients[0]
        scale=Decimal.from_float(float(temperature))*Decimal.from_float(float(p.boltzmann))
        root=(Decimal.from_float(pi)/2).sqrt();angle=Decimal.from_float(float(theta))
        total=Decimal(0);numerator=Decimal(0)
        for a,w,t in components:
            amplitude,width,target=map(Decimal.from_float,map(float,(a,w,t)))
            d=angle-target;g=amplitude/(width*root)*(-2*(d/width)**2).exp()
            total+=g;numerator+=g*d/width**2
        return float(-scale*total.ln()),float(4*scale*numerator/total)


class GaussianAnglePhysics(TestCase):
    def test_single_component_harmonic_identity_and_underflow(self):
        for width,temperature in ((.3,.4),(1e-4,.4),(.3,-.4),(.3,0.)):
            p=GaussianAngles(((0,1,2,1),),((1,temperature,((.02,width,1.2),)),))
            s=system(1.1);actual=evaluate(s,(p,),virial=True)
            if temperature>0:
                expected=evaluate(s,(HarmonicAngles(((0,1,2),),4*temperature/width**2,1.2),),virial=True)
                self.assertAlmostEqual(actual.energy,expected.energy-temperature*log(.02/(width*sqrt(pi/2))),delta=3e-9*max(1.,abs(actual.energy)))
                for a,b in zip(actual.forces,expected.forces):
                    for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-14*max(1.,abs(y)))
            energy,derivative=p._terms[0].angular(1.1)[:2]
            ref=decimal_reference(p,1.1)
            for x,y in zip((energy,derivative),ref):self.assertAlmostEqual(x,y,delta=3e-14*max(1.,abs(y)))
            if temperature==0.:self.assertEqual(actual.forces,((0.,)*3,)*3)

    def test_decimal_mixture_weights_and_parameter_scaling(self):
        p=model()
        for theta in (.1,.8,1.1,1.7,2.1,2.9):
            energy,derivative=p._terms[0].angular(theta)[:2]
            for a,b in zip((energy,derivative),decimal_reference(p,theta)):
                self.assertAlmostEqual(a,b,delta=2e-14*max(1.,abs(b)))
        amplitude=1e300;width=1e-10
        huge=GaussianAngles(((0,1,2,1),),((1,.4,((amplitude,width,1.1),)),))
        self.assertAlmostEqual(huge._terms[0].angular(1.1)[0],-.4*(log(amplitude)-log(width)-.5*log(pi/2)),delta=1e-13)
        scaled=replace(p,boltzmann=.002)
        a,b=evaluate(system(),(p,)),evaluate(system(),(scaled,))
        self.assertAlmostEqual(b.energy,.002*a.energy,delta=1e-17)
        for x,y in zip(b.forces,a.forces):
            for v,w in zip(x,y):self.assertAlmostEqual(v,.002*w,delta=1e-16)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)

    def test_cartesian_nine_affine_derivatives_and_periodic_images(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));p=model();h=1e-6
        a=evaluate(s,(p,),virial=True)
        for i,axis in product(range(3),range(3)):
            energies=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                energies.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=5e-9)
        index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            energies=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=5e-9)
        shift=s.cell.cartesian((2,-1,3));x=(tuple(v+w for v,w in zip(s.positions[0],shift)),*s.positions[1:])
        b=evaluate(replace(s,positions=x),(p,),virial=True)
        self.assertAlmostEqual(a.energy,b.energy,delta=3e-14)
        for x,y in zip(a.forces,b.forces):
            for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=5e-14)

    def test_collinear_stationary_limits_domains_and_immutable_components(self):
        for theta in (0.,pi):
            p=GaussianAngles(((0,1,2,1),),((1,.4,((.02,.3,theta),)),))
            s=replace(system(),positions=((1.1,0.,0.),(0.,)*3,((1.2 if theta==0 else -1.2),0.,0.)))
            self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*3)
            with self.assertRaisesRegex(ValueError,'collinear'):evaluate(s,(model(),))
        components=[[.02,.3,1.2]]
        p=GaussianAngles(((0,1,2,1),),[[1,.4,components]])
        components[0][0]=2.
        self.assertEqual(p.coefficients[0][2],((.02,.3,1.2),))
        for coeff in ((1,.4,()),(1,.4,((0.,.3,1.),)),(1,.4,((.1,0.,1.),)),(1,.4,((.1,.3),))):
            with self.assertRaises(ValueError):GaussianAngles(((0,1,2,1),),(coeff,))


@skipUnless(np is not None,'requires arrays extra')
class GaussianAngleRuns(TestCase):
    def test_point_sphere_body_baths_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s,p=system(),model()
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*3,angular_velocities=((.1,.2,.3),)*3),
                    dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                        dt=.0001,steps=8,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_imported_degree_centers_and_deleted_input_protocol_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';write_data(data,model())
                coefficients=read_lammps_data(data).typed_coefficients('Angles','gaussian')
                params=dict(topology='system',lammps_coefficients='gaussian',boltzmann=.5)
                entries=dict(gaussian_angles=params) if dictionary else [dict(params,style='gaussian_angles')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source)
                self.assertEqual(run.potentials[0],replace(model(),coefficients=coefficients,boltzmann=.5))
                self.assertEqual(coefficients[0][2][0][1],.375)
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                checkpoint=root/'saved.npz';save_checkpoint(checkpoint,frames[2])
                for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
