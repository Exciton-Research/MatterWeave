"""Polynomial bending, real Fourier frequencies, work and exact continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (QuarticAngles,MM3Angles,SimpleFourierAngles,CosinePeriodicAngles,
    Cell,evaluate,read_lammps_data,NoseHoover,IsotropicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_angle_extensions import system
from tests.test_gaussian_angles import write_data as gaussian_data,model as gaussian_model

try:
    import numpy as np
except ImportError:
    np=None


SCHEMAS={QuarticAngles:('quartic','quartic_angles'),MM3Angles:('mm3','mm3_angles'),
    SimpleFourierAngles:('fourier/simple','simple_fourier_angles')}


def models():
    angles=((0,1,2,1),)
    return (QuarticAngles(angles,((1,.8,.4,-.1,.07),)),MM3Angles(angles,((1,.4,.8),)),
        SimpleFourierAngles(angles,((1,.4,-.7,2.3),)))


def write_data(path,p,s=None):
    gaussian_data(path,gaussian_model(),s)
    values=list(p.coefficients[0]);style,_=SCHEMAS[type(p)]
    if type(p) is QuarticAngles:values[1]*=180/pi
    elif type(p) is MM3Angles:values[2]*=180/pi
    text=path.read_text();start=text.index('Angle Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'Angle Coeffs # '+style+'\n\n'+' '.join(format(v,'.17g') for v in values)+text[end:]
    path.write_text(text.replace('Gaussian angle import','Polynomial/Fourier angle import',1))


def decimal_polynomial(p,theta,*,source=False):
    with localcontext() as ctx:
        ctx.prec=90
        values=list(map(Decimal.from_float,map(float,p.coefficients[0][1:])))
        if type(p) is QuarticAngles:
            target,*coeffs=values
        else:
            k,target=values
            if source:
                coeffs=[k,k*Decimal.from_float(-.802141),k*Decimal.from_float(.183837),
                    k*Decimal.from_float(-.131664),k*Decimal.from_float(.237090)]
            else:
                force=[1.,-1.203211,.367674,-.3239159,.711270]
                coeffs=[2*k*Decimal.from_float(v)/Decimal(j+2) for j,v in enumerate(force)]
        d=Decimal.from_float(float(theta))-target
        energy=sum(a*d**(j+2) for j,a in enumerate(coeffs))
        derivative=sum(Decimal(j+2)*a*d**(j+1) for j,a in enumerate(coeffs))
        return float(energy),float(derivative)


class BendingPhysics(TestCase):
    def test_independent_polynomials_and_mm3_actual_force_integral(self):
        for p in models()[:2]:
            for theta in (.05,.4,.8,1.1,1.7,2.8,3.1):
                actual=p._terms[0].angular(theta)[:2];expected=decimal_polynomial(p,theta)
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,delta=3e-14*max(1.,abs(b)))
                h=1e-6
                gradient=(p._terms[0].angular(theta+h)[0]-p._terms[0].angular(theta-h)[0])/(2*h)
                self.assertAlmostEqual(gradient,actual[1],delta=2e-8)
        p=models()[1]
        self.assertGreater(abs(decimal_polynomial(p,2.8)[1]-decimal_polynomial(p,2.8,source=True)[1]),.01)

    def test_simple_fourier_real_frequencies_and_integer_polynomial_identity(self):
        for n,c in product((0.,.3,-1.2,2.,2.3,7.),(-1.,.3,1.)):
            p=SimpleFourierAngles(((0,1,2,1),),((1,.4,c,n),))
            for theta in (.1,.4,1.1,2.3,3.):
                result=evaluate(system(theta),(p,));expected=.4*(1+c*cos(n*theta))
                self.assertAlmostEqual(result.energy,expected,delta=3e-15)
                work=1.2*(-result.forces[2][0]*sin(theta)+result.forces[2][1]*cos(theta))
                self.assertAlmostEqual(work,.4*c*n*sin(n*theta),delta=1e-13)
        for n in range(1,9):
            p=SimpleFourierAngles(((0,1,2,1),),((1,.4,1.,n),))
            q=CosinePeriodicAngles(((0,1,2,1),),((1,.4*n*n/2,-(-1)**n,n),))
            a,b=evaluate(system(),(p,)),evaluate(system(),(q,))
            self.assertAlmostEqual(a.energy,b.energy,delta=2e-15)
            for x,y in zip(a.forces,b.forces):
                for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=3e-14)

    def test_endpoint_precision_and_differentiability(self):
        for n in (1.,2.,3.,7.):
            coefficient=-(-1)**int(n)
            p=SimpleFourierAngles(((0,1,2,1),),((1,.4,coefficient,n),))
            s=1e-12;energy,derivative=p._terms[0].radial(-1.,s)
            self.assertAlmostEqual(energy/(.2*n*n*s*s),1.,delta=4e-16)
            self.assertAlmostEqual(derivative/(.4*n*n),1.,delta=3e-16)
            self.assertEqual(p._terms[0].radial(-1.,0.)[0],0.)
        with self.assertRaisesRegex(ValueError,'fractional'):models()[2]._terms[0].radial(-1.,0.)
        for cls,coeff in ((QuarticAngles,(1,0.,.4,-.1,.07)),(MM3Angles,(1,.4,0.))):
            p=cls(((0,1,2,1),),(coeff,))
            s=replace(system(),positions=((1.1,0.,0.),(0.,)*3,(1.2,0.,0.)))
            self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*3)

    def test_cartesian_nine_affine_derivatives_winding_and_serialization(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for p in models():
            a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(3),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-9)
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    positions=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    energies.append(evaluate(replace(s,cell=cell,positions=positions),(p,)).energy)
                self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=3e-9)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            shift=s.cell.cartesian((2,-1,3));x=(tuple(v+w for v,w in zip(s.positions[0],shift)),*s.positions[1:])
            self.assertAlmostEqual(evaluate(replace(s,positions=x),(p,)).energy,a.energy,delta=2e-14)

    def test_source_coefficients_convert_only_equilibrium_angles(self):
        with TemporaryDirectory() as tmp:
            for p in models():
                data=Path(tmp)/'molecule.data';write_data(data,p)
                rows=read_lammps_data(data).typed_coefficients('Angles',SCHEMAS[type(p)][0])
                expected=p.coefficients[0]
                for a,b in zip(rows[0],expected):self.assertAlmostEqual(a,b,delta=3e-16)
        for cls,coeff in ((QuarticAngles,(1,.8,.4)),(MM3Angles,(1,.4,float('nan'))),(SimpleFourierAngles,(1,.4,1.))):
            with self.assertRaises(ValueError):cls(((0,1,2,1),),(coeff,))


@skipUnless(np is not None,'requires arrays extra')
class BendingRuns(TestCase):
    def test_baths_and_point_sphere_body_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for p,geometry,control in product(models(),({},dict(radii=(.2,)*3),dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)),
                    ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    potentials=(p,),dt=.0002,steps=8,pressure=True,**geometry,**control))
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_imported_protocol_both_forms_after_source_deletion(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for p,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';write_data(data,p)
                style,native=SCHEMAS[type(p)];params=dict(topology='system',lammps_coefficients=style)
                entries={native:params} if dictionary else [dict(params,style=native)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                checkpoint=root/'saved.npz';save_checkpoint(checkpoint,frames[2])
                for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
