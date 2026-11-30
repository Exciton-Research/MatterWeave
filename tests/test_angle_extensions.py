"""Periodic and shifted bending, exact shape limits and restricted poles."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,exp,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (CosinePeriodicAngles,CosineShiftAngles,CosineShiftExpAngles,CosineSquaredRestrictedAngles,
    State,Cell,evaluate,read_lammps_data)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate

try:
    import numpy as np
except ImportError:
    np=None


SCHEMAS={CosinePeriodicAngles:('cosine/periodic','cosine_periodic_angles'),
    CosineShiftAngles:('cosine/shift','cosine_shift_angles'),CosineShiftExpAngles:('cosine/shift/exp','cosine_shift_exp_angles'),
    CosineSquaredRestrictedAngles:('cosine/squared/restricted','cosine_squared_restricted_angles')}


def system(theta=1.1):
    return State(range(3),(1.,2.,1.),((3.1,2.,2.),(2.,2.,2.),(2.+1.2*cos(theta),2.+1.2*sin(theta),2.)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03)),Cell((10.,)*3),types=(1,2,1))


def models():
    angles=((0,1,2,1),)
    return (CosinePeriodicAngles(angles,((1,.4,-1,3),)),CosineShiftAngles(angles,((1,.4,.8),)),
        CosineShiftExpAngles(angles,((1,.4,.8,2.),)),CosineSquaredRestrictedAngles(angles,((1,.15,.8),)))


def reference_law(m,theta):
    values=m.coefficients[0][1:]
    if type(m) is CosinePeriodicAngles:
        k,b,n=values;sign=b*(-1)**n;return 2*k/n**2*(1-sign*cos(n*theta)),2*k/n*sign*sin(n*theta)
    if type(m) is CosineSquaredRestrictedAngles:
        k,target=values;d=cos(theta)-cos(target)
        return k*d*d/sin(theta)**2,-2*k*d/sin(theta)-2*k*cos(theta)*d*d/sin(theta)**3
    depth,target,*shape=values;delta=theta-target;a=shape[0] if shape else 0.;b=(1+cos(delta))/2
    if not a:return -depth*b,.5*depth*sin(delta)
    factor=depth/(exp(a)-1)
    return -factor*(exp(a*b)-1),.5*factor*a*exp(a*b)*sin(delta)


def write_data(path,m,s=None):
    s=system() if s is None else s;style,_=SCHEMAS[type(m)];values=list(m.coefficients[0][1:])
    if type(m) is not CosinePeriodicAngles:values[1]*=180/pi
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    coefficients=' '.join(format(v,'.17g') for v in values)
    path.write_text('Bending law import\n\n3 atoms\n2 atom types\n1 angles\n1 angle types\n'
        '0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n2 2\n\n'
        'Angle Coeffs # '+style+'\n\n1 '+coefficients+'\n\nAtoms # full\n\n'+atoms+
        '\n\nVelocities\n\n'+velocities+'\n\nAngles\n\n1 1 1 2 3\n')


class ExtendedAnglePhysics(TestCase):
    def test_manual_energy_and_endpoint_work(self):
        for m,theta in product(models(),(.2,.6,1.1,2.,2.8)):
            state=replace(system(theta),positions=((1.1,0.,0.),(0.,)*3,(1.2*cos(theta),1.2*sin(theta),0.)))
            result=evaluate(state,(m,),virial=True);energy,derivative=reference_law(m,theta)
            self.assertAlmostEqual(result.energy,energy,delta=2e-15)
            work=1.2*(-result.forces[2][0]*sin(theta)+result.forces[2][1]*cos(theta))
            self.assertAlmostEqual(work,-derivative,delta=2e-14)
            self.assertAlmostEqual(sum(result.virial[:3]),0.,delta=1e-14)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_periodic_all_signs_multiplicities_and_collinear_limits(self):
        s=system()
        for b,n in product((-1,1),range(1,9)):
            m=CosinePeriodicAngles(((0,1,2,1),),((1,.4,b,n),))
            for theta in (0.,.1,1.2,pi):
                state=system(theta)
                if theta==pi:state=replace(state,positions=(state.positions[0],state.positions[1],(.8,2.,2.)))
                actual=evaluate(state,(m,));energy,derivative=reference_law(m,theta)
                self.assertAlmostEqual(actual.energy,energy,delta=5e-16)
                if theta in (0.,pi):self.assertEqual(actual.forces,((0.,)*3,)*3)
        for coeffs in ((1,.4,0,3),(1,.4,1,0),(1,.4,1,2.5)):
            with self.assertRaises(ValueError):CosinePeriodicAngles(((0,1,2,1),),(coeffs,))

    def test_cartesian_all_affine_derivatives_and_molecular_image_shift(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for m in models():
            actual=evaluate(s,(m,),virial=True)
            for i,a in product(range(3),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(m,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=3e-10)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(m,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=4e-10)
            x=list(s.positions);x[0]=tuple(a+b for a,b in zip(x[0],s.cell.vectors[1]))
            self.assertAlmostEqual(evaluate(replace(s,positions=x),(m,)).energy,actual.energy,delta=2e-16)

    def test_shifted_cusps_restricted_poles_and_removable_limits(self):
        for m in models()[1:]:
            for theta in (0.,pi):
                state=replace(system(),positions=((3.1,2.,2.),(2.,2.,2.),(3.2 if theta==0. else .8,2.,2.)))
                with self.assertRaises(ValueError):evaluate(state,(m,))
                values=list(m.coefficients[0]);values[2]=theta;p=replace(m,coefficients=(tuple(values),))
                result=evaluate(state,(p,));self.assertEqual(result.forces,((0.,)*3,)*3)
                self.assertAlmostEqual(result.energy,0. if type(m) is CosineSquaredRestrictedAngles else -.4,delta=1e-16)
        # Retain transverse resolution when cos(theta) has rounded to one.
        m=replace(models()[-1],coefficients=((1,.15,0.),))
        s=State(range(3),(1.,)*3,((1.,0.,0.),(0.,)*3,(1.,1e-20,0.)),((0.,)*3,)*3)
        result=evaluate(s,(m,));self.assertAlmostEqual(result.energy,.15/4*1e-40,delta=1e-56)
        self.assertAlmostEqual(result.forces[2][1],-.15/2*1e-20,delta=1e-36)
        genuine=replace(m,coefficients=((1,.15,1e-8),))
        with self.assertRaises(ValueError):evaluate(replace(s,positions=((1.,0.,0.),(0.,)*3,(1.,0.,0.))),(genuine,))

    def test_exact_exponential_shapes_independent_decimal_reference(self):
        base=models()[2]
        for a,theta in product((0.,1e-14,-1e-14,.0005,-.0005,2.,-3.,1000.,-1000.),(.2,.8,1.2,2.6)):
            m=replace(base,coefficients=((1,.4,.8,a),));actual=evaluate(system(theta),(m,))
            with localcontext() as ctx:
                ctx.prec=80;depth=Decimal.from_float(.4);shape=Decimal.from_float(a);b=Decimal.from_float(cos((theta-.8)/2)**2)
                expected=-depth*b if not a else -depth*((shape*b).exp()-1)/(shape.exp()-1)
            self.assertAlmostEqual(actual.energy,float(expected),delta=2e-14)


@skipUnless(np is not None,'requires arrays extra')
class ExtendedAngleRuns(TestCase):
    def test_all_models_geometries_baths_and_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for m in models():
                for geometry in ({},dict(radii=(.2,)*3),dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),
                            dt=.0002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_import_and_deleted_file_protocol_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for m,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';source=root/'run.json';write_data(data,m)
                style,native=SCHEMAS[type(m)];coeffs=read_lammps_data(data).typed_coefficients('Angles',style)
                params=dict(topology='system',lammps_coefficients=style)
                entries={native:params} if dictionary else [dict(params,style=native)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials[0],replace(m,coefficients=coeffs));data.unlink();source.unlink()
                frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
