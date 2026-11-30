"""Additional proper torsions: manual laws, signed gradients and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,exp,pi,remainder,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MultiHarmonicDihedrals,NHarmonicDihedrals,QuadraticDihedrals,HelixDihedrals,
    CosineSquaredRestrictedDihedrals,CosineShiftExpDihedrals,State,Cell,evaluate,read_lammps_data)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate

try:
    import numpy as np
except ImportError:
    np=None


SCHEMAS={MultiHarmonicDihedrals:('multi/harmonic','multi_harmonic_dihedrals'),
    NHarmonicDihedrals:('nharmonic','nharmonic_dihedrals'),QuadraticDihedrals:('quadratic','quadratic_dihedrals'),
    HelixDihedrals:('helix','helix_dihedrals'),CosineSquaredRestrictedDihedrals:('cosine/squared/restricted','cosine_squared_restricted_dihedrals'),
    CosineShiftExpDihedrals:('cosine/shift/exp','cosine_shift_exp_dihedrals')}


def system(phi=.8):
    return State(range(4),(1.,2.,1.,2.),((2.,3.,2.),(2.,2.,2.),(3.,2.,2.),(3.,2.+cos(phi),2.+sin(phi))),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03),(-.01,-.02,.03)),Cell((10.,)*3),types=(1,2,1,2))


def models():
    topology=((0,1,2,3,1),)
    return (MultiHarmonicDihedrals(topology,((1,.2,-.3,.1,.4,-.15),)),
        NHarmonicDihedrals(topology,((1,.2,-.3,.1,.4,-.15,.07,-.02),)),
        QuadraticDihedrals(topology,((1,.4,-.3),)),HelixDihedrals(topology,((1,.3,.2,-.1),)),
        CosineSquaredRestrictedDihedrals(topology,((1,.15,1.1),)),
        CosineShiftExpDihedrals(topology,((1,.4,-.3,2.),)))


def reference_law(m,phi):
    values=m.coefficients[0][1:]
    if type(m) in (MultiHarmonicDihedrals,NHarmonicDihedrals):
        return sum(a*cos(phi)**i for i,a in enumerate(values)), -sin(phi)*sum(i*a*cos(phi)**(i-1) for i,a in enumerate(values) if i)
    if type(m) is QuadraticDihedrals:
        k,target=values;d=remainder(phi-target,2*pi);return k*d*d,2*k*d
    if type(m) is HelixDihedrals:
        a,b,c=values
        return a*(1-cos(phi))+b*(1+cos(3*phi))+c*(1+cos(phi+pi/4)),a*sin(phi)-3*b*sin(3*phi)-c*sin(phi+pi/4)
    if type(m) is CosineSquaredRestrictedDihedrals:
        k,target=values;d=cos(phi)-cos(target)
        return k*d*d/sin(phi)**2,-2*k*d/sin(phi)-2*k*cos(phi)*d*d/sin(phi)**3
    depth,target,a=values;b=(1+cos(phi-target))/2
    if not a:return -depth*b,depth/2*sin(phi-target)
    factor=depth/(exp(a)-1)
    return -factor*(exp(a*b)-1),.5*factor*a*exp(a*b)*sin(phi-target)


def write_data(path,m,s=None):
    s=system() if s is None else s;style,_=SCHEMAS[type(m)];values=list(m.coefficients[0][1:])
    if type(m) is NHarmonicDihedrals:values.insert(0,len(values))
    elif type(m) in (QuadraticDihedrals,CosineSquaredRestrictedDihedrals,CosineShiftExpDihedrals):values[1]*=180/pi
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    coefficients=' '.join(format(v,'.17g') for v in values)
    path.write_text('Proper torsion import\n\n4 atoms\n2 atom types\n1 dihedrals\n1 dihedral types\n'
        '0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n2 2\n\n'
        'Dihedral Coeffs # '+style+'\n\n1 '+coefficients+'\n\nAtoms # full\n\n'+atoms+
        '\n\nVelocities\n\n'+velocities+'\n\nDihedrals\n\n1 1 1 2 3 4\n')


class ProperTorsionPhysics(TestCase):
    def test_manual_energies_and_endpoint_work_both_handednesses(self):
        for m,phi in product(models(),(-2.4,-.7,.4,1.2,2.6)):
            actual=evaluate(system(phi),(m,),virial=True);energy,derivative=reference_law(m,phi)
            self.assertAlmostEqual(actual.energy,energy,delta=8e-16)
            work=-actual.forces[3][1]*sin(phi)+actual.forces[3][2]*cos(phi)
            self.assertAlmostEqual(work,-derivative,delta=4e-15)
            self.assertAlmostEqual(sum(actual.virial[:3]),0.,delta=1e-15)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_cartesian_all_affine_gradients_and_image_invariance(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for m in models():
            actual=evaluate(s,(m,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(m,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=4e-10)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(m,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=1e-9)
            x=list(s.positions);x[0]=tuple(a+b for a,b in zip(x[0],s.cell.vectors[1]))
            shifted=evaluate(replace(s,positions=x),(m,),virial=True)
            self.assertAlmostEqual(shifted.energy,actual.energy,delta=8e-16)

    def test_exponential_exact_small_shape_large_shape_and_limits(self):
        base=models()[-1]
        for a,phi in product((0.,1e-14,-1e-14,.0005,-.0005,2.,-3.,1000.,-1000.),(-1.2,-.3,.7,2.)):
            m=replace(base,coefficients=((1,.4,-.3,a),));actual=evaluate(system(phi),(m,))
            with localcontext() as ctx:
                ctx.prec=80;depth=Decimal.from_float(.4);shape=Decimal.from_float(a);b=Decimal.from_float(cos((phi+.3)/2)**2)
                expected=-depth*b if not a else -depth*((shape*b).exp()-1)/(shape.exp()-1)
            self.assertAlmostEqual(actual.energy,float(expected),delta=2e-14)
        for a in (0.,.0005,-.0005,1000.,-1000.):
            m=replace(base,coefficients=((1,.4,0.,a),))
            self.assertAlmostEqual(evaluate(system(0.),(m,)).energy,-.4,delta=2e-16)
            self.assertAlmostEqual(evaluate(system(pi),(m,)).energy,0.,delta=2e-16)

    def test_wrapped_quadratic_restricted_removable_limits_and_singularities(self):
        q=models()[2]
        self.assertAlmostEqual(evaluate(system(-pi+.1),(replace(q,coefficients=((1,.4,pi-.1),)),)).energy,.4*.2**2,delta=1e-16)
        with self.assertRaises(ValueError):evaluate(system(pi),(replace(q,coefficients=((1,.4,0.),)),))
        restricted=models()[4]
        for target in (0.,pi):
            m=replace(restricted,coefficients=((1,.4,target),));result=evaluate(system(target),(m,))
            self.assertEqual(result.energy,0.);self.assertEqual(result.forces,((0.,)*3,)*4)
        for phi in (0.,pi):
            with self.assertRaises(ValueError):evaluate(system(phi),(restricted,))
        # A target whose cosine rounds to one still has a genuine pole.
        for target,pole in ((1e-8,0.),(pi-1e-8,pi)):
            m=replace(restricted,coefficients=((1,.4,target),))
            with self.assertRaises(ValueError):evaluate(system(pole),(m,))
            self.assertAlmostEqual(evaluate(system(target),(m,)).energy,0.,delta=1e-16)
        for m in models():
            collinear=replace(system(),positions=((1.,0.,0.),(2.,0.,0.),(3.,0.,0.),(4.,0.,0.)))
            with self.assertRaises(ValueError):evaluate(collinear,(m,))
        constant=NHarmonicDihedrals(((0,1,2,3,1),),((1,.7),))
        self.assertEqual(evaluate(collinear,(constant,)).energy,.7)

    def test_arbitrary_ids_order_reversal_and_invalid_parameters(self):
        s=system();ids=(91,-7,204,18);order=(2,0,3,1)
        shuffled=replace(s,ids=tuple(ids[i] for i in order),masses=tuple(s.masses[i] for i in order),
            positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order),types=tuple(s.types[i] for i in order))
        for m in models():
            p=replace(m,dihedrals=((*ids[::-1],1),));actual=evaluate(shuffled,(p,));expected=evaluate(s,(m,))
            self.assertAlmostEqual(actual.energy,expected.energy,delta=1e-15)
            for row,i in zip(actual.forces,order):
                for a,b in zip(row,expected.forces[i]):self.assertAlmostEqual(a,b,delta=1e-15)
            for rows in (((0,1,2,2,1),),((0,1,2,3,2),),((0,1,2,3,1),(3,2,1,0,1))):
                with self.assertRaises(ValueError):replace(m,dihedrals=rows)
            with self.assertRaises(ValueError):replace(m,coefficients=((1,float('nan')),))
        with self.assertRaises(ValueError):QuadraticDihedrals(((0,1,2,3,1),),((1,-.1,0.),))


@skipUnless(np is not None,'requires arrays extra')
class ProperTorsionRuns(TestCase):
    def test_all_models_finite_geometry_baths_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for m in models():
                for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),
                            dt=.0002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_source_import_and_deleted_file_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for m,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';source=root/'run.json';write_data(data,m)
                style,native=SCHEMAS[type(m)];coeffs=read_lammps_data(data).typed_coefficients('Dihedrals',style)
                params=dict(topology='system',lammps_coefficients=style)
                entries={native:params} if dictionary else [dict(params,style=native)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials[0],replace(m,coefficients=coeffs))
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));path=root/'saved.npz'
                save_checkpoint(path,frames[2]);actual=list(restart(path,steps=None,pressure=True))
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
