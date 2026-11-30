"""Quartic length laws, independent exponential energies and molecular imports."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import GromosBonds,QuarticExponentialBonds,HarmonicBonds,evaluate,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_angle_extensions import system
from tests.test_bonded_tables import write_data as table_data,model as table_model

try:
    import numpy as np
except ImportError:
    np=None


def models():return (GromosBonds(((0,1,1),),((1,.4,1.2),)),QuarticExponentialBonds(((0,1,1),),((1,1.2,.4,-.15,.12,.3,.7),)))
STYLES={GromosBonds:('gromos_bonds','gromos'),QuarticExponentialBonds:('quartic_exp_bonds','quartic/exp')}


def decimal_radial(p,r):
    with localcontext() as context:
        context.prec=100;q=Decimal(r);values=list(map(Decimal,p.coefficients[0][1:]));zero=Decimal(0)
        if isinstance(p,GromosBonds):
            k,reference=values;gap=q*q-reference*reference;energy=k*gap*gap;force=-4*k*q*gap
        else:
            reference,k2,k3,k4,amplitude,length=values;d=q-reference
            energy=k2*d*d+k3*d**3+k4*d**4;force=-2*k2*d-3*k3*d*d-4*k4*d**3
            if amplitude:
                exponential=amplitude*(-q/length).exp();energy+=exponential;force+=exponential/length
        return float(energy),float(force)


def write_data(path,p,s=None):
    table_data(path,table_model(False),s);text=path.read_text();start=text.index('Bond Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'Bond Coeffs # '+STYLES[type(p)][1]+'\n\n'+' '.join(format(v,'.17g') for v in p.coefficients[0])+text[end:]
    path.write_text(text)


class PolynomialBondTests(TestCase):
    def test_independent_polynomial_and_signed_exponential_oracles(self):
        profiles=(*models(),replace(models()[0],coefficients=((1,-.4,-1.2),)),
            replace(models()[1],coefficients=((1,-1.2,-.4,.15,-.12,-.3,-.7),)))
        for p,r in product(profiles,(0.,.2,.8,1.1,1.2,1.7,2.6)):
            for actual,expected in zip(p._terms[0].radial(r),decimal_radial(p,r)):
                self.assertAlmostEqual(actual,expected,delta=3e-14)
        p=models()[0]
        for r in (nextafter(1.2,0.),1.2,nextafter(1.2,2.)):
            for actual,expected in zip(p._terms[0].radial(r),decimal_radial(p,r)):
                if expected:self.assertLess(abs(actual/expected-1),5e-16)
                else:self.assertEqual(actual,0.)

    def test_stable_exponential_scaling_disabled_terms_and_zero_force_overlaps(self):
        for amplitude,length,r in ((1e300,1.,800.),(1e-300,-1.,800.),(-1e300,1.,800.)):
            p=QuarticExponentialBonds(((0,1,1),),((1,0.,0.,0.,0.,amplitude,length),))
            for actual,expected in zip(p._terms[0].radial(r),decimal_radial(p,r)):self.assertLess(abs(actual/expected-1),5e-14)
        p=QuarticExponentialBonds(((0,1,1),),((1,1e300,0.,0.,0.,0.,0.),))
        self.assertEqual(p._terms[0].radial(1e300),(0.,0.))
        state=system();state=replace(state,positions=(state.positions[1],*state.positions[1:]))
        for p in (models()[0],QuarticExponentialBonds(((0,1,1),),((1,0.,.4,.1,.2,0.,0.),))):
            self.assertEqual(evaluate(state,(p,)).forces,((0.,)*3,)*3)
        with self.assertRaises(ValueError):evaluate(state,(models()[1],))

    def test_harmonic_and_class2_limits(self):
        from matterweave import Class2Bonds
        s=system();gromos,quartic=models()
        k,reference=gromos.coefficients[0][1:]
        expanded=Class2Bonds(((0,1,1),),((1,reference,4*k*reference*reference,4*k*reference,k),))
        for p,expected in ((gromos,expanded),(replace(quartic,coefficients=((1,1.2,.4,0.,0.,0.,0.),)),HarmonicBonds(((0,1),),.8,1.2))):
            a,b=evaluate(s,(p,),virial=True),evaluate(s,(expected,),virial=True)
            self.assertAlmostEqual(a.energy,b.energy,delta=1e-16)
            for x,y in zip(a.forces,b.forces):
                for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=5e-16)

    def test_cartesian_all_affine_derivatives_and_winding(self):
        s=system();h=2e-6
        for p in models():
            a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(3),range(3)):
                energies=[]
                for sign in (-1,1):
                    positions=[list(row) for row in s.positions];positions[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=positions),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-10)
            index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=3e-10)
            wound=replace(s,positions=((s.positions[0][0]+10.,*s.positions[0][1:]),*s.positions[1:]))
            self.assertAlmostEqual(evaluate(wound,(p,)).energy,a.energy,delta=2e-15)

    def test_import_normalization_serde_and_domain_errors(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data'
            for p in models():
                write_data(path,p);rows=read_lammps_data(path).typed_coefficients('Bonds',STYLES[type(p)][1])
                self.assertEqual(rows,p.coefficients);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for p in models():
            with self.assertRaises(ValueError):replace(p,coefficients=((*p.coefficients[0],.2),))
        with self.assertRaises(ValueError):replace(models()[1],coefficients=((1,1.2,.4,.1,.2,1.,0.),))
        with self.assertRaises(ValueError):replace(models()[0],coefficients=((1,float('inf'),1.2),))
        with self.assertRaises(ValueError):models()[1]._terms[0].radial(1e300)


@skipUnless(np is not None,'requires arrays extra')
class PolynomialBondRuns(TestCase):
    def test_point_sphere_body_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for p in models():
                s=system()
                for geometry,control in product(({},dict(radii=(.2,)*3),dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                        dt=.0002,steps=8,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_imported_protocol_forms_and_deleted_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for p,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';write_data(data,p);style,source_style=STYLES[type(p)]
                params=dict(topology='system',lammps_coefficients=source_style);entries={style:params} if dictionary else [dict(params,style=style)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
