"""Screened collision expressions, exact derivatives, units and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ExpressionPair,ChargeExpressionPair,SphereExpressionPair,RadialMixture,
    PeriodicImages,State,Cell,evaluate,SpecialBonds)
from matterweave.expressions import RadialExpression
from matterweave.native import potential_spec,potential_from_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_particle_expressions import system,write_data

try:
    import numpy as np
except ImportError:
    np=None


def decimal_zbl(zi,zj,r):
    with localcontext() as ctx:
        ctx.prec=80;zi,zj,r=map(Decimal.from_float,map(float,(zi,zj,r)))
        inverse=((zi.ln()*Decimal.from_float(.23)).exp()+(zj.ln()*Decimal.from_float(.23)).exp())/Decimal.from_float(.46850)
        energy=Decimal(0);force=Decimal(0)
        for c,d in ((.18175,3.19980),(.50986,.94229),(.28022,.40290),(.02817,.20162)):
            c,d=map(Decimal.from_float,(c,d));term=zi*zj/r*c*(-d*inverse*r).exp()
            energy+=term;force+=term*(d*inverse+1/r)
        return float(energy),float(force)


def model(kind='ordinary',mode='none',*,typed=False):
    cls={'ordinary':ExpressionPair,'charge':ChargeExpressionPair,'sphere':SphereExpressionPair}[kind]
    extra={'ordinary':'','charge':'+qi*qj/r','sphere':'+.05*(r-radi-radj)^2'}[kind]
    if not typed:return cls('zbl(6,8,r)'+extra,3.2,cutoff_mode=mode)
    return RadialMixture(tuple((a,b,cls(f'zbl({zi},{zj},r)'+extra,cutoff,cutoff_mode=mode))
        for a,b,zi,zj,cutoff in ((1,1,6,6,2.7),(1,2,6,8,3.2),(2,2,8,8,3.))))


class CollisionExpressionPhysics(TestCase):
    def test_independent_high_precision_screening_and_distance_chain_rule(self):
        for zi,zj,r in product((1.,6.,29.,92.),(1.,8.),(.02,.2,1.,3.,100.)):
            p=ExpressionPair('zbl(zi,zj,r)',150.,parameters=(('zi',zi),('zj',zj)))
            for actual,expected in zip(p.radial(r),decimal_zbl(zi,zj,r)):
                self.assertAlmostEqual(actual/expected,1.,delta=2e-13)
        p=ExpressionPair('zbl(6,8,r^2+.1)')
        for r in (.2,.7,1.3):
            energy,force=decimal_zbl(6,8,r*r+.1);actual=p.radial(r)
            self.assertAlmostEqual(actual[0],energy,delta=2e-14*energy)
            self.assertAlmostEqual(actual[1],force*2*r,delta=2e-14*force)

    def test_cartesian_and_nine_affine_derivatives_all_variants_and_shifts(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6),coul=(.8,.7,.5))
        for kind,mode in product(('ordinary','charge','sphere'),('none','energy_shift','force_shift')):
            p=replace(model(kind,mode,typed=True),special_bonds=special);actual=evaluate(s,(p,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=3e-10)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(p,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=6e-10)
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))

    def test_live_nuclear_inputs_are_held_fixed_in_the_radial_derivative(self):
        s=State((0,1),(1.,)*2,((1.,0.,0.),(0.,)*3),((0.,)*3,)*2,charges=(5.,7.),radii=(5.,7.))
        for p in (ChargeExpressionPair('zbl(qi+1,qj+1,r)'),SphereExpressionPair('zbl(radi+1,radj+1,r)')):
            result=evaluate(s,(p,));energy,force=decimal_zbl(6.,8.,1.)
            self.assertAlmostEqual(result.energy,energy,delta=3e-16)
            self.assertAlmostEqual(result.forces[0][0],force,delta=1e-15)

    def test_explicit_unit_conversion_and_primitive_image_work(self):
        for c,length in ((1.,1.),(14.399645,1.),(332.06371,1.),(230.7078669,.1)):
            p=ExpressionPair('C/L*zbl(6,8,r/L)',3.2*length,parameters=(('C',c),('L',length)))
            s=State((0,1),(1.,)*2,((1.2*length,0.,0.),(0.,)*3),((0.,)*3,)*2)
            result=evaluate(s,(p,));energy,force=decimal_zbl(6,8,1.2)
            self.assertAlmostEqual(result.energy,c/length*energy,delta=2e-13*max(1.,abs(result.energy)))
            self.assertAlmostEqual(result.forces[0][0],c/length**2*force,delta=2e-13*max(1.,abs(result.forces[0][0])))
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3))
        result=evaluate(s,(PeriodicImages(ExpressionPair('zbl(6,8,r)',2.8)),),virial=True)
        energy,force=decimal_zbl(6,8,2.)
        self.assertAlmostEqual(result.energy,3*energy,delta=3e-17);self.assertEqual(result.forces,((0.,)*3,))
        for value in result.virial[:3]:self.assertAlmostEqual(value,2*force,delta=5e-17)

    def test_domains_and_source_derivative_restrictions(self):
        for expression in ('zbl(6,8,0)','zbl(0,8,r)','zbl(-1,8,r)','zbl(6,8,-r)','zbl(r,8,r)'):
            with self.assertRaises(ValueError):ExpressionPair(expression).radial(1.)
        for expression in ('zbl(6,8)','zbl(6,8,r,1)'):
            with self.assertRaises(ValueError):ExpressionPair(expression)
        # Other expression families keep their existing function/name scope.
        with self.assertRaises(ValueError):RadialExpression('zbl(6,8,r)')
        self.assertEqual(RadialExpression('zbl*r',(('zbl',2.),)).at(1.,2.),(2.,2.))
        with self.assertRaises(ValueError):ExpressionPair('r',parameters=(('zbl',2.),))


@skipUnless(np is not None,'requires arrays extra')
class CollisionExpressionRuns(TestCase):
    def test_sphere_baths_and_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for kind in ('ordinary','charge','sphere'):
                p=model(kind,'force_shift',typed=True)
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,
                        angular_velocities=((.1,.2,.3),)*4,potentials=(p,),dt=.0002,steps=6,pressure=True,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','radii','angular_velocities','torques'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_deleted_imported_protocol_embeds_collision_formulas(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for kind in ('ordinary','charge','sphere'):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';source=root/'run.json'
                write_data(data,'sphere' if kind=='sphere' else 'charge',model(kind,typed=True))
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),
                    potentials=[dict(style='radial_mixture',lammps_coefficients={'ordinary':'lepton','charge':'lepton/coul','sphere':'lepton/sphere'}[kind],
                        cutoff_mode='force_shift')],dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
