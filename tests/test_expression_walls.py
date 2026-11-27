"""User formulas and outside-only wall laws against independent derivatives."""

import cmath
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ExpressionWall,OutsideHarmonicWall,PlanarWall,State,Cell,evaluate
from matterweave.expressions import RadialExpression
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


class ExpressionWalls(TestCase):
    def test_analytic_laws_definitions_parameters_and_shifts(self):
        formulas = (
            ('4*eps*((sig/r)^12-(sig/r)^6)',dict(method='lj126'),(('eps',.3),('sig',.7))),
            ('eps*(r-rc)^2',dict(method='harmonic'),(('eps',.3),)),
            ('depth*(a*a-2*a);a=exp(-alpha*(r-r0));r0=.9',dict(method='morse',length=.9,alpha=1.3),
             (('depth',.3),('alpha',1.3))))
        for (formula,settings,parameters),mode in product(formulas,('none','energy_shift','force_shift')):
            p = ExpressionWall(formula,parameters=parameters,cutoff_mode=mode)
            expected = PlanarWall(epsilon=.3,sigma=.7,cutoff_mode=mode,**settings)
            for r in (.4,.7,.9,1.1,2.1,2.49999):
                for a,b in zip(p.energy_force(r),expected.energy_force(r)):
                    self.assertAlmostEqual(a,b,delta=max(1e-14,abs(b)*1e-10))
        # Definitions may be reordered when they remain acyclic.
        p = ExpressionWall('a;a=b*b;b=r+1',cutoff_mode='none')
        self.assertEqual(p.energy_force(.5),(2.25,-3.))
        self.assertEqual(ExpressionWall('2',cutoff_mode='none').energy_force(.5),(2.,0.))
        self.assertEqual(ExpressionWall('r').energy_force(.5),(-2.,-1.))
        # Unused formulas are validated, but are not evaluated at runtime.
        self.assertEqual(ExpressionWall('r;unused=log(r-1)',cutoff_mode='none').energy_force(.5),(.5,-1.))

    def test_smooth_functions_against_complex_step_and_five_point_oracles(self):
        cases = dict(sqrt=cmath.sqrt,exp=cmath.exp,log=cmath.log,sin=cmath.sin,cos=cmath.cos,
            sec=lambda x:1/cmath.cos(x),csc=lambda x:1/cmath.sin(x),tan=cmath.tan,cot=lambda x:1/cmath.tan(x),
            asin=cmath.asin,acos=cmath.acos,atan=cmath.atan,sinh=cmath.sinh,cosh=cmath.cosh,tanh=cmath.tanh,
            expm1=lambda x:cmath.exp(x)-1,log1p=lambda x:cmath.log(1+x))
        r,h = .37,1e-25
        for name,oracle in cases.items():
            value,gradient = RadialExpression(name+'(r)').at(r,2.5)
            self.assertAlmostEqual(value,oracle(r).real,places=14,msg=name)
            self.assertAlmostEqual(gradient,oracle(r+1j*h).imag/h,places=13,msg=name)
        for name in ('erf','erfc'):
            oracle = getattr(math,name)
            h = 1e-4
            expected = (oracle(r-2*h)-8*oracle(r-h)+8*oracle(r+h)-oracle(r+2*h))/(12*h)
            value,gradient = RadialExpression(name+'(r)').at(r,2.5)
            self.assertEqual(value,oracle(r))
            self.assertAlmostEqual(gradient,expected,places=11)
        formula = RadialExpression('r^r+(-r)^3+pi*r+e')
        value,gradient = formula.at(r,2.5)
        self.assertAlmostEqual(value,r**r-r**3+math.pi*r+math.e,places=14)
        self.assertAlmostEqual(gradient,r**r*(math.log(r)+1)-3*r*r+math.pi,places=14)

    def test_nonsmooth_function_conventions_and_constant_subexpressions(self):
        for text,r,expected in (
            ('abs(r)',0.,(0.,1.)),('abs(r)',-.3,(.3,-1.)),
            ('min(r,2*r)',0.,(0.,2.)),('max(r,2*r)',0.,(0.,1.)),
            ('step(r)',0.,(1.,0.)),('delta(r)',0.,(1.,0.)),
            ('delta(r)',.3,(0.,0.)),('floor(r)',1.3,(1.,0.)),('ceil(r)',1.3,(2.,0.)),
            ('select(r,r^2,3*r)',0.,(0.,3.)),('select(r,r^2,3*r)',.3,(.09,.6)),
            ('sqrt(0)+r^0+0^r',.3,(1.,0.))):
            self.assertEqual(RadialExpression(text).at(r,2.5),expected)
        self.assertEqual(RadialExpression('rc*r').at(.3,2.5),(.75,2.5))

    def test_invalid_syntax_domains_and_no_code_execution(self):
        invalid = ('__import__("os")','r.__class__','[r][0]','(lambda x:x)(r)',
            'r if r>1 else 0','[x for x in r]','r&1','{"a":r}',
            'foo(r)','sin(r,r)','sin(x=r)','unknown','a;a=b;b=a','r;unused=unknown',
            'r;r=2','r;a=1;a=2','r;','1e309','9'*1000)
        for formula in invalid:
            with self.assertRaises(ValueError,msg=formula):
                ExpressionWall(formula)
        for formula,r in (('sqrt(r-1)',.5),('log(r)',0.),('1/(r-1)',1.),('exp(1000*r)',2.),('(-1)^r',.3),
                          ('sqrt(r^2)',0.),('(r^2)^.2',0.),('(-1)^(r^2)',0.)):
            with self.assertRaises(ValueError,msg=formula):
                RadialExpression(formula).at(r,2.5)
        # Finite energy at rc is sufficient for an energy-only shift.
        p = ExpressionWall('sqrt(rc-r)')
        self.assertAlmostEqual(p.energy_force(1.5)[0],1.)
        with self.assertRaises(ValueError):
            replace(p,cutoff_mode='force_shift')
        for parameters in ((('r',1.),),(('x',1.),('x',2.)),(('x',float('nan')),)):
            with self.assertRaises(ValueError):
                ExpressionWall('r',parameters=parameters)

    def test_outside_law_faces_cutoff_and_signed_work(self):
        for face in ('xlo','xhi','ylo','yhi','zlo','zhi'):
            axis,normal = 'xyz'.index(face[0]),1. if face.endswith('lo') else -1.
            x = [[2.,2.,2.] for _ in range(4)]
            for row,distance in zip(x,(.5,0.,-.3,-2.)):
                row[axis] = 2.+normal*distance
            s = State((7,19,41,59),(1.,)*4,x,[(0.,)*3]*4)
            p = OutsideHarmonicWall(face=face,position=2.,epsilon=.4,cutoff=1.)
            result = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(result.energy,.036,places=14)
            self.assertAlmostEqual(result.forces[2][axis],normal*.24,places=14)
            self.assertAlmostEqual(result.virial[axis],.072,places=14)
            for i in (0,1,3):
                self.assertEqual(result.forces[i],(0.,)*3)
            unbounded = replace(p,cutoff=None,virial_mode='position')
            result = evaluate(s,[unbounded],virial=True)
            self.assertAlmostEqual(result.energy,1.636,places=14)
            self.assertAlmostEqual(result.forces[3][axis],normal*1.6,places=14)
            h = 1e-5
            for i in (0,2,3):
                energies = []
                for sign in (-1,1):
                    moved = [list(row) for row in x]
                    moved[i][axis] += sign*h
                    energies.append(evaluate(replace(s,positions=moved),[unbounded]).energy)
                self.assertAlmostEqual(-(energies[1]-energies[0])/(2*h),result.forces[i][axis],delta=2e-10)
        p = OutsideHarmonicWall(epsilon=.4,cutoff=1.)
        self.assertGreater(p.energy_force(-.999999)[0],.39)
        self.assertEqual(p.energy_force(-1.),(0.,0.))
        self.assertEqual(potential_from_spec(potential_spec(p)),p)
        self.assertEqual(potential_from_spec(potential_spec(ExpressionWall('r^2'))),ExpressionWall('r^2'))
        for options in (dict(epsilon=-1.),dict(cutoff=0.),dict(face='bad')):
            with self.assertRaises(ValueError):
                OutsideHarmonicWall(**options)


@skipUnless(np is not None,'requires arrays extra')
class FormulaWallRuns(TestCase):
    def test_scalar_array_finite_bodies_and_pressure_restart(self):
        from matterweave import NoseHoover,AxisNPT,velocity_verlet
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        x,v = [(2.,2.,.6),(3.,3.,1.1)],[(.1,.2,.3),(-.2,.1,-.1)]
        cell = Cell((8.,8.,4.),periodic=(True,True,False))
        terms = [ExpressionWall('.1*(r-rc)^2'),OutsideHarmonicWall(position=1.,epsilon=.2)]
        for finite,bath in product(({},dict(radii=[.2,.3],angular_velocities=np.ones((2,3))*.1),
                                    dict(semiaxes=[(.2,.3,.4)]*2,angular_momenta=np.ones((2,3))*.01)),
                                   ({},dict(nvt=NoseHoover(.2,.2)),dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy')))):
            frames = list(periodic_md(x,v,cell,potentials=terms,dt=.0001,steps=6,pressure=True,**bath,**finite))
            if not bath and not finite:
                state = State(range(2),(1.,1.),x,v,cell)
                for (s,result),f in zip(velocity_verlet(state,terms,.0001,6),frames):
                    np.testing.assert_allclose(s.positions,f.positions,rtol=0.,atol=1e-15)
                    self.assertEqual(result.energy,f.potential_energy)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','npt_rates','angular_velocities','angular_momenta'):
                        if getattr(a,name) is not None:
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy)
                    self.assertEqual(a.extended_energy,b.extended_energy)

    def test_json_protocol_embeds_expression_and_unbounded_outside_wall(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        data = dict(version=1,positions=[(2.,2.,.6),(3.,3.,1.1)],velocities=[(.1,0.,0.),(0.,.1,0.)],
            box=[8.,8.,4.],periodic=[True,True,False],dt=.0001,
            potentials=[potential_spec(ExpressionWall('k*(r-rc)^2',parameters=(('k',.1),))),
                        potential_spec(OutsideHarmonicWall(position=1.,epsilon=.2))],
            stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.2)),
                    dict(name='pressure',steps=3,npt=dict(mode='axes',axes=['x','y'],couple='xy',temperature=.1,pressure=.001,tdamp=.2,pdamp=1.))])
        with TemporaryDirectory() as tmp:
            source,checkpoint = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(checkpoint,frames[2])
            source.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)
