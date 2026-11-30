"""Independent soft-core Morse laws, activation joins, cell work and complete phase."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SoftCoreMorse,RadialMixture,PeriodicImages,SpecialBonds,State,Cell,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system
from tests.test_softcore_lj import continuation

try:
    import numpy as np
except ImportError:
    np=None


def oracle(p,r,precision=120,derivative=False):
    with localcontext() as ctx:
        ctx.prec=precision;D=Decimal;depth=D(p.depth);a=D(p.alpha);length=D(p.length);x=D(r);lam=D(p.activation);join=D(p.transition_activation);t=(-a*(x-length)).exp();b=-2*depth*(-2*a*length).exp()*((a*length).exp()-1)/3*(t**3);base=depth*(t*t-2*t);f=2*a*depth*(t*t-t)
        if derivative:return float(-b/(1-join) if lam>=join else (base+b)*p.exponent*(lam**(p.exponent-1) if p.exponent>1 else D(1))/join**p.exponent)
        if lam<join:
            scale=(lam/join)**p.exponent;return float((base+b)*scale),float((f+3*a*b)*scale)
        scale=(1-lam)/(1-join);return float(base+scale*b),float(f+3*a*b*scale)


def range_controls():
    return ((SoftCoreMorse(1e-300,1e180,1e-180),1e-200),(SoftCoreMorse(1e300,1e-200,1e200),1e-200),(SoftCoreMorse(1e300,1e-200,1e200),1e-210),(SoftCoreMorse(1e300,activation=1e-100),.1),(SoftCoreMorse(1e200,1000.,345.,1e-300,1000),.001))


class SoftCoreMorseLaw(TestCase):
    def test_independent_laws_and_activation_derivatives(self):
        for lam,n,alpha,length,r in product((0.,.1,.5,.9,1.),(1,2,4),(.1,1.,3.),(0.,1.,3.),(0.,.1,1.,3.)):
            p=SoftCoreMorse(.2,alpha,length,lam,n);expected=(*oracle(p,r),oracle(p,r,derivative=True))
            for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/max(1.,abs(b)),b/max(1.,abs(b)),delta=5e-16)
        for lam in (.1,.5,.95):
            p=SoftCoreMorse(.2,1.3,1.1,lam);h=1e-6
            for r in (.1,.7,1.5):
                self.assertAlmostEqual(p.radial(r)[1],-(p.radial(r+h)[0]-p.radial(r-h)[0])/(2*h),delta=3e-9);self.assertAlmostEqual(p.activation_derivative(r),(replace(p,activation=lam+h).radial(r)[0]-replace(p,activation=lam-h).radial(r)[0])/(2*h),delta=3e-9)

    def test_activation_join_overlap_and_invalid_parameters(self):
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((0.,)*3,)*2)
        for lam in (0.,.3,.9):
            p=SoftCoreMorse(activation=lam);self.assertEqual(p.radial(0.)[1],0.);self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*2)
        p=SoftCoreMorse(activation=1.)
        with self.assertRaisesRegex(ValueError,'overlapping'):evaluate(s,(p,))
        self.assertEqual(evaluate(s,(replace(p,depth=0.),)).energy,0.)
        p=SoftCoreMorse(activation=.9);self.assertEqual(p.activation_derivative(.7),oracle(p,.7,derivative=True));self.assertNotAlmostEqual(p.activation_derivative(.7),replace(p,activation=.9-1e-10).activation_derivative(.7))
        for r in (0.,.7,2.):
            self.assertAlmostEqual(p.radial(r)[0],replace(p,activation=.9-1e-10).radial(r)[0],delta=2e-9);self.assertAlmostEqual(p.radial(r)[1],replace(p,activation=.9-1e-10).radial(r)[1],delta=2e-9)
        for options in (dict(depth=-1.),dict(alpha=-1.),dict(length=-1.),dict(activation=-.1),dict(activation=1.1),dict(exponent=0),dict(exponent=1.5),dict(transition_activation=0.),dict(transition_activation=1.),dict(max_pairs=0)):
            with self.assertRaises(ValueError):SoftCoreMorse(**options)

    def test_dimensional_powers_and_complete_weighted_tiny_geometry(self):
        for p,r in range_controls():
            expected=(*oracle(p,r,2000),oracle(p,r,2000,True))
            for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/b if b else a,1. if b else 0.,delta=5e-16)
        s=State((0,1),(1.,1.),((0.,0.,0.),(1e-200,0.,0.)),((0.,)*3,)*2);p=SoftCoreMorse(1e-300,1e180,1e-180);a=evaluate(s,(p,),virial=True);b=evaluate(s,(RadialMixture(((1,1,p),)),),virial=True);self.assertEqual(a.energy,b.energy);self.assertEqual(a.forces,b.forces)

    def test_conservative_cell_work_molecular_tables_images_and_specs(self):
        s=replace(system(),types=(1,)*4);h=1e-6
        for mode,lam in product(('none','energy_shift','force_shift'),(.3,.95)):
            p=SoftCoreMorse(.2,1.3,1.1,lam,cutoff=3.5,cutoff_mode=mode);a=evaluate(s,(p,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][k],-(values[1]-values[0])/(2*h),delta=3e-10)
            for index,(x,y) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[x] if k==y else v for k,v in enumerate(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[index],-(values[1]-values[0])/(2*h),delta=3e-10)
            graph=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.3,.6,.9));table=RadialMixture(((1,1,p),),special_bonds=graph);a=evaluate(s,(replace(p,special_bonds=graph),));b=evaluate(s,(table,));self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
            for model in (p,table,PeriodicImages(p)):self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)


@skipUnless(np is not None,'NumPy is optional')
class SoftCoreMorseDynamics(TestCase):
    def test_shapes_ensembles_and_complete_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        s=system()
        for shape,bath in product(('point','sphere','body'),('nve','nvt','npt','langevin')):
            p=SoftCoreMorse(.2,1.3,1.1,.3,cutoff=3.5);extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};controls=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,719)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.001,steps=6,pressure=True,**extra,**controls))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=2)

    def test_deleted_protocol_and_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=system()
        for style,dictionary in product(('softcore_morse',),(False,True)):
            with TemporaryDirectory() as tmp:
                params=dict(depth=.2,alpha=1.3,length=1.1,activation=.3,cutoff=3.5);entries={style:params} if dictionary else [dict(params,style=style)];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=2,protocol=True)
