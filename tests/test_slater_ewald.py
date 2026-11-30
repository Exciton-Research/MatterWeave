"""Fused Slater Ewald kernels, independent reciprocal composition and cell work."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,hypot,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SlaterEwald,Ewald,Cell,State,evaluate,PeriodicImages,SpecialBonds,ImageSpecialBonds,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_slater_coulomb import system,oracle as slater_oracle

try:
    import numpy as np
except ImportError:
    np=None



def model():return SlaterEwald(kmax=3)


def erfc_decimal(x):
    with localcontext() as ctx:
        ctx.prec=160;rootpi=Decimal('3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117067982148086513282306647093844609550582231725359408128481117450284102701938521').sqrt()
        if x<=8:
            term=x;total=x
            for n in range(1,1200):
                term*=-x*x/n;total+=term/(2*n+1)
                if abs(term)<Decimal('1e-145'):break
            return 1-2/rootpi*total
        term=Decimal(1);total=term
        for n in range(1,1500):
            next_term=term*-(2*n-1)/(2*x*x)
            if abs(next_term)>=abs(term):break
            total+=next_term;term=next_term
            if abs(term)<Decimal('1e-130'):break
        return (-x*x).exp()*total/(rootpi*x)


def real_oracle(p,r,weight=1.):
    with localcontext() as ctx:
        ctx.prec=140;q,l,a,w=map(Decimal,(r,p.decay_length,p.alpha,weight));rootpi=Decimal('3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117067982148086513282306647093844609550582231725359408128481117450284102701938521').sqrt()
        if not q:return float(w/l-2*a/rootpi),0.
        x=q/l;z=a*q;t=(-2*x).exp();screen=erfc_decimal(z);gauss=(-z*z).exp()
        energy=(screen-w*(1+x)*t-(1-w))/q
        force=(screen+2*z/rootpi*gauss-w*(1+2*x*(1+x))*t-(1-w))/(q*q)
        return float(energy),float(force)


class SlaterEwaldPhysics(TestCase):
    def test_high_precision_fused_kernel_overlap_and_small_real_tails(self):
        for length,alpha,weight in product((.2,1.,2.),(.3,.5),(0.,.3,1.)):
            p=SlaterEwald(length,alpha=alpha)
            for r in (0.,1e-10,.1,.7,1.5,3.,6.,30.):
                actual=p._real(r,weight);expected=real_oracle(p,r,weight)
                for a,b in zip(actual,expected):
                    if b and abs(b)>1e-50:self.assertAlmostEqual(a/b,1.,delta=2e-12)
                    else:self.assertAlmostEqual(a,b,delta=1e-50)
        p=SlaterEwald(.1,alpha=3.);e,f=p._real(3.)
        self.assertNotEqual(e,0.);self.assertNotEqual(f,0.)
        for a,b in zip((e,f),real_oracle(p,3.)):self.assertAlmostEqual(a/b,1.,delta=4e-14)

    def test_cartesian_and_nine_cell_changes_background_and_exclusions(self):
        s=system();h=2e-6
        for special,background in ((None,False),(SpecialBonds(((0,1),(1,2)),(0.,)*3,(.3,.6,.9)),False),(None,True)):
            p=replace(model(),special_bonds=special,neutralizing_background=background);state=replace(s,charges=(.3,-.2,.1,-.1)) if background else s;a=evaluate(state,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in state.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(state,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-10)
            dielectric_tests.DielectricPhysics.affine(self,p,state,a)

    def test_independent_point_ewald_composition_and_image_lattice(self):
        p=model();s=system();a=evaluate(s,(p,),virial=True);point=evaluate(s,(Ewald(p.cutoff,p.alpha,p.kmax,p.dielectric),),virial=True);energy=point.energy;forces=[list(row) for row in point.forces];virial=list(point.virial)
        for i in range(4):
            for j in range(i+1,4):
                delta=s.displacement(i,j);r=hypot(*delta)
                if r>=p.cutoff:continue
                x=r/p.decay_length;c=s.charges[i]*s.charges[j]/p.dielectric;t=exp(-2*x);energy-=c*(1+x)*t/r;f=-c*(1+2*x*(1+x))*t/r**2;addition=tuple(f*d/r for d in delta)
                for axis,v in enumerate(addition):forces[i][axis]+=v;forces[j][axis]-=v
                for index,(u,v) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):virial[index]+=delta[u]*addition[v]
        self.assertAlmostEqual(a.energy,energy,delta=3e-17)
        for x,y in zip(sum(a.forces,()),sum(map(tuple,forces),())):self.assertAlmostEqual(x,y,delta=3e-17)
        for x,y in zip(a.virial,virial):self.assertAlmostEqual(x,y,delta=1e-16)
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),charges=(.2,));p=replace(p,neutralizing_background=True);a=evaluate(s,(PeriodicImages(p),),virial=True);point=evaluate(s,(PeriodicImages(Ewald(p.cutoff,p.alpha,p.kmax,p.dielectric,True)),),virial=True);correction=0.
        for indices in product(range(-3,4),repeat=3):
            r=hypot(*(1.73*i for i in indices))
            if not r or r>=p.cutoff:continue
            x=r/p.decay_length;correction-=.5*.04*(1+x)*exp(-2*x)/r
        self.assertAlmostEqual(a.energy,point.energy+correction,delta=3e-17);self.assertLess(max(abs(v) for v in a.forces[0]),1e-22);dielectric_tests.DielectricPhysics.affine(self,PeriodicImages(p),s,a)

    def test_image_specific_exclusions_select_one_lattice_pair(self):
        s=State((0,1),(1.,)*2,((.2,.3,.4),(.8,.3,.4)),((0.,)*3,)*2,Cell((1.73,)*3),charges=(.2,-.2));p=model()
        full=evaluate(s,(PeriodicImages(p),),virial=True);special=ImageSpecialBonds(((0,1,0,0,0),),(0.,)*3,(.3,.6,.9));image=PeriodicImages(p,image_special_bonds=special);a=evaluate(s,(image,),virial=True)
        softened=slater_oracle(p,.6)[0];self.assertAlmostEqual(a.energy,full.energy+.7*.04*softened,delta=6e-17)
        dielectric_tests.DielectricPhysics.affine(self,image,s,a)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(image)))),image)

    def test_regular_overlap_charge_channel_serde_and_domains(self):
        p=model();s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2,Cell((8.,)*3),charges=(.2,-.2));a=evaluate(s,(p,),virial=True);self.assertAlmostEqual(a.energy,-.04,delta=2e-17);self.assertEqual(a.forces,((0.,)*3,)*2);self.assertEqual(a.virial,(0.,)*6)
        first=replace(p,special_bonds=SpecialBonds(((0,1),),(0.,)*3,(0.,)*3));second=replace(p,special_bonds=SpecialBonds(((0,1),),(1.,)*3,(0.,)*3));self.assertEqual(evaluate(s,(first,),virial=True),evaluate(s,(second,),virial=True));self.assertAlmostEqual(evaluate(s,(first,)).energy,0.,delta=2e-17)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for changes in (dict(kmax=True),dict(alpha=0.),dict(decay_length=0.),dict(search='other'),dict(neutralizing_background=1)):
            with self.assertRaises(ValueError):replace(p,**changes)
        with self.assertRaises(ValueError):evaluate(replace(s,charges=(.2,.2)),(p,))
        with self.assertRaises(ValueError):evaluate(replace(s,cell=None),(p,))


@skipUnless(np is not None,'requires arrays extra')
class SlaterEwaldRuns(TestCase):
    def test_numpy_scalars_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=SlaterEwald(np.float32(.9),alpha=np.float32(.5),kmax=np.int64(2),dielectric=np.float32(2.));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                    ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','charges','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_json_forms_and_exact_staged_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);s=system();params=dict(decay_length=.9,alpha=.5,kmax=2);entries=dict(slater_ewald=params) if dictionary else [dict(params,style='slater_ewald')]
                source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,box=s.cell.lengths,charges=s.charges,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
