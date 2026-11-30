"""Independent pair calculus, mixed coefficients, images and continued ensembles."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (BornGaussian,Pedone,UhlenbeckFord,HarmonicRepulsion,State,Cell,evaluate,RadialMixture,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin,read_lammps_data)
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


STYLES={BornGaussian:('born/gauss',('amplitude','alpha','attraction','beta','center')),Pedone:('pedone',('depth','alpha','length','repulsion')),
    UhlenbeckFord:('ufm',('epsilon','sigma')),HarmonicRepulsion:('harmonic/cut',('stiffness',))}


def models():return BornGaussian(),Pedone(),UhlenbeckFord(.3,.9,3.),HarmonicRepulsion(.2,3.)


def oracle(p,r):
    with localcontext() as ctx:
        ctx.prec=120;x=Decimal(r)
        if isinstance(p,BornGaussian):
            a,alpha,b,beta,c=map(Decimal,(p.amplitude,p.alpha,p.attraction,p.beta,p.center));d=x-c;first=a*(-alpha*x).exp();second=b*(-beta*d*d).exp();e=first-second;f=alpha*first-2*beta*d*second
        elif isinstance(p,Pedone):
            d,a,c,b=map(Decimal,(p.depth,p.alpha,p.length,p.repulsion));t=(-a*(x-c)).exp();e=d*(t*t-2*t);f=2*d*a*(t*t-t)
            if b:e+=b/x**12;f+=12*b/x**13
        elif isinstance(p,UhlenbeckFord):
            e,s=map(Decimal,(p.epsilon,p.sigma));z=x*x/(s*s)
            if z<Decimal('1e-80'):
                # Core remainder is below the requested precision; avoid
                # subtracting two numbers indistinguishable at 120 digits.
                e,f=-e*z.ln(),2*e/x
            elif z>100:
                tail=(-z).exp();e,f=e*tail,2*e*x/(s*s)*tail
            else:
                t=(-z).exp();e,f=-e*(1-t).ln(),2*e*x/(s*s)*t/(1-t)
        else:
            k,c=map(Decimal,(p.stiffness,p.cutoff));e,f=(k*(c-x)**2,2*k*(c-x)) if x<c else (Decimal(0),Decimal(0))
        return float(e),float(f)


def table(p,mixing='geometric'):
    if isinstance(p,UhlenbeckFord):return p.mixture(((1,1,p.epsilon,p.sigma,p.cutoff),(2,2,.6*p.epsilon,1.2*p.sigma,.9*p.cutoff)),mixing=mixing,cutoff_mode=p.cutoff_mode)
    if isinstance(p,HarmonicRepulsion):return p.mixture(((1,1,p.stiffness,p.cutoff),(2,2,.6*p.stiffness,.9*p.cutoff)),mixing=mixing,cutoff_mode=p.cutoff_mode)
    return RadialMixture(tuple((a,b,replace(p,cutoff=p.cutoff if isinstance(p,BornGaussian) else p.cutoff*(1.-.05*(a+b-2)))) for a,b in ((1,1),(1,2),(2,2))))


def write_data(path,p,s=None,diagonal=False,special=None):
    s=replace(system(),charges=(0.,)*4) if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start);style,fields=STYLES[type(p.pairs[0][2])]
    lines=[]
    for a,b,child in p.pairs:
        if diagonal and a!=b:continue
        values=(a,) if diagonal else (a,b)
        values+=tuple(getattr(child,name) for name in (*fields,'cutoff'));lines.append(' '.join(format(v,'.17g') for v in values))
    section='Pair Coeffs' if diagonal else 'PairIJ Coeffs';text=text[:start]+section+' # '+style+'\n\n'+'\n'.join(lines)+text[end:]
    if special is not None:
        text=text.replace('2 atom types',f'2 atom types\n{len(special.bonds)} bonds\n1 bond types').replace('\n\nAtoms','\n\nBond Coeffs # harmonic\n\n1 0 1\n\nAtoms')
        text+='\nBonds\n\n'+'\n'.join(f'{i+1} 1 {a+1} {b+1}' for i,(a,b) in enumerate(special.bonds))+'\n'
    path.write_text(text.replace('MOF-FF data','Fluid radial data',1))


class FluidPhysics(TestCase):
    def test_independent_energies_derivatives_and_extreme_tails(self):
        profiles=(*models(),replace(models()[0],amplitude=-.7,attraction=-.2),replace(models()[0],alpha=0.,center=0.),replace(models()[1],repulsion=0.),UhlenbeckFord(1e300,1.,40.))
        for p in profiles:
            for r in (.01,.2,.5,.9,1.1,1.2,1.8,2.3,2.999999,30.):
                for a,b in zip(p.radial(r),oracle(p,r)):
                    if b:self.assertAlmostEqual(a/b,1.,delta=4e-13)
                    else:self.assertEqual(a,0.)
        for r in (1e-200,1e-160,1e-154,1e-10,1e-8):
            for a,b in zip(UhlenbeckFord().radial(r),oracle(UhlenbeckFord(),r)):self.assertAlmostEqual(a/b,1.,delta=8e-14)
        p=BornGaussian(1.,1e308,0.,0.,0.,1.);e,f=oracle(p,8e-306);self.assertEqual(e,0.);self.assertGreater(f,0.);self.assertAlmostEqual(p.radial(8e-306)[1]/f,1.,delta=2e-13)
        p=Pedone(0.,2.,1.,1e-300);self.assertAlmostEqual(p.radial(1e-25)[0],1.,delta=2e-13)

    def test_cartesian_and_all_nine_cell_changes(self):
        s=system();h=2e-6;special=SpecialBonds(((0,1),(1,2)),(.3,.6,.9),(0.,0.,0.))
        for p,mode in product(models(),('none','energy_shift','force_shift')):
            t=replace(table(replace(p,cutoff_mode=mode)),special_bonds=special);a=evaluate(s,(t,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(t,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-9)
            dielectric_tests.DielectricPhysics.affine(self,t,s,a)

    def test_source_mixing_and_explicit_overrides(self):
        for p,rule in product(models()[2:],('geometric','arithmetic','sixthpower')):
            t=table(p,rule);a,b=t._parameters[1,1],t._parameters[2,2];c=t._parameters[1,2]
            wa,wb=(a.sigma,b.sigma) if isinstance(p,UhlenbeckFord) else (a.cutoff,b.cutoff)
            strength=(a.epsilon*b.epsilon if isinstance(p,UhlenbeckFord) else a.stiffness*b.stiffness)**.5
            if rule=='sixthpower':strength*=2*wa**3*wb**3/(wa**6+wb**6)
            self.assertAlmostEqual(c.epsilon if isinstance(p,UhlenbeckFord) else c.stiffness,strength,delta=2e-16)
            if isinstance(p,UhlenbeckFord):
                override=p.mixture(((1,1,.3,.9,3.),(1,2,.7,1.1,2.),(2,2,.4,.8,2.5)),mixing=rule);self.assertEqual(override._parameters[1,2].epsilon,.7)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'system.data';write_data(path,t,diagonal=True);imported=RadialMixture(read_lammps_data(path).radial_pairs(STYLES[type(p)][0],mixing=rule));self.assertEqual(imported,t)
        for cls in (UhlenbeckFord,HarmonicRepulsion):
            with self.assertRaises(ValueError):cls.mixture(())
            with self.assertRaises(ValueError):cls.mixture(((1,2,.2,2.),))
            with self.assertRaises(ValueError):cls.mixture(((1,1,.2,2.),),mixing='other')

    def test_complete_images_serde_inactive_and_cusp_limits(self):
        primitive=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3));overlap=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        for p in models():
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            a=evaluate(primitive,(PeriodicImages(p),),virial=True);self.assertEqual(a.forces,((0.,)*3,));dielectric_tests.DielectricPhysics.affine(self,PeriodicImages(p),primitive,a)
            with self.assertRaises(ValueError):evaluate(overlap,(p,))
        for p in (BornGaussian(1.,0.,.3,2.,0.),Pedone(0.,1.,1.,0.),UhlenbeckFord(0.),HarmonicRepulsion(0.)):
            self.assertEqual(evaluate(overlap,(p,)).forces,((0.,)*3,)*2)
        self.assertEqual(Pedone(repulsion=0.).radial(1.1)[1],0.)
        for cls,kwargs in ((BornGaussian,dict(beta=-1.)),(Pedone,dict(repulsion=-1.)),(UhlenbeckFord,dict(sigma=0.)),(HarmonicRepulsion,dict(stiffness=True))):
            with self.assertRaises(ValueError):cls(**kwargs)


@skipUnless(np is not None,'requires arrays extra')
class FluidRuns(TestCase):
    def test_scalar_normalization_baths_shapes_modes_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for p,mode in product(models(),('none','energy_shift','force_shift')):
                fields=STYLES[type(p)][1];p=replace(p,**{field:np.float32(getattr(p,field)) for field in fields},cutoff_mode=mode);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_json_forms_imported_mixing_deleted_inputs_and_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for p,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'system.data';mixed=isinstance(p,(UhlenbeckFord,HarmonicRepulsion));write_data(path,table(p,'sixthpower'),diagonal=mixed);params=dict(lammps_coefficients=STYLES[type(p)][0])
                if mixed:params['mixing']='sixthpower'
                entries=dict(radial_mixture=params) if dictionary else [dict(params,style='radial_mixture')];source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file=path.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
