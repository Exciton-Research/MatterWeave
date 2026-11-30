"""Independent Beck/Pirani/Wang-Frenkel laws, molecular work and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import hypot,nextafter,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Beck,Pirani,WangFrenkel,Cell,State,evaluate,RadialMixture,PeriodicImages,SpecialBonds,
    NoseHoover,IsotropicNPT,Langevin,read_lammps_data)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


STYLES={Beck:('beck',('amplitude','dispersion','core','alpha','beta')),Pirani:('lj/pirani',('alpha','beta','gamma','length','epsilon')),
    WangFrenkel:('wf/cut',('epsilon','sigma','nu','mu'))}


def models():
    return (Beck(1.2,.02,.675,2.1,.03,3.),Pirani(4.,8.,6.,1.1,.2,3.),WangFrenkel(.2,.9,2,3,2.8))


def oracle(p,r):
    """100 digit direct source equations and independently differentiated terms."""
    with localcontext() as ctx:
        ctx.prec=100;q=Decimal(r);zero=Decimal(0)
        if isinstance(p,Beck):
            A,B,a,alpha,beta=map(Decimal,(p.amplitude,p.dispersion,p.core,p.alpha,p.beta));rep=A*(-alpha*q-beta*q**6).exp();s=q*q+a*a;c=Decimal(2.709)+3*a*a
            energy=rep-B/s**3*(1+c/s) if B else rep
            force=rep*(alpha+6*beta*q**5)-B*q*(6/s**4+8*c/s**5) if B else rep*(alpha+6*beta*q**5)
            return float(energy),float(force)
        if isinstance(p,Pirani):
            a,b,m,length,e=map(Decimal,(p.alpha,p.beta,p.gamma,p.length,p.epsilon));x=q/length;n=a*x*x+b;gap=n-m;dn=2*a*q/length**2
            if not gap:
                L=x.ln();energy=-e*x**(-m)*(1+m*L);force=-e*m*x**(-m)*L/q*(m+L*a*x*x)
            else:
                first=e*m/gap*x**(-n);second=-e*n/gap*x**(-m);energy=first+second
                force=-(first*(-dn/gap-dn*x.ln()-n/q)+second*(dn/n-dn/gap-m/q))
            return float(energy),float(force)
        if not p.epsilon or r>=p.cutoff:return 0.,0.
        e,s,cut=map(Decimal,(p.epsilon,p.sigma,p.cutoff));nu,mu=p.nu,p.mu;Q=(cut/s)**(2*mu)
        A=2*nu*Q*((Decimal(1+2*nu))/(2*nu*(Q-1)))**(2*nu+1)
        u=(s/q)**(2*mu)-1;v=(cut/q)**(2*mu)-1
        return float(e*A*u*v**(2*nu)),float(e*A*2*mu/q*((u+1)*v**(2*nu)+2*nu*u*(v+1)*v**(2*nu-1)))


def write_data(path,p,s=None):
    s=system() if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start)
    style,fields=STYLES[type(p)];values=tuple(getattr(p,f) for f in fields)+(p.cutoff,)
    text=text[:start]+'PairIJ Coeffs # '+style+'\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in (a,b,*values)) for a,b in ((1,1),(1,2),(2,2)))+text[end:]
    path.write_text(text.replace('MOF-FF data','Radial pair data',1))


class SpecialRadialPhysics(TestCase):
    def test_independent_direct_energy_and_derivative_oracles(self):
        beck,pirani,wf=models()
        profiles=(beck,replace(beck,amplitude=-1.2,dispersion=-.02,core=-.675),replace(beck,alpha=0.,beta=0.),pirani,
            replace(pirani,alpha=0.,beta=12.),replace(pirani,alpha=0.,beta=6.),replace(pirani,alpha=4.,beta=2.,gamma=3.,length=1.),
            wf,replace(wf,nu=1,mu=1),replace(wf,nu=3,mu=2,cutoff=1.2))
        for p in profiles:
            for r in (.2,.5,.7,.9,1.,1.1,1.3,1.7,2.3,nextafter(p.cutoff,0.)):
                for a,b in zip(p.radial(r),oracle(p,r)):self.assertAlmostEqual(a,b,delta=8e-14*max(1.,abs(b)))

        p=Beck(amplitude=1e300,dispersion=0.,alpha=1.,beta=0.,cutoff=900.)
        for a,b in zip(p.radial(800.),oracle(p,800.)):self.assertAlmostEqual(a/b,1.,delta=5e-14)
        p=Beck(amplitude=1.,dispersion=0.,alpha=1e308,beta=0.,cutoff=3.)
        actual=p.radial(8e-306);expected=oracle(p,8e-306);self.assertEqual(actual[0],0.)
        self.assertAlmostEqual(actual[1]/expected[1],1.,delta=2e-13)

    def test_pirani_removable_exponent_limit_and_lj_equivalence(self):
        from matterweave import Mie
        p=Pirani(4.,2.,3.,1.,.2,3.)
        for r in (nextafter(.5,0.),.5,nextafter(.5,1.)):
            for a,b in zip(p.radial(r),oracle(p,r)):self.assertAlmostEqual(a,b,delta=4e-14)
        p=Pirani(0.,12.,6.,1.1,.2,3.);lj=Mie(.2,1.1*2**(-1/6),12.,6.,3.)
        for r in (.7,.9,1.1,1.5,2.9):
            for a,b in zip(p.radial(r),lj.radial(r)):self.assertAlmostEqual(a,b,delta=3e-13*max(1.,abs(b)))
        p=replace(p,alpha=4.,beta=8.);h=1e-5
        self.assertEqual(p.radial(p.length),(-p.epsilon,0.))
        curvature=-(p.radial(p.length+h)[1]-p.radial(p.length-h)[1])/(2*h)
        self.assertAlmostEqual(curvature,72*p.epsilon/p.length**2,delta=3e-7)

    def test_wang_frenkel_normalized_minimum_and_stable_cutoff(self):
        for nu,mu in product((1,2,3),(1,2,3)):
            p=WangFrenkel(.3,.9,nu,mu,1.2);a=p.radial(p.minimum);self.assertAlmostEqual(a[0],-.3,delta=3e-15)
            with localcontext() as ctx:
                ctx.prec=90;e,s,c=map(Decimal,(p.epsilon,p.sigma,p.cutoff));expected=c*((1+2*nu)/(1+2*nu*(c/s)**(2*mu)))**(Decimal(1)/(2*mu))
            self.assertAlmostEqual(p.minimum,float(expected),delta=3e-16)
            self.assertEqual(p.radial(p.cutoff),(0.,0.));r=nextafter(p.cutoff,0.)
            for x,y in zip(p.radial(r),oracle(p,r)):
                # Logarithms near -200 round the tiny tail within two exponent ulps.
                if y:self.assertAlmostEqual(x/y,1.,delta=8e-14)
                else:self.assertEqual(x,0.)

    def test_cartesian_nine_affine_derivatives_and_molecular_weights(self):
        s=system();h=2e-6;special=SpecialBonds(((0,1),(1,2)),(.2,.4,.7))
        for p in models():
            p=replace(p,special_bonds=special);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=3e-9)
            self.affine(p,s,a)

    def affine(self,p,s,a,h=2e-6):
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                values.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(values[1]-values[0])/(2*h),delta=4e-9)

    def test_primitive_images_against_independent_lattice_sum(self):
        s=State((81,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.7,)*3))
        for p in models():
            image=PeriodicImages(p);a=evaluate(s,(image,),virial=True);energy=0.;virial=[0.]*6
            for vector in product(range(-2,3),repeat=3):
                if vector==(0,0,0):continue
                w=s.cell.cartesian(vector);r=hypot(*w)
                if r>=p.cutoff:continue
                e,f=oracle(p,r);energy+=e/2
                for i,(first,second) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):virial[i]+=f*w[first]*w[second]/(2*r)
            self.assertEqual(a.forces,((0.,)*3,));self.assertAlmostEqual(a.energy,energy,delta=3e-15)
            for x,y in zip(a.virial,virial):self.assertAlmostEqual(x,y,delta=4e-15)
            self.affine(image,s,a)

    def test_defined_core_limits_imports_domains_and_serialization(self):
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        for p in models():
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            inactive=replace(p,amplitude=0.,dispersion=0.) if isinstance(p,Beck) else replace(p,epsilon=0.)
            self.assertEqual(evaluate(s,(inactive,)).energy,0.)
            with self.assertRaises(ValueError):evaluate(s,(p,))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'system.data';write_data(path,p);rows=read_lammps_data(path).radial_pairs(STYLES[type(p)][0]);table=RadialMixture(rows)
                self.assertEqual(evaluate(system(),(p,)),evaluate(system(),(table,)))
        if np is not None:
            for p,values in ((Beck(),dict(alpha=2.1,beta=.03)),(Pirani(),dict(alpha=4.1,epsilon=.2)),(WangFrenkel(),dict(epsilon=.2,sigma=.9))):
                fields={name:np.float32(value) for name,value in values.items()};a=replace(p,**fields);b=replace(p,**{name:float(value) for name,value in fields.items()})
                self.assertEqual(a.radial(np.float32(1.1)),b.radial(float(np.float32(1.1))))
                self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(a)))),b)
        p=replace(models()[0],alpha=0.)
        self.assertAlmostEqual(evaluate(s,(p,)).energy,oracle(p,0.)[0],delta=2e-15)
        self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*2)
        for p,changes in ((Beck(),dict(alpha=-1.)),(Pirani(),dict(beta=0.)),(Pirani(),dict(gamma=0.)),(WangFrenkel(),dict(cutoff=1.)),(WangFrenkel(),dict(nu=0)),(WangFrenkel(),dict(mu=1.5)),(WangFrenkel(),dict(nu=True))):
            with self.assertRaises(ValueError):replace(p,**changes)


@skipUnless(np is not None,'requires arrays extra')
class SpecialRadialRuns(TestCase):
    def test_cutoff_modes_baths_finite_particles_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for base,mode in product(models(),('none','energy_shift','force_shift')):
                p=replace(base,cutoff_mode=mode)
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_protocol_forms_source_imports_and_deleted_sources(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary,p in product((False,True),models()):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';write_data(data,p);source=root/'run.json';params=dict(lammps_coefficients=STYLES[type(p)][0])
                entries=dict(radial_mixture=params) if dictionary else [dict(params,style='radial_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'saved.npz';save_checkpoint(saved,frames[2])
                for a,b in zip(restart(saved,steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
