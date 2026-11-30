"""Independent water-star sums, molecular images and continued E3B runs."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,fsum,nextafter,log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import E3B,State,Cell,PeriodicImages,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests

try:
    import numpy as np
except ImportError:
    np=None


def system(count=3,wrapped=False):
    centers=((2.,2.,2.),(3.7,2.1,2.),(2.8,3.8,2.2),(4.6,3.8,2.4))[:count]
    offsets=((0.,0.,0.),(.3,.1,.2),(.3,-.3,.1))
    positions=tuple(tuple(a+b for a,b in zip(center,offset)) for center in centers for offset in offsets)
    if wrapped:positions=tuple(tuple(x+10 if i%3 and axis==0 else x for axis,x in enumerate(row)) for i,row in enumerate(positions))
    n=len(positions)
    return State(tuple(range(n)),(16.,1.,1.)*count,positions,tuple((.003*(i-2),-.002*i,.001) for i in range(n)),Cell((10.,)*3, (.3,.2,.1)),types=(1,2,2)*count)


def model(count=3,**kwargs):
    params=dict(ea=.3,eb=-.7,ec=.5,e2=.4,k3=1.2,k2=2.,switch=2.7,cutoff3=3.5,cutoff2=2.8)
    params.update(kwargs)
    return E3B(tuple((3*i,3*i+1,3*i+2) for i in range(count)),**params)


def oracle(p,s):
    """100-digit source-equivalent quadratic star sums, without periodic copies."""
    with localcontext() as ctx:
        ctx.prec=100;zero=Decimal(0);one=Decimal(1);two=Decimal(2)
        rows=p._indices(s);n=len(rows);f={};accept=[zero]*n;donate=[[zero,zero] for _ in rows];parts=[zero]*4
        k3,k2,rs,rc3,rc2=map(Decimal,(p.k3,p.k2,p.switch,p.cutoff3,p.cutoff2))
        for i,j in product(range(n),repeat=2):
            if i==j:continue
            d=tuple(map(Decimal,s.displacement(rows[i][0],rows[j][0])));r=sum(v*v for v in d).sqrt()
            if i<j and r<rc2:parts[0]+=Decimal(p.e2)*(-k2*r).exp()
            for h in range(2):
                d=tuple(map(Decimal,s.displacement(rows[i][0],rows[j][h+1])));r=sum(v*v for v in d).sqrt();v=zero
                if r<rc3:
                    u=(rc3-r)/(rc3-rs) if r>rs else one
                    v=(-k3*r).exp()*u*u*(3-two*u)
                f[i,j,h]=v;accept[i]+=v;donate[j][h]+=v
        for (i,j,h),v in f.items():
            parts[1]+=Decimal(p.ea)*v*(donate[j][1-h]-f[i,j,1-h])/two
            parts[2]+=Decimal(p.eb)*v*(accept[j]+sum(donate[i])-two*(f[j,i,0]+f[j,i,1]))/two
            parts[3]+=Decimal(p.ec)*v*(accept[i]-f[i,j,0]-f[i,j,1])/two
        return tuple(map(float,parts))


class E3BPhysics(TestCase):
    def test_dangling_hydrogens_switch_tail_and_unused_overlap(self):
        positions=((2.,2.,2.),(2.9,2.,2.),(2.,2.9,2.),(7.6,2.,2.),(6.7,2.,2.),(7.6,2.9,2.),(4.8,4.,2.),(4.8,3.1,2.),(5.7,4.,2.))
        s=replace(system(),positions=positions,cell=Cell((16.,)*3));p=model(e2=0.,k3=1.907,switch=5.,cutoff3=5.2,cutoff2=5.2)
        self.assertAlmostEqual(evaluate(s,(p,)).energy,fsum(oracle(p,s)),delta=3e-19)
        # Last representable point inside the cubic taper retains both tails.
        r=nextafter(p.cutoff3,0.);value,force=p._kernel(r)
        with localcontext() as ctx:
            ctx.prec=100;x,k,rc,rs=map(Decimal,(r,p.k3,p.cutoff3,p.switch));u=(rc-x)/(rc-rs);switch=u*u*(3-2*u);v=(-k*x).exp()*switch;f=(-k*x).exp()*(k*switch+6*u*(1-u)/(rc-rs))
        self.assertAlmostEqual(exp(value)/float(v),1.,delta=2e-14);self.assertAlmostEqual(exp(force)/float(f),1.,delta=2e-14)
        # An unused OH cusp cannot create a force in a two-water three-body term.
        s=replace(system(2),positions=((2.,2.,2.),(3.,2.,2.),(3.,3.,2.),(3.,2.,2.),(2.,2.,2.),(3.,3.,2.)))
        a=evaluate(s,(model(2,e2=0.),),virial=True);self.assertEqual(a.energy,0.);self.assertEqual(a.forces,((0.,)*3,)*6)
        s=replace(s,positions=((2.,)*3,)*6)
        self.assertEqual(evaluate(s,(model(2,e2=.4,k2=0.),)).energy,.4)
        with self.assertRaises(ValueError):evaluate(s,(model(2),))

    def test_independent_components_and_exact_two_water_limit(self):
        for count in (2,3,4):
            s=system(count);p=model(count);actual=p.components(s);expected=oracle(p,s)
            for x,y in zip(actual.values(),expected):self.assertAlmostEqual(x,y,delta=2e-16)
            self.assertAlmostEqual(evaluate(s,(p,)).energy,fsum(expected),delta=3e-16)
            if count==2:self.assertEqual(tuple(actual.values())[1:],(0.,0.,0.))
        p=model(2,ea=0.,eb=0.,ec=0.);s=system(2);a=evaluate(s,(p,));r=sum(d*d for d in s.displacement(0,3))**.5;expected=p.e2*exp(-p.k2*r)
        self.assertAlmostEqual(a.energy,expected,delta=3e-17);self.assertAlmostEqual(sum(f*f for f in a.forces[0])**.5,p.k2*expected,delta=3e-17)

    def test_cartesian_and_all_nine_cell_derivatives_of_every_term(self):
        s=system(4);h=2e-6
        for component in ('e2','ea','eb','ec','combined'):
            options={} if component=='combined' else {name:0. for name in ('e2','ea','eb','ec') if name!=component}
            p=model(4,**options);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(len(s.ids)),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-10)
            dielectric_tests.DielectricPhysics.affine(self,p,s,a)
            for axis in range(3):self.assertAlmostEqual(sum(row[axis] for row in a.forces),0.,delta=2e-16)

    def test_complete_images_molecular_wrapping_and_arbitrary_ids(self):
        s=system();wrapped=replace(s,positions=tuple(tuple(x+v for x,v in zip(row,s.cell.vectors[0])) if i%3 else row for i,row in enumerate(s.positions)));p=model()
        a=evaluate(s,(p,),virial=True);b=evaluate(wrapped,(p,),virial=True)
        self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
        for x,y in zip(sum(a.forces,()),sum(b.forces,())):self.assertAlmostEqual(x,y,delta=3e-16)
        ids=tuple(100+7*i for i in s.ids);remapped=replace(p,waters=tuple(tuple(ids[i] for i in row) for row in p.waters));self.assertEqual(a,evaluate(replace(s,ids=ids),(remapped,),virial=True))
        s=replace(system(1),cell=Cell((1.73,)*3),positions=((.2,.3,.4),(.5,.4,.6),(.5,0.,.5)));p=model(1);a=evaluate(s,(replace(p,images=True),),virial=True);b=evaluate(s,(PeriodicImages(p),),virial=True)
        self.assertEqual(a,b);self.assertNotEqual(a.energy,0.);dielectric_tests.DielectricPhysics.affine(self,replace(p,images=True),s,a)
        for axis in range(3):self.assertAlmostEqual(sum(row[axis] for row in a.forces),0.,delta=2e-14)
        # A supercell contains the same physical molecular stars as the primitive.
        positions=tuple(tuple(x+1.73*n for x,n in zip(row,shift)) for shift in product(range(3),repeat=3) for row in s.positions)
        large=State(tuple(range(len(positions))),(16.,1.,1.)*27,positions,((0.,)*3,)*len(positions),Cell((5.19,)*3),types=(1,2,2)*27);q=model(27,images=True)
        self.assertAlmostEqual(evaluate(large,(q,)).energy/27,a.energy,delta=2e-13)

    def test_presets_validation_extreme_products_and_serialization(self):
        s=system();self.assertEqual(E3B.waters_from_state(s),model().waters)
        for preset,units in product((2011,2015),('real','metal','si','cgs')):
            p=E3B.from_preset(model().waters,preset,units);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            self.assertEqual(potential_from_spec(dict(style='e3b',waters=p.waters,preset=preset,units=units)),p)
        for kwargs in (dict(k3=-1.),dict(switch=4.,cutoff3=3.),dict(images=1),dict(max_terms=True),dict(waters=((0,1,1),))):
            with self.assertRaises(ValueError):model(**kwargs) if 'waters' not in kwargs else E3B(**kwargs)
        with self.assertRaises(ValueError):E3B.waters_from_state(replace(s,types=(1,)*9))
        with self.assertRaises(ValueError):evaluate(s,(E3B(((100,101,102),)),))
        with self.assertRaises(ValueError):E3B.from_preset((),2008)
        with self.assertRaises(ValueError):evaluate(system(),(model(max_terms=1),))
        # The two kernel factors underflow individually, but their product with
        # a large coefficient has a finite nonzero energy and force.
        p=model(e2=0.,ea=1e300,eb=0.,ec=0.,k3=250.);a=evaluate(system(),(p,));expected=oracle(p,system())[1]
        self.assertNotEqual(expected,0.);self.assertAlmostEqual(a.energy/expected,1.,delta=3e-13)


@skipUnless(np is not None,'requires arrays extra')
class E3BRuns(TestCase):
    def test_arrays_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((10.,)*3));p=model(ea=np.float32(.3),max_terms=np.int64(100000))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*9),dict(semiaxes=((.2,.3,.4),)*9,angular_momenta=((.01,.02,.03),)*9)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_runfile_water_inference_and_preset_checkpoint(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);params=dict(oxygen_type=1,preset=2015,units='real');entries=dict(e3b=params) if dictionary else [dict(params,style='e3b')];source=root/'run.json'
                source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=[12.,12.,12.],potentials=entries,dt=.00001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
