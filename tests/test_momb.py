"""MOMB pair calculus, damped tails, molecular imports and exact continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import MOMB,State,Cell,evaluate,RadialMixture,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


FIELDS=('depth','alpha','length','dispersion','radius')


def oracle(p,r):
    with localcontext() as ctx:
        ctx.prec=100;d,a,l,c,radius,scale,damping,q=map(Decimal,(p.depth,p.alpha,p.length,p.dispersion,p.radius,p.scale,p.damping,r));t=(-a*(q-l)).exp();e=d*(t*t-2*t);f=2*d*a*(t*t-t)
        if c and scale:
            profile=1/(1+(-damping*(q/radius-1)).exp());disp=scale*c/q**6*profile;e-=disp;f+=disp/q*(damping*q/radius*(1-profile)-6)
        return float(e),float(f)


def model():return MOMB()


def table(p=None):
    p=model() if p is None else p
    return RadialMixture(tuple((a,b,replace(p,depth=p.depth*(1+.1*(a+b-2)),radius=p.radius*(1+.05*(a+b-2)),cutoff=p.cutoff*(1.-.05*(a+b-2)))) for a,b in ((1,1),(1,2),(2,2))))


def write_data(path,p,s=None,special=None):
    s=replace(system(),charges=(0.,)*4) if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start)
    rows=tuple((a,b,*(getattr(child,name) for name in (*FIELDS,'cutoff'))) for a,b,child in p.pairs);text=text[:start]+'PairIJ Coeffs # momb\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in rows)+text[end:]
    if special is not None:
        text=text.replace('2 atom types',f'2 atom types\n{len(special.bonds)} bonds\n1 bond types').replace('\n\nAtoms','\n\nBond Coeffs # harmonic\n\n1 0 1\n\nAtoms')
        text+='\nBonds\n\n'+'\n'.join(f'{i+1} 1 {a+1} {b+1}' for i,(a,b) in enumerate(special.bonds))+'\n'
    path.write_text(text.replace('MOF-FF data','MOMB pair data',1))


class MOMBPhysics(TestCase):
    def test_independent_radial_law_damping_and_extreme_products(self):
        for p in (model(),replace(model(),scale=0.),replace(model(),damping=0.),replace(model(),depth=0.),replace(model(),alpha=0.),replace(model(),damping=1000.,depth=0.),replace(model(),radius=1e-309,damping=1e-308)):
            for r in (.1,.5,.9,1.1,1.5,1.8,2.5,3.5):
                for a,b in zip(p.radial(r),oracle(p,r)):
                    if b:self.assertAlmostEqual(a/b,1.,delta=5e-13)
                    else:self.assertEqual(a,0.)
        p=MOMB(0.,0.,0.,1e-300,1.,3.,1.,0.);self.assertAlmostEqual(p.radial(1e-50)[0]/oracle(p,1e-50)[0],1.,delta=5e-13)
        self.assertEqual(replace(model(),depth=0.,dispersion=0.).radial(0.),(0.,0.))

    def test_cartesian_and_nine_cell_changes_and_molecular_weights(self):
        s=system();h=2e-6;special=SpecialBonds(((0,1),(1,2)),(.3,.6,.9),(0.,0.,0.))
        for mode in ('none','energy_shift','force_shift'):
            p=replace(table(replace(model(),cutoff_mode=mode)),special_bonds=special);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-10)
            dielectric_tests.DielectricPhysics.affine(self,p,s,a)

    def test_complete_images_imports_serde_and_domains(self):
        p=model();s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3));a=evaluate(s,(PeriodicImages(p),),virial=True);self.assertEqual(a.forces,((0.,)*3,));dielectric_tests.DielectricPhysics.affine(self,PeriodicImages(p),s,a)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data';write_data(path,table(p));result=RadialMixture(read_lammps_data(path).radial_pairs('momb',scale=p.scale,damping=p.damping));self.assertEqual(result,table(p))
        with self.assertRaises(ValueError):p.radial(0.)
        for changes in (dict(radius=0.),dict(damping=-1.),dict(scale=True),dict(alpha=-1.)):
            with self.assertRaises(ValueError):replace(p,**changes)


@skipUnless(np is not None,'requires arrays extra')
class MOMBRuns(TestCase):
    def test_scalar_normalization_modes_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for mode in ('none','energy_shift','force_shift'):
                p=replace(model(),**{name:np.float32(getattr(model(),name)) for name in (*FIELDS,'scale','damping')},cutoff_mode=mode);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_json_forms_deleted_sources_and_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'system.data';write_data(path,table());params=dict(lammps_coefficients='momb',scale=.75,damping=20.);entries=dict(radial_mixture=params) if dictionary else [dict(params,style='radial_mixture')]
                source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file=path.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
