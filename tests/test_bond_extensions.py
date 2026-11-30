"""Extended bonds, stable Gaussian tails, generalized cores and restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,log,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (GeneralizedFENEBonds,NonlinearBonds,ShiftedHarmonicBonds,CutShiftedHarmonicBonds,
    GaussianBonds,FENEBonds,State,Cell,evaluate,read_lammps_data)
from matterweave.bond_extensions import repulsive_nm
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate

try:
    import numpy as np
except ImportError:
    np=None


SCHEMAS={GeneralizedFENEBonds:('fene/nm','fene_nm_bonds'),NonlinearBonds:('nonlinear','nonlinear_bonds'),
    ShiftedHarmonicBonds:('harmonic/shift','shifted_harmonic_bonds'),
    CutShiftedHarmonicBonds:('harmonic/shift/cut','cut_shifted_harmonic_bonds'),GaussianBonds:('gaussian','gaussian_bonds')}


def system():
    return State(range(4),(1.,2.,1.,2.),((1.,2.,3.),(2.1,2.1,3.),(3.2,2.3,3.1),(4.4,2.2,3.2)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03),(-.01,-.02,.03)),Cell((10.,)*3),types=(1,2,1,2))


def models():
    bonds=((0,1,1),(1,2,1),(2,3,1))
    return (GeneralizedFENEBonds(bonds,((1,2.,2.4,.2,1.15,14.2,6.3),)),
        NonlinearBonds(bonds,((1,.4,1.1,.8),)),ShiftedHarmonicBonds(bonds,((1,.3,1.1,1.8),)),
        CutShiftedHarmonicBonds(bonds,((1,.3,1.1,1.8),)),
        GaussianBonds(bonds,((1,.2,((.3,.4,1.),(.2,.6,1.4))),)))


def reference_law(m,r):
    values=m.coefficients[0][1:]
    if type(m) is GeneralizedFENEBonds:
        k,maximum,depth,minimum,n,a=values;energy=-.5*k*maximum**2*log(1-(r/maximum)**2);force=-k*r/(1-(r/maximum)**2)
        if r<minimum:
            first,second=(minimum/r)**n,(minimum/r)**a
            energy+=depth/(n-a)*(a*first-n*second)+depth
            force+=depth*n*a/(n-a)/r*(first-second)
        return energy,force
    if type(m) is NonlinearBonds:
        depth,length,maximum=values;d=r-length;denominator=maximum**2-d*d
        return depth*d*d/denominator,-2*depth*d*maximum**2/denominator**2
    if type(m) is GaussianBonds:
        thermal,groups=values;weights=[a/(w*sqrt(pi/2))*exp(-2*((r-center)/w)**2) for a,w,center in groups]
        return -thermal*log(sum(weights)),-4*thermal*sum(weight*(r-center)/w**2 for weight,(a,w,center) in zip(weights,groups))/sum(weights)
    depth,length,cutoff=values
    if type(m) is CutShiftedHarmonicBonds and r>cutoff:return 0.,0.
    k=depth/(cutoff-length)**2
    return k*((r-length)**2-(cutoff-length)**2),-2*k*(r-length)


def write_data(path,m,s=None):
    s=system() if s is None else s;style,_=SCHEMAS[type(m)];values=list(m.coefficients[0][1:])
    if type(m) is GaussianBonds:values=[values[0],len(values[1]),*(v for row in values[1] for v in row)]
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    coefficients=' '.join(format(v,'.17g') for v in values)
    bonds='\n'.join(' '.join(map(str,(i+1,row[-1],row[0]+1,row[1]+1))) for i,row in enumerate(m.bonds))
    path.write_text('Extended bonds\n\n4 atoms\n2 atom types\n'+str(len(m.bonds))+' bonds\n1 bond types\n'
        '0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n2 2\n\n'
        'Bond Coeffs # '+style+'\n\n1 '+coefficients+'\n\nAtoms # full\n\n'+atoms+
        '\n\nVelocities\n\n'+velocities+'\n\nBonds\n\n'+bonds+'\n')


class ExtendedBondPhysics(TestCase):
    def test_manual_radial_energies_forces_and_serialization(self):
        for m,r in product(models(),(.8,1.1,1.4)):
            pair=replace(m,bonds=((0,1,1),));s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
            actual=evaluate(s,(pair,),virial=True);energy,force=reference_law(m,r)
            self.assertAlmostEqual(actual.energy,energy,delta=3e-14*max(1,abs(energy)))
            self.assertAlmostEqual(actual.forces[0][0],force,delta=3e-14*max(1,abs(force)))
            self.assertAlmostEqual(actual.virial[0],r*force,delta=3e-14*max(1,abs(force)))
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_nm_core_minimum_close_powers_and_standard_fene_limit(self):
        for n,m,r in product((12.,6.000000000001),(6.,),(.7,1.1*(1-1e-8),1.1*(1-1e-12))):
            energy,force=repulsive_nm(r,.4,1.1,n,m)
            with localcontext() as ctx:
                ctx.prec=90;dn,dm,dr,minimum,depth=map(Decimal.from_float,(n,m,r,1.1,.4))
                first=(dn*(minimum/dr).ln()).exp();second=(dm*(minimum/dr).ln()).exp()
                e=depth*(dm*first-dn*second)/(dn-dm)+depth
                f=depth*dn*dm/(dn-dm)/dr*(first-second)
            self.assertAlmostEqual(energy,float(e),delta=3e-14*max(1.,abs(float(e))))
            self.assertAlmostEqual(force,float(f),delta=3e-14*max(1.,abs(float(f))))
            if r>1.:self.assertAlmostEqual(energy/float(e),1.,delta=2e-12)
        s=system();sigma=1.;minimum=2**(1/6)*sigma
        p=GeneralizedFENEBonds(((0,1,1),(1,2,1)),((1,2.,2.4,.2,minimum,12.,6.),))
        a,b=evaluate(s,(p,)),evaluate(s,(FENEBonds(((0,1),(1,2)),2.,2.4,.2,sigma),))
        self.assertAlmostEqual(a.energy,b.energy,delta=1e-15)
        for first,second in zip(a.forces,b.forces):
            for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=5e-15)
        self.assertEqual(repulsive_nm(1.1,.4,1.1,12.,6.),(0.,0.))

    def test_cartesian_all_affine_gradients_and_image_shift(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for m in models():
            actual=evaluate(s,(m,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(m,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=2e-9)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(m,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=3e-9)
            x=list(s.positions);x[0]=tuple(a+b for a,b in zip(x[0],s.cell.vectors[1]))
            self.assertAlmostEqual(evaluate(replace(s,positions=x),(m,)).energy,actual.energy,delta=8e-15)

    def test_gaussian_far_tail_and_smooth_origin(self):
        p=GaussianBonds(((0,1,1),),((1,.2,((.3,.4,1.),)),))
        s=State((0,1),(1.,)*2,((50.,0.,0.),(0.,)*3),((0.,)*3,)*2)
        actual=evaluate(s,(p,));expected=-.2*log(.3/(.4*sqrt(pi/2)))+.4*(49/.4)**2
        self.assertAlmostEqual(actual.energy,expected,delta=2e-12)
        self.assertAlmostEqual(actual.forces[0][0],-.8*49/.4**2,delta=6e-14)
        origin=replace(s,positions=((0.,)*3,)*2)
        smooth=replace(p,coefficients=((1,.2,((.3,.4,0.),)),))
        self.assertEqual(evaluate(origin,(smooth,)).forces,((0.,)*3,)*2)
        with self.assertRaises(ValueError):evaluate(origin,(p,))

    def test_cutoff_reentry_domains_and_invalid_parameters(self):
        m=models()[3];p=replace(m,bonds=((0,1,1),))
        s=State((0,1),(1.,)*2,((1.9,0.,0.),(0.,)*3),((0.,)*3,)*2)
        self.assertEqual(evaluate(s,(p,)).energy,0.)
        self.assertLess(evaluate(replace(s,positions=((1.1,0.,0.),(0.,)*3)),(p,)).energy,0.)
        for model,r in ((models()[0],2.4),(models()[1],2.)):
            with self.assertRaises(ValueError):evaluate(replace(s,positions=((r,0.,0.),(0.,)*3)),(replace(model,bonds=((0,1,1),)),))
        for p in models():
            with self.assertRaises(ValueError):replace(p,bonds=((0,0,1),))
            with self.assertRaises(ValueError):replace(p,coefficients=((1,float('nan')),))
        with self.assertRaises(ValueError):GeneralizedFENEBonds(((0,1,1),),((1,2.,2.4,.2,1.,6.,6.),))
        with self.assertRaises(ValueError):GaussianBonds(((0,1,1),),((1,.2,()),))

    def test_arbitrary_ids_storage_order_and_bond_reversal(self):
        s=system();ids=(91,-7,204,18);order=(2,0,3,1)
        shuffled=replace(s,ids=tuple(ids[i] for i in order),masses=tuple(s.masses[i] for i in order),
            positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order),types=tuple(s.types[i] for i in order))
        for p in models():
            m=replace(p,bonds=tuple((ids[b],ids[a],t) for a,b,t in p.bonds));actual=evaluate(shuffled,(m,));expected=evaluate(s,(p,))
            self.assertAlmostEqual(actual.energy,expected.energy,delta=1e-15)
            for row,i in zip(actual.forces,order):
                for a,b in zip(row,expected.forces[i]):self.assertAlmostEqual(a,b,delta=1e-15)


@skipUnless(np is not None,'requires arrays extra')
class ExtendedBondRuns(TestCase):
    def test_all_models_geometries_baths_and_exact_restart(self):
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

    def test_import_and_deleted_file_protocol_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for m,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';source=root/'run.json';write_data(data,m)
                style,native=SCHEMAS[type(m)];coeffs=read_lammps_data(data).typed_coefficients('Bonds',style)
                params=dict(topology='system',lammps_coefficients=style)
                entries={native:params} if dictionary else [dict(params,style=native)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials[0],replace(m,coefficients=coeffs));data.unlink();source.unlink()
                frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
