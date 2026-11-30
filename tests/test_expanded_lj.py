"""Expanded radial cores, source cutoff geometry, weights and continuation."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ExpandedLennardJones,ExpandedLennardJonesMixture,LennardJones,RadialMixture,
    PeriodicImages,ImageSpecialBonds,SpecialBonds,State,Cell,evaluate,read_lammps_data)
from matterweave.native import potential_spec,potential_from_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_mie import system

try:
    import numpy as np
except ImportError:
    np=None


COEFFICIENTS=((1,1,.4,.9,.1,2.7),(2,2,.7,1.1,-.15,3.2))


def model(rule='geometric',mode='none',override=False):
    rows=(*COEFFICIENTS,(1,2,.3,1.,.05,3.)) if override else COEFFICIENTS
    return ExpandedLennardJonesMixture(rows,mix=rule,cutoff_mode=mode)


def write_data(path,p,*,diagonal=True,state=None):
    s=system() if state is None else state
    coeff='\n'.join(' '.join(map(str,(a,*row) if diagonal else (a,b,*row))) for a,b,*row in p.coefficients)
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,q,*x))) for i,(t,q,x) in enumerate(zip(s.types,s.charges,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    path.write_text('Expanded LJ import\n\n4 atoms\n2 atom types\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n'
        '\nMasses\n\n1 1\n2 2\n\n'+('Pair Coeffs' if diagonal else 'PairIJ Coeffs')+' # lj/expand\n\n'+coeff+
        '\n\nAtoms # full\n\n'+atoms+'\n\nVelocities\n\n'+velocities+'\n')


class ExpandedPairPhysics(TestCase):
    def test_independent_shifted_coordinate_force_and_true_cutoff(self):
        for delta,mode,r in product((-.2,0.,.25),('none','energy_shift','force_shift'),(.8,1.2,2.4)):
            p=ExpandedLennardJones(.4,.8,delta,2.7,cutoff_mode=mode)
            def law(r):
                h=r-delta;power=(.8/h)**6
                return 1.6*(power*power-power),9.6/h*(2*power*power-power)
            energy,force=law(r)
            if mode!='none':
                e,f=law(p.cutoff);energy-=e
                if mode=='force_shift':energy+=(r-p.cutoff)*f;force-=f
            state=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
            actual=evaluate(state,(p,),virial=True)
            self.assertAlmostEqual(actual.energy,energy,delta=2e-14*max(1.,abs(energy)))
            self.assertAlmostEqual(actual.forces[0][0],force,delta=2e-14*max(1.,abs(force)))
            self.assertAlmostEqual(actual.virial[0],r*force,delta=2e-14*max(1.,abs(r*force)))
            self.assertEqual(p.cutoff,p.core_cutoff+p.delta)
        p=ExpandedLennardJones(.4,.8,.25,2.7,cutoff_mode='energy_shift')
        r=p.cutoff-1e-8;s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
        self.assertLess(abs(evaluate(s,(p,)).energy),1e-8)
        self.assertEqual(evaluate(replace(s,positions=((p.cutoff,0.,0.),(0.,)*3)),(p,)).energy,0.)

    def test_zero_expansion_matches_lj_and_all_source_mixing_rules(self):
        s=system();a=evaluate(s,(ExpandedLennardJones(.4,.9,0.,3.,cutoff_mode='energy_shift'),),virial=True)
        b=evaluate(s,(LennardJones(.4,.9,3.),),virial=True)
        self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
        for row,other in zip(a.forces,b.forces):
            for x,y in zip(row,other):self.assertAlmostEqual(x,y,delta=3e-15)
        for rule in ('geometric','arithmetic','sixthpower'):
            p=model(rule);child=p._table._parameters[1,2];a,b=COEFFICIENTS
            distance=lambda x,y:(x*y)**.5 if rule=='geometric' else (x+y)/2 if rule=='arithmetic' else ((x**6+y**6)/2)**(1/6)
            expected=(.4*.7)**.5
            if rule=='sixthpower':expected*=2*.9**3*1.1**3/(.9**6+1.1**6)
            self.assertAlmostEqual(child.epsilon,expected,delta=3e-16)
            self.assertEqual(child.delta,(.1-.15)/2)
            self.assertAlmostEqual(child.sigma,distance(.9,1.1),delta=1e-15)
            self.assertAlmostEqual(child.core_cutoff,distance(2.7,3.2),delta=1e-15)
            self.assertEqual(model(rule,override=True)._table._parameters[1,2].delta,.05)
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))

    def test_cartesian_and_all_affine_work_under_fractional_weights(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for mode in ('none','energy_shift','force_shift'):
            p=replace(model('arithmetic',mode),special_bonds=special);actual=evaluate(s,(p,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=2e-8)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(p,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=3e-8)

    def test_primitive_images_core_domain_and_radial_table_composition(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3));p=ExpandedLennardJones(.4,.8,.2,2.5)
        actual=evaluate(s,(PeriodicImages(p),),virial=True);energy,force=p.radial(2.)
        self.assertAlmostEqual(actual.energy,3*energy,delta=2e-17);self.assertEqual(actual.forces,((0.,)*3,))
        for value in actual.virial[:3]:self.assertAlmostEqual(value,2*force,delta=3e-17)
        excluded=PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),lj=(0.,)*3))
        self.assertAlmostEqual(evaluate(s,(excluded,)).energy,2*energy,delta=3e-17)
        for r in (.1,.2):
            with self.assertRaises(ValueError):p.radial(r)
        self.assertEqual(replace(p,epsilon=0.).radial(.1),(0.,0.))
        for params in (dict(core_cutoff=0.),dict(delta=-3.),dict(delta=1e16,core_cutoff=1.)):
            with self.assertRaises(ValueError):ExpandedLennardJones(**params)
        table=RadialMixture(((1,1,potential_spec(p)),));self.assertEqual(table.pairs[0][2],p)

    def test_source_diagonal_pairij_import_and_core_cutoff_fallbacks(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data'
            for diagonal in (False,True):
                p=model(override=not diagonal);write_data(path,p,diagonal=diagonal)
                for style in ('lj/expand','lj/expand/coul/long'):
                    self.assertEqual(ExpandedLennardJonesMixture(read_lammps_data(path).pair_coefficients(style)),p)
                lines=[];inside=False
                for line in path.read_text().splitlines():
                    if line.startswith('Pair'):inside=True
                    elif line.startswith('Atoms'):inside=False
                    elif inside and line.strip():line=line.rsplit(' ',1)[0]
                    lines.append(line)
                path.write_text('\n'.join(lines)+'\n')
                with self.assertRaises(ValueError):read_lammps_data(path).pair_coefficients('lj/expand')
                self.assertEqual(tuple(row[-1] for row in read_lammps_data(path).pair_coefficients('lj/expand',3.)),(3.,)*len(p.coefficients))


@skipUnless(np is not None,'requires arrays extra')
class ExpandedPairRuns(TestCase):
    def test_all_geometries_baths_and_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for p in (ExpandedLennardJones(.4,.9,.1,3.2,cutoff_mode='force_shift'),model(mode='force_shift')):
                for geometry in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),
                        dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                            dt=.0002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','radii','quaternions','angular_momenta','angular_velocities','torques'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_imported_protocol_both_json_forms_retains_core_cutoffs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';source=root/'run.json';p=model();write_data(data,p)
                params=dict(lammps_coefficients='lj/expand',cutoff_mode='energy_shift')
                entries=dict(expanded_lj_mixture=params) if dictionary else [dict(params,style='expanded_lj_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials,(replace(p,cutoff_mode='energy_shift'),))
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
