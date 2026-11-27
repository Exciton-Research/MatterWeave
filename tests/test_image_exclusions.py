"""Nearest bare molecular corrections without excluding periodic replicas."""

from dataclasses import replace
from itertools import product
import json
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (PeriodicImages,Ewald,PPPM,DipoleEwald,DipoleCut,Coulomb,LennardJones,
    SpecialBonds,State,Cell,evaluate)
from matterweave.native import potential_spec,potential_from_spec
from matterweave.runfile import _parse
from matterweave.rotation import multiply

try:
    import numpy as np
except ImportError:
    np = None


def dimer(polar=False):
    return State((7,19),(1.,2.),((.2,.3,.4),(.4,.4,.5)),((0.,)*3,)*2,
        Cell((1.2,1.4,1.7),(.15,.1,.1)),charges=(.2,-.2),semiaxes=((.1,)*3,)*2 if polar else None)


def chain(polar=False):
    return State(range(4),(1.,2.,1.,2.),((.2,.3,.4),(.35,.32,.44),(.48,.45,.5),(.6,.52,.65)),
        ((.01,.02,.03),(-.01,-.02,-.03),(.02,.01,-.01),(-.02,-.01,.01)),
        Cell((1.2,1.4,1.7),(.15,.1,.1)),charges=(.4,-.2,-.3,.1),types=(1,1,1,1) if polar else (1,2,1,2),
        semiaxes=((.1,)*3,)*4 if polar else None)


class MolecularImageCorrections(TestCase):
    def test_charge_exclusion_is_one_bare_pair_not_all_replicas(self):
        s = dimer()
        bare = evaluate(s,[Coulomb(cutoff=.5)],virial=True)
        for cutoff,weight in product((.15,3.5),(0.,.25,1.)):
            inner = Ewald(cutoff=cutoff,alpha=1.3,kmax=5)
            full = evaluate(s,[PeriodicImages(inner)],virial=True)
            special = SpecialBonds(((7,19),),(0.,0.,0.),(weight,0.,.5))
            selected = evaluate(s,[PeriodicImages(replace(inner,special_bonds=special))],virial=True)
            self.assertAlmostEqual(selected.energy-full.energy,(weight-1.)*bare.energy,delta=2e-15)
            for first,second,third in zip(selected.forces,full.forces,bare.forces):
                for a,b,c in zip(first,second,third):
                    self.assertAlmostEqual(a-b,(weight-1.)*c,delta=2e-15)
            for a,b,c in zip(selected.virial,full.virial,bare.virial):
                self.assertAlmostEqual(a-b,(weight-1.)*c,delta=2e-15)
        # All Coulomb weights one leaves all electrostatic replicas intact,
        # independently of the graph's LJ weights.
        self.assertEqual(selected.energy,full.energy)

    def test_complete_multipole_bare_correction_and_embedded_spec(self):
        s = dimer(True)
        moments = ((1,.02,-.03,.04),)
        bare = evaluate(s,[DipoleCut(.5,moments)],virial=True)
        inner = DipoleEwald(3.5,moments,alpha=1.3,kmax=5)
        full = evaluate(s,[PeriodicImages(inner)],virial=True)
        for weight in (0.,.25,1.):
            p = PeriodicImages(replace(inner,special_bonds=SpecialBonds(((7,19),),(0.,)*3,(weight,0.,.5))))
            r = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(r.energy-full.energy,(weight-1.)*bare.energy,delta=2e-15)
            for name in ('forces','torques','virial','virial_lower'):
                a,b,c = getattr(r,name),getattr(full,name),getattr(bare,name)
                if name in ('forces','torques'):
                    a,b,c = sum(a,()),sum(b,()),sum(c,())
                for x,y,z in zip(a,b,c):
                    self.assertAlmostEqual(x-y,(weight-1.)*z,delta=3e-15)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)

    def test_molecular_force_and_cell_energy_derivatives(self):
        s = chain()
        special = SpecialBonds(((0,1),(1,2),(2,3)),(1.,)*3,(0.,.25,.5))
        # The 3.5 lattice shell is exactly on this cell's cutoff surface;
        # affine derivatives must avoid an unshifted truncation jump.
        p = PeriodicImages(Ewald(cutoff=3.53,alpha=1.3,kmax=5,special_bonds=special))
        r = evaluate(s,[p],virial=True)
        for i,axis in product(range(4),range(3)):
            energies = []
            for sign in (-1,1):
                x = [list(row) for row in s.positions]
                x[i][axis] += sign*1e-6
                energies.append(evaluate(replace(s,positions=x),[p]).energy)
            self.assertAlmostEqual(r.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=3e-9)
        for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energies = []
            for sign in (-1,1):
                h = sign*1e-6
                x = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.positions]
                vectors = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.cell.vectors]
                cell = Cell((vectors[0][0],vectors[1][1],vectors[2][2]),(vectors[1][0],vectors[2][0],vectors[2][1]))
                energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
            self.assertAlmostEqual(r.virial[k],-(energies[1]-energies[0])/2e-6,delta=3e-9)

    def test_top_level_inheritance_null_duplicate_and_finite_rejection(self):
        s = chain()
        top = dict(bonds=[[0,1],[1,2],[2,3]],coul=[0.,0.,.5],lj=[.1,.2,.3])
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,
            types=s.types,charges=s.charges,tilts=s.cell.tilts,special_bonds=top,
            potentials=[potential_spec(PeriodicImages(Ewald(cutoff=3.5))),potential_spec(LennardJones(0.,.1,.4))])
        data = json.loads(json.dumps(data))
        run = _parse(data)
        self.assertEqual(run.potentials[0].pair.special_bonds.coul,(0.,0.,.5))
        self.assertEqual(run.potentials[1].special_bonds.lj,(.1,.2,.3))
        # Parsing does not insert the inherited topology into caller input.
        self.assertIsNone(data['potentials'][0]['pair']['special_bonds'])
        data['potentials'][0]['pair']['special_bonds'] = dict(bonds=[[0,1]],coul=[0.,0.,.5],lj=[1.]*3)
        with self.assertRaisesRegex(ValueError,'top-level or per-interaction'):
            _parse(data)
        data['potentials'] = [potential_spec(PeriodicImages(Coulomb(cutoff=3.5)))]
        with self.assertRaisesRegex(ValueError,'top-level molecular exclusions'):
            _parse(data)

    def test_excluded_dipolar_energy_generates_force_torque_and_full_cell_work(self):
        s = chain(True)
        special = SpecialBonds(((0,1),(1,2),(2,3)),(1.,)*3,(0.,0.,.5))
        inner = DipoleEwald(3.53,((1,.02,-.03,.04),),alpha=1.3,kmax=5,special_bonds=special)
        p = PeriodicImages(inner)
        r = evaluate(s,[p],virial=True)
        for i,axis in product(range(4),range(3)):
            translations,rotations = [],[]
            for sign in (-1,1):
                x = [list(row) for row in s.positions]
                x[i][axis] += sign*1e-6
                translations.append(evaluate(replace(s,positions=x),[p]).energy)
                q = list(s.quaternions)
                turn = (cos(1e-6/2),)+tuple(sign*sin(1e-6/2) if a == axis else 0. for a in range(3))
                q[i] = multiply(turn,q[i])
                rotations.append(evaluate(replace(s,quaternions=q),[p]).energy)
            self.assertAlmostEqual(r.forces[i][axis],-(translations[1]-translations[0])/2e-6,delta=3e-9)
            self.assertAlmostEqual(r.torques[i][axis],-(rotations[1]-rotations[0])/2e-6,delta=3e-9)
        for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energies = []
            for sign in (-1,1):
                h = sign*1e-6
                x = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.positions]
                vectors = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.cell.vectors]
                cell = Cell((vectors[0][0],vectors[1][1],vectors[2][2]),(vectors[1][0],vectors[2][0],vectors[2][1]))
                energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
            work = r.virial[k] if k < 3 else r.virial_lower[k-3]
            self.assertAlmostEqual(work,-(energies[1]-energies[0])/2e-6,delta=3e-9)
        # Excluding charge-charge from a polar solver can still be composed
        # with a separate charge solver using the same molecular graph.
        split = evaluate(s,[PeriodicImages(replace(inner,include_charge_charge=False)),
            PeriodicImages(Ewald(cutoff=3.53,alpha=1.3,kmax=5,special_bonds=special))],virial=True)
        self.assertAlmostEqual(split.energy,r.energy,delta=2e-15)
        for name in ('forces','torques','virial','virial_lower'):
            first,second = getattr(split,name),getattr(r,name)
            if name in ('forces','torques'):
                first,second = sum(first,()),sum(second,())
            for a,b in zip(first,second):
                # Splitting the charge force changes the order in which
                # large screened/bare terms cancel in this compact chain.
                self.assertAlmostEqual(a,b,delta=5e-14)


@skipUnless(np is not None,'requires arrays extra')
class MolecularImageRuns(TestCase):
    def test_mesh_exclusion_and_array_ensembles_restart(self):
        from matterweave import NoseHoover,AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s = chain()
        special = SpecialBonds(((0,1),(1,2),(2,3)),(1.,)*3,(0.,0.,.5))
        inner = PPPM(cutoff=3.5,alpha=1.3,mesh=(24,)*3,order=8)
        full = evaluate(s,[PeriodicImages(inner)])
        r = evaluate(s,[PeriodicImages(replace(inner,special_bonds=special))])
        # Exact mesh cancellation leaves the same single bare correction as
        # direct Ewald; it never scales the periodic charge distribution.
        direct = Ewald(cutoff=3.5,alpha=1.3,kmax=5)
        a,b = evaluate(s,[PeriodicImages(direct)]),evaluate(s,[PeriodicImages(replace(direct,special_bonds=special))])
        self.assertAlmostEqual(r.energy-full.energy,b.energy-a.energy,delta=2e-15)
        for inner in (Ewald(cutoff=3.5,alpha=1.3,kmax=4),PPPM(cutoff=3.5,alpha=1.3,mesh=(16,)*3,order=6)):
            p = PeriodicImages(replace(inner,special_bonds=special))
            for bath in ({},dict(nvt=NoseHoover(.02,.2)),dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy'))):
                frames = list(periodic_md(s.positions,s.velocities,Cell(s.cell.lengths),masses=s.masses,charges=s.charges,
                    types=s.types,potentials=[p],dt=.0001,steps=5,pressure=True,**bath))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'molecular-images.npz'
                    save_checkpoint(path,frames[2])
                    for x,y in zip(restart(path,steps=3,pressure=True),frames[2:]):
                        np.testing.assert_array_equal(x.positions,y.positions)
                        np.testing.assert_array_equal(x.forces,y.forces)

    def test_deleted_input_polar_protocol_keeps_topology(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s = chain(True)
        p = PeriodicImages(DipoleEwald(3.5,((1,.02,-.03,.04),),alpha=1.3,kmax=4))
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,charges=s.charges,
            box=s.cell.lengths,tilts=s.cell.tilts,semiaxes=s.semiaxes,potentials=[potential_spec(p)],dt=.0001,
            special_bonds=dict(bonds=[[0,1],[1,2],[2,3]],coul=[0.,0.,.5]),
            stages=[dict(name='free',steps=3),dict(name='thermal',steps=4,nvt=dict(temperature=.02,tdamp=.2))])
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'molecular-images.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(path,frames[2])
            source.unlink()
            for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                for name in ('positions','forces','quaternions','angular_momenta','torques'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
