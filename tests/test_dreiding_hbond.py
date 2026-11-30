"""Directed hydrogen bonds, exact angular gradients and independently wrapped work."""

from dataclasses import replace
from itertools import product
import json
from math import cos,hypot,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (DreidingHydrogenBonds,SpecialBonds,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State(range(5),(1.,1.,2.,1.5,1.),((2.,3.,3.),(3.,3.1,3.1),(5.,3.6,3.2),(4.2,4.5,3.7),(2.8,2.5,3.3)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03),(-.01,-.02,.03),(.01,-.01,.02)),Cell((12.,)*3),types=(1,3,2,4,5))


def model(method='lj',offset=0.,*,inner=2.8,outer=4.5,weighted=False):
    radial=(.4,2.5) if method=='lj' else (.4,1.2,2.5)
    rows=((1,2,3,*radial,4,inner,outer,pi/2,pi-offset),(1,2,5,*radial,2,inner,outer,pi/2,pi-offset))
    bonds=((0,1),(0,4),(1,3),(3,2));special=SpecialBonds(bonds,lj=(.2,.4,.6)) if weighted else None
    return DreidingHydrogenBonds(bonds,rows,method,special_bonds=special)


def periodic_triangle():
    return State((0,1,2),(1.,)*3,((.2,3.,3.),(1.2,3.1,3.),(3.8,3.2,3.)),((0.,)*3,)*3,
        Cell((6.6,12.,12.)),types=(1,3,2))


def write_data(path,s,bonds):
    count=max(s.types);index={pid:i+1 for i,pid in enumerate(s.ids)}
    lines=['Dreiding hydrogen bond data','',f'{len(s.ids)} atoms',f'{count} atom types',f'{len(bonds)} bonds','1 bond types']
    lines += [f'0 {length:.17g} {axis}lo {axis}hi' for axis,length in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines.append(' '.join(map(str,s.cell.tilts))+' xy xz yz')
    lines+=['','Masses','']
    for label in range(1,count+1):lines.append(f'{label} '+str(next((m for m,t in zip(s.masses,s.types) if t==label),1.)))
    lines+=['','Atoms # full','']
    lines+=[' '.join(map(str,(i+1,1,t,q,*x))) for i,(t,q,x) in enumerate(zip(s.types,s.charges,s.positions))]
    lines+=['','Velocities','']+[' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities)]
    lines+=['','Bonds','']+[' '.join(map(str,(i+1,1,index[a],index[b]))) for i,(a,b) in enumerate(bonds)]
    path.write_text('\n'.join(lines)+'\n')


class HydrogenBondPhysics(TestCase):
    def test_independent_linear_and_offset_equilibrium_energy(self):
        for method,angle in product(('lj','morse'),(pi/2,2.4,2.8,pi)):
            donor=(0.,0.,0.);hydrogen=(1.,0.,0.);acceptor=(1.+1.6*cos(pi-angle),1.6*sin(pi-angle),0.)
            radius=hypot(*acceptor);radial=(.4,radius) if method=='lj' else (.4,1.2,radius)
            p=DreidingHydrogenBonds(((0,1),),((1,2,3,*radial,4,radius+1.,radius+2.,pi/2,angle),),method)
            s=State((0,1,2),(1.,)*3,(donor,hydrogen,acceptor),((0.,)*3,)*3,types=(1,3,2))
            a=evaluate(s,(p,),virial=True);self.assertAlmostEqual(a.energy,-.4,delta=1e-15)
            self.assertLess(max(abs(v) for row in a.forces for v in row),1e-14)

    def test_cartesian_and_nine_affine_derivatives_in_switched_and_wound_triangles(self):
        h=1e-6;indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for method,offset,wound in product(('lj','morse'),(0.,.15),(False,True)):
            s=periodic_triangle() if wound else replace(system(),cell=Cell((12.,)*3,(.4,-.2,.3)))
            p=model(method,offset,inner=2.4,outer=3.2) if wound else model(method,offset,weighted=True)
            if wound:p=replace(p,bonds=((0,1),))
            a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(len(s.ids)),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-8)
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=3e-8)

    def test_directed_roles_multiple_hydrogens_and_molecular_weights(self):
        s=system();p=model();a=evaluate(s,(p,));first=evaluate(s,(replace(p,coefficients=p.coefficients[:1]),))
        second=evaluate(s,(replace(p,coefficients=p.coefficients[1:]),))
        self.assertAlmostEqual(a.energy,first.energy+second.energy,delta=1e-16)
        reverse=replace(p,coefficients=tuple((2,1,*row[2:]) for row in p.coefficients))
        self.assertEqual(evaluate(s,(reverse,)).energy,0.)
        weighted=evaluate(s,(model(weighted=True),))
        self.assertAlmostEqual(weighted.energy,.6*a.energy,delta=1e-16)
        for row,other in zip(weighted.forces,a.forces):
            for v,w in zip(row,other):self.assertAlmostEqual(v,.6*w,delta=2e-16)
        self.assertEqual(evaluate(s,(replace(p,special_bonds=SpecialBonds(p.bonds,(0.,0.,0.))),)).energy,0.)

    def test_permutation_unwrapped_geometry_and_roundtrip(self):
        s=system();p=model('morse',.15);a=evaluate(s,(p,),virial=True)
        rev=replace(s,ids=s.ids[::-1],types=s.types[::-1],masses=s.masses[::-1],positions=s.positions[::-1],velocities=s.velocities[::-1])
        b=evaluate(rev,(p,),virial=True);self.assertAlmostEqual(a.energy,b.energy,delta=2e-16)
        for x,y in zip(a.forces,b.forces[::-1]):
            for v,w in zip(x,y):self.assertAlmostEqual(v,w,delta=1e-15)
        shift=s.cell.cartesian((7,-5,3));x=list(s.positions);x[1]=tuple(v+d for v,d in zip(x[1],shift))
        b=evaluate(replace(s,positions=x),(p,),virial=True);self.assertAlmostEqual(a.energy,b.energy,delta=2e-13)
        self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))

    def test_domains_cutoffs_collinear_offset_cusps_and_inactive_types(self):
        p=model();row=p.coefficients[0]
        for changed in (row[:5]+(1.5,)+row[6:],row[:6]+(5.,4.,)+row[8:],row[:-1]+(pi/3,)):
            with self.assertRaises(ValueError):replace(p,coefficients=(changed,))
        with self.assertRaises(ValueError):replace(p,coefficients=(row,row))
        with self.assertRaises(ValueError):evaluate(system(),(replace(p,bonds=((0,999),)),))
        linear=State((0,1,2),(1.,)*3,((0.,)*3,(1.,0.,0.),(3.,0.,0.)),((0.,)*3,)*3,types=(1,3,2))
        offset=replace(model(offset=.15),bonds=((0,1),))
        with self.assertRaises(ValueError):evaluate(linear,(offset,))
        ordinary=replace(model(),bonds=((0,1),));self.assertTrue(evaluate(linear,(ordinary,)).energy<0.)
        far=replace(linear,positions=((0.,)*3,(1.,0.,0.),(ordinary.cutoff,0.,0.)))
        self.assertEqual(evaluate(far,(ordinary,)).energy,0.)
        self.assertEqual(evaluate(replace(linear,types=(4,4,4)),(ordinary,)).energy,0.)
        sharp=replace(model(inner=3.5,outer=3.5),bonds=((0,1),))
        self.assertLess(evaluate(linear,(sharp,)).energy,0.)
        self.assertEqual(evaluate(replace(linear,positions=((0.,)*3,(1.,0.,0.),(3.5,0.,0.))),(sharp,)).energy,0.)


@skipUnless(np is not None,'requires arrays extra')
class HydrogenBondRuns(TestCase):
    def test_all_forms_geometries_and_baths_continue_exactly(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for method,offset in product(('lj','morse'),(0.,.15)):
                p=model(method,offset)
                for geometry in ({},dict(radii=(.2,)*5,angular_velocities=((.1,.2,.3),)*5),
                        dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                            dt=.0005,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2])
                        for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                            self.assertEqual(a.extended_energy,b.extended_energy)

    def test_imported_bond_topology_deleted_files_and_staged_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for method,offset,dictionary in product(('lj','morse'),(0.,.15),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'atoms.data';source=root/'run.json';p=model(method,offset);write_data(data,system(),p.bonds)
                params=dict(topology='system',method=method,coefficients=p.coefficients)
                entries=dict(dreiding_hydrogen_bonds=params) if dictionary else [dict(params,style='dreiding_hydrogen_bonds')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0005,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'state.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
