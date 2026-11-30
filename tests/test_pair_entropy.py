"""Independent high-precision entropy quadrature and physical neighborhood checks."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,hypot,nextafter,pi,sin
from unittest import TestCase,skipUnless

from matterweave import State,Cell,PairEntropy,pair_entropy,SpecialBonds
from tests.test_mofff import system
from tests.test_structure import crystal

try:
    import numpy as np
except ImportError:
    np=None


def oracle(s,sigma,cutoff,local=False,density_cutoff=None,average_cutoff=None):
    """80-digit direct g(r) construction and trapezoidal integration."""
    with localcontext() as ctx:
        ctx.prec=80;D=Decimal;P=D('3.141592653589793238462643383279502884197169399375105820974944592307816406286');width=D(sigma);bins=int(cutoff/sigma)+1;distances=[[hypot(*s.displacement(i,j)) if i!=j else None for j in range(len(s.ids))] for i in range(len(s.ids))];raw=[]
        for row in distances:
            if local:
                count=sum(r is not None and r<density_cutoff for r in row)
                if not count:raw.append(D(0));continue
                rho=D(count)/(D(4)/3*P*D(density_cutoff)**3)
            else:rho=D(len(s.ids))/D(s.cell.lengths[0])/D(s.cell.lengths[1])/D(s.cell.lengths[2])
            integrals=[]
            for k in range(1,bins):
                radius=D(k)*width;g=D(0)
                for r in row:
                    if r is None or r>=cutoff or abs(k-int(r/sigma))>3:continue
                    g+=(-(D(r)-radius)**2/(2*width**2)).exp()/(4*P*rho*radius**2*(2*P).sqrt()*width)
                integrand=(g*g.ln()-g+1 if g>=D('1e-10') else D(1))*radius**2;integrals.append(integrand/(2 if k==bins-1 else 1))
            raw.append(-2*P*rho*width*sum(integrals))
        values=raw if average_cutoff is None else [sum([raw[i]]+[raw[j] for j,r in enumerate(row) if r is not None and r<average_cutoff])/(1+sum(r is not None and r<average_cutoff for r in row)) for i,row in enumerate(distances)]
        return tuple(map(float,values)),tuple(map(float,raw))


class PairEntropyPhysics(TestCase):
    def test_uniform_integrand_cancellation_and_discrete_window_boundary(self):
        from matterweave.pair_entropy import _entropy_bin
        with localcontext() as ctx:
            ctx.prec=80
            for amplitude in (1.,1.+1e-8,1.-1e-8,1.+1e-12,1.-1e-12):
                value=Decimal(amplitude);expected=float(value*value.ln()-value+1);actual=_entropy_bin(amplitude,1.)
                self.assertAlmostEqual(actual,expected,delta=max(1e-40,abs(expected)*2e-15))
        values=[]
        for distance in (nextafter(1.,0.),nextafter(1.,2.)):
            s=State((0,1),(1.,)*2,((distance,0.,0.),(0.,)*3),((0.,)*3,)*2,Cell((10.,)*3));r=pair_entropy(s,.2,2.8);expected,_=oracle(s,.2,2.8);self.assertAlmostEqual(r.values[0],expected[0],delta=2e-15);values.append(r.values[0])
        self.assertGreater(abs(values[0]-values[1]),1e-5)

    def test_high_precision_global_local_averaged_and_selected_values(self):
        s=system()
        for local,average in product((False,True),(None,1.7,0.)):
            params=dict(local=local,average_cutoff=average)
            if local:params['density_cutoff']=3.3
            expected,raw=oracle(s,.2,2.8,local,3.3,average);r=pair_entropy(s,.2,2.8,**params);self.assertIsInstance(r,PairEntropy)
            for a,b in zip(r.values,expected):self.assertAlmostEqual(a,b,delta=8e-15)
            for a,b in zip(r.raw_values,raw):self.assertAlmostEqual(a,b,delta=8e-15)
            restricted=pair_entropy(s,.2,2.8,ids=s.ids[::2],**params)
            for i,value in enumerate(restricted.values):self.assertEqual(value,r.values[i] if i%2==0 else 0.)

    def test_closed_empty_shell_and_second_order_grid_refinement(self):
        s=State((17,),(1.,),((1.,1.,1.),),((0.,)*3,),Cell((10.,)*3));continuous=-2*pi*.001/3;errors=[]
        for count in (4,8,16,32):
            sigma=1/count;r=pair_entropy(s,sigma,1.);expected=-2*pi*.001*sigma**3*count*(2*count*count+1)/6;self.assertAlmostEqual(r.values[0],expected,delta=2e-18);errors.append(abs(r.values[0]-continuous))
        for a,b in zip(errors,errors[1:]):self.assertAlmostEqual(a/b,4.,delta=1e-11)
        self.assertEqual(pair_entropy(s,.1,1.,local=True).values,(0.,));self.assertEqual(pair_entropy(s,2.,1.).values,(-0.,));self.assertEqual(pair_entropy(replace(s,cell=None),.1,1.,density=.001).values,pair_entropy(s,.1,1.).values)

    def test_complete_primitive_neighborhoods_match_supercells(self):
        for local,average in product((False,True),(None,1.7)):
            options=dict(local=local,average_cutoff=average)
            if local:options['density_cutoff']=2.3
            a=pair_entropy(crystal(cells=1),.2,2.1,images=True,**options);b=pair_entropy(crystal(),.2,2.1,**options)
            for value in a.values:self.assertAlmostEqual(value,b.values[0],delta=4e-15)
            self.assertEqual(set(a.neighbor_counts),set(b.neighbor_counts));self.assertEqual(set(a.density_counts),set(b.density_counts))

    def test_rotation_extreme_units_and_excluded_neighbors(self):
        s=system();a=pair_entropy(s,.2,2.8,local=True,density_cutoff=3.3);theta=.37;rotate=lambda v:(cos(theta)*v[0]-sin(theta)*v[1],sin(theta)*v[0]+cos(theta)*v[1],v[2]);open_state=replace(s,cell=None)
        first=pair_entropy(open_state,.2,2.8,density=.01);rotated=pair_entropy(replace(open_state,positions=tuple(rotate(v) for v in s.positions)),.2,2.8,density=.01)
        for x,y in zip(first.values,rotated.values):self.assertAlmostEqual(x,y,delta=1e-14)
        for local,scale in product((False,True),(1e-200,1e-160,1e200)):
            options=dict(local=local)
            if local:options['density_cutoff']=3.3*scale
            t=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions),cell=Cell(tuple(v*scale for v in s.cell.lengths),tuple(v*scale for v in s.cell.tilts)));r=pair_entropy(t,.2*scale,2.8*scale,**options);expected=a if local else pair_entropy(s,.2,2.8)
            for x,y in zip(r.values,expected.values):self.assertAlmostEqual(x,y,delta=2e-14)
        p=SpecialBonds(((s.ids[0],s.ids[1]),),lj=(0.,0.,0.),coul=(0.,0.,0.));excluded=pair_entropy(s,.2,2.8,special_bonds=p);self.assertEqual(excluded.neighbor_counts[0],pair_entropy(s,.2,2.8).neighbor_counts[0]-1)

    def test_origin_short_bonds_limits_and_invalid_settings(self):
        s=system();s=replace(s,positions=((1.,)*3,)*4);r=pair_entropy(s,.2,2.8);self.assertTrue(all(value<=0 for value in r.values));self.assertTrue(all(value==r.values[0] for value in r.values))
        for kwargs in (dict(local=1),dict(local=True,density=.1),dict(density_cutoff=3.),dict(local=True,density_cutoff=1.),dict(max_bins=2),dict(max_terms=2),dict(ids=(999,)),dict(max_pairs=1),dict(average_cutoff=-1.)):
            with self.assertRaises(ValueError):pair_entropy(s,.2,2.8,**kwargs)
        with self.assertRaises(ValueError):pair_entropy(s,0.,2.8)
        with self.assertRaises(ValueError):pair_entropy(replace(s,cell=None),.2,2.8)
        if np is not None:self.assertEqual(pair_entropy(s,np.float32(.2),np.float32(2.8)),pair_entropy(s,float(np.float32(.2)),float(np.float32(2.8))))


@skipUnless(np is not None,'requires arrays extra')
class PairEntropyContinuation(TestCase):
    def test_raw_and_averaged_entropy_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            return pair_entropy(replace(s,positions=frame.positions,cell=frame.settings.cell or Cell(frame.settings.box)),.2,2.8,local=True,density_cutoff=3.3,average_cutoff=1.7)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))
