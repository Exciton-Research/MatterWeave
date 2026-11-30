"""ID alignment, analytic displacement statistics and persistent reference samples."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import fsum,hypot
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,displacements,mean_squared_displacement,
    non_gaussian_displacement,velocity_autocorrelation,DisplacementTracker)
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def moved(s,offsets):
    return replace(s,positions=tuple(tuple(x+d for x,d in zip(row,offset)) for row,offset in zip(s.positions,offsets)))


def oracle(current,reference,ids=None,remove_com=False):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;selected=tuple(current.ids if ids is None else ids);a={pid:i for i,pid in enumerate(current.ids)};b={pid:i for i,pid in enumerate(reference.ids)};rows=[tuple(D(x)-D(y) for x,y in zip(current.positions[a[pid]],reference.positions[b[pid]])) for pid in selected]
        if not rows:return (0.,)*4,(0.,)*3
        if remove_com:
            masses=tuple(D(current.masses[a[pid]]) for pid in selected);total=sum(masses);drift=tuple(sum(m*row[k] for m,row in zip(masses,rows))/total for k in range(3));rows=[tuple(v-d for v,d in zip(row,drift)) for row in rows]
        components=tuple(sum(row[k]**2 for row in rows)/len(rows) for k in range(3));second=sum(components);fourth=sum(sum(v*v for v in row)**2 for row in rows)/len(rows);parameter=D(3)*fourth/(5*second**2)-1 if second else D(0)
        return tuple(map(float,(*components,second))),tuple(map(float,(second,fourth,parameter)))


class CorrelationPhysics(TestCase):
    def test_100_digit_group_moments_and_mass_weighted_drift(self):
        s=replace(system(),masses=(1.,2.,3.,4.));t=moved(s,((.1,.2,.3),(-.2,.1,.4),(.3,-.1,.2),(.4,.3,-.2)))
        for group,com in product((None,s.ids[::2],(),(s.ids[0],)),(False,True)):
            expected,ng=oracle(t,s,group,com);actual=mean_squared_displacement(t,s,ids=group,remove_com=com);moments=non_gaussian_displacement(t,s,ids=group,remove_com=com)
            for a,b in zip(actual+moments,expected+ng):self.assertAlmostEqual(a,b,delta=2e-15)
        r=displacements(t,s,ids=s.ids[::2]);self.assertEqual(r.vectors[1],(0.,)*3);self.assertEqual(r.vectors[3],(0.,)*3)
        for row,radius in zip(r.vectors,r.magnitudes):self.assertEqual(hypot(*row),radius)

    def test_particle_id_reordering_unwrapped_crossings_and_cell_changes(self):
        s=system();offsets=tuple(s.cell.cartesian((i,-i,2*i)) for i in range(4));t=moved(s,offsets);a=mean_squared_displacement(t,s);self.assertGreater(a[3],100.)
        order=(3,1,0,2);u=replace(t,ids=tuple(t.ids[i] for i in order),masses=tuple(t.masses[i] for i in order),positions=tuple(t.positions[i] for i in order),velocities=tuple(t.velocities[i] for i in order));self.assertEqual(mean_squared_displacement(u,s),a);r=displacements(u,s);self.assertEqual(r.vectors,tuple(displacements(t,s).vectors[i] for i in order));self.assertEqual(a,mean_squared_displacement(replace(t,cell=None),s))
        exact=replace(s,positions=tuple(tuple(round(v*4)/4 for v in row) for row in s.positions));pure=moved(exact,((2.,3.,4.),)*4);self.assertEqual(mean_squared_displacement(pure,exact,remove_com=True),(0.,)*4);self.assertEqual(non_gaussian_displacement(pure,exact)[2],-.4)

    def test_velocity_products_signs_com_correction_and_extreme_units(self):
        s=system();negative=replace(s,velocities=tuple(tuple(-v for v in row) for row in s.velocities));expected=tuple(-fsum(row[k]*row[k] for row in s.velocities)/4 for k in range(3));actual=velocity_autocorrelation(negative,s)
        for a,b in zip(actual,(*expected,fsum(expected))):self.assertAlmostEqual(a,b,delta=1e-18)
        v=(.2,-.1,.3);uniform=replace(s,velocities=(v,)*4);self.assertEqual(velocity_autocorrelation(uniform,uniform,remove_com=True),(0.,)*4)
        for first,second in ((1e200,1e-200),(1e-200,1e200)):
            a=replace(s,velocities=tuple(tuple(v*first for v in row) for row in s.velocities));b=replace(s,velocities=tuple(tuple(v*second for v in row) for row in s.velocities))
            for x,y in zip(velocity_autocorrelation(a,b),velocity_autocorrelation(s,s)):self.assertAlmostEqual(x,y,delta=1e-18)
        reference=State((1,2),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        for scale in (1e-70,1e70):
            current=replace(reference,positions=((scale,0.,0.),(0.,2*scale,0.)));msd=mean_squared_displacement(current,reference);ng=non_gaussian_displacement(current,reference);self.assertAlmostEqual((msd[3]/scale)/scale,2.5,delta=1e-15);self.assertAlmostEqual(ng[2],.6*8.5/2.5**2-1,delta=3e-16)

    def test_running_reference_sample_counts_and_json_continuation(self):
        s=system()
        for com,average in product((False,True),repeat=2):
            tracker=DisplacementTracker.capture(s,remove_com=com,average=average);history=[]
            for step in range(6):
                current=moved(s,tuple((step*.1*(i+1),step*.03,-step*.02) for i in range(4)));tracker,value=tracker.sample(current);self.assertEqual(tracker.samples,step+1);history.append(current)
                expected=moved(s,tuple((step*.05*(i+1),step*.015,-step*.01) for i in range(4))) if average else s
                for a,b in zip(value,mean_squared_displacement(current,expected,remove_com=com)):self.assertAlmostEqual(a,b,delta=3e-15)
                loaded=DisplacementTracker.from_dict(json.loads(json.dumps(tracker.to_dict())));self.assertEqual(loaded,tracker);self.assertEqual(loaded.sample(current),tracker.sample(current))
            self.assertEqual(DisplacementTracker.capture(s,average=True).sample(history[-1])[1],(0.,)*4)

    def test_missing_particles_masses_groups_flags_and_zero_moments(self):
        s=system();self.assertEqual(mean_squared_displacement(s,s),(0.,)*4);self.assertEqual(non_gaussian_displacement(s,s),(0.,)*3);self.assertEqual(velocity_autocorrelation(s,s,ids=()),(0.,)*4)
        for kwargs in (dict(ids=(999,)),dict(ids=(0,0)),dict(remove_com=1),dict(max_atoms=1),dict(max_atoms=True)):
            with self.assertRaises(ValueError):mean_squared_displacement(s,s,**kwargs)
        reference=replace(s,ids=(7,8,9,10))
        with self.assertRaises(ValueError):displacements(s,reference)
        changed=replace(s,masses=(2.,)*4)
        with self.assertRaises(ValueError):displacements(changed,s,remove_com=True)
        tracker=DisplacementTracker.capture(s)
        with self.assertRaises(ValueError):tracker.sample(changed)
        with self.assertRaises(ValueError):tracker.sample(reference)
        for payload in ({},dict(tracker.to_dict(),samples=True),dict(tracker.to_dict(),positions=((0.,0.,0.),)),dict(tracker.to_dict(),extra=1)):
            with self.assertRaises(ValueError):DisplacementTracker.from_dict(payload)


@skipUnless(np is not None,'requires arrays extra')
class CorrelationContinuation(TestCase):
    def test_correlations_and_reference_samples_after_ensemble_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def current(frame):return replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box))
        def observed(frame):
            state=current(frame);return displacements(state,s),mean_squared_displacement(state,s,remove_com=True),non_gaussian_displacement(state,s),velocity_autocorrelation(state,s)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);expected=DisplacementTracker.capture(s,average=True,remove_com=True)
                for f in frames[:3]:expected,_=expected.sample(current(f))
                loaded=DisplacementTracker.from_dict(json.loads(json.dumps(expected.to_dict())))
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observed(a),observed(b));loaded,left=loaded.sample(current(a));expected,right=expected.sample(current(b));self.assertEqual(left,right);self.assertEqual(loaded,expected)
