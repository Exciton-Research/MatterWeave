"""Independent molecular clusters preserve scalar projection arithmetic."""

from math import sqrt
from unittest import TestCase,skipUnless
from unittest.mock import patch

from matterweave import Cell,LennardJones,NoseHoover,Rattle,SpecialBonds

try:
    import numpy as np
except ImportError:
    np = None


def mixed_clusters():
    rng = np.random.default_rng(42)
    points,edges = [],[]
    templates = (
        ([(0,0,0),(1,0,0)],[(0,1)]),
        ([(0,0,0),(1,0,0),(-.25,sqrt(1-.25**2),0)],[(0,1),(0,2),(1,2)]),
        ([(0,0,0),(1,0,0),(.2,1,0),(.1,.2,1)],
         [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]),
        ([(0,0,0),(1,0,0),(.2,1,0),(.1,.2,1)],[(0,1),(1,2),(2,3)]))
    for cluster in range(48):
        positions,connections = templates[cluster%len(templates)]
        positions = np.array(positions)+rng.uniform(0,8,3)
        shift = len(points)
        points.extend(positions)
        for i,j in connections:
            edges.append((shift+i,shift+j,float(np.linalg.norm(positions[i]-positions[j]))))
    x = np.array(points)
    # Sparse, reordered IDs exercise orientation independently of particle rows.
    ids = tuple((i*7+3)*(-1 if i%3 else 1) for i in range(len(x)))
    rng.shuffle(edges)
    constraints = Rattle([(ids[i],ids[j],length) for i,j,length in edges])
    masses = rng.uniform(.7,20,len(x))
    velocities = rng.normal(0,.2,x.shape)
    return x,velocities,masses,ids,constraints


@skipUnless(np is not None,'requires arrays extra')
class Batches(TestCase):
    def test_mixed_clusters_match_scalar_positions_velocities_and_forces(self):
        from matterweave.array_constraints import _ArrayRattle
        x,v,masses,ids,constraints = mixed_clusters()
        dt = .002
        rng = np.random.default_rng(13)
        for cell in (Cell([19,21,23]),Cell([19,21,23],periodic=[True,False,True])):
            previous = x+rng.integers(-2,3,x.shape)*np.array(cell.lengths)*np.array(cell.periodic)
            trial = previous+dt*v
            solver = _ArrayRattle(constraints,masses,cell,dt,ids)
            self.assertTrue(solver.fast)
            expected = constraints.positions(previous,trial,v,masses,cell,dt,ids)
            actual = solver.positions(previous,trial,v)
            for first,second in zip(actual,expected):
                np.testing.assert_array_equal(first,second)
            positions,velocities = actual
            expected = constraints.velocities(positions,velocities,masses,cell,dt,ids)
            velocities = solver.velocities(positions,velocities)
            np.testing.assert_array_equal(velocities,expected)
            conservative = rng.normal(size=x.shape)
            expected = constraints.forces(positions,velocities,conservative,masses,cell,ids)
            forces,virial = solver.forces(positions,velocities,conservative)
            np.testing.assert_array_equal(forces,expected[0])
            np.testing.assert_array_equal(virial,expected[1])
            np.testing.assert_allclose(forces.sum(axis=0),0,atol=1e-13)
            # The force solution independently satisfies the second time
            # derivative of every squared-distance constraint.
            rows = constraints.rows(ids)
            for i,j,_ in rows:
                delta = np.array(cell.minimum_image(positions[i]-positions[j]))
                relative = velocities[i]-velocities[j]
                acceleration = (forces[i]+conservative[i])/masses[i]-(forces[j]+conservative[j])/masses[j]
                self.assertAlmostEqual(float(np.dot(delta,acceleration)+np.dot(relative,relative)),0,delta=1e-12)

    def test_singular_clusters_and_failed_projections_raise(self):
        from matterweave.array_constraints import _ArrayRattle
        x = np.concatenate([np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]])+[0,3*i,0] for i in range(32)])
        edges = [(3*k+i,3*k+j,float(j-i)) for k in range(32) for i,j in ((0,1),(1,2),(0,2))]
        constraints = Rattle(edges)
        solver = _ArrayRattle(constraints,np.ones(len(x)),Cell([100]*3),.002,range(len(x)))
        self.assertTrue(solver.fast)
        with self.assertRaisesRegex(ValueError,'dependent'):
            solver.forces(x,np.zeros_like(x),np.zeros_like(x))
        x,v,masses,ids,constraints = mixed_clusters()
        failed = Rattle(constraints.bonds,max_iterations=1)
        solver = _ArrayRattle(failed,masses,Cell([20]*3),.1,ids)
        with self.assertRaisesRegex(ValueError,'did not converge'):
            solver.positions(x,x+.1*v,v)

    def test_velocity_curvature_matches_scalar_rounding(self):
        from matterweave.array_constraints import _ArrayRattle
        x,v,masses,ids,constraints = mixed_clusters()
        cell = Cell([20]*3)
        solver = _ArrayRattle(constraints,masses,cell,.002,ids)
        # Large tangent velocities make the quadratic curvature term visible
        # without an external force overwhelming its last few bits.
        v = solver.velocities(x,v*30)
        actual = solver.forces(x,v,np.zeros_like(x))
        expected = constraints.forces(x,v,np.zeros_like(x),masses,cell,ids)
        for first,second in zip(actual,expected):
            np.testing.assert_array_equal(first,second)

    def test_complete_nve_nvt_frames_are_identical(self):
        from matterweave.array_constraints import _ArrayRattle
        from matterweave.array_md import periodic_md
        x = np.concatenate([np.array([[0.,0.,0.],[1.,0.,0.],[-.25,sqrt(1-.25**2),0.]])+
            [3*(i%4)+1.,3*(i//4)+1.,2.] for i in range(32)])
        mass = np.tile([16.,1.,1.],32)
        v = np.random.default_rng(42).normal(0,.1,x.shape)
        rows = [(3*k+i,3*k+j,float(np.linalg.norm(x[3*k+i]-x[3*k+j])))
                for k in range(32) for i,j in ((0,1),(0,2),(1,2))]
        constraints = Rattle(rows)
        special = SpecialBonds([(i,j) for i,j,_ in rows],[0,0,0])
        model = LennardJones(epsilon=.2,sigma=.6,special_bonds=special,skin=.3)
        def scalar(*args):
            solver = _ArrayRattle(*args)
            solver.fast = False
            return solver
        for ensemble in ({},{'nvt':NoseHoover(.1,.2)}):
            options = dict(masses=mass,constraints=constraints,model=model,dt=.0005,steps=8,pressure=True,**ensemble)
            with patch('matterweave.array_constraints._ArrayRattle',side_effect=scalar):
                expected = list(periodic_md(x,v,(16.,28.,8.),**options))
            actual = list(periodic_md(x,v,(16.,28.,8.),**options))
            self.assertEqual(len(actual),len(expected))
            for first,second in zip(actual,expected):
                for name in ('positions','velocities','forces','constraint_forces'):
                    np.testing.assert_array_equal(getattr(first,name),getattr(second,name))
                self.assertEqual(first.pressure_tensor,second.pressure_tensor)
                self.assertEqual(first.kinetic_energy,second.kinetic_energy)
                self.assertEqual(first.extended_energy,second.extended_energy)
