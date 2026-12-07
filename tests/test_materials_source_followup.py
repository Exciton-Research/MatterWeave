"""Separate source phases, source-grid pairing and minimum-image safeguards."""

from pathlib import Path
from unittest import TestCase,skipUnless

try:
    import numpy as np
except ImportError:
    np=None

if np is not None:
    from benchmarks.materials_source_followup import jobs,prepare,thermo_tables


@skipUnless(np is not None,'requires NumPy')
class MaterialSourceDesign(TestCase):
    def test_hot_and_production_zero_steps_remain_separate(self):
        header='Step c_completed_temp PotEng KinEng TotEng c_completed_pressure Volume Density Lx Ly Lz\n'
        text=header+'0 2500 -1 2 1 3 4 5 6 7 8\n50 2490 -2 3 1 4 5 6 7 8 9\nLoop time\n'
        text+=header+'0 1083 -3 4 1 5 6 7 8 9 10\n50 1080 -4 5 1 6 7 8 9 10 11\nLoop time\n'
        hot,production=thermo_tables(text)
        self.assertEqual(hot[0,1],2500)
        self.assertEqual(production[0,1],1083)
        self.assertEqual(len(hot),2);self.assertEqual(len(production),2)

    def test_mesh_branches_share_the_same_initial_randomness(self):
        tasks=jobs(Path('out'),Path('lmp'));self.assertEqual(len(tasks),32)
        first=tasks[0];second=dict(first,grid='original')
        a,_,commands,steps,hot,stride=prepare(first)
        b,*_=prepare(second)
        np.testing.assert_array_equal(a.positions,b.positions)
        np.testing.assert_array_equal(a.velocities,b.velocities)
        self.assertEqual(steps,20000);self.assertEqual(hot,1000);self.assertEqual(stride,50)
        self.assertEqual(sum('all halt 1' in line for line in commands),3)
