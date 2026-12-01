#!/usr/bin/env python3
"""Recheck state conditioning against the original pilot root profiles."""

import csv,json
from pathlib import Path
import numpy as np
from benchmarks.fluid_conditioning import conditioned_estimate
from benchmarks.fluid_independent import observations
folder=Path('benchmarks/results/fluid-free-energy');report=json.loads((folder/'results.json').read_text());settings=report['settings'];data=observations(folder,8);errors=[];calls=[]
for index,case in enumerate(report['cases']):
 for replica in case['replicas']:
  windows=[data[index,replica['replica'],i] for i in range(8)]
  for name,keep,reference in [('refined',list(range(8)),replica),('coarse',[0,1,3,4,5,6,7],replica['paired_coarse'])]:
   selected=[np.asarray(windows[i]['energy'])[::reference['selected_strides'][j],keep] for j,i in enumerate(keep)]
   reduced=np.concatenate(selected).T/settings['temperature'];counts=[len(v) for v in selected]
   result=conditioned_estimate(reduced,counts,temperature=settings['temperature'],records=calls)
   error=max(abs(np.asarray(result.free_energies)/32-reference['mbar_profile_per_particle']));assert error<2e-8;errors.append(error)
print(json.dumps(dict(estimates=len(errors),maximum_profile_difference=max(errors),maximum_iterations=max(c['iterations'] for c in calls),calls=calls)))
