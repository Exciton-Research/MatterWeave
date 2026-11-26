"""Read a version-one unit-mass checkpoint with the current MPI engine."""

import json
from pathlib import Path
import sys

from mpi4py import MPI
import numpy as np

from matterweave.mpi_checkpoint import _RECORD_V1, restart

comm = MPI.COMM_WORLD
path = Path(sys.argv[1])
if comm.rank == 0:
    rows = np.zeros(2, dtype=_RECORD_V1)
    rows['id'] = [17, 23]
    rows['x'] = [[3.9, 1., 1.], [5.1, 1., 1.]]
    metadata = dict(generation='legacy-test', particles=2, step=7, box=[12., 8., 8.], dt=.002,
                    model=dict(epsilon=1., sigma=1., cutoff=2.5, search='auto'))
    with path.open('wb') as stream:
        stream.write(b'MatterWeave-MPI-v1\n'+json.dumps(metadata).encode('ascii')+b'\n')
        rows.tofile(stream)
comm.Barrier()
frame = next(restart(path, steps=0))
assert frame.step == 7
np.testing.assert_array_equal(frame.masses, np.ones(len(frame.ids)))
np.testing.assert_array_equal(frame.types, np.ones(len(frame.ids), dtype=int))
assert comm.allreduce(len(frame.ids)) == 2
if comm.rank == 0:
    print('legacy unit-mass checkpoint passed')
