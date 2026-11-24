"""Compare NPT heating, cooling, compression, and expansion ramps with LAMMPS."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from matterweave.array_md import periodic_md
from .npt import DT, initial, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, (args.out/"accuracy.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("case protocol seed samples max_volume max_density max_temperature max_pressure max_energy".split())
        for case in ("gas", "liquid"):
            for protocol in ("heat_compress", "cool_expand", "pressure_only", "temperature_only"):
                for seed in (23, 41):
                    x, v, box, model, ensemble = initial(case, seed)
                    factor = .8 if protocol == "cool_expand" else 1.2
                    ensemble = replace(ensemble, ramp_steps=100,
                                       final_temperature=ensemble.temperature*factor if protocol != "pressure_only" else None,
                                       final_pressure=ensemble.pressure*factor if protocol != "temperature_only" else None)
                    expected = reference(Path(tmp), args.lmp, x, v, box, model, ensemble, steps=100, every=1)
                    values = []
                    for frame in periodic_md(x, v, box, model=model, npt=ensemble, dt=DT, steps=100, pressure=True):
                        volume = np.prod(frame.settings.box)
                        values.append((volume, len(x)/volume, 2*frame.kinetic_energy/(3*len(x)),
                                       frame.pressure_tensor.scalar, frame.potential_energy))
                    errors = np.max(abs(np.array(values)-expected), axis=0)
                    np.testing.assert_allclose(errors, 0., atol=1e-8, rtol=0.)
                    writer.writerow([case, protocol, seed, len(values), *errors])
                    stream.flush()


if __name__ == "__main__":
    main()
