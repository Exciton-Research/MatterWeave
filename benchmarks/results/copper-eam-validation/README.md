# EAM and thermal-degree extension validation

`validation.json` records the final 310-module inventory, the producer
inventory, targeted test runs, installed-wheel bytes, tutorial checks and
local documentation/desktop evidence. It identifies the source revision and
file hashes; overlapping focused runs must not be added into a suite total.
The earlier 2398-test complete-suite result belongs to the separately frozen
309-module snapshot under `softcore-numpy/`.

Production and serial controls use the recorded producer runtime. A later
parser correction accepts the EAM backend selector in file and embedded
run inputs. Only `matterweave/runfile.py` differs; force and integration
files match production. The original compatibility failure, isolated fix
check and final source checks remain in `logs/`.

The final selected runtime matrix is 102 tests on Python 3.14/NumPy 2.5.5,
Python 3.10/NumPy 1.24.4, and an isolated installed Python 3.14 wheel.
The standard-library matrix discovers the same 102 tests and skips 50
optional-array cases. All selected wheel modules and test fixtures are
checked against source. The fixture source archive was built before the
final validation receipt; its checksum describes that test input, not a
final release archive containing its own checksum.

The selected matrix can be repeated with:

```sh
python3 -m unittest tests.test_native tests.test_native_runfile \
  tests.test_drude tests.test_drude_thermostat tests.test_finite_kinetics \
  tests.test_sphere_thermostats tests.test_asphere_langevin \
  tests.test_spheres tests.test_aspheres tests.test_array_md \
  tests.test_eam tests.test_array_eam tests.test_thermal_dof
python3 -S -m unittest tests.test_native tests.test_native_runfile \
  tests.test_drude tests.test_drude_thermostat tests.test_finite_kinetics \
  tests.test_sphere_thermostats tests.test_asphere_langevin \
  tests.test_spheres tests.test_aspheres tests.test_array_md \
  tests.test_eam tests.test_array_eam tests.test_thermal_dof
```

Use an environment with the arrays extra for the first command. Run the
second from a checkout without optional dependency paths. The recorded
installed check uses wheel files installed outside the checkout and tests
and examples extracted from the source archive.

`tutorial/` contains the actual two-ps copper tutorial output: 101 scalar
rows, 101 saved coordinate frames and an exact final checkpoint. This is
a usage example, not a converged material measurement. The full scientific
study is separate under `../copper-confirmation/`, with 396 trajectory pairs,
all conservative/performance controls and four coordinate movies.

Desktop evidence includes all unit tests, real Tk checks, a real 396-case
study-opening check and the source-coordinate export check. These scoped
checks do not establish general equilibration, calibrated intervals,
complete LAMMPS parity or universal material accuracy.
