# Install only what you need

The core engine requires Python 3.10 or newer and the Python standard library.
It does not require NumPy, MPI, LAMMPS, a compiler, a GPU, or desktop libraries.
No simulation command downloads or installs packages automatically.

From a source checkout, you can run the reference engine without installing
anything:

```sh
python3 -m matterweave chain --steps 100
python3 -m unittest discover -s tests -v
```

For an installed command, create a virtual environment and install the local
source. Python's pip builds the package using setuptools; those are installation
tools, not simulation dependencies. Some operating systems provide pip and
venv as separate packages.

```sh
python3 -m venv .venv
# Linux/macOS; on Windows use .venv\Scripts\activate
. .venv/bin/activate
python -m pip install .
matterweave chain --steps 100
```

## Optional features

| Feature | Additional runtime requirement | Installation |
| --- | --- | --- |
| Reference simulations, custom forces, minimization | None | `python -m pip install .` |
| Array backend, checkpoints, NVT, NPT, staged protocols | NumPy >= 1.24 | `python -m pip install '.[arrays]'` |
| Distributed fluids | NumPy, mpi4py, compatible MPI runtime/launcher | `python -m pip install '.[mpi]'`, plus your system's MPI |
| Browser workbench | Core engine and a browser; NumPy optional | See the GUI repository README |
| Comparisons against LAMMPS | NumPy and an external LAMMPS executable | Development/verification only |
| Browser UI testing | Node, Playwright and Chromium | Local development only |

Choose the reference backend for a standard-library installation. Requesting
an unavailable array feature produces an installation hint; it does not change
the environment. The core package never imports the GUI. The separate GUI
serves its prebuilt React interface from Python and needs no Tk or Node at
runtime; installing the core alone does not install it.

MPI must match mpi4py and the launcher used on each host. Use your cluster's
module/environment instructions. MPI is not needed for multiple NumPy CPU
workers on one machine.

## Offline and reproducible installations

On a connected machine using the same operating system, CPU architecture and
Python version as the destination, prepare wheels for the selected features:

```sh
python -m pip wheel '.[arrays]' --wheel-dir wheelhouse
```

Copy `wheelhouse` to the destination, then install without network access:

```sh
python -m pip install --no-index --find-links wheelhouse 'matterweave[arrays]'
```

For a standard-library runtime, build wheels for `.` and install `matterweave`
without the arrays extra instead. Include the GUI
wheel separately if needed. MPI is a system component and must be provided
independently; pip does not install it for this project. Optional GUI media
and plots extras supply MP4 and publication-figure export.

Save `python -m pip freeze` with published results. The benchmark profiler also
records Python and NumPy versions and the operating system. General installation
instructions use supported version ranges; reproducibility records should use
the exact versions used for a particular experiment.

## Checks without extras

Run the suite locally both without NumPy and with NumPy.
Array-specific cases explicitly skip when NumPy is absent. The reference tests
still execute. Run MPI checks and external LAMMPS comparisons separately.

For benchmark programs that read upstream potential tables or conversion
tools, set `LAMMPS_SOURCE` to the absolute path of a separate LAMMPS source
checkout. The `lammps/` checkout in a MatterWeave workspace is detected
automatically, as is a containing LAMMPS checkout in the older layout. Any
explicit file or directory arguments still take precedence. The copper
density-symmetry control uses the registered LAMMPS potential files and skips
if they are absent. It still verifies their checksums before running.

Developers can additionally use `python3 -S -m unittest discover -s tests -v`
from the source tree to exclude site-packages. This is a dependency check, not
a replacement for testing an installed package.

## Source archives and package validation

The source distribution includes runtime modules, tests and their internal
fixtures, bundled examples, guides, benchmark programs, selected research
records and media. These records make the source archive substantially larger
than the runtime wheel, which contains the engine and command. Additional
research records and external LAMMPS executables, data and potential files
remain checkout resources; external comparisons require those separately.

Manuscripts, LaTeX sources and figures are maintained in
the workspace papers directory and are excluded from engine packages. See the [manuscript instructions](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/README.md).

The [complete local validation matrices](../benchmarks/results/copper-path-validation/README.md)
record Python 3.10 and 3.14 with NumPy, an isolated installed Python 3.14
wheel, and Python 3.14 without optional dependencies. The Python 3.10 array
run uses NumPy 1.24.4 to exercise the supported minimum minor series.
Installed tests use tests and examples extracted from the source archive,
with the imported runtime outside the checkout. This checks missing fixtures
and accidental imports of checkout code. MPI and LAMMPS comparisons are
separate verification steps. Use the [local validation commands](development.md)
for another environment; no remote workflow is required.

The earlier [audit-fix validation](../benchmarks/results/audit-fixes/README.md)
retains the runtimes, dependencies, test counts and distribution hashes for
its frozen historical snapshot. Later checks keep their own records instead
of relabeling those earlier measurements.
