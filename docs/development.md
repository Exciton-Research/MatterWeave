# Development checks

Run package checks locally in the Python environments and platforms you
intend to support. The driver builds a source archive and wheel, installs
the wheel, and tests the archived fixtures outside the checkout. Logs are
saved locally. No GitHub Actions workflow is provided or required.

Run the inexpensive documentation checks from the package root:

```sh
python devtools/check_docs.py
python -m unittest devtools.test_tools
```

Local Markdown targets and heading anchors are checked. External URLs are
not fetched. The complete runnable examples are explicitly listed in
`docs/examples.json`; fragments illustrating only part of an API are not
executed. Install the arrays extra to include checkpoint and NumPy CLI examples.
LAMMPS implementation links identify the exact source revision used for
the reference comparisons and work in a standalone MatterWeave checkout.
Source archives include the curated reports and audit evidence referenced
by these guides; large generated per-case runs remain reproducible local output.

The portable package driver is usable in a disposable Python
environment:

```sh
python devtools/ci.py install --arrays=true
python devtools/ci.py source
python devtools/ci.py build
python devtools/ci.py installed
```

The last command reinstalls the wheel in that environment. Keep exactly one
wheel and one source archive in `dist`. Tests from the installed package are
run with an isolated working directory and without an inherited `PYTHONPATH`.

## Complete test matrix with per-module deadlines

For a long local run, the bounded runner isolates each test module and saves
its original console log:

```sh
python3 devtools/test_suite.py --out build/tests-complete --workers 4 --timeout 600
python3 -S devtools/test_suite.py --out build/tests-stdlib --workers 4 --timeout 600
```

Use fresh output directories and install the arrays extra for the first
command. The standard-library command excludes site-packages in both the
runner and its children; unset optional dependency paths in `PYTHONPATH` too.
Each module's deadline is in seconds. A timed-out module and its children
are terminated, and the overall result fails; no test is silently dropped.
`results.json` records module status, test/skip counts, log hashes, runtime
module hashes and the actual imported package directory. An absolute optional
dependency path is needed if the runner launches from another working directory.

The [four recorded complete matrices](../benchmarks/results/copper-path-validation/README.md)
retain the 2414 tests at that revision on Python 3.10 and 3.14, including an
installed wheel outside the checkout and the standard-library run with optional skips.
Earlier snapshots keep their own counts and environments. This validation
checks the recorded software behavior; physical model accuracy and sampling
require the separate scientific controls.

The subsequent copper response and fresh common-window studies add separate
10-test and 18-test scientific-tool executions. Their receipts fingerprint the
tested helpers; the four earlier full matrices are reused only after equality
of all 310 runtime module bytes is established. Do not combine these counts
and describe them as a newly executed complete matrix.
