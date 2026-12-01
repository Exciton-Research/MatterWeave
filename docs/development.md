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
