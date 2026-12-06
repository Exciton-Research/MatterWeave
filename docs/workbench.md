# Local simulation workbench

The separate MatterWeave GUI now uses React, Next.js, TypeScript, Chart.js and
Lucide, matching RoboGoGoGo Studio's frontend foundation. It opens a browser
workbench with persistent
navigation, run settings, a large orbitable particle view, recorded plots,
playback and a run inspector. The browser is the only GUI. Its Analysis page
provides replica and paired comparisons, thermal diagnostics, four-state
scientific results, curvature plots and scientific/movie exports.

![React workbench showing recorded precision-study copper at 1200 ps elapsed](browser-workbench/copper.png)

The screenshot shows a completed 864-atom, 600-K source precision branch at
frame index 240 and 1200 ps elapsed. It illustrates recorded coordinates; the
[complete independent precision results](copper-precision-results.md) supply
the statistical comparisons. Earlier inconclusive intervals remain unchanged.

[![Current browser workflow screen recording](browser-workbench/walkthrough.gif)](browser-workbench/walkthrough.mp4)

The recording covers a real 1,500-step model-fluid run, playback, the builder
and recorded copper analysis. These current interface captures are identified
in [the documentation media record](browser-workbench/README.md).

![Recorded copper curvature in the browser Analysis page](browser-workbench/curvature.png)

## Install and open

From the GUI checkout with Python 3.10+ and Make installed:

```sh
make launch
```

This installs both Python packages, fetches a missing sibling engine checkout,
and opens the bundled browser interface. Existing checkouts are used as-is.
Use `make up` for subsequent launches. Node is only required when developing
or rebuilding the frontend; the full source workflow with Node 22.6+ is:

```sh
make install
make build
make up
```

These commands install the two source checkouts and frontend dependencies,
bundle the Next.js export, and start the workbench at
`http://127.0.0.1:8765`. `make up` performs no installation. Choose another
workspace with `make up WORKSPACE=/path/to/workspace`. Node is needed for
development and rebuilding; the installed GUI serves prebuilt assets with
Python, and browser clients need no Node runtime.

With the engine and `matterweave-gui` checkouts beside each other, run from
the engine checkout in a Python environment:

```sh
python -m pip install '.[arrays]' ../matterweave-gui
matterweave-gui --workspace ..
```

The GUI prints a loopback address and opens it in your browser. Its installed
runtime requires no Node, account or automatic downloads. NumPy is
optional for reference-backend runs and required for checkpoints, NVT/NPT and
multiple workers. GUI requirements remain separate from the engine.

Choose **Library** for the real model-fluid example or a JSON engine input.
Choose **Builder** to generate a simple-cubic, BCC or FCC model lattice,
import a structure, or edit a complete JSON run file. Inspect initial particle
centers, validate with the engine, save under a new name and choose **Use in
simulation**. Text structures can be uploaded from the browser to a remote
workspace. The lattice form uses reduced units; imports require explicitly
chosen force models and compatible units. Advanced fields remain available
in the JSON editor, including bonded topology, charges, minimization and
staged protocols. Python callbacks still require the Python API.

Guided panels assign types, masses and charges, edit common pair/bonded
interactions, configure minimization, and assemble staged dynamics. Select
atoms in the preview or a table, delete atoms to create vacancies, replicate
cells/topology, or add vacuum for an orthogonal surface. Scientific preflight
flags overlaps, missing typed coefficients, unit ambiguity and selected
numerical-control concerns. Explicit unit annotations preserve numerical
labels through GUI checkpoint continuation; they perform no conversion.

Staged runs retain every CLI frame in `trajectory-stages.dump`. The playback
copy keeps the final recorded state at each step so repeated stage-boundary
labels do not break the viewer. Measurements retain all original rows.

The [three recorded builder examples](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/builder-examples.md)
cover a 64-particle LJ fluid, 108-atom Cu_u3.eam crystal and harmonic bonded
dimer. Each has 1000 primary steps, a matched-duration half-timestep control,
an actual LAMMPS comparison, and recorded MP4/GIF media. The analytic dimer
error decreases by a factor of four. These are short usage/numerical checks;
they do not add independent parents or alter the copper precision results.

The builder supports up to 10,000 preview particles and 2 MiB inputs/uploads.
It preserves existing files, shows no inferred bonds, and provides no automatic
force-field assignment, molecular packing or interactive atom placement.
The [system-builder guide](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/system-builder.md)
describes the workflow and temperature convention. Input validation does not
establish dynamical stability, equilibration or material accuracy.

**Simulate** keeps the trajectory, playback and recorded measurements in view.
**Runs** opens saved results. **Studies** reads registered protocols and
published comparison bounds, preserving inconclusive results and parent
counts. The browser also reads the saved copper coordinate arrays directly,
including their recorded elapsed-time origins. Source units require the
recorded copper protocol and a matching measurement-file receipt.

Close the browser tab normally. Press Ctrl+C in the launching terminal to
close the local server and request a cooperative stop for an active run.
Closing just the tab lets the local simulation continue. Use **Analysis** in
the same browser for scientific comparisons and exports. Optional media and
plots extras supply MP4 and PNG/PDF/SVG rendering; CSV needs no plotting extra.

To use a remote machine, run `make up BROWSER=0` there, then on your computer:

```sh
ssh -N -L 8765:127.0.0.1:8765 user@server
```

Open `http://127.0.0.1:8765` locally. Inputs and simulations stay on the remote
machine. Keep both forwarded ports equal. This supplies access to the
single-workspace application; shared public accounts and isolated workspaces
are outside this setup. Developers can use `make api-dev` and `make dev` in
separate terminals for Next.js hot reload through the same Python API.

The [GUI workbench guide](https://github.com/Exciton-Research/matterweave-gui/blob/main/docs/workbench.md)
describes recording, analysis, file boundaries and current coverage. Its
historical React migration record reports 47 passing Python tests, two
frontend regressions, and a browser flow against actual
model-fluid and copper data. It checks both 222 historical diagnostic rows
and the completed precision study's 132 diagnostics and five interactions,
including compressed reports and recorded physical times. The original
trajectory reader and scientific movie renderer remain unchanged. These are software and
reporting checks, rather than a material-accuracy or equilibration certificate.
The completed browser-only migration adds the Analysis page and removes the
desktop modules. Current GUI validation covers 73 Python tests, five frontend
tests, MP4 and figure export, and real Chromium workflows without a Tk display.
