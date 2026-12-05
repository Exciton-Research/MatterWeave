# Local simulation workbench

The separate MatterWeave GUI now uses React, Next.js, TypeScript, Chart.js and
Lucide, matching RoboGoGoGo Studio's frontend foundation. It opens a browser
workbench with persistent
navigation, run settings, a large orbitable particle view, recorded plots,
playback and a run inspector. The existing Tk interface remains available for
its detailed replica, paired-strain, curvature and movie-export tools.

![React workbench showing recorded precision-study copper at 1200 ps elapsed](workbench.png)

The screenshot shows a completed 864-atom, 600-K source precision branch at
frame 240 and 1200 ps elapsed. It illustrates recorded coordinates; the
[complete independent precision results](copper-precision-results.md) supply
the statistical comparisons. Earlier inconclusive intervals remain unchanged.

## Install and open

From the GUI checkout with Python 3.10+, Node 22.6+ and Make installed:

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
**Simulate** keeps the trajectory, playback and recorded measurements in view.
**Runs** opens saved results. **Studies** reads registered protocols and
published comparison bounds, preserving inconclusive results and parent
counts. The browser also reads the saved copper coordinate arrays directly,
including their recorded elapsed-time origins. Source units require the
recorded copper protocol and a matching measurement-file receipt.

Close the browser tab normally. Press Ctrl+C in the launching terminal to
close the local server and request a cooperative stop for an active run.
Closing just the tab lets the local simulation continue. Use
`matterweave-gui --desktop` for the Tk analysis and export tools.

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
React migration validation records 47 passing Python tests on a real Python
3.10/Tk display, two frontend regressions, and a browser flow against actual
model-fluid and copper data. It checks both 222 historical diagnostic rows
and the completed precision study's 132 diagnostics and five interactions,
including compressed reports and recorded physical times. The original
trajectory reader and scientific movie renderer remain unchanged. These are software and
reporting checks, rather than a material-accuracy or equilibration certificate.
