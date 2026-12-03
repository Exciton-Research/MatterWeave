# Local simulation workbench

The separate MatterWeave GUI now opens a local browser workbench: persistent
navigation, run settings, a large orbitable particle view, recorded plots,
playback and a run inspector. The existing Tk interface remains available for
its detailed replica, paired-strain, curvature and movie-export tools.

![Browser workbench showing a recorded 2048-atom warm copper state](workbench.png)

The screenshot shows the earlier 800-ps diagnostic cohort, at 640 ps elapsed.
It illustrates the interface and recorded coordinates; it is not evidence
that the old warm-window or size comparisons converged. Those outcomes remain
inconclusive in the published report. The new
[independent precision study](copper-precision.md) is a separate campaign.

## Install and open

With the engine and `matterweave-gui` checkouts beside each other, run from
the engine checkout in a Python environment:

```sh
python -m pip install '.[arrays]' ../matterweave-gui
matterweave-gui --workspace ..
```

The GUI prints a loopback address and opens it in your browser. It requires
no Node, account, external server or automatic runtime downloads. NumPy is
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

The [GUI workbench guide](https://github.com/Exciton-Research/matterweave-gui/blob/main/docs/workbench.md)
describes recording, analysis, file boundaries and current coverage. Its
validation records 45 passing Python tests on a real Python 3.10/Tk display,
the browser flow against actual model-fluid and copper data, and an isolated
installed-package run and checkpoint continuation. These are software and
reporting checks, rather than a material-accuracy or equilibration certificate.
