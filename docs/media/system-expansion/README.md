# Recorded aluminium, polymer and water trajectories

These six movies use the current browser workbench's shaded WebGL renderer.
They retain actual saved particle centers, integration steps and elapsed time,
with a fixed camera and arbitrary display radii. Frames are not interpolated.
The [scientific results](../../system-expansion-results.md) and
[methods](../../system-expansion.md) define the models, measured responses,
uncertainty and sampling limits. Motion in a movie does not establish
equilibration or experimental accuracy.

| Aluminium: 500 atoms | Eight-bead melts: 512 beads | Water: 125 molecules |
| --- | --- | --- |
| [![Al at 300 K](aluminium-T300.gif)](aluminium-T300.mp4) | [![Polymer at reduced temperature 0.8](polymer-T0p8.gif)](polymer-T0p8.mp4) | [![Water at 300 K](water-T300.gif)](water-T300.mp4) |
| [![Al at 600 K](aluminium-T600.gif)](aluminium-T600.mp4) | [![Polymer at reduced temperature 1.2](polymer-T1p2.gif)](polymer-T1p2.mp4) | [![Water at 350 K](water-T350.gif)](water-T350.mp4) |

Aluminium uses the Mendelev 2008 EAM table, fixed FCC volume and a recorded
2-8 ps window. Its movies contain 121 frames, separated by 0.05 ps. Water
uses the original SPC/E-parameterized, shifted 6 A LJ + PPPM study and the
1-4 ps window: 121 frames separated by 0.025 ps. Gold centers are O and blue
centers are H; the colors and common display radii are visual conventions.
The water movies show the original thermal trajectories, rather than the
separate refined-electrostatics NVE controls.

Polymer movies show the separately fixed longer continuation, 160-240 tau:
81 frames separated by one reduced time unit. Their display explicitly says
`tau`, rather than picoseconds. All chains contain eight beads, with FENE
bonds and WCA repulsion. The renderer displays bead centers without drawing
chain bonds. The later higher-temperature gyration window difference remains
nonzero; the movie does not resolve that sampling limitation.

All six sources use seed 202612061. Each MP4 includes the sampling window's
final endpoint for playback; statistical windows exclude that endpoint.
Playback is 20 frames/s. GIFs retain the first 81 frames at the same cadence.

The [plan](plan.json), individual movie JSON receipts, keyframes and
[verification](verification.json) identify the source SHA256, every recorded
step/time, the time unit, browser scene hash and encoded video checksum.
Verification decodes every MP4, checks its frame count, compares first/middle/
last images against the actual browser PNGs and checks GIF frame timing.

To regenerate, install the sibling GUI's optional media dependencies and
frontend development tools, plus Playwright/Chromium, then run from the
engine source checkout into a new directory:

```bash
python devtools/system_study_media.py --out build/additional-webgl-movies
```

The GUI movie tool records the unchanged runtime particle renderer. Its
optional publication wrapper adds physical/reduced time labels and source
provenance; it does not change simulation coordinates or model types.
