# Recorded fresh-material trajectories

These five movies use the current browser workbench's shaded WebGL renderer
and actual saved particle centers. All use seed 202612071. They are selected
illustrations from the complete 92-trajectory campaign, not extra independent
replicas. The [scientific results](../../materials-campaign-results.md) and
[fixed methods](../../materials-campaign.md) retain all states, measured
temperatures, practical comparisons and finite-window limitations.

Temperature labels denote thermostat targets. Argon uses the scaled
linear-force-shifted LJ model; silicon uses SW at zero pressure; molten NaCl
uses the recorded Tosi-Fumi law with PPPM at 1 bar. The refined water movie
uses the 7.5 A cutoff, alpha 0.6/A, order five and 40^3 mesh. The polymer
movie uses a fresh eight-bead WCA/FENE melt at reduced density 0.85.
Water colors are O gold/H blue; salt colors are Na gold/Cl blue. Display
radii and colors are arbitrary. Polymer bonds are not drawn.

Every full MP4 includes all selected saved frames and the final endpoint,
at 20 display frames/s without interpolation. Each GIF shows its first 81
frames at that same cadence. Statistical primary windows exclude the final
endpoint. Display duration is separate from simulation time. Silicon and
salt retain their changing recorded cells; coordinates wrap periodically.
Polymer time is explicitly reduced tau. Movies alone do not establish
equilibration, phase boundaries, transport or experimental accuracy.

## Argon-scaled LFS fluid | target 119.8 K

[![Recorded argon trajectory](argon.gif)](argon.mp4)

256 particles, NVT. Full movie: 129 frames, 20-100 ps. GIF: 20-70 ps.

## Diamond silicon | target 900 K

[![Recorded silicon trajectory](silicon.gif)](silicon.mp4)

216 particles, NPT. Full movie: 107 frames, 2.025-6 ps. GIF: 2.025-5.025 ps.

## Molten sodium chloride | target 1300 K

[![Recorded salt trajectory](salt.gif)](salt.mp4)

512 particles, NPT. Full movie: 101 frames, 3-8 ps. GIF: 3-7 ps.

## Refined rigid water | target 350 K

[![Recorded water trajectory](water.gif)](water.mp4)

375 particles, NVT. Full movie: 121 frames, 2-8 ps. GIF: 2-6 ps.

## Fresh eight-bead polymer melt | target 1.2 reduced

[![Recorded polymer trajectory](polymer.gif)](polymer.mp4)

512 particles, NVT. Full movie: 81 frames, 500-1000 tau. GIF: 500-1000 tau.

## Reproduce and verify

The [plan](plan.json), individual movie receipts and
[verification](verification.json) identify the source SHA256, every step
and elapsed time, the explicit unit, renderer hash and encoded video hash.
Verification decodes each full MP4 and checks its frame count, compares
first/middle/last frames with actual browser PNGs, and checks every GIF
frame's timing. Recorded positions are the source of both previews and MP4s.

Install the sibling GUI's optional media dependencies and frontend tools,
plus Playwright/Chromium, and run from the engine checkout into a new folder:

```bash
python devtools/materials_campaign_media.py --out build/fresh-material-movies
```

The optional publication wrapper reuses the unchanged runtime renderer and
adds model, sampling-window and physical/reduced-time labels. It changes no
simulation coordinates or particle types.
