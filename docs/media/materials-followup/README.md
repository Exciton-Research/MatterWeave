# Recorded precision and salt follow-up trajectories

These four illustrations use actual saved particle centers and the browser
workbench's current WebGL renderer. They come from the completed fixed
follow-up, separately from the preceding 92-trajectory campaign. The
[results](../../materials-followup-results.md) report all 96 native runs and
32 source controls from four separate seed groups. The [methods](../../materials-followup.md)
give every cohort, preparation and fixed comparison margin.

Argon, polymer and silicon use fresh seed 202612081. The refined salt uses
original seed 202612071 and preserves its original endpoint positions,
velocities and cell, with new thermostat/piston chains and no velocity
rescaling. Its displayed time is time after the refined restart, not total
parent age. Add 8 ps to obtain age since the original target-stage start.
The salt has a 96^3 mesh at alpha 0.6/A, order five; this is a thermal
continuation, distinct from the earlier short numerical-control branches.

Targets label thermostat settings; measured temperatures and pressures are
reported in the results. Every full MP4 shows all selected saved frames at
20 display frames/s without interpolation. GIFs retain the first 81 frames
at 50 ms/frame. The final endpoint appears in the movies and is excluded
from primary statistical means. Silicon and salt use their recorded changing
cells. Coordinates wrap periodically. Polymer time is reduced tau, and
polymer bonds are not drawn. Colors and display radii are arbitrary.
Movies do not establish equilibration, phase boundaries or experimental
accuracy.

## Argon-scaled LFS fluid | target 89.85 K

[![Recorded argon trajectory](argon.gif)](argon.mp4)

108 particles, NVT, seed 202612081. Full MP4: 129 frames, 50-250 ps. GIF: 50-175 ps.

## Eight-bead polymer melt | target 0.8 reduced

[![Recorded polymer trajectory](polymer.gif)](polymer.mp4)

512 particles, NVT, seed 202612081. Full MP4: 81 frames, 1000-2000 tau. GIF: 1000-2000 tau.

## Diamond silicon | target 295.65 K

[![Recorded silicon trajectory](silicon.gif)](silicon.mp4)

216 particles, NPT, seed 202612081. Full MP4: 107 frames, 10.125-30 ps. GIF: 10.125-25.125 ps.

## Refined molten sodium chloride | target 1300 K

[![Recorded salt trajectory](salt.gif)](salt.mp4)

512 particles, NPT, seed 202612071. Full MP4: 107 frames, 4.05-12 ps. GIF: 4.05-10.05 ps.

Original parent ages: 12.05-20 ps in the full MP4.

## Reproduce and verify

The [plan](plan.json), per-movie receipts and
[verification](verification.json) identify every recorded step and time,
the coordinate-source hash, retained renderer and encoded files. Each MP4
is decoded to check frame count and compare its first/middle/last frames
with browser PNGs. Every GIF frame's timing is checked.

Install the sibling GUI's media extras and frontend dependencies, plus
Playwright/Chromium, and run from the engine checkout into a new folder:

```bash
python devtools/materials_followup_media.py --out build/materials-followup-movies
```

The publication wrapper adds model, cohort and time labels to the unchanged
runtime renderer. It does not alter simulation coordinates.
