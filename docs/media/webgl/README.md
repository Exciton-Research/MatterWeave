# Recorded copper dynamics in the browser WebGL renderer

These current README/gallery presentations use the workbench's unchanged
`ParticleScene` WebGL renderer: shaded particle centers, the recorded periodic
cell, physical-time labels and an explicit source-frame counter. The camera
is fixed. Radii are arbitrary and bonds are not inferred.

| Movie | Recorded source | Full frames | Physical times, ps |
| --- | --- | --- | --- |
| main-A | Mishin, 864 atoms, LAMMPS NVT, 300 K | 320 | 800-2395 |
| main-C | Mishin, 864 atoms, LAMMPS NVT, 600 K | 320 | 800-2395 |
| warm-lammps | Mishin, 864 atoms, LAMMPS warm companion | 192 | 640-1595 |
| warm-native | Mishin, 864 atoms, MatterWeave warm companion | 192 | 640-1595 |
| mishin-T300 / mishin-T600 | Mishin, 864 atoms, MatterWeave NPT parents | 81 each | 0-160 |
| u3-T300 / u3-T600 | Universal-3, 864 atoms, MatterWeave NPT parents | 81 each | 0-160 |

Each full H.264 MP4 retains every recorded source frame in its declared
window, at 20 display frames/s. Main clips last 16 seconds; warm clips 9.6
seconds; NPT clips 4.05 seconds. GIFs use the first 81 frames at the same rate,
with a smaller 640-by-400 palette-quantized image. No coordinates are
interpolated. Crystal motion illustrates a single recorded trajectory;
it does not establish equilibration, independence or ensemble uncertainty.

Each movie's JSON identifies its original coordinate file and receipt,
their SHA256 values, every step and physical time, the source array index,
wrapped-coordinate hashes, render hashes and the unchanged WebGL source.
`verification.json` checks complete MP4 frame counts and compares first,
middle and last decoded video frames against the actual browser renders.
Mean absolute RGB error must remain below four intensity units. All 81 GIF
frames and 50-ms frame durations are checked. Original archived media retain
their original bytes and scientific source hashes.

With both sibling checkouts, GUI frontend development dependencies,
Playwright/Chromium and the GUI array/media extras installed:

```sh
python devtools/render_webgl_media.py --out build/new-webgl-media
```

Choose a fresh output directory. `PLAYWRIGHT_MODULE`, `CHROMIUM_EXECUTABLE`
and `CHROMIUM_ARGS_JSON` can select an existing browser environment. This
optional documentation build needs Node; using the installed browser GUI
still does not. Rendering reads the existing observations and does not run
new simulations or add independent scientific parents.
