# Precision results, manuscripts and recorded movies

The independent precision campaigns have completed their fixed endpoints; see the [complete outcomes](copper-precision-results.md). Their registered design,
analysis, independent verifier, publisher and report generators are separate
from the earlier results. Templates under `paper/templates/` supply the
outcome-bound article and supplement. The active
paper PDFs now use the complete verified precision outcomes, including every
failed and inconclusive comparison. The original intervals and manuscripts remain archived.

After [publishing the verified cohorts](copper-precision-evidence.md), generate
the complete secondary [stress](copper-precision-stress.md) and
[density-displacement](copper-density-response.md) reports. The result
generator requires complete cohorts and binds both secondary reports to the
exact primary analysis. It produces full-precision CSV values, all primary
tables, all 145 registered scalar diagnostic rows, five PDF/PNG figures,
and a results narrative with the original interval classifications.

```bash
python -m paper.generate_copper_precision \
  --main benchmarks/results/copper-precision \
  --native benchmarks/results/copper-native-precision \
  --stress build/copper-precision-stress.json \
  --density build/copper-density-response --out paper
```

The optional `--render-manuscripts` flag renders the article and supplement
from the reviewed templates only after outcome generation succeeds. It
accepts the exact archived pre-precision manuscripts or unchanged rendered
templates; it refuses to overwrite additional author edits. The new article
centers on heating, dilation, stress convention and the complete microscopic
interaction. Software controls and the full diagnostic record belong in the
supplement. Generated decisions can remain inconclusive: rendering never
changes a margin, sampling window, model or outcome to make the paper pass.
Author metadata remains pending before external submission.

The current README and gallery show WebGL renderings of the same retained
coordinates. Build and verify fresh copies with the sibling GUI and its
frontend development dependencies available:

```bash
python devtools/render_webgl_media.py --out build/new-webgl-media
```

The [rendering record](media/webgl/README.md) documents source hashes, exact
frame/time selections, the shared browser renderer and decoded-frame checks.
Both main movies retain 320 primary frames; warm companions retain 192.
Previews use the first 81 recorded frames, at 20 display frames/s, without
interpolation. Physical-time labels come from the original recordings.

The original archived rendering can still be reproduced from its explicit
public raw subset:

```bash
python -m devtools.build_precision_media \
  --main benchmarks/results/copper-precision \
  --native benchmarks/results/copper-native-precision \
  --out docs/media/precision
python -m devtools.build_precision_media \
  --main benchmarks/results/copper-precision \
  --native benchmarks/results/copper-native-precision \
  --out docs/media/precision --verify
```

The two main Mishin A/C videos retain all 320 primary frames; both companion
videos retain all 192. Each has a lossless PNG poster and an 81-frame GIF
preview from the start of its primary interval. Source time labels use the
actual 1- or 2-fs timestep and 5-ps recording gap, at 20 display frames per
second. There is no interpolation. GIF pixels must match the quantized
original render exactly; every decoded MP4 frame must match the source render
within the fixed mean RGB error bound of eight. Arbitrary display radii and
periodic wrapping are disclosed. Individual motion is not an equilibration
test or a measurement of ensemble uncertainty.

The historical coordinate renderer and trajectory reader stay byte-identical
to the earlier recorded-media validation. The NPZ reader and encoder are
identified by hash, with Pillow and encoder versions in the media manifest.
Rendering needs the separate GUI source or installed package, Pillow and
imageio-ffmpeg; plotting needs Matplotlib. These remain optional research
tools, outside the core engine's mandatory dependencies.

The precision research controls require NumPy. With the arrays extra present,
all 23 controls run; without it, their classes are explicitly skipped so
standard-library-only test discovery still works. No physics assertion is
weakened in the NumPy runs. The density controls additionally use the two
identified original copper tables from `../potentials`, as specified by the
registered source-checkout design.

After compiling the rendered manuscripts with Tectonic and retaining their
logs, `paper.verify_copper_precision_documents` checks bibliography/reference
resolution, overfull text, embedded fonts, generated results, raw evidence,
documented examples and the separate research-test logs. It reuses the earlier
full engine matrices only after all 310 runtime module hashes match exactly.
Synthetic layout-test PDFs are explicitly rejected as production papers.
The proof certifies document and evidence integrity, not canonical sampling,
confidence coverage, a bulk limit or agreement with experiment.

## Automatic local completion

Once both registered collectors and analyzers have started, their fixed
outputs can feed the entire local reporting sequence without altering a
scientific parameter:

```bash
python -m benchmarks.copper_precision_completion run --watch \
  --tex-engine /path/to/tectonic --workers 4
```

The runner verifies that every pinned program is committed. It waits for
complete cohort reports, checks the registered process health where local
process receipts exist, and retains failures. It then independently verifies
raw records, publishes the bounded evidence bundles, archives the complete
raw data locally, evaluates both secondary analyses, renders the figures,
movies and manuscripts, updates the README/docs, compiles both papers and
checks their evidence chain. No trajectory is added, shortened or changed
according to the statistical outcome. A cohort may complete while one or
more scientific comparisons remain inconclusive.

Stage receipts, logs and the current status live under
`build/copper-precision-completion/`. An interrupted runner can use
`--resume --watch` only with the identical environment and verified completed
outputs. A failed stage retains its partial evidence for inspection. This
runner does not upload archives, create workflows, commit or push; generated
changes remain available for final scientific review and focused commits.
