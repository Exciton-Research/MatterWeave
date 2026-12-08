# Precision-study figures and recorded trajectories

The [precision results](copper-precision-results.md) report measured copper
responses and all registered comparison outcomes. The
[evidence guide](copper-precision-evidence.md) describes the recorded inputs,
verification and published data bundles. Secondary
[stress](copper-precision-stress.md) and
[density-displacement](copper-density-response.md) analyses retain the same
parent groups and source identities.

## View and analyze results

Open supported reports in the browser workbench's **Analysis** page. The
[workbench guide](workbench.md) explains result loading, curvature plots,
recorded intervals, figure export and movie export. The
[gallery](gallery.md) links the published figures and movies.

The movies display saved particle coordinates. Their physical-time labels
use the recorded timestep and frame spacing. Display radii are illustrative;
periodic wrapping changes the displayed positions. Particle motion alone
does not establish equilibration or ensemble uncertainty.

## Reproduce rendered trajectories

With the GUI and its frontend development dependencies available, run from
the engine checkout:

```bash
python devtools/render_webgl_media.py --out build/new-webgl-media
```

This renders the retained coordinate frames through the browser workbench.
Media receipts identify the source frames, renderer and encoding checks.
Rendering is separate from the simulation and analysis. Plotting and media
dependencies are optional; see the GUI's installation instructions.

## Manuscript resources

Manuscripts, templates and article-production commands are maintained in the
workspace's [paper collection](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/README.md).
The [precision manuscript workflow](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-precision-workflow.md)
documents those tools separately from the engine and its numerical validation.
