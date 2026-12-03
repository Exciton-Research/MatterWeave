# Diagnostic-study draft package verification

The final build records fresh wheel and source-archive verification here
after the copper diagnostic study and final paper revision. Completion is
established by the populated verification receipts. `packaging.json` identifies
the exact source commit and checksums; the distributions are retained locally
under `build/copper-sampling-final-dist`. This is a draft verification, not a
public release, and author/license metadata remains pending.

Checks compare all 310 runtime module bytes and current documentation, paper,
inference-summary and scientific-helper files against the distributions.
Nine research-tool tests execute from the extracted source archive on Python
3.14 and 3.10. Installed-wheel probes continue the new cold and warm native
checkpoints by one step with exact source-output comparison and unchanged
inputs. Raw production trajectories remain in the separate repository evidence
archives; they are not silently counted as source-archive fixtures.

The four earlier 2414-test runtime matrices are reused only because all runtime
module bytes are unchanged. New scientific-tool counts remain separate. The
previous common-window package proof and distributions are preserved.

The source archive also includes the four recorded copper videos, two GIF
previews and figure PNGs embedded in the README and study guides. The media
receipt checks every GIF frame against its recorded coordinates; package
checks compare the bundled bytes and run all local documentation links from
the extracted source archive.
