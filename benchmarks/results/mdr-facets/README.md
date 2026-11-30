# MDR multi-face confinement validation archive

The ordinary reference is revision
06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026. See
[face identity and source differences](../../../docs/mdr-facets.md).

Build the audit binaries from a matching serial SMALLBIG C++17
archive, its main object and its Lepton archive. This copies inputs into
the specified build directory and leaves the parent source tree untouched:

```sh
python3 -m benchmarks.mdr_facets_reference --source /path/to/lammps \
  --archive /path/to/liblammps.a --main-object /path/to/main.cpp.o \
  --lepton /path/to/liblammps_lepton.a --out build/facet-reference
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.mdr_facets \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/mdr-facets \
  --patched-lmp build/facet-reference/lmp \
  --rebuilt-lmp build/facet-reference/lmp-baseline \
  --tight-lmp build/facet-reference/lmp-tight
```

[results.json](results.json) separates the evidence:

- 120 unchanged-source nonadhesive controls, 19320 matched frames.
- 120 adhesive controls against the explicitly tighter source Newton
  tolerance, 19320 matched frames.
- 120 corresponding unchanged-source adhesive arithmetic audits.
- One single-region history-index audit, with rebuilt baseline and isolated
  index-correction results.
- Eighteen independent foundation integrations and 251 exact continuations.

Source trajectory controls use equivalent separate primitive faces, avoiding
the pinned source's single-region history permutation. Native retains the
original block/prism/capped-cylinder model. Five geometries, fixed/linear/
oscillatory motion, both damping modes, both tangential laws, zero/nonzero
adhesion and two bulk triggers exercise face switching, confinement and
shared particle properties. Inputs, source screens, owner/property dumps,
checkpoints and comparison summaries are retained. Modified source controls
are explicitly separate from unchanged-source results.

Largest unchanged-source force/property differences are 3.094e-11 and
1.178e-11. The tighter adhesive source gives 3.595e-11 and 3.378e-11.
Original adhesive source arithmetic instead gives maximum force/property
differences of 2.921e-7 and 2.814e-7. Native radius differences are zero in
both validated source matrices. Independent integrated foundation forces
agree within 1.674e-10.

The one-block source audit first differs at step 26 and reaches .37494 in
force. Changing only the contact-map direction gives maximum difference
1.999e-15 from native, while the rebuilt original reproduces the original
reference exactly. [history-index.patch](history-index.patch) and
[adhesive-tolerance.patch](adhesive-tolerance.patch) identify the isolated
changes; [audit-source-hashes.json](audit-source-hashes.json) identifies
source/archive/binary inputs. The second audit includes both the index
correction and tighter adhesive tolerance; its separate-face trajectory
controls have no nontrivial contact permutation.

Every matched matrix trajectory has exact midpoint continuation. Ten
additional NVT/Langevin continuations and a deleted-input NVE/NVT protocol
retain all face histories, radii, forces, spin and pressure. Earlier failing
single-region and loose-root pilot files remain available as diagnostic
artifacts. Boolean/exterior composite surfaces, rotating regions,
accelerated kernels and distributed execution were not executed.
