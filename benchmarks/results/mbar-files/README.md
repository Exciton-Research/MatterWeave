# Source-compatible MBAR vector files

[Finished results](results.json) retain 24 actual source vector-file controls
with 252 samples, 48 executions of the original source converter,
and 24 independently enumerable file-to-MBAR partition pipelines.
There are 12 orthogonal and 12 tilted source controls, two held-window
lengths, three target-state counts and complete/short final windows.

The source producer records step zero. Native retains every sample and its
unequal state counts; the source converter retains 200 samples after equal-count
truncation. Native rewrites and original source files produce byte-identical
source arrays for that retained subset. Inputs, original/native text files,
source arrays, converter stdout/stderr and verification records are preserved.
Source coupling updates use the matching held-state schedule; these short
format fixtures do not establish equilibration.

Early build/mbar-io-benchmark and build/mbar-io-final-benchmark probes stopped
at an unsupported source expression and an incorrect assumption that step
zero would be omitted. This archive uses the completed observed-source
benchmark and preserves step zero.

Reproduce with `PYTHONPATH=. python3 -m benchmarks.mbar_io --lmp build/reference-fep/lmp --lammps-root .. --out /tmp/mbar-file-results`.

Final suites, examples and artifact checks are in [validation.json](validation.json).

Source and installed wheel each pass all 2,355 tests; the standard-library
run passes with 749 optional-dependency skips. Five older Morse checkpoints
and eleven historic checkpoints continue exactly. Executable JSON and MBAR
examples match source and installation byte-for-byte. All 304 package
modules match source, wheel and installation. Final hashes and checks are
recorded in [validation.json](validation.json).
