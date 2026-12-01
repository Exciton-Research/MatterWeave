# Independent analysis of the exploratory fluid observations

PyMBAR 4.0.3 checks all 16 refined replica estimates and their 16 paired
coarse controls on exactly the same selected configurations, reduced
energies and counts. Both original timesteps are included. No simulation
is repeated or altered by this check.

The maximum free-energy profile difference is 2.68e-12 per particle,
maximum overlap-matrix difference 2.06e-12 and maximum BAR endpoint
difference 1.42e-13. SciPy independently forms pointwise Student intervals
across PyMBAR replica endpoints and checks the saved intervals.

`results.json` records each comparison, input digests, tolerances, software
versions and PyMBAR source hashes. The constant-ensemble control in
`devtools/test_scientific_tools.py` independently checks the checker against
known nonzero free energies and unequal sample counts.

```sh
python3 -m pip install -r benchmarks/requirements-science.txt
python3 -m benchmarks.fluid_independent --data benchmarks/results/fluid-free-energy \
  --out build/fluid-independent.json
```

Agreement verifies numerical analysis and interval arithmetic, not
independence of selected frames, equilibration, coverage or absolute
interacting free-energy accuracy. The fresh-seed confirmation and size
controls have a separate frozen protocol in `paper/confirmation-protocol.json`.
