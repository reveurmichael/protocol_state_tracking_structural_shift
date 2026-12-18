# Legacy joint-error and paired metric-gap analysis

The original S1 analysis helper is restored byte for byte. Its SHA-256 is
`8f06d585c4c3849d669632fa48ceb3a4b932886761d93f5e018164eb4b297e41`, matching
the frozen dependency in both S2 and N3. Historical command defaults in this
file are preserved to retain that identity; use the portable entry points below.

Install the repository analysis dependencies, then run from the repository root:

```sh
python -m pip install -r code/requirements.txt
python code/verify_legacy_analysis.py
```

This gathers 13 byte-identical helper modules into `.audit/legacy/helpers/`,
validates their frozen hashes, and runs the N3 constructed tests (27/27), the
frozen strict scorer tests (13/13), and S2 constructed tests (11/11). The helper
gatherer reads the existing code directories and the pinned E3 archive. It never
substitutes a newly implemented scorer or changes a frozen hash.

For the empirical S1 checks and full S2 reproduction, first extract/verify E3:

```sh
python code/e3_backtest/verify.py --archive data/raw/a5_e3_results.tar.gz --output-dir .audit/e3
python code/verify_legacy_analysis.py --full
```

The full command checks the six archived S1 model/split slices for fixed runs
3 and 5, then runs a separately labelled synthetic pipeline test. It does not
claim those synthetic fixtures are experimental data or reproduce all five
historical S1 runs. `A5_S1_validate_joint_v1.py` now accepts `--source-dir`,
`--helpers-dir` and `--data-dir` instead of personal machine paths; its scientific
assertions are unchanged.

S2 then rescores all 6,240 saved E3 outputs, reproduces the original points and
paired transitions, and recomputes the 20,000-draw exploratory protocol-bootstrap
intervals with the recorded seeds. The command compares the result section with
the distributed report and checks byte identity of `e3_metric_gap.csv`,
`protocol_gap.csv` and `per_input_gap.jsonl`. Results and logs go under
`.audit/legacy/`; original data remain unchanged.

N3's check here covers its constructed weighting/scoring contracts, not a full
numerical replay of its inventory-bound five-checkpoint analysis. Its original
script and `--helper-dir` option remain unchanged. E3/S2 timing or outputs are
not re-generated, no models are loaded, and Length remains a nested subset of
Family rather than a separate independent sample.
