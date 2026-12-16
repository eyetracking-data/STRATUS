# Decision records (DE4DS 2027, Section 7.5)

Scripts behind the decision-record analysis and the reproduction check reported in the
DE4DS 2027 paper. Run them from the project directory `stratus-regime-aware-preprocessing/`.
`REPO` is that directory, `REF` the local `clean_reference_segments.csv`.

| Script | Purpose |
| --- | --- |
| `rebuild_reference.py REPO ETDD70_DIR AUTISM_DIR OUT.csv` | Rebuilds the reference file from the first ten original CSVs per dataset; prints its SHA-256 (expected `c4e4b81c...7525`). CRLF line endings are written explicitly, matching the original Windows run. |
| `decision_records_examples.py REPO REF OUT_DIR` | Per-sample and interval records for the two examples of the qualitative figure (ETDD70 1003, Autism 37). |
| `decision_records_testset.py REPO REF OUT_DIR` | Record statistics for all 2,100 held-out sequences (Hybrid-P and STRATUS-H). |
| `repairs_by_reference_state.py REPO REF` | Median replacements broken down by reference state, corruption, and posterior. |
| `reference_state_counts.py REPO REF` | Reference-state denominators of the test set. |

The model is fitted exactly as in `scripts/run_hybrid_experiment.py` (C = 1, lambda = 1,
seeds `RANDOM_SEED+2/+3`); the example values reproduce `results/hybrid/qualitative/figure2_examples.csv`.

`results/` contains aggregated outputs without coordinates. `*_samples.csv` files written by
`decision_records_examples.py` contain coordinate-level data and must not be committed.

Reproduction check (Linux, Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1):
`scripts/run_hybrid_experiment.py` on the rebuilt reference reproduces all 8,400
sequence-level results (max. absolute difference 3e-14) and all bootstrap intervals.
