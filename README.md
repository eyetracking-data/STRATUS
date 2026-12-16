# STRATUS

**Auditable Decision Chains for Time-Series Preprocessing**

Code, results, and verification scripts for the paper *STRATUS: Auditable Decision Chains for Time-Series Preprocessing* (Jennifer Landes, Meike Klettke; submitted to the BTW 2027 workshop DE4DS).

STRATUS turns local time-series preprocessing into an explicit decision chain: interpretable **diagnostics** → an operational **state** per sample → a fixed **action**. Stable and moving samples are preserved, short gaps (≤ 0.5 s) are interpolated, long gaps are deliberately **kept missing**, and unstable finite values are replaced by a rolling median. Every decision is recorded per sample. A selective hybrid hidden Markov model (**STRATUS-H**) adds learned temporal coupling only inside finite blocks; the matched control **Hybrid-P** is identical except for the temporal decoding. The case study uses two public eye-tracking datasets (ETDD70, Eye-Tracking Autism).

![STRATUS architecture](paper/figures/figure1_architecture.png)

Raw third-party eye-tracking data are **not** redistributed (see [Data](#data-and-licenses)).

## Where is what

```text
STRATUS/
├── src/stratus/          Core library: diagnostics, states, hybrid HMM, policy, metrics, baselines
├── scripts/              Quality experiments, qualitative figure, result verification
├── decision_records/     Decision-record analysis (paper Section 6.1) and reference rebuild
├── runtime_benchmark/    Processing-cost benchmark (paper Section 6.4): code, 4,200 timings, verification
├── results/
│   ├── hybrid/           Main results of the paper (primary, shifted, weight sensitivity, qualitative)
│   ├── tables/           Participant split, reference metadata, earlier baseline tables
│   └── figures/          Exploratory plots from earlier experiment versions
├── pointwise-baseline/   Pointwise-D versus STRATUS-D persistence ablation
├── paper/figures/        Figures used in the current paper
├── docs/                 Model, metrics, reference data, reproduction guide
├── notebooks/            Original case-study notebook (reference-window extraction)
├── data/                 Instructions and empty placeholders for the raw datasets
├── tests/                Automated tests
└── archive/              Figures and bibliography of earlier manuscript versions (not used)
```

### Paper → files

| Paper | Content | Files |
| --- | --- | --- |
| Fig. 1, Fig. 2 | Architecture, controlled contrasts | [`paper/figures/`](paper/figures/) |
| Tab. 2 | Reference windows and split | [`results/tables/participant_split.csv`](results/tables/participant_split.csv), [`results/tables/reference_extraction_summary.csv`](results/tables/reference_extraction_summary.csv) |
| Tab. 3, Tab. 5 | Primary and per-dataset results | STRATUS-H, Hybrid-P, Pointwise-D, STRATUS-D: [`results/hybrid/primary/`](results/hybrid/primary/) (`macro_results.csv`, `dataset_results.csv`); oracle, STRATUS-BW, context baselines: [`results/tables/macro_results.csv`](results/tables/macro_results.csv) |
| Sec. 6.1, Tab. 4, Fig. 3 | Decision records, qualitative examples | [`decision_records/`](decision_records/), [`results/hybrid/qualitative/`](results/hybrid/qualitative/), [`paper/figures/figure2_qualitative_hybrid.pdf`](paper/figures/figure2_qualitative_hybrid.pdf) |
| Sec. 6.2 | Coupling contrast with bootstrap intervals | [`results/hybrid/primary/paired_bootstrap_contrasts.csv`](results/hybrid/primary/paired_bootstrap_contrasts.csv) |
| Sec. 6.3 | Generator shift, weight sensitivity | [`results/hybrid/shifted/`](results/hybrid/shifted/), [`results/hybrid/weight_sensitivity/`](results/hybrid/weight_sensitivity/) |
| Sec. 6.4, Tab. 6 | Processing cost | [`runtime_benchmark/`](runtime_benchmark/) |

## Headline results

47 reference windows, a participant-separated 33/14 training/test split, and 2,100 held-out corruption sequences; equal-weight dataset macro-averages.

| Method | MAE ↓ | RMSE ↓ | Local-action score ↑ |
| --- | ---: | ---: | ---: |
| **STRATUS-H** | 3.598 | **14.615** | **0.920** |
| Hybrid-P | 3.825 | 14.821 | 0.914 |
| Pointwise-D | **3.566** | 22.703 | 0.882 |
| STRATUS-D | 4.849 | 32.456 | 0.841 |
| STRATUS-BW | 5.542 | 39.121 | 0.642 |

STRATUS-H minus Hybrid-P (isolated effect of temporal coupling): local-action score **+0.0057** [0.0043, 0.0071], MAE −0.227 [−0.320, −0.148], RMSE −0.206 [−0.348, −0.063]; all 14 test participants improve. Coupling costs 1.50× (Autism) to 2.65× (ETDD70) processing time for 8-second segments. Score definitions: [`docs/METRICS.md`](docs/METRICS.md); interpretation: [`docs/RESULTS_HYBRID.md`](docs/RESULTS_HYBRID.md).

## Installation

```bash
git clone https://github.com/eyetracking-data/STRATUS.git
cd STRATUS
python -m venv .venv          # then activate it for your operating system
python -m pip install --upgrade pip
python -m pip install -e ".[dev,notebook]"
python -m pytest
```

Python 3.11–3.13 is supported. The runtime benchmark machine used Python 3.13.16; exact versions are in [`runtime_benchmark/results/runtime/environment.json`](runtime_benchmark/results/runtime/environment.json).

## Verify the published results (no raw data needed)

```bash
python scripts/verify_hybrid_results.py                 # quality results, contrasts, invariants
python runtime_benchmark/verify_runtime_results.py      # 4,200 timings and aggregates
python scripts/run_hybrid_experiment.py --self-test --output /tmp/stratus-self-test
```

## Reproduce from the original datasets

1. Obtain ETDD70 and the Eye-Tracking Autism dataset ([`data/README.md`](data/README.md)).
2. Rebuild the exact reference file (checks the published SHA-256 `c4e4b81c…7525`):
   ```bash
   python decision_records/rebuild_reference.py . /path/to/etdd70_csv /path/to/autism_csv clean_reference_segments.csv
   ```
3. Rerun the experiments:
   ```bash
   python scripts/run_hybrid_experiment.py --reference clean_reference_segments.csv --output results/reproduced/primary
   python scripts/run_shifted_robustness.py --reference clean_reference_segments.csv --seeds 2
   python decision_records/decision_records_testset.py . clean_reference_segments.csv results/reproduced/decision_records
   ```

Rebuilding the reference file from the original sources and rerunning the primary study reproduced the file byte-identically and all 8,400 sequence-level results. Details: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`docs/REFERENCE_DATA.md`](docs/REFERENCE_DATA.md).

## Scope and validity

Operational labels are synthetic; `Movement` is a displacement proxy, not a clinical oculomotor category. The study uses one participant split; the shifted generator is a sensitivity check. Processing is offline, because complete gap lengths and centered windows use future observations. Timings come from one Windows 11 machine and short sequences.

## Data and licenses

ETDD70 and the Eye-Tracking Autism dataset belong to their original providers. Neither raw recordings nor coordinate-level reference segments are redistributed; see [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md). The code is licensed under [MIT](LICENSE). Citation metadata: [`CITATION.cff`](CITATION.cff).
