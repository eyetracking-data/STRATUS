"""Rebuild clean_reference_segments.csv from the original ETDD70/Autism CSVs.
Usage: python decision_records/rebuild_reference.py <repo_project_dir> <etdd70_csv_dir> <autism_csv_dir> <out.csv>
Writes CRLF line endings (as pandas does on Windows), which reproduces the published
SHA-256 c4e4b81c948e28c80e0ba50c84e118e54081d5257cb3c5b7a2a9d1e85e467525."""
import sys, hashlib
sys.path.insert(0, sys.argv[1] + "/src")
import pandas as pd
from stratus.loaders import load_dataset, extract_valid_segments
segs = []
for folder, ds in [(sys.argv[2], "dyslexia"), (sys.argv[3], "autism")]:
    df = load_dataset(folder, dataset=ds, n_files=10)
    segs.append(extract_valid_segments(df, segment_seconds=8.0, max_segments_per_participant=1,
                                       min_valid_fraction=0.98, selection_seed=42))
data = pd.concat(segs, ignore_index=True).to_csv(index=False, lineterminator="\r\n").encode()
open(sys.argv[4], "wb").write(data)
print(hashlib.sha256(data).hexdigest())
