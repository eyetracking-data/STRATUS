import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
REPO=Path(sys.argv[1]); REF=sys.argv[2]
spec=importlib.util.spec_from_file_location("runner", REPO/"scripts/run_hybrid_experiment.py")
r=importlib.util.module_from_spec(spec); sys.modules["runner"]=r; spec.loader.exec_module(r)
ref=pd.read_csv(REF, low_memory=False); ref["participant_id"]=ref["participant_id"].map(r.normalize_id)
split=pd.read_csv(REPO/"results/tables/participant_split.csv", dtype=str); split["participant_id"]=split["participant_id"].map(r.normalize_id)
cases=r.build_clean_cases(ref)
avail={(str(f["dataset"].iloc[0]), r.normalize_id(f["participant_id"].iloc[0])) for f in cases.values()}
test={(a.dataset,a.participant_id) for a in split.itertuples(index=False) if a.split.lower()=="test" and (a.dataset,a.participant_id) in avail}
tc=r.generate_prepared_cases(cases, test, r.EVAL_SEEDS, r.SEVERITIES, r.CORRUPTIONS, cap_per_dataset=None, selection_seed=r.RANDOM_SEED+4)
rows=[]
for c in tc:
    d=c.diag; v=d["true_regime"].value_counts().to_dict(); v["dataset"]=c.dataset; v["corruption"]=c.corruption; rows.append(v)
df=pd.DataFrame(rows).fillna(0)
print(df.groupby("dataset").sum(numeric_only=True))
print(df[df.corruption.isin(["short_gap","long_gap"])].groupby("dataset").sum(numeric_only=True))
