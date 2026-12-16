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
sel=lambda s:{(a.dataset,a.participant_id) for a in split.itertuples(index=False) if a.split.lower()==s and (a.dataset,a.participant_id) in avail}
tc=r.generate_prepared_cases(cases, sel("train"), r.TRAIN_SEEDS, r.SEVERITIES, r.CORRUPTIONS, cap_per_dataset=120, selection_seed=r.RANDOM_SEED+2)
model=r.fit_hybrid(tc, c_value=1.0, max_samples_per_class=75000, seed=r.RANDOM_SEED+3)
test=r.generate_prepared_cases(cases, sel("test"), r.EVAL_SEEDS, r.SEVERITIES, r.CORRUPTIONS, cap_per_dataset=None, selection_seed=r.RANDOM_SEED+4)
rows=[]
for case in test:
    d=case.diag.reset_index(drop=True); refst=d["true_regime"].to_numpy(str)
    post=np.exp(model.emission_log_probabilities(d,case.fs_hz).max(axis=1))
    # error of the degraded and clean at repaired positions
    for name,lam in [("Hybrid-P",0.0),("STRATUS-H",1.0)]:
        st=r.apply_policy(d,model.predict(d,case.fs_hz,lam),expanded=True)["pred_regime"].to_numpy(str)
        rep=st=="Unstable"
        for rs in ["Stable","Movement","Unstable"]:
            m=rep&(refst==rs)
            rows.append(dict(dataset=case.dataset,corruption=case.corruption,method=name,ref=rs,n=int(m.sum()),n_low=int((m&(post<0.6)).sum())))
        rows.append(dict(dataset=case.dataset,corruption=case.corruption,method=name,ref="ALL_REF_UNSTABLE",n=int((refst=="Unstable").sum()),n_low=0))
        rows.append(dict(dataset=case.dataset,corruption=case.corruption,method=name,ref="ALL_SAMPLES",n=len(d),n_low=0))
df=pd.DataFrame(rows)
pd.set_option("display.width",200)
print(df.groupby(["dataset","method","ref"])[["n","n_low"]].sum())
print(df[df.ref.isin(["Stable","Movement","Unstable"])].groupby(["dataset","method","corruption","ref"]).n.sum().unstack().round(0))
