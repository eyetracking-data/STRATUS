import sys, importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd
REPO=Path(sys.argv[1]); REF=sys.argv[2]; OUT=Path(sys.argv[3]); OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location("runner", REPO/"scripts/run_hybrid_experiment.py")
r=importlib.util.module_from_spec(spec); sys.modules["runner"]=r; spec.loader.exec_module(r)
ref=pd.read_csv(REF, low_memory=False); ref["participant_id"]=ref["participant_id"].map(r.normalize_id)
split=pd.read_csv(REPO/"results/tables/participant_split.csv", dtype=str)
split["participant_id"]=split["participant_id"].map(r.normalize_id)
cases=r.build_clean_cases(ref)
avail={(str(f["dataset"].iloc[0]), r.normalize_id(f["participant_id"].iloc[0])) for f in cases.values()}
sel=lambda s:{(a.dataset,a.participant_id) for a in split.itertuples(index=False) if a.split.lower()==s and (a.dataset,a.participant_id) in avail}
train,test=sel("train"),sel("test")
tc=r.generate_prepared_cases(cases, train, r.TRAIN_SEEDS, r.SEVERITIES, r.CORRUPTIONS, cap_per_dataset=120, selection_seed=r.RANDOM_SEED+2)
model=r.fit_hybrid(tc, c_value=1.0, max_samples_per_class=75000, seed=r.RANDOM_SEED+3)
test_cases=r.generate_prepared_cases(cases, test, r.EVAL_SEEDS, r.SEVERITIES, r.CORRUPTIONS, cap_per_dataset=None, selection_seed=r.RANDOM_SEED+4)
print(len(test_cases), flush=True)
def n_iv(a): return int(1+np.sum(a[1:]!=a[:-1]))
rows=[]
for k,case in enumerate(test_cases):
    d=case.diag.reset_index(drop=True)
    em=model.emission_log_probabilities(d,case.fs_hz); post=np.exp(em.max(axis=1))
    refst=d["true_regime"].to_numpy(str)
    finite=~d["m_t"].to_numpy(bool)
    for name,lam in [("Hybrid-P",0.0),("STRATUS-H",1.0)]:
        idx=model.predict(d,case.fs_hz,lam)
        out=r.apply_policy(d,idx,expanded=True)
        st=out["pred_regime"].to_numpy(str)
        xin,yin=d["x_degraded"].to_numpy(float),d["y_degraded"].to_numpy(float)
        xo,yo=out["x"].to_numpy(float),out["y"].to_numpy(float)
        same=(np.isnan(xin)&np.isnan(xo))|(np.isclose(xin,xo,atol=1e-9)&np.isclose(yin,yo,atol=1e-9))
        changed=~same
        rep=(st=="Unstable")
        false_rep=rep&np.isin(refst,["Stable","Movement"])
        rows.append(dict(dataset=case.dataset,participant=case.participant_id,corruption=case.corruption,severity=case.severity,seed=case.seed,method=name,
            T=len(d), intervals=n_iv(st), intervals_ref=n_iv(refst), singleton_finite=int(sum(1 for i in range(len(st)) if finite[i] and (i==0 or st[i]!=st[i-1]) and (i==len(st)-1 or st[i]!=st[i+1]))),
            changed=int(changed.sum()), withheld=int((st=="LossLong").sum()), interpolated=int((st=="LossShort").sum()),
            repaired=int(rep.sum()), false_repair=int(false_rep.sum()),
            rep_lowconf=int((rep&(post<0.6)).sum()), false_rep_lowconf=int((false_rep&(post<0.6)).sum()),
            state_acc=float((st==refst).mean())))
    if (k+1)%300==0: print(k+1, flush=True)
df=pd.DataFrame(rows); df.to_csv(OUT/"provenance_all_sequences.csv",index=False)
