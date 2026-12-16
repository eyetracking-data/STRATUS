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
train={(a.dataset,a.participant_id) for a in split.itertuples(index=False) if a.split.lower()=="train" and (a.dataset,a.participant_id) in avail}
# identical to scripts/make_qualitative_figure.py
tc=r.generate_prepared_cases(cases, train, r.TRAIN_SEEDS, r.SEVERITIES, r.CORRUPTIONS, cap_per_dataset=120, selection_seed=r.RANDOM_SEED+2)
model=r.fit_hybrid(tc, c_value=1.0, max_samples_per_class=75000, seed=r.RANDOM_SEED+3)
q=lambda m: float(np.nanmean([1-m["long_hallucination"],m["short_recovery"],m["movement_preservation"],m["stable_preservation"],m["unstable_repair_score"]]))
ACTION={"Stable":"preserve","Movement":"preserve","LossShort":"interpolate","LossLong":"keep missing","Unstable":"rolling median"}
summary={}
for seg,corr,sev,seed in [("ETDD70__1003__seg0","mixed","medium",5),("Autism__37__seg18","mixed","medium",2)]:
    case=r.prepare_case(cases[seg],corr,sev,seed)
    d=case.diag.reset_index(drop=True)
    idx_h=model.predict(d,case.fs_hz,1.0); idx_p=model.predict(d,case.fs_hz,0.0)
    out_h=r.apply_policy(d,idx_h,expanded=True); out_p=r.apply_policy(d,idx_p,expanded=True)
    mh=r.evaluate_output(out_h,case.width,case.height); mp=r.evaluate_output(out_p,case.width,case.height)
    em=model.emission_log_probabilities(d,case.fs_hz)
    conf=np.exp(em.max(axis=1)); conf[d["m_t"].to_numpy(bool)]=np.nan
    rec=pd.DataFrame({
        "t_s": d["time_s"]-d["time_s"].iloc[0],
        "state_internal":[r.EXPANDED_STATES[i] for i in idx_h],
        "state":out_h["pred_regime"].values,
        "state_hybrid_p":out_p["pred_regime"].values,
        "reference_state":d["true_regime"].values,
        "m_t":d["m_t"].values,"gap_s":d["r_t"].values/case.fs_hz,
        "c_t":d["c_t"].values,"u_t":d["u_t"].values,"p_t":d["p_t"].values,
        "max_posterior":conf,
        "x_in":d["x_degraded"].values,"y_in":d["y_degraded"].values,
        "x_out":out_h["x"].values,"y_out":out_h["y"].values})
    rec["action"]=rec["state"].map(ACTION)
    xin,xout,yin,yout=rec.x_in.values,rec.x_out.values,rec.y_in.values,rec.y_out.values
    same=((np.isnan(xin)&np.isnan(xout))|(np.isclose(xin,xout,atol=1e-9,equal_nan=False)&np.isclose(yin,yout,atol=1e-9)))
    rec["value_changed"]=~same
    rec.to_csv(OUT/f"{seg}_samples.csv",index=False)
    # compact into intervals of equal public state
    key=rec["state"].values; brk=np.r_[True, key[1:]!=key[:-1]]; gid=np.cumsum(brk)
    iv=rec.groupby(gid).agg(t_start=("t_s","first"),t_end=("t_s","last"),n=("t_s","size"),state=("state","first"),action=("action","first"),
        internal=("state_internal",lambda s:"/".join(sorted(set(s)))),
        ref_major=("reference_state",lambda s:s.value_counts().index[0]),
        ref_agree=("reference_state",lambda s:None),
        gap_s=("gap_s","max"),u_max=("u_t","max"),c_max=("c_t","max"),post_min=("max_posterior","min"),
        changed=("value_changed","sum"),hp_disagree=("state_hybrid_p",lambda s:None)).reset_index(drop=True)
    starts=np.where(brk)[0]; ends=np.r_[starts[1:],len(rec)]
    iv["ref_agree"]=[float((rec.reference_state.values[a:b]==rec.state.values[a:b]).mean()) for a,b in zip(starts,ends)]
    iv["hp_disagree"]=[int((rec.state_hybrid_p.values[a:b]!=rec.state.values[a:b]).sum()) for a,b in zip(starts,ends)]
    iv.to_csv(OUT/f"{seg}_intervals.csv",index=False)
    # reference intervals count
    rk=rec.reference_state.values; ref_iv=int(np.r_[True, rk[1:]!=rk[:-1]].sum())
    pk=rec.state_hybrid_p.values; p_iv=int(np.r_[True, pk[1:]!=pk[:-1]].sum())
    s={"samples":len(rec),"fs":case.fs_hz,"intervals_H":len(iv),"intervals_P":p_iv,"intervals_ref":ref_iv,
       "Q_H":q(mh),"Q_P":q(mp),"MAE_H":mh["mae"],"MAE_P":mp["mae"],
       "state_acc_H":float((rec.state==rec.reference_state).mean()),"state_acc_P":float((rec.state_hybrid_p==rec.reference_state).mean()),
       "samples_by_action":rec.action.value_counts().to_dict(),
       "changed_by_action":rec.groupby("action").value_changed.sum().astype(int).to_dict(),
       "missing_out":int(np.isnan(xout).sum())}
    summary[seg]=s
    print(seg, json.dumps(s, indent=1, default=float))
    pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
    print(iv.round(3).to_string())
json.dump(summary, open(OUT/"summary.json","w"), indent=1, default=float)
