"""CPU-only v4 reporting. Same KL/MIA/gap/bootstrap definitions as v3.1."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import v4_core as v
from . import config as C
from .evaluate_v3 import ExpData, analyze_run, at_point, PS_KEYS, Boot, paired_metric


class ExpV4(ExpData):
    def metrics_ps(self,U,mia_t,mia_r,ta,ra,sel,ref="R"):
        out,ps=super().metrics_ps(U,mia_t,mia_r,ta,ra,sel,ref)
        st=sel[self.test]; need=self.need[self.test]
        for name,g in (("need",need),("noneed",~need),("selected",st),("unselected",~st)):
            out[f"n_{name}"]=int(g.sum())
            for metric in ("kl","js","act","mia","ua"):
                out[f"{metric}_{name}"]=float(ps[metric][g].mean()) if g.any() else np.nan
        return out,ps


def get_exp(root,exp):
    ex=ExpV4.__new__(ExpV4); ex.exp=exp
    with np.load(root/"reference.npz") as z:
        ex.O,ex.R,ex.R2=z["logits_F"]
        mt,mr,ta,ra=z["logits_mia_test"],z["logits_mia_retain"],z["test_acc"],z["retain_acc"]
    with np.load(root/"split.npz") as sp:
        ex.y=sp["train_label"][sp["F_ids"]]; ex.y_clean=sp["y_clean"][sp["F_ids"]]
        ex.test=sp["split"]==1
    with np.load(root/"need.npz") as z: ex.need=z["need"]
    ex.need_t=ex.need[ex.test].astype(float); ex.nT=int(ex.test.sum())
    ex.mia_y=np.load(root/"mia_test_labels.npy")
    ex.R_ref=None
    ex.R_ref=ex.metrics(ex.R,mt[1],mr[1],float(ta[1]),float(ra[1]),np.zeros(len(ex.y),bool),ref=None)[0]
    ex.ua_ps_R,ex.mia_ps_R=ex.per_sample(ex.R,mt[1],mr[1])
    ex.ref_metrics={}
    for i,(name,z) in enumerate(zip(("O","R","R2"),(ex.O,ex.R,ex.R2))):
        ex.ref_metrics[name]=ex.metrics(z,mt[i],mr[i],float(ta[i]),float(ra[i]),np.zeros(len(ex.y),bool))[0]
    return ex


def final_point(an):
    i=-1
    row={k:float(a[i]) for k,a in an["S"].items()}
    row.update({f"{k}_ps":a[i] for k,a in an["PS"].items()})
    row.update(step=float(an["steps"][i]),ta_drop_tune=float(an["drop"][i]),test_drop=float(an["test_drop"][i]),
               retain_drop=float(an["retain_drop"][i]),t_unlearn=float(an["tsec"][i]))
    return row


def stats(points):
    if len(points)!=3 or any(x is None for x in points): return None
    ans=dict(seeds=list(v.SEEDS))
    for key in PS_KEYS: ans[f"{key}_ps"]=np.stack([p[f"{key}_ps"] for p in points])
    for key in ("gap_ra","gap_ta"): ans[f"{key}_seeds"]=np.array([p[key] for p in points])
    return ans


def report(out):
    from run_v4 import run_id, read, write, done
    out=Path(out)
    rows=[]; missing=[]; criteria=[]; ci_rows=[]; refs=[]; curve_rows=[]
    for exp in v.DATASETS:
        root=out/exp
        if not (root/"reference.npz").exists():
            missing.extend(f"{exp}/{p['method']}/{run_id(p)} (reference missing)" for p in v.plan() if p["exp"]==exp)
            continue
        ex=get_exp(root,exp); boot=Boot(ex.nT,C.N_BOOT)
        refs.extend(dict(exp=exp,model=name,**metrics) for name,metrics in ex.ref_metrics.items())
        for method in v.METHODS:
            points={}; logs={}
            for p in v.plan():
                if (p["exp"],p["method"])!=(exp,method): continue
                d=root/method/run_id(p); key=(p["mode"],p["strategy"],p["lam"],p["k"],p["seed"])
                if not done(d):
                    missing.append(f"{exp}/{method}/{d.name}"); continue
                log=read(d/"log.json")
                with np.load(d/"curve.npz") as z:
                    run={k:z[k] for k in z.files}
                mask=run["selected"]
                run["log"]=log
                an=analyze_run(run,ex,mask)
                if p["mode"]=="static":
                    for i,step in enumerate(an["steps"]):
                        curve_rows.append(dict(**p,step=step,V_drop=an["drop"][i],tuning_flags="; ".join(log["tuning_flags"]),
                                               **{k:vals[i] for k,vals in an["S"].items()}))
                pt=at_point(an,("delta",3.0)) if p["mode"]=="static" else final_point(an)
                # NaN runs are reported, never silently excluded from criteria.
                valid=pt is not None and log["stop_reason"]!="nan"
                points[key]=pt if valid else None
                logs[key]=log
                rows.append(dict(**p,status="ok" if valid else ("nan" if log["stop_reason"]=="nan" else "not_reached"),
                                 stop_reason=log["stop_reason"],actual_steps=log["actual_steps"],accepted_steps=log["accepted_steps"],
                                 target_rate=log.get("target_rate"),mean_target_gap=log.get("mean_target_gap"),
                                 train_Rs_seconds=log["rs_train_seconds"],train_Rs_same_gpu_est=log["rs_train_seconds_same_gpu_est"],
                                 calibration_seconds=log["calibration_seconds"],score_seconds=log["score_seconds"],
                                 unlearn_seconds=log["seconds"],p_check_seconds=log["p_check_seconds"],
                                 V_check_seconds=log["v_check_seconds"],retrain_seconds=log["retrain_ref_seconds"],
                                 cost_ratio=log["cost_ratio"],selected_count=log["selected_count"],
                                 T_O=log["T_O"],T_s=log["T_s"],T_star=log["T_star"],T_max=log["T_max"],gpu=log["gpu"],
                                 **{f"hp_{k}":a for k,a in log["hp"].items()},
                                 tuning_flags="; ".join(log["tuning_flags"]),
                                 **{k:a for k,a in (pt or {}).items() if not k.endswith("_ps")}))
            def get(mode,strategy,lam,k=None):
                return [points.get((mode,strategy,lam,k,s)) for s in v.SEEDS]
            means=[]
            klmeans=[]
            flags=next(("; ".join(l["tuning_flags"]) for l in logs.values()),"missing")
            for lam in v.LAMBDAS:
                sel=get("operational","sel",lam); allp=get("operational","ALL",lam)
                means.append(np.mean([p["forget_acc_need"] for p in sel]) if all(p is not None for p in sel) else np.nan)
                klmeans.append(np.mean([p["kl"] for p in sel]) if all(p is not None for p in sel) else np.nan)
                a,b=stats(sel),stats(allp)
                ci_over=ci_leak=None
                if a is not None and b is not None:
                    for name in ("kl","leak","over","js","act","gap_ua","gap_mia","gap_ra","gap_ta"):
                        ci=paired_metric(a,b,name,ex,boot)
                        if name=="over": ci_over=ci
                        if name=="leak": ci_leak=ci
                        ci_rows.append(dict(exp=exp,method=method,mode="operational",lam=lam,comparison="sel-ALL",
                                            metric=name,diff=ci[0],lo=ci[1],hi=ci[2],tuning_flags=flags))
                cr=[logs.get(("operational","sel",lam,None,s)) for s in v.SEEDS]
                cost=np.mean([l["cost_ratio"] for l in cr]) if all(l is not None for l in cr) and a is not None else np.nan
                criteria.append(dict(exp=exp,method=method,lam=lam,P5=(bool(ci_over[0]<0 and ci_leak[1]<=0)
                                 if ci_over is not None and np.isfinite(ci_over).all() and np.isfinite(ci_leak).all() else None),
                                     P6=bool(cost<=.30) if np.isfinite(cost) else None,
                                     cost_ratio=cost,tuning_flags=flags))
            p4=bool(np.all(np.diff(means)<=0) and means[-1]<means[0]) if np.isfinite(means).all() else None
            best=v.LAMBDAS[int(np.nanargmin(klmeans))] if np.isfinite(klmeans).all() else None
            criteria.append(dict(exp=exp,method=method,lam="all",P4=p4,
                                 need_acc_by_lambda=json.dumps(means),best_lambda_analysis_only=best,tuning_flags=flags))
            a=stats(get("static","sel",None))
            for base in ("ALL","RAND","conf_O"):
                b=stats(get("static",base,None))
                if a is None or b is None: continue
                for name in ("kl","leak","over","js","act","gap_ua","gap_mia","gap_ra","gap_ta"):
                    ci=paired_metric(a,b,name,ex,boot)
                    ci_rows.append(dict(exp=exp,method=method,mode="static_at_V_drop3",comparison="sel-"+base,
                                        metric=name,diff=ci[0],lo=ci[1],hi=ci[2],tuning_flags=flags))
    table=pd.DataFrame(rows)
    if len(table):
        table[table["mode"]!="static"].to_csv(out/"report_operational.csv",index=False)
        table[table["mode"]=="static"].to_csv(out/"report_static_at_V_drop3.csv",index=False)
    else:
        pd.DataFrame(columns=["status"]).to_csv(out/"report_operational.csv",index=False)
        pd.DataFrame(columns=["status"]).to_csv(out/"report_static_at_V_drop3.csv",index=False)
    if len(table):
        cols=[k for k in table.select_dtypes(include="number").columns if k not in ("lam","k","seed")]
        for name,subset in (("operational",table[table["mode"]!="static"]),("static",table[table["mode"]=="static"])):
            subset.groupby(["exp","method","mode","strategy","lam","k","status","tuning_flags"],dropna=False)[cols].agg(["mean","std","min","max"]).to_csv(out/f"report_{name}_seed_summary.csv")
    pd.DataFrame(curve_rows).to_csv(out/"static_curves.csv",index=False)
    pd.DataFrame(criteria).to_csv(out/"criteria_v4.csv",index=False)
    pd.DataFrame(ci_rows).to_csv(out/"ci_v4.csv",index=False)
    pd.DataFrame(refs).to_csv(out/"reference_metrics.csv",index=False)
    p4=[r["P4"] for r in criteria if "P4" in r]
    summary={"P4":sum(x is True for x in p4)>=4 if len(p4)==6 and all(x is not None for x in p4) else None,
             "complete_runs":len(rows),"expected_runs":len(list(v.plan())),"missing":missing}
    for f,key in (("E1_choice.json","P1"),("E2_choice.json","P2"),("E3_gate.json","P3")):
        summary[key]=read(out/f).get(key) if (out/f).exists() else None
    write(out/"summary_v4.json",summary)
    flags=sorted({r["tuning_flags"] for r in rows if r["tuning_flags"]})
    lines=["# V4.1 — report",f"Runs: {len(rows)}/{len(list(v.plan()))}",
           "Operational results and static same-V-drop results are separate; missing or NaN not passed.",
           "E1/E2 model development uses R-derived need labels on F_cal; test never used for tuning.",
           "P6 uses same-session 1-epoch extrapolation and measured calibration, scoring, unlearning, p_U and V checks.",
           "## Criteria",*[f"- {k}: {summary[k]}" for k in ("P1","P2","P3","P4")],
           "P5/P6: per-cell and lambda in criteria_v4.csv. P4 uses group need accuracy and all six cells.",
           "## Tuning flags",*(flags or ["None recorded."]),"## Limitations",
           "Selective omission is not certified deletion. P5 favors sel; P3 in B may be easy with many need examples.",
           "Lambda is heuristic, R_s may overforget; S/H seed dependence. V must precede O; F_cal/F_test split same F.",
           "S is sampled after removing F; deployment requests intersecting S are unresolved.",
           "## Missing",*(missing or ["None."])]
    (out/"summary.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")
    if curve_rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        df=pd.DataFrame(curve_rows); figs=out/"figures"; figs.mkdir(exist_ok=True)
        for (exp,method),cell in df.groupby(["exp","method"]):
            for axis in ("step","V_drop"):
                fig,axes=plt.subplots(2,3,figsize=(13,7))
                for ax,metric in zip(axes.flat,("kl","forget_acc_need","over","leak","mia","ta")):
                    for strategy,group in cell.groupby("strategy"):
                        if axis=="step":
                            g=group.groupby("step")[metric].agg(["mean","min","max"])
                            xx=g.index.to_numpy(float); line=ax.plot(xx,g["mean"].to_numpy(float),label=strategy)[0]
                            ax.fill_between(xx,g["min"].to_numpy(float),g["max"].to_numpy(float),color=line.get_color(),alpha=.15)
                        else:
                            series=[]
                            for seed,g in group.groupby("seed"):
                                g=g.sort_values("step")
                                series.append((g.V_drop.to_numpy(float),g[metric].to_numpy(float)))
                            max_common=min(np.max(d) for d,_ in series)
                            if max_common<0: continue
                            xx=np.linspace(0,max_common,60)
                            vals=[]
                            for d,a in series:
                                vals.append([a[0] if target==0 else next((a[i-1]+(a[i]-a[i-1])*(target-d[i-1])/(d[i]-d[i-1])
                                    for i in range(1,len(d)) if d[i-1]<target<=d[i]),np.nan) for target in xx])
                            vals=np.array(vals)
                            line=ax.plot(xx,np.mean(vals,axis=0),label=strategy)[0]
                            ax.fill_between(xx,np.min(vals,axis=0),np.max(vals,axis=0),color=line.get_color(),alpha=.15)
                    ax.set(title=metric,xlabel=axis)
                axes.flat[0].legend(); fig.tight_layout()
                fig.savefig(figs/f"{exp}_{method}_{axis}.png",dpi=135); plt.close(fig)
    print(f"report: {len(rows)} runs; {len(missing)} missing",flush=True)
