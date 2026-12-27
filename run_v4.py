"""V4.1 stages: prep, rs_stop, rs_size, tune, neggrad, salun, scrub, report, large."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from src import config as C
from src import v4_core as v
from src.scores import kl_full
from src.schedule_v3 import t_max_steps,milestone_steps

STAGES=("prep","rs_stop","rs_size","tune","neggrad","salun","scrub","report","large")


class Stop(RuntimeError): pass


def write(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save_np(path,**arrays):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**arrays); tmp.replace(path)


def load_np(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}


def done(path):
    path=Path(path)
    if not (path/"DONE").is_file(): return False
    manifest=read(path/"DONE")
    for rel,sha in manifest.items():
        p=path/rel
        if not p.is_file() or digest(p)!=sha: raise Stop(f"artifact integrity failure: {p}")
    return True


def mark(path):
    path=Path(path)
    write(path/"DONE",{str(p.relative_to(path)):digest(p) for p in sorted(path.rglob("*"))
                        if p.is_file() and p.name!="DONE"})


def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for buf in iter(lambda:f.read(2**20),b""): h.update(buf)
    return h.hexdigest()


def merge_inputs(out, inputs):
    """No silently mixing inconsistent artifacts. Only completed run files or resume sqlite etc."""
    for root in inputs:
        root=Path(root)
        if not root.is_dir(): raise Stop(f"input not found: {root}")
        # Kaggle nests dataset output sometimes.
        candidates=[root]+[p.parent for p in root.rglob("manifest_v4.json")]
        src=next((p for p in candidates if (p/"manifest_v4.json").is_file()),None)
        if src is None: raise Stop(f"missing v4 manifest in {root}")
        for f in src.rglob("*"):
            if not f.is_file() or f.name in ("RESUME.md","STOPPED.md") or f.name.endswith(".tmp"): continue
            dst=out/f.relative_to(src)
            if dst.exists() and digest(dst)!=digest(f): raise Stop(f"conflicting artifact: {dst}")
            if not dst.exists():
                dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(f,dst)


def migrate_proxy_fix(out, old_manifest, new_manifest):
    """Migrate only verified v4.1 prep/E1 or incomplete E2 outputs from the known baseline."""
    allowed = {"1cb42e79b5178185d9dea0db85e786b2e7ab9168",
               "7249a56c7837bf1d304498a4423593f8cb8517c4"}
    if (old_manifest.get("commit") not in allowed or old_manifest.get("version") != v.VERSION
            or old_manifest.get("dev") or new_manifest.get("dev")):
        raise Stop("unknown input provenance: cannot migrate this commit")
    if (out/"DONE_rs_size").exists() or (out/"E2_choice.json").exists() or (out/"tuning").exists():
        raise Stop("completed E2/tuning results cannot be migrated automatically")
    checked = []
    for exp in v.DATASETS:
        root=out/exp
        if not (root/"prep_manifest.json").exists() or not done(root/"ref"):
            raise Stop(f"missing verified prep for {exp}")
        for rel,sha in read(root/"prep_manifest.json").items():
            if not (root/rel).is_file() or digest(root/rel)!=sha:
                raise Stop(f"prep artifact mismatch: {exp}/{rel}")
        split=load_np(root/"split.npz")
        v.validate_split(split,len(split["train_label"]))
        for group in ("rs","rs_h"):
            for d in sorted((root/group).glob("*")):
                if not d.is_dir() or not (d/"DONE").exists():
                    continue
                if not done(d): raise Stop(f"incomplete run {d}")
                match=__import__("re").fullmatch(r"(oc20|oc30|oc50|plateau)_k(5|10|20|40)_s([012])_h([0-3])",d.name)
                if not match: raise Stop(f"unknown proxy run {d}")
                k,seed,h=(int(match.group(i)) for i in (2,3,4))
                a=load_np(d/"scores.npz")
                expected_s,expected_h=v.proxy_split(split,k*len(split["F_ids"]),seed,h)
                if not np.array_equal(a["S"],expected_s) or not np.array_equal(a["H"],expected_h):
                    raise Stop(f"proxy split changed: cannot reuse {d}")
                checked.append(str(d.relative_to(out)))
    write(out/"migration_proxy_fix.json",dict(from_commit=old_manifest["commit"],
          to_commit=new_manifest["commit"],verified_proxy_runs=checked,
          note="Historical results retain original commit in logs; reused only after S/H identity and artifact hash checks."))


class Budget:
    def __init__(self,hours): self.end=time.monotonic()+hours*3600; self.speeds={}
    def left(self): return self.end-time.monotonic()
    def before(self,kind="",remaining=None):
        estimate=self.speeds.get(kind,0.)
        if self.left()<max(1800,1.15*estimate): raise Stop("TIME_BUDGET: save output and resume")
        if remaining is not None and estimate:
            print(f"{kind}: estimated remaining {remaining*estimate/3600:.2f} h",flush=True)
    def after(self,kind,start,remaining):
        seconds=time.monotonic()-start
        self.speeds[kind]=seconds
        print(f"{kind}: actual {seconds:.1f}s; estimate remaining {remaining*seconds/3600:.2f}h",flush=True)


def context(out,exp,raw,device):
    import torch
    from src.data import GPUData
    from src.data_v2 import fetch_cifar100n
    x,y,xt,yt=raw
    root=out/exp; root.mkdir(exist_ok=True)
    labels=y if exp=="A" else fetch_cifar100n(y)
    split_path=root/"split.npz"
    proposed=v.make_split(y,labels,exp)
    if split_path.exists():
        sp=load_np(split_path)
        if not all(np.array_equal(sp[k],proposed[k]) for k in proposed): raise Stop("split mismatch")
    else: sp=proposed; save_np(split_path,**sp)
    s=SimpleNamespace(**sp)
    assert len(y)==50000 and len(yt)==10000, "CIFAR100 size mismatch"
    data=GPUData(x,xt,yt,s,device,mean=C.V2_MEAN,std=C.V2_STD,num_classes=100,group_names=sp["group_names"])
    g=v.rng(71); r=g.permutation(s.D_r_ids)
    ix=dict(retain_eval=r[:10000],tune_retain=r[10000:15000],mia_retain=r[15000:15500],
            mia_test=v.rng(72).choice(len(yt),500,False),V=s.V)
    np.save(root/"mia_test_labels.npy",yt[ix["mia_test"]])
    if not (root/"indices.npz").exists(): save_np(root/"indices.npz",**ix)
    else:
        old=load_np(root/"indices.npz")
        if not all(np.array_equal(old[k],ix[k]) for k in ix): raise Stop("fixed indices mismatch")
    T=lambda a:torch.as_tensor(a,device=device,dtype=torch.long)
    return SimpleNamespace(exp=exp,dir=root,split=s,data=data,device=device,
                           O_path=str(root/"ref/O/model.pt"),retain_ids_t=T(s.D_r_ids),V_ids_t=T(s.V),
                           retain_eval_ids_t=T(ix["retain_eval"]),tune_retain_ids_t=T(ix["tune_retain"]),
                           mia_retain_idx_t=T(ix["mia_retain"]),mia_test_idx_t=T(ix["mia_test"]),
                           ta_idx_t=T(np.arange(len(yt))),tune_test_idx_t=None)


def evaluate(model,ctx):
    """Official test evaluated only for reporting. Never used by selection/stop/tuning."""
    from src.unlearn import eval_model
    return eval_model(model,ctx)


def prep(ctx,budget):
    import torch
    from src.train_v4 import train_v4
    from src.data import predict
    for i,name in enumerate(("O","R","R2")):
        dest=ctx.dir/"ref"/name
        if done(dest): continue
        budget.before("ref",3-i)
        start=time.monotonic()
        ids=ctx.split.D_all_ids if name=="O" else ctx.split.D_r_ids
        m,log=train_v4(ctx.data,ids,1 if name=="R2" else 0,ctx.device,reference=True)
        dest.mkdir(parents=True,exist_ok=True)
        ev=evaluate(m,ctx)
        vl=predict(m,ctx.data,ctx.data.X[ctx.V_ids_t])
        if not ev["finite"] or not np.isfinite(vl).all(): raise Stop(f"invalid {name}")
        if name=="O":
            log["T_O"]=v.temperature(vl,ctx.split.train_label[ctx.split.V])
        torch.save(m.state_dict(),dest/"model.pt")
        save_np(dest/"eval.npz",**{k:a for k,a in ev.items() if k!="finite"},logits_V=vl)
        write(dest/"log.json",log); mark(dest); del m
        budget.after("ref",start,2-i)
    z=[load_np(ctx.dir/"ref"/n/"eval.npz") for n in ("O","R","R2")]
    save_np(ctx.dir/"reference.npz",**{key:np.stack([a[key] for a in z]) for key in
         ("logits_F","logits_mia_test","logits_mia_retain","test_acc","retain_acc","logits_V")})
    main=kl_full(z[1]["logits_F"],z[0]["logits_F"])
    save_np(ctx.dir/"need.npz",s_main=main,need=main>=C.V3_NEED_TAU)
    mark(ctx.dir/"ref")
    write(ctx.dir/"prep_manifest.json",{str(p.relative_to(ctx.dir)):digest(p) for p in (ctx.dir/"split.npz",ctx.dir/"indices.npz",ctx.dir/"mia_test_labels.npy",ctx.dir/"reference.npz",ctx.dir/"need.npz",ctx.dir/"ref"/"DONE")})


def reference(ctx):
    if hasattr(ctx,"ref_cache"): return ctx.ref_cache
    if not done(ctx.dir/"ref"): raise Stop("run prep first")
    for rel,sha in read(ctx.dir/"prep_manifest.json").items():
        if digest(ctx.dir/rel)!=sha: raise Stop(f"prep artifact mismatch: {rel}")
    z=load_np(ctx.dir/"reference.npz")
    ctx.ref_cache=(z,load_np(ctx.dir/"need.npz")["need"])
    return ctx.ref_cache


def rsrun(ctx,variant,kappa,seed,budget,h_seed=0,tag="rs",remaining=0):
    from src.train_v4 import train_v4
    from src.data import predict
    dest=ctx.dir/tag/f"{variant}_k{kappa}_s{seed}_h{h_seed}"
    if done(dest): return dest
    z,need=reference(ctx)
    split=vars(ctx.split)
    S,H=v.proxy_split(split,kappa*len(split["F_ids"]),seed,h_seed)
    choose=split["split"]==0
    pos=np.flatnonzero(choose)
    y=split["train_label"][split["F_ids"]]
    import torch
    gpu=torch.cuda.get_device_name(ctx.device)
    key=hashlib.sha256(gpu.encode()).hexdigest()[:12]
    bpath=ctx.dir/"rs_bench"/f"{key}.json"
    if not bpath.exists():
        budget.before("rs_bench")
        bstart=time.monotonic()
        bm,bl=train_v4(ctx.data,split["D_r_ids"],0,ctx.device,reference=True,epochs_override=1); del bm
        write(bpath,dict(gpu=gpu,retrain_ref_seconds=50*bl["train_seconds"]))
        budget.after("rs_bench",bstart,0)
    budget.before("rs")
    started=time.monotonic()
    m,log=train_v4(ctx.data,S,seed,ctx.device,variant,H,(pos,need[choose],y[choose]))
    t=time.perf_counter()
    logits=predict(m,ctx.data,ctx.data.X[ctx.data.F_ids])
    p0=v.label_p(logits,y); p=v.label_p(logits,y,log["temperature"])
    log["score_seconds"]=time.perf_counter()-t
    log["retrain_ref_seconds"]=read(bpath)["retrain_ref_seconds"]
    if not np.isfinite(logits).all(): raise Stop("invalid proxy logits")
    save_np(dest/"scores.npz",S=S,H=H,logits=logits,p_raw=p0,p_scaled=p)
    write(dest/"log.json",log); mark(dest); del m
    budget.after("rs",started,remaining)
    return dest


def rs_path(root,variant,kappa,seed,h=0,tag="rs"):
    return root/tag/f"{variant}_k{kappa}_s{seed}_h{h}"


def rs_stats(root,variant,kappa,h=0,tag="rs"):
    paths=[rs_path(root,variant,kappa,s,h,tag) for s in v.SEEDS]
    if not all(done(p) for p in paths): raise Stop("missing R_s runs")
    scores=[load_np(p/"scores.npz") for p in paths]
    logs=[read(p/"log.json") for p in paths]
    return scores,logs


def split_report(out,stage,variants):
    rows=[]
    for exp in v.DATASETS:
        root=out/exp; sp=load_np(root/"split.npz"); y=sp["train_label"][sp["F_ids"]]
        need=load_np(root/"need.npz")["need"]
        for variant,k,h,tag in variants:
            sc,logs=rs_stats(root,variant,k,h,tag)
            for seed,(a,l) in enumerate(zip(sc,logs)):
                for fold in (0,1):
                    idx=sp["split"]==fold; yy=need[idx]
                    mask=v.select(a["logits"],y,l["temperature"])
                    rows.append(dict(exp=exp,variant=variant,kappa=k,h_seed=h,seed=seed,fold=fold,
                                     auroc=v.auc(1-a["p_scaled"][idx],yy),auroc_raw=v.auc(1-a["p_raw"][idx],yy),
                                     auprc=v.ap(1-a["p_scaled"][idx],yy),**v.prf(mask[idx],yy),
                                     train_seconds=l["train_seconds"],calibration_seconds=l["calibration_seconds"],
                                     score_seconds=l["score_seconds"],epochs_run=l["epochs_run"],best_epoch=l["best_epoch"],
                                     temperature=l["temperature"],
                                     gpu=l["gpu"],train_retrain_ratio=l["train_seconds"]/l["retrain_ref_seconds"]))
    pd.DataFrame(rows).to_csv(out/f"{stage}.csv",index=False)
    return rows


def compare_rs(out,cand,base,tol,time_limit=False):
    rows=[]
    for exp in v.DATASETS:
        root=out/exp; sp=load_np(root/"split.npz"); cal=sp["split"]==0
        need=load_np(root/"need.npz")["need"][cal]
        a,la=rs_stats(root,*cand); b,lb=rs_stats(root,*base)
        ci=v.paired_ci(np.stack([1-x["p_scaled"][cal] for x in a]),
                       np.stack([1-x["p_scaled"][cal] for x in b]),v.auc,need)
        gpus={l["gpu"] for l in la+lb}
        if time_limit and len(gpus)!=1: raise Stop(f"E1 timing cannot compare different GPU types: {sorted(gpus)}")
        if not np.isfinite(ci["diff"]): raise Stop(f"undefined F_cal AUROC: {exp}")
        ta=float(np.mean([l["train_seconds"] for l in la])); tb=float(np.mean([l["train_seconds"] for l in lb]))
        rows.append(dict(exp=exp,**ci,time_candidate=ta,time_base=tb,
                         passed=bool(np.isfinite(ci["diff"]) and ci["diff"]>=-tol and (not time_limit or ta<=tb))))
    return rows


def choose_stop(out):
    comparisons={m:compare_rs(out,(m,20),("oc50",20),.01,m=="plateau") for m in ("plateau","oc20","oc30")}
    method=next((m for m in comparisons if all(x["passed"] for x in comparisons[m])),"oc50")
    write(out/"E1_choice.json",dict(variant=method,comparisons=comparisons,P1=method=="plateau",development_uses_R=True))
    return method


def choose_size(out,method):
    comp={str(k):compare_rs(out,(method,k),(method,40),.02) for k in v.KAPPAS}
    k=next((k for k in v.KAPPAS if all(x["passed"] for x in comp[str(k)])),None)
    if k is None: raise Stop("E2 AUROC undefined; cannot choose kappa")
    write(out/"E2_choice.json",dict(variant=method,kappa=k,comparisons=comp,P2=k<=20,development_uses_R=True))
    target_rows=[]
    for exp in v.DATASETS:
        root=out/exp; sp=load_np(root/"split.npz")
        sc,_=rs_stats(root,method,k)
        prs=np.stack([a["p_scaled"] for a in sc])
        po=v.label_p(load_np(root/"reference.npz")["logits_F"][0],sp["train_label"][sp["F_ids"]],read(root/"ref/O/log.json")["T_O"])
        for lam in v.LAMBDAS:
            targets=(1-lam)*po+lam*prs
            for i,idx in enumerate(sp["F_ids"]):
                target_rows.append(dict(exp=exp,sample=int(idx),fold=int(sp["split"][i]),lam=lam,
                                        p_Rs_mean=prs[:,i].mean(),p_Rs_std=prs[:,i].std(ddof=1),
                                        target_mean=targets[:,i].mean(),target_std=targets[:,i].std(ddof=1)))
    pd.DataFrame(target_rows).to_csv(out/"E2_target_seed_variation.csv",index=False)
    return k


def threshold_report(out,variant,kappa):
    rows=[]; gates=[]; p3=[]
    for exp in v.DATASETS:
        root=out/exp; sp=load_np(root/"split.npz"); y=sp["train_label"][sp["F_ids"]]
        need=load_np(root/"need.npz")["need"]; cal=sp["split"]==0
        ref=load_np(root/"reference.npz"); po=v.label_p(ref["logits_F"][0],y,read(root/"ref/O/log.json")["T_O"])
        sc,logs=rs_stats(root,variant,kappa)
        aa=[]; bb=[]; fq=[]; fs=[]
        for seed,(z,l) in enumerate(zip(sc,logs)):
            score=1-z["p_scaled"]
            for threshold in ("argmax","p50"):
                for k in v.KS:
                    sel=v.select(z["logits"],y,l["temperature"],k,threshold)
                    n=sel.sum()
                    rand=np.zeros(len(y),bool); rand[v.rng(61,seed).choice(len(y),n,False)]=True
                    strategies={"threshold":sel,"conf_O":v.top_mask(1-po,n),"RAND":rand,
                                "top_score_matched_n":v.top_mask(score,n),
                                **{f"q{q}":v.top_mask(score,int(np.ceil(q*len(y)/100))) for q in (20,40,60)}}
                    for fold in (0,1):
                        idx=sp["split"]==fold
                        for strategy,mask in strategies.items():
                            rows.append(dict(exp=exp,seed=seed,fold=fold,threshold=threshold,k=k or "inf",
                                             strategy=strategy,n_total=int(mask.sum()),**v.prf(mask[idx],need[idx])))
                    if threshold=="argmax" and k is None:
                        aa.append(sel[cal]);bb.append(rand[cal])
                        fs.append(v.prf(sel[~cal],need[~cal])["f1"])
                        fq.append(v.prf(strategies["q40"][~cal],need[~cal])["f1"])
        ci=v.paired_ci(aa,bb,lambda mask,y:v.prf(mask,y)["precision"],need[cal])
        gates.append(dict(exp=exp,**ci,passed=bool(ci["lo"]>0)))
        p3.append(dict(exp=exp,F1_threshold=float(np.mean(fs)),F1_q40=float(np.mean(fq)),passed=bool(np.mean(fs)>np.mean(fq))))
    pd.DataFrame(rows).to_csv(out/"E3_threshold.csv",index=False)
    gate=dict(gates=gates,passed=all(g["passed"] for g in gates),P3_by_dataset=p3,P3=all(x["passed"] for x in p3))
    write(out/"E3_gate.json",gate)
    if not gate["passed"]: raise Stop("E3 STOP: threshold precision not clearly above matched RAND on F_cal (paired CI lower bound >0 required)")


def tune(ctx,out,budget,only=None):
    from src.tune_v4 import TunerV4
    from src.tune_v3 import tune_method,append_verify_diag,run_diagnostics
    if not read(out/"E3_gate.json")["passed"]: raise Stop("E3 gate failed")
    dest=out/"tuning"; dest.mkdir(exist_ok=True)
    reference(ctx)
    # v3 diagnostic uses retain/F only; no test evaluations.
    np.save(ctx.dir/"retain_eval.npy",ctx.retain_eval_ids_t.cpu().numpy())
    run_diagnostics(ctx,str(dest))
    tuner=TunerV4(ctx)
    for method in v.METHODS:
        if only and method!=only: continue
        hp_path=dest/f"hparams_{method}.json"
        if hp_path.exists(): continue
        budget.before("tune")
        t=time.monotonic()
        r=tune_method(method,tuner,str(dest),budget.left)
        if r["status"]=="incomplete": raise Stop("TIME_BUDGET: resume Optuna")
        append_verify_diag(dest,method,r)
        flags=r.get("verify",{}).get("flags",[])
        other=[x for x in r.get("failure_reasons",[]) if not x.startswith("kiểm chứng sau tuning bị gắn cờ:")]
        if not r.get("hp") or not r.get("t_star") or other or (flags and method!="scrub"):
            write(dest/f"TUNING_FAILED_{method}.json",r)
            raise Stop(f"Tuning failed: {method}; see tuning results")
        write(hp_path,dict(method=method,hp=r["hp"],t_star=r["t_star"],flags=flags,source="A ALL F_cal,V,tune_retain; R verification only",frozen=True))
        budget.after("tune",t,0)


def run_id(p):
    return f'{p["mode"]}_{p["strategy"]}_l{p["lam"]}_k{p["k"]}_s{p["seed"]}'


def method_stage(ctx,out,method,budget):
    from src.unlearn_v4 import run_v4
    from src.train_v4 import train_v4
    if not read(out/"E3_gate.json")["passed"]: raise Stop("E3 gate failed")
    choice=read(out/"E2_choice.json"); variant,kappa=choice["variant"],choice["kappa"]
    hp_info=read(out/"tuning"/f"hparams_{method}.json")
    if not hp_info.get("frozen") or hp_info.get("method")!=method or hp_info["t_star"]<=0: raise Stop("invalid frozen hparams")
    hp=dict(hp_info["hp"]); total=t_max_steps(hp_info["t_star"])
    if method=="scrub": hp["max_iters"]=max(hp["max_iters"],(total+1)//2)
    ref,need=reference(ctx)
    y=ctx.split.train_label[ctx.split.F_ids]
    T_O=read(ctx.dir/"ref/O/log.json")["T_O"]
    po=v.label_p(ref["logits_F"][0],y,T_O)
    sc,logs=rs_stats(ctx.dir,variant,kappa)
    # Same-session v3-style 1-epoch benchmarks. Proxy extrapolation uses measured E2 stopping epoch.
    import torch
    gpu=torch.cuda.get_device_name(ctx.device)
    gpu_key=hashlib.sha256(gpu.encode()).hexdigest()[:12]
    benchpath=ctx.dir/method/f"bench_{gpu_key}_{int(time.time())}.json"
    planned=[p for p in v.plan() if p["method"]==method and p["exp"]==ctx.exp]
    if all(done(ctx.dir/method/run_id(p)) for p in planned): return
    if not benchpath.exists():
        budget.before("bench")
        started=time.monotonic()
        m,rlog=train_v4(ctx.data,ctx.split.D_r_ids,0,ctx.device,reference=True,epochs_override=1); del m
        proxy=[]
        for seed in v.SEEDS:
            m,slog=train_v4(ctx.data,sc[seed]["S"],seed,ctx.device,"oc50",sc[seed]["H"],epochs_override=1); del m
            proxy.append(slog["train_seconds"])
        write(benchpath,dict(retrain_ref=rlog["train_seconds"]*50,proxy_epoch=proxy,
                             gpu=rlog["gpu"],note="same-session 1-epoch extrapolation including H; calibration/scoring measured in proxy session"))
        budget.after("bench",started,0)
    bench=read(benchpath)
    for i,p in enumerate(planned):
        dest=ctx.dir/method/run_id(p)
        if done(dest): continue
        budget.before("unlearn",len(planned)-i)
        start=time.monotonic()
        seed=p["seed"]; z,l=sc[seed],logs[seed]
        score_start=time.perf_counter()
        mask=v.masks(z["logits"],y,l["temperature"],po,seed,p["k"])[p["strategy"]]
        tau,exempt=(None,None) if p["lam"] is None else v.targets(po,z["p_scaled"],p["lam"])
        selection_seconds=time.perf_counter()-score_start
        res=run_v4(method,hp,ctx,mask,seed,total,lambda m:evaluate(m,ctx),tau,exempt,T_O,tuple(milestone_steps(hp_info["t_star"]).values()))
        evs=res.pop("evals"); steps=res.pop("steps"); times=res.pop("train_seconds_cum")
        save_np(dest/"curve.npz",steps=steps,train_seconds_cum=times,selected=mask,
                **{key:np.stack([e[key] for e in evs]) for key in ("logits_F","logits_mia_test","logits_mia_retain",
                   "test_acc","retain_acc","tune_test_acc")})
        # ALL does not need selection, but operational ALL still uses R_s calibrated targets.
        uses_proxy=p["mode"]!="static" or p["strategy"]=="sel"
        proxy_sec=bench["proxy_epoch"][seed]*l["epochs_run"] if uses_proxy else 0.
        calibration=l["calibration_seconds"] if uses_proxy else 0.
        score=(l["score_seconds"] if uses_proxy else 0.)+selection_seconds
        cost=proxy_sec+calibration+score+res["seconds"]+res["p_check_seconds"]+res["v_check_seconds"]
        write(dest/"log.json",dict(**p,**res,hp=hp,T_star=hp_info["t_star"],T_max=total,tuning_flags=hp_info["flags"],
                                  rs_train_seconds=l["train_seconds"] if uses_proxy else 0.,
                                  rs_train_seconds_same_gpu_est=proxy_sec,calibration_seconds=calibration,
                                  score_seconds=score,retrain_ref_seconds=bench["retrain_ref"],cost_ratio=cost/bench["retrain_ref"],
                                  selected_count=int(mask.sum()),T_O=T_O,T_s=l["temperature"],gpu=gpu,bench_file=benchpath.name))
        mark(dest)
        budget.after("unlearn",start,len(planned)-i-1)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp",choices=["v4"],default="v4")
    ap.add_argument("--stage",choices=STAGES,required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--inputs",default="")
    ap.add_argument("--resume-dir",default="")
    ap.add_argument("--migrate-proxy-fix",action="store_true", help="verify and reuse baseline prep/E1 and unfinished E2 after proxy allocation fix")
    ap.add_argument("--time-budget-hours",type=float,default=9.5)
    ap.add_argument("--tune-method",choices=v.METHODS)
    ap.add_argument("--large-data",help="path to verified ImageNet32/ImageNet100 training npy directory")
    ap.add_argument("--large-fallback-data",help="verified ImageNet100 npy directory, only if full ImageNet32 exceeds quota")
    ap.add_argument("--large-kind",choices=["imagenet32","imagenet100"],default="imagenet32")
    args=ap.parse_args(argv)
    out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    try:
        import subprocess
        repo=Path(__file__).resolve().parent
        commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
        if subprocess.check_output(["git","-C",str(repo),"status","--porcelain"],text=True).strip(): commit+="+dirty"
        if commit=="unknown" or commit.endswith("+dirty"): raise Stop("run from clean pinned git commit")
        merge_inputs(out,[x for x in [*args.inputs.split(","),args.resume_dir] if x])
        manifest=dict(version=v.VERSION,commit=commit,dev=C.DEV)
        if C.DEV: raise Stop("MU_DEV is not an experimental data source for v4")
        if (out/"manifest_v4.json").exists() and read(out/"manifest_v4.json")!=manifest:
            if not args.migrate_proxy_fix:
                raise Stop("manifest commit/version mismatch; use --migrate-proxy-fix only for verified baseline output")
            migrate_proxy_fix(out,read(out/"manifest_v4.json"),manifest)
        write(out/"manifest_v4.json",manifest)
        budget=Budget(args.time_budget_hours)
        if args.stage=="report":
            from src.report_v4 import report
            report(out); return 0
        import torch
        if not torch.cuda.is_available(): raise Stop("GPU required for experimental stages")
        dev=torch.device("cuda")
        if args.stage=="large":
            from src.large_v4 import large
            large(out,args.large_data,args.large_kind,dev,budget,args.large_fallback_data); return 0
        from src.data_v2 import load_cifar100
        raw=load_cifar100()
        data_hash={name:hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest() for name,a in zip(("x","y","xt","yt"),raw)}
        dataset_path=out/"cifar_data_hash.json"
        if dataset_path.exists() and read(dataset_path)!=data_hash: raise Stop("CIFAR data hash mismatch")
        write(dataset_path,data_hash)
        stage=args.stage
        if stage in v.METHODS and stage=="scrub":
            for prior in ("neggrad","salun"):
                if not (out/f"DONE_{prior}").exists(): raise Stop(f"complete {prior} before SCRUB")
        if stage=="rs_size": variant=read(out/"E1_choice.json")["variant"]
        for exp in v.DATASETS:
            if stage=="tune" and exp!="A": continue
            ctx=context(out,exp,raw,dev)
            if stage=="prep": prep(ctx,budget)
            elif stage=="rs_stop":
                jobs=[(m,s) for m in v.VARIANTS for s in v.SEEDS]
                for i,(m,s) in enumerate(jobs): rsrun(ctx,m,20,s,budget,remaining=len(jobs)-i-1)
            elif stage=="rs_size":
                jobs=[(k,s) for k in v.KAPPAS for s in v.SEEDS]
                for i,(k,s) in enumerate(jobs): rsrun(ctx,variant,k,s,budget,remaining=len(jobs)-i-1)
            elif stage=="tune": tune(ctx,out,budget,args.tune_method)
            else: method_stage(ctx,out,stage,budget)
            del ctx; torch.cuda.empty_cache()
        if stage=="rs_stop":
            variant=choose_stop(out)
            for exp in v.DATASETS:
                ctx=context(out,exp,raw,dev)
                jobs=[(h,s) for h in (1,2,3) for s in v.SEEDS]
                for i,(h,s) in enumerate(jobs): rsrun(ctx,variant,20,s,budget,h,tag="rs_h",remaining=len(jobs)-i-1)
                del ctx; torch.cuda.empty_cache()
            e1=split_report(out,"E1_rs_stop",[(m,20,0,"rs") for m in v.VARIANTS]+[(variant,20,h,"rs_h") for h in (1,2,3)])
            hdf=pd.DataFrame(e1)
            hdf=hdf[(hdf.variant==variant)&(hdf.kappa==20)]
            hdf.groupby(["exp","seed","fold"])[["epochs_run","best_epoch","auroc"]].agg(["mean","std","min","max"]).to_csv(out/"E1_H_stability.csv")
        if stage=="rs_size":
            split_report(out,"E2_rs_size",[(variant,k,0,"rs") for k in v.KAPPAS])
            k=choose_size(out,variant)
            threshold_report(out,variant,k)
        (out/f"DONE_{stage}").write_text("ok\n")
        print(f"stage {stage} completed; save {out} as Kaggle Dataset",flush=True)
        return 0
    except Exception as e:
        file="RESUME.md" if "TIME_BUDGET" in str(e) else "STOPPED.md"
        (out/file).write_text(f"# {args.stage}\n\n{type(e).__name__}: {e}\n",encoding="utf8")
        print(f"STOP: {type(e).__name__}: {e}",file=sys.stderr,flush=True)
        if not isinstance(e,Stop): raise
        return 3


if __name__=="__main__": sys.exit(main())
