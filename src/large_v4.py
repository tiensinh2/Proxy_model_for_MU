"""E2b only: selection on explicitly supplied ImageNet32 or ImageNet100 data.
Use CPU-mapped uint8 NHWC arrays to avoid placing the full dataset on GPU.
"""
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from .data import GPUData,predict
from .train_v4 import train_v4
from .scores import kl_full
from . import v4_core as v
from . import config as C


class HostImages:
    def __init__(self,x,device): self.x=x; self.device=device
    def __getitem__(self,idx):
        if torch.is_tensor(idx): idx=idx.detach().cpu().numpy()
        return torch.from_numpy(np.array(self.x[idx],copy=True)).to(self.device)


class LargeData(GPUData):
    def __init__(self,x,y,sp,device):
        self.device=device; self.num_classes=len(np.unique(y)); self.split=SimpleNamespace(**sp)
        self.group_names=("random",); self.X=HostImages(x,device)
        self.train_label=torch.as_tensor(y,device=device)
        self.F_ids=torch.as_tensor(sp["F_ids"],device=device)
        # Fixed ImageNet normalization; no official test used.
        self._mean=torch.tensor((.485,.456,.406),device=device).view(1,3,1,1)
        self._std=torch.tensor((.229,.224,.225),device=device).view(1,3,1,1)


def load_dataset(path,kind):
    if not path: raise ValueError("E2b requires --large-data: verified ImageNet32/ImageNet100 input; no synthetic fallback")
    root=Path(path)
    x=np.load(root/"images.npy",mmap_mode="r",allow_pickle=False)
    y=np.load(root/"labels.npy",allow_pickle=False).astype(np.int64)
    nc=1000 if kind=="imagenet32" else 100
    if x.dtype!=np.uint8 or x.shape!=(len(y),32,32,3) or y.ndim!=1 or not np.array_equal(np.unique(y),np.arange(nc)):
        raise ValueError("invalid ImageNet data: expected uint8 NHWC 32x32 and contiguous labels")
    if kind=="imagenet32" and len(y)<1200000: raise ValueError("not full ImageNet32")
    if kind=="imagenet100" and len(y)<100000: raise ValueError("ImageNet100 must be a large verified training subset")
    return x,y


def large(out,path,kind,device,budget,fallback=None):
    from run_v4 import write,read,save_np,load_np,done,mark,Stop,digest
    import pandas as pd
    if not (out/"summary_v4.json").exists(): raise Stop("E2b runs after report")
    choice=read(out/"E1_choice.json"); variant=choice["variant"]
    x,y=load_dataset(path,kind)
    nc=len(np.unique(y))
    sp=v.make_split(y,y,"A",n_v=25*nc)
    data=LargeData(x,y,sp,device)
    root=out/"large"/kind; root.mkdir(parents=True,exist_ok=True)
    manifest=dict(kind=kind,n=len(y),n_classes=nc,images_sha256=digest(Path(path)/"images.npy"),labels_sha256=digest(Path(path)/"labels.npy"))
    if (root/"dataset.json").exists() and read(root/"dataset.json")!=manifest: raise Stop("large input changed")
    write(root/"dataset.json",manifest)
    save_np(root/"split.npz",**sp)
    sizes=(10000,int(round(.20*len(sp["D_r_ids"]))))
    h_n=50*nc
    # Stop instead of silently reducing H when per-class quotas are not feasible.
    jobs=[("O",sp["D_all_ids"],0,None),("R",sp["D_r_ids"],0,None),("R2",sp["D_r_ids"],1,None)]
    for size in sizes:
        for seed in v.SEEDS:
            S,H=v.proxy_split(sp,size,seed,h_n=h_n)
            jobs.append((f"Rs_m{size}_s{seed}",S,seed,H))
    if not (root/"estimate.json").exists():
        estimate=[]
        for name,ids,seed,H in jobs:
            budget.before("large_bench")
            started=time.monotonic()
            m,l=train_v4(data,ids,seed,device,"oc50",H,reference=H is None,epochs_override=1); del m
            # plateau is budgeted conservatively using max 100 epochs
            ep=50 if H is None else (100 if variant=="plateau" else int(variant[2:]))
            estimate.append(dict(run=name,one_epoch_seconds=l["train_seconds"],estimated_seconds=ep*l["train_seconds"]))
            budget.after("large_bench",started,0)
        write(root/"estimate.json",estimate)
    else: estimate=read(root/"estimate.json")
    hours=sum(r["estimated_seconds"] for r in estimate if not done(root/r["run"]))/3600
    print(f"E2b {kind}: projected remaining {hours:.2f} h; session remaining {budget.left()/3600:.2f} h",flush=True)
    if hours*3600*1.15>budget.left():
        if kind=="imagenet32" and fallback:
            write(root/"QUOTA_FALLBACK.json",dict(estimated_hours=hours,reason="remaining quota/session budget insufficient"))
            del x,y,data
            return large(out,fallback,"imagenet100",device,budget)
        raise Stop("E2b quota insufficient; supply verified ImageNet100 fallback or more time; no fabricated result")
    for i,(name,ids,seed,H) in enumerate(jobs):
        dest=root/name
        if done(dest): continue
        budget.before("large_train")
        start=time.monotonic()
        m,l=train_v4(data,ids,seed,device,variant if H is not None else "oc50",H,reference=H is None)
        logits=predict(m,data,data.X[data.F_ids]); del m
        if not np.isfinite(logits).all(): raise Stop("nonfinite E2b logits")
        save_np(dest/"logits.npz",logits=logits)
        write(dest/"log.json",l); mark(dest); budget.after("large_train",start,len(jobs)-i-1)
    O=load_np(root/"O/logits.npz")["logits"]; R=load_np(root/"R/logits.npz")["logits"]
    R2=load_np(root/"R2/logits.npz")["logits"]
    need=kl_full(R,O)>=.5; yf=y[sp["F_ids"]]
    rows=[]; preds={}
    for size in sizes:
        preds[size]=[]
        for seed in v.SEEDS:
            d=root/f"Rs_m{size}_s{seed}"
            z=load_np(d/"logits.npz")["logits"]; l=read(d/"log.json")
            score=1-v.label_p(z,yf,l["temperature"]); preds[size].append(score)
            for fold in (0,1):
                ix=sp["split"]==fold
                rows.append(dict(kind=kind,n_retain=len(sp["D_r_ids"]),size=size,seed=seed,fold=fold,
                                 auroc=v.auc(score[ix],need[ix]),auprc=v.ap(score[ix],need[ix]),
                                 seconds=l["train_seconds"],**v.prf(v.select(z,yf,l["temperature"])[ix],need[ix])))
    pd.DataFrame(rows).to_csv(root/"E2b.csv",index=False)
    comparisons=[]
    for fold in (0,1):
        ix=sp["split"]==fold
        ci=v.paired_ci(np.array(preds[sizes[0]])[:,ix],np.array(preds[sizes[1]])[:,ix],v.auc,need[ix])
        comparisons.append(dict(fold=fold,**ci))
    write(root/"comparison.json",dict(comparison=comparisons,noise_floor=float(kl_full(R,R2).mean()),note="class count/difficulty differ; not a causal retain-size comparison"))
