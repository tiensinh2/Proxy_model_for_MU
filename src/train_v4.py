"""V4.1 reference and R_s training; only H controls proxy stopping."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from . import config as C
from .train import set_seed, _sync, get_commit
from .model import ResNet18
from .data import predict
from .v4_core import temperature, label_p, auc


def train_v4(data, ids, seed, device, variant="oc50", H=None, diagnostic=None, reference=False,
             epochs_override=None, budget_check=None):
    """Same SGD/AMP/crop/drop_last recipe as v3; H metrics and calibrated proxy outputs."""
    cfg=C.MAIN if reference else C.PROXY
    bs, lr=cfg["batch_size"],cfg["max_lr"]
    epochs=epochs_override or (100 if variant=="plateau" else int(variant[2:]))
    ids=torch.as_tensor(ids,device=device)
    H=None if H is None else torch.as_tensor(H,device=device)
    steps=len(ids)//bs
    if steps<1: raise ValueError("not enough examples for recipe")
    set_seed(seed)
    gen=torch.Generator(device=device).manual_seed(seed)
    m=ResNet18(num_classes=data.num_classes,width=C.MODEL_WIDTH).to(device).to(memory_format=torch.channels_last)
    opt=torch.optim.SGD(m.parameters(),lr=lr,momentum=C.MOMENTUM,nesterov=True,weight_decay=C.WEIGHT_DECAY)
    sched=None if variant=="plateau" else torch.optim.lr_scheduler.OneCycleLR(
        opt,max_lr=lr,total_steps=epochs*steps,pct_start=C.PCT_START,cycle_momentum=False)
    if variant=="plateau" and H is None: raise ValueError("H required")
    amp=device.type=="cuda"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    best=None; best_loss=float("inf"); best_epoch=0; bad=0; reductions=0
    history=[]; train_sec=0.; diagnostic_sec=0.
    for epoch in range(1,epochs+1):
        if budget_check: budget_check()
        _sync(device); started=time.perf_counter()
        if variant=="plateau" and epoch<=5:
            opt.param_groups[0]["lr"]=lr*epoch/5
        m.train()
        perm=ids[torch.randperm(len(ids),device=device,generator=gen)]
        loss_sum=0.; correct=0
        for j in range(steps):
            b=perm[j*bs:(j+1)*bs]; y=data.train_label[b]
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                z=m(data.train_input(b,gen)); loss=F.cross_entropy(z,y)
            if not torch.isfinite(loss): raise ValueError("nonfinite train loss")
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if sched is not None: sched.step()
            loss_sum+=float(loss.detach()); correct+=int((z.argmax(1)==y).sum())
        row=dict(epoch=epoch,train_loss=loss_sum/steps,train_acc=correct/(steps*bs),lr=opt.param_groups[0]["lr"])
        stop=False
        if H is not None:
            logits=predict(m,data,data.X[H]); y=data.train_label[H].cpu().numpy()
            if not np.isfinite(logits).all(): raise ValueError("nonfinite H logits")
            row["loss_H"]=float(F.cross_entropy(torch.from_numpy(logits),torch.from_numpy(y)))
            row["acc_H"]=float((logits.argmax(1)==y).mean())
            if variant=="plateau":
                if row["loss_H"]<best_loss:
                    best_loss=row["loss_H"]; best_epoch=epoch
                    best={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
                    bad=0
                elif epoch>5:
                    bad+=1
                    if bad>=5:
                        if reductions==2: stop=True
                        else:
                            opt.param_groups[0]["lr"]*=.1; reductions+=1; bad=0
        _sync(device); train_sec+=time.perf_counter()-started
        row["train_seconds_cum"]=train_sec
        if diagnostic is not None:
            t=time.perf_counter()
            # Diagnostic R-derived label only; never passed to scheduler or model.
            pos, need, y=diagnostic
            l=predict(m,data,data.X[data.F_ids[pos]])
            row["auroc_F_cal_raw"]=auc(1-label_p(l,y),need)
            diagnostic_sec+=time.perf_counter()-t
        history.append(row)
        print(f"epoch {epoch}/{epochs}: {row}",flush=True)
        if stop: break
    if variant=="plateau":
        m.load_state_dict(best)
    else: best_epoch=epoch
    T=1.; calibration_seconds=0.
    if H is not None:
        started=time.perf_counter()
        T=temperature(predict(m,data,data.X[H]),data.train_label[H].cpu().numpy())
        calibration_seconds=time.perf_counter()-started
    log=dict(variant=variant,seed=seed,n_train=len(ids),epochs_run=epoch,best_epoch=best_epoch,
             train_seconds=train_sec,diagnostic_seconds=diagnostic_sec,calibration_seconds=calibration_seconds,
             temperature=T,history=history,commit=get_commit(),gpu=torch.cuda.get_device_name(device) if amp else "cpu")
    return m,log
