"""Reuse V3 Optuna search/reranking, replacing every tuning nonmember use with V.
No official test observations enter objective, pruning or verification.
"""
import numpy as np
import torch
from .tune_v3 import Tuner, membership_auc, mia_efficacy, log_softmax, kl_full
from .data import predict
from .unlearn import load_model


class TunerV4(Tuner):
    def __init__(self,ctx):
        self.ctx=ctx; self.dev_steps=None
        d,dev=ctx.data,ctx.device
        cal=np.where(ctx.split.split==0)[0]
        self.cal_ids_t=d.F_ids[torch.as_tensor(cal,device=dev)]
        self.retain_ids_t=ctx.tune_retain_ids_t
        self.test_ids_t=ctx.V_ids_t
        self.mask_all=np.ones(len(ctx.split.F_ids),bool)
        yr=d.train_label[self.cal_ids_t].cpu().numpy()
        yv=d.train_label[self.test_ids_t].cpu().numpy()
        R=load_model(str(ctx.dir/"ref/R/model.pt"),dev)
        self.logits_R_cal=predict(R,d,d.X[self.cal_ids_t])
        def evaluate(model):
            lf=predict(model,d,d.X[self.cal_ids_t])
            lv=predict(model,d,d.X[self.test_ids_t])
            lr=predict(model,d,d.X[self.retain_ids_t])
            lm=predict(model,d,d.X[ctx.mia_retain_idx_t])
            finite=all(np.isfinite(a).all() for a in (lf,lv,lr,lm))
            if not finite:
                return dict(finite=False)
            ua=float((lf.argmax(1)==yr).mean())
            ta=float((lv.argmax(1)==yv).mean())
            ra=float((lr.argmax(1)==d.train_label[self.retain_ids_t].cpu().numpy()).mean())
            lossf=-log_softmax(lf)[np.arange(len(yr)),yr]
            lossv=-log_softmax(lv)[np.arange(len(yv)),yv]
            j1=abs(ua-ta); j2=abs(membership_auc(lossf,lossv)-.5)
            mia=mia_efficacy(lm,lv,lf)
            return dict(finite=True,ua=ua,ra=ra,ta=ta,mia=mia,j1=j1,j2=j2,j=(j1+j2)/2,
                        kl=float(kl_full(self.logits_R_cal,lf).mean()),logits_F_cal=lf)
        self.eval_fn=evaluate
        evr=evaluate(R); del R
        O=load_model(ctx.O_path,dev); evo=evaluate(O); del O
        self.ua_R,self.ra_R,self.ta_R,self.mia_R=[evr[k] for k in ("ua","ra","ta","mia")]
        self.ua_O,self.ra_O,self.ta_O,self.mia_O=[evo[k] for k in ("ua","ra","ta","mia")]
        self.ta0,self.ra0=self.ta_O,self.ra_O
        self.j_O,self.j1_O,self.j2_O,self.kl0=[evo[k] for k in ("j","j1","j2","kl")]
        self.avg_gap_O=float(np.mean([abs(evo[k]-evr[k]) for k in ("ua","ra","ta","mia")]))

    def run_trial(self,method,hp,seed,trial=None):
        r=super().run_trial(method,hp,seed,trial)
        if trial is not None and trial.number==0:
            from . import config as C
            cfg=C.V3_OPTUNA[method]
            est=min(r["seconds"]*cfg["n"],cfg["minutes"]*60)
            print(f"{method}: first trial {r['seconds']:.1f}s; initial study estimate {est/3600:.2f}h before top-5 reruns",flush=True)
        return r
