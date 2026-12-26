"""V4.1 unlearning loop; original v3 optimizer recipes, per-sample active-set control.
SCRUB counts one v3 iteration (forget then retain) as one step, as in v3.1.
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from . import config as C
from .data import predict
from .unlearn import load_model, freeze_bn_stats, Cycler, distill_kl, salun_mask
from .schedule_v3 import ckpt_schedule
from .v4_core import active_mask, label_p, EPS


def run_v4(method, hp, ctx, forget_mask, seed, total_steps, eval_fn, tau=None, exempt=None, T_O=1., milestones=()):
    """Static: no targets/brake. Operational: eval every selected example after every step.
    Return accepted model checkpoint plus measured attempted steps/time (including rollback work).
    """
    d, dev = ctx.data, ctx.device
    total = int(total_steps)
    sched = ckpt_schedule(total, must_include=(*milestones,total))
    sched_set = set(sched)

    pos = torch.as_tensor(np.where(forget_mask)[0], device=dev)
    f_ids = d.F_ids[pos]
    f_lab = d.train_label[f_ids]
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    model = load_model(ctx.O_path, dev)
    teacher = None
    extra = {}
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)      # noqa: E731
    if method == "scrub":
        teacher = load_model(ctx.O_path, dev)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    masks = p0 = None
    sync()
    t_mark = time.perf_counter()                       # đo thời gian CHỈ của bước unlearn (loại eval, lưu file)
    t_train = 0.0
    if method == "salun" and len(pos):
        masks, kept = salun_mask(model, ctx, f_ids, f_lab, hp["ratio"])
        extra["mask_kept_fraction"] = kept
        p0 = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=hp["momentum"], weight_decay=hp["weight_decay"])
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    fc = Cycler(len(f_ids), hp["forget_bs"], gen, dev)
    active = np.ones(len(pos), bool)
    last_active=None
    active_cycler=None

    def f_batch():
        nonlocal last_active,active_cycler
        if tau is None:
            return fc.next()
        ids = torch.as_tensor(np.flatnonzero(active), device=dev)
        if last_active is None or not np.array_equal(last_active,active):
            active_cycler=Cycler(len(ids),hp["forget_bs"],gen,dev)
            last_active=active.copy()
        return ids[active_cycler.next()]
    rc = Cycler(len(ctx.retain_ids_t), hp.get("retain_bs", 128), gen, dev)
    clip = hp.get("clip_norm")

    def fwd(x, amp):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp and use_amp):
            return model(x)

    def opt_step(loss, amp, mask_grads=False):
        opt.zero_grad(set_to_none=True)
        amp = amp and use_amp
        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss.backward()
        if mask_grads:
            for p, m in zip(model.parameters(), masks):
                if p.grad is not None:
                    p.grad.mul_(m)
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        if amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        if mask_grads:                                   # chỉ trọng số trong mặt nạ được đổi
            with torch.no_grad():
                for p, m, q in zip(model.parameters(), masks, p0):
                    p.copy_(torch.where(m, p, q))

    bn_mode = hp.get("bn_mode", "eval")

    def one_step(t):
        """Trả loss (float) của bước; NaN/inf nếu loss không hữu hạn (khi đó KHÔNG cập nhật)."""
        if bn_mode == "eval":
            freeze_bn_stats(model)
        else:
            model.train()
        if not len(f_ids) and method!="scrub":
            return 0.0
        if method == "neggrad":                          # tối đa hóa loss: fp32, không AMP
            b = f_batch()
            loss = -F.cross_entropy(fwd(d.train_input(f_ids[b], gen), False).float(), f_lab[b])
            if not torch.isfinite(loss):
                return float("nan")
            opt_step(loss, False)
            return loss.item()
        if method == "scrub":
            tot = 0.0
            if t < hp["max_iters"] and len(f_ids):                       # bước tối đa hóa KL với teacher trên U: fp32
                b = f_batch()
                x = d.train_input(f_ids[b], gen)
                with torch.no_grad():
                    tl = teacher(x)
                loss = -distill_kl(fwd(x, False), tl, hp["T"])
                if not torch.isfinite(loss):
                    return float("nan")
                opt_step(loss, False)
                tot += loss.item()
            b = rc.next()                                 # bước tối thiểu hóa gamma*CE + alpha*KL trên retain (AMP được)
            ids = ctx.retain_ids_t[b]
            x, y = d.train_input(ids, gen), d.train_label[ids]
            with torch.no_grad():
                tl = teacher(x)
            out = fwd(x, True)
            loss = hp["gamma"] * F.cross_entropy(out.float(), y) + hp["alpha"] * distill_kl(out, tl, hp["T"])
            if not torch.isfinite(loss):
                return float("nan")
            opt_step(loss, True)
            return tot + loss.item()
        if method == "salun":
            b = f_batch()
            rb = rc.next()
            yf = f_lab[b]
            yrand = (yf + torch.randint(1, d.num_classes, yf.shape, device=dev, generator=gen)) % d.num_classes
            rids = ctx.retain_ids_t[rb]
            x = torch.cat([d.train_input(f_ids[b], gen), d.train_input(rids, gen)])
            y = torch.cat([yrand, d.train_label[rids]])
            loss = F.cross_entropy(fwd(x, True).float(), y)
            if not torch.isfinite(loss):
                return float("nan")
            opt_step(loss, True, mask_grads=True)
            return loss.item()
        raise ValueError(method)


    sync()
    t_train += time.perf_counter() - t_mark
    evals=[]; steps=[]; times=[]
    p_seconds=0.; v_seconds=0.
    def snapshot():
        nonlocal t_train
        sync(); start=time.perf_counter()
        state={k:v.detach().clone() for k,v in model.state_dict().items()}
        sync(); t_train+=time.perf_counter()-start
        return state
    def restore(state):
        nonlocal t_train
        sync(); start=time.perf_counter(); model.load_state_dict(state); sync()
        t_train+=time.perf_counter()-start
    def checked_state():
        return all(bool(torch.isfinite(v).all()) for v in model.state_dict().values() if v.is_floating_point())
    def measure_v():
        nonlocal v_seconds
        sync(); start=time.perf_counter()
        v=ctx.V_ids_t
        lg=predict(model,d,d.X[v])
        acc=float((lg.argmax(1)==d.train_label[v].cpu().numpy()).mean()) if np.isfinite(lg).all() else np.nan
        sync(); v_seconds+=time.perf_counter()-start
        return acc
    def measure_p():
        nonlocal p_seconds
        sync(); start=time.perf_counter()
        p=label_p(predict(model,d,d.X[f_ids]),f_lab.cpu().numpy(),T_O) if len(pos) else np.empty(0)
        sync(); p_seconds+=time.perf_counter()-start
        return p
    def save(step, v_acc):
        ev=eval_fn(model)
        ev["tune_test_acc"]=v_acc
        if not ev.get("finite",True):
            raise FloatingPointError("nonfinite reporting logits")
        evals.append(ev); steps.append(step); times.append(t_train)
    v0=measure_v()
    if not np.isfinite(v0): raise FloatingPointError("nonfinite O on V")
    last_finite=snapshot(); safe_state=last_finite
    finite_step=safe_step=0; safe_v=v0
    save(0,v0)
    p=measure_p() if tau is not None else None
    if tau is not None:
        tau=np.asarray(tau)[forget_mask]; exempt=np.asarray(exempt)[forget_mask]
        active=active_mask(p,tau,exempt,np.ones(len(pos),bool),initial=True)
    stop="target" if tau is not None and not active.any() else "budget"
    actual=0; accepted=0
    if stop!="target":
        for step in range(1,total+1):
            sync(); start=time.perf_counter()
            l=one_step(step-1)
            finite=np.isfinite(l) and checked_state()
            sync(); t_train+=time.perf_counter()-start; actual=step
            if not finite:
                stop="nan"; restore(last_finite); accepted=finite_step; break
            if tau is not None:
                p=measure_p()
                if not np.isfinite(p).all():
                    stop="nan"; restore(last_finite); accepted=finite_step; break
                active=active_mask(p,tau,exempt,np.ones(len(pos),bool))
            at_target=tau is not None and not active.any()
            check_v=(step<=10 or step%5==0 or step==total or at_target) if tau is not None else step in sched_set
            if check_v:
                v_acc=measure_v()
                if not np.isfinite(v_acc):
                    stop="nan"; restore(last_finite); accepted=finite_step; break
                if tau is not None and (v0-v_acc)*100>EPS+1e-9:
                    stop="brake"; restore(safe_state); accepted=safe_step; break
                safe_state=snapshot(); safe_step=step; safe_v=v_acc
                if tau is None:
                    save(step,v_acc)
            last_finite=snapshot(); finite_step=step; accepted=step
            if at_target:
                stop="target"; break
    # Check returned checkpoint for brake even if NaN happened between V checks.
    if tau is not None:
        v_acc=measure_v()
        if not np.isfinite(v_acc) or (v0-v_acc)*100>EPS+1e-9:
            restore(safe_state); accepted=safe_step; v_acc=safe_v
        p=measure_p()
        reached=~active_mask(p,tau,exempt,np.ones(len(pos),bool))
        if accepted!=0: save(accepted,v_acc)
        target_stats=dict(target_rate=float(reached.mean()) if len(reached) else 1.,
                          mean_target_gap=float((p-tau).mean()) if len(p) else None)
    else:
        if accepted!=steps[-1]: save(accepted,measure_v())
        target_stats={}
    return dict(steps=np.array(steps),train_seconds_cum=np.array(times),evals=evals,stop_reason=stop,
                actual_steps=actual,accepted_steps=accepted,seconds=t_train,p_check_seconds=p_seconds,
                v_check_seconds=v_seconds,extra=extra,**target_stats)
