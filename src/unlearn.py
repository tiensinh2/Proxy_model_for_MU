"""v3: NegGrad, SCRUB, SalUn và đánh giá checkpoint (mục 3-4). Cần torch.

Quy ước chung: bắt đầu từ trọng số O; forget = tập U (một phần của F); retain = D \\ F; mẫu F không thuộc U
không tham gia. BatchNorm giữ thống kê chạy (eval) khi unlearn để batch forget nhỏ không làm lệch thống kê;
tham số affine của BN vẫn được cập nhật. AMP fp16 + GradScaler; loss tính ở fp32.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .data import predict
from .metrics_v3 import membership_auc
from .model import ResNet18


def load_model(path, device, num_classes=C.V2_NUM_CLASSES):
    m = ResNet18(num_classes=num_classes, width=C.MODEL_WIDTH).to(device).to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(path, map_location=device))
    return m


def freeze_bn_stats(model):
    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()


class Cycler:
    """Lấy lần lượt các batch chỉ số, xáo lại sau mỗi vòng."""

    def __init__(self, n, bs, gen, device):
        self.n, self.bs, self.gen, self.dev = n, min(bs, n), gen, device
        self.perm, self.p = None, 0

    def next(self):
        if self.perm is None or self.p + self.bs > self.n:
            self.perm = torch.randperm(self.n, generator=self.gen, device=self.dev)
            self.p = 0
        idx = self.perm[self.p:self.p + self.bs]
        self.p += self.bs
        return idx


def distill_kl(s_logits, t_logits, T):
    return F.kl_div(F.log_softmax(s_logits.float() / T, 1), F.softmax(t_logits.float() / T, 1),
                    reduction="batchmean") * T * T


# ============================================================================
# Đánh giá model
# ============================================================================
@torch.no_grad()
def eval_model(model, ctx, forget_mask=None):
    """test acc, retain acc (retain_eval), logits F (fp32), loss từng mẫu test và membership AUROC.
    forget_mask: (500,) bool vị trí F đang bị unlearn; AUROC chỉ trên F_test (selected / unselected) so với test."""
    d = ctx.data
    model.eval()
    use_amp = ctx.device.type == "cuda"
    n_te = ctx.eval_n_test
    losses, correct = [], 0
    for s in range(0, n_te, 1000):
        e = min(n_te, s + 1000)
        with torch.autocast(device_type=ctx.device.type, dtype=torch.float16, enabled=use_amp):
            lg = model(d.eval_input(d.Xte[s:e]))
        lg = lg.float()
        y = d.yte[s:e]
        losses.append(F.cross_entropy(lg, y, reduction="none").cpu())
        correct += int((lg.argmax(1) == y).sum())
    test_loss = torch.cat(losses).numpy().astype(np.float64)
    ids = ctx.retain_eval_ids_t
    rc = 0
    for s in range(0, len(ids), 1000):
        b = ids[s:s + 1000]
        with torch.autocast(device_type=ctx.device.type, dtype=torch.float16, enabled=use_amp):
            lg = model(d.eval_input(d.X[b]))
        rc += int((lg.float().argmax(1) == d.train_label[b]).sum())
    logits_F = predict(model, d, d.X[d.F_ids])
    out = dict(test_acc=correct / n_te, retain_acc=rc / len(ids), logits_F=logits_F, test_loss=test_loss,
               mia_sel=float("nan"), mia_unsel=float("nan"))
    if forget_mask is not None:
        y = d.train_label[d.F_ids].cpu().numpy()
        z = logits_F.astype(np.float64)
        z = z - z.max(1, keepdims=True)
        fl = -(z - np.log(np.exp(z).sum(1, keepdims=True)))[np.arange(len(y)), y]
        te = ctx.split.split == 1
        out["mia_sel"] = membership_auc(fl[forget_mask & te], test_loss)
        out["mia_unsel"] = membership_auc(fl[~forget_mask & te], test_loss)
    return out


# ============================================================================
# SalUn: mặt nạ saliency
# ============================================================================
def salun_mask(model, ctx, f_ids, f_lab, ratio):
    """Giữ top `ratio` trọng số theo |gradient| của loss quên (CE trên U) tại O, ngưỡng toàn cục.
    Trả (list mask bool theo thứ tự tham số, tỉ lệ thực tế)."""
    d = ctx.data
    freeze_bn_stats(model)
    model.zero_grad(set_to_none=True)
    n = len(f_ids)
    for s in range(0, n, 128):
        ids, lab = f_ids[s:s + 128], f_lab[s:s + 128]
        out = model(d.eval_input(d.X[ids]))
        (F.cross_entropy(out.float(), lab, reduction="sum") / n).backward()
    params = list(model.parameters())
    allg = torch.cat([p.grad.abs().flatten() for p in params])
    k = max(1, int(round(ratio * allg.numel())))
    thr = torch.topk(allg, k).values.min()
    masks = [p.grad.abs() >= thr for p in params]
    kept = sum(int(m.sum()) for m in masks) / allg.numel()
    model.zero_grad(set_to_none=True)
    return masks, kept


# ============================================================================
# Vòng unlearn
# ============================================================================
def run_unlearn(method, hp, ctx, forget_mask, seed, steps=None, every=None, tag=""):
    """Chạy một lần unlearn. Trả dict: steps, test_acc, retain_acc, mia_sel, mia_unsel, logits_F (C,500,100),
    loss, stop_reason, seconds, extra. Checkpoint 0 là điểm xuất phát (U = O)."""
    d, dev = ctx.data, ctx.device
    steps = steps or C.V3_CKPT_EVERY * C.V3_MAX_CKPT
    every = every or C.V3_CKPT_EVERY
    pos = torch.as_tensor(np.where(forget_mask)[0], device=dev)
    f_ids = d.F_ids[pos]
    f_lab = d.train_label[f_ids]
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    model = load_model(ctx.O_path, dev)
    teacher = None
    extra = {}
    if method == "scrub":
        teacher = load_model(ctx.O_path, dev)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    masks = p0 = None
    if method == "salun":
        masks, kept = salun_mask(model, ctx, f_ids, f_lab, hp["ratio"])
        extra["mask_kept_fraction"] = kept
        p0 = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=hp["momentum"],
                          weight_decay=hp["weight_decay"])
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    fc = Cycler(len(f_ids), hp["forget_bs"], gen, dev)
    rc = Cycler(len(ctx.retain_ids_t), hp.get("retain_bs", 128), gen, dev)

    def fwd(x):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            return model(x)

    def opt_step(loss, mask_grads=False):
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if mask_grads:
            scaler.unscale_(opt)
            for p, m in zip(model.parameters(), masks):
                if p.grad is not None:
                    p.grad.mul_(m)
        scaler.step(opt)
        scaler.update()
        if mask_grads:                                   # chỉ trọng số trong mặt nạ được đổi
            with torch.no_grad():
                for p, m, q in zip(model.parameters(), masks, p0):
                    p.copy_(torch.where(m, p, q))

    def one_step(t):
        freeze_bn_stats(model)
        if method == "neggrad":
            b = fc.next()
            out = fwd(d.train_input(f_ids[b], gen))
            loss = -F.cross_entropy(out.float(), f_lab[b])
            opt_step(loss)
            return loss.item()
        if method == "scrub":
            tot = 0.0
            if t < hp["max_iters"]:                       # bước tối đa hóa KL với teacher trên U
                b = fc.next()
                x = d.train_input(f_ids[b], gen)
                with torch.no_grad():
                    tl = teacher(x)
                loss = -distill_kl(fwd(x), tl, hp["T"])
                opt_step(loss)
                tot += loss.item()
            b = rc.next()                                 # bước tối thiểu hóa KL + CE trên retain
            ids = ctx.retain_ids_t[b]
            x, y = d.train_input(ids, gen), d.train_label[ids]
            with torch.no_grad():
                tl = teacher(x)
            out = fwd(x)
            loss = hp["gamma"] * F.cross_entropy(out.float(), y) + hp["alpha"] * distill_kl(out, tl, hp["T"])
            opt_step(loss)
            return tot + loss.item()
        if method == "salun":
            b = fc.next()
            rb = rc.next()
            yf = f_lab[b]
            yrand = (yf + torch.randint(1, C.V2_NUM_CLASSES, yf.shape, device=dev, generator=gen)) % C.V2_NUM_CLASSES
            rids = ctx.retain_ids_t[rb]
            x = torch.cat([d.train_input(f_ids[b], gen), d.train_input(rids, gen)])
            y = torch.cat([yrand, d.train_label[rids]])
            loss = F.cross_entropy(fwd(x).float(), y)
            opt_step(loss, mask_grads=True)
            return loss.item()
        raise ValueError(method)

    t0 = time.perf_counter()
    cks = [eval_model(model, ctx, forget_mask)]
    ck_steps, ck_loss = [0], [float("nan")]
    stop, recent = "max_steps", []
    for t in range(steps):
        l = one_step(t)
        recent.append(l)
        step = t + 1
        if step % every == 0 or step == steps:
            ev = eval_model(model, ctx, forget_mask)
            if not (np.isfinite(ev["logits_F"]).all() and np.isfinite(recent[-1])):
                stop = "nan"
                break
            cks.append(ev)
            ck_steps.append(step)
            ck_loss.append(float(np.mean(recent)))
            recent = []
            if method == "neggrad" and cks[-1]["retain_acc"] < cks[0]["retain_acc"] - C.V3_NEGGRAD_RETAIN_DROP:
                stop = "retain_drop"
                break
            if len(cks) - 1 >= C.V3_MAX_CKPT and not ctx.smoke:
                break
    secs = time.perf_counter() - t0
    if masks is not None:                                # kiểm tra: không có trọng số ngoài mặt nạ bị đổi
        extra["unmasked_params_changed"] = int(sum(int(((p != q) & ~m).sum()) for p, m, q in
                                                   zip(model.parameters(), masks, p0)))
    del model, teacher, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(steps=np.array(ck_steps), test_acc=np.array([c["test_acc"] for c in cks]),
                retain_acc=np.array([c["retain_acc"] for c in cks]),
                mia_sel=np.array([c["mia_sel"] for c in cks]), mia_unsel=np.array([c["mia_unsel"] for c in cks]),
                logits_F=np.stack([c["logits_F"] for c in cks]).astype(np.float32),
                loss=np.array(ck_loss), stop_reason=stop, seconds=secs, extra=extra)
