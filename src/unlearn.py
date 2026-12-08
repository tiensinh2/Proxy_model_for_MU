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
def eval_model(model, ctx):
    """TA (test acc trên tập test trừ 500 mẫu MIA-test), RA (retain_eval), logits F (fp32) và logits của
    500 mẫu MIA-test và 500 mẫu MIA-retain (fp32). TA và RA tính tại chỗ (fp16 trên GPU), chỉ lưu số."""
    d = ctx.data
    model.eval()
    use_amp = ctx.device.type == "cuda"

    def acc(x_u8, y):
        correct = 0
        for s in range(0, len(y), 1000):
            with torch.autocast(device_type=ctx.device.type, dtype=torch.float16, enabled=use_amp):
                lg = model(d.eval_input(x_u8[s:s + 1000]))
            correct += int((lg.float().argmax(1) == y[s:s + 1000]).sum())
        return correct / len(y)

    ta = acc(d.Xte[ctx.ta_idx_t], d.yte[ctx.ta_idx_t])
    ids = ctx.retain_eval_ids_t
    ra = acc(d.X[ids], d.train_label[ids])
    return dict(test_acc=ta, retain_acc=ra, logits_F=predict(model, d, d.X[d.F_ids]),
                logits_mia_test=predict(model, d, d.Xte[ctx.mia_test_idx_t]),
                logits_mia_retain=predict(model, d, d.X[ctx.mia_retain_idx_t]))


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
def run_unlearn(method, hp, ctx, forget_mask, seed, steps=None, every=None):
    """Chạy một lần unlearn. Trả dict: steps, test_acc (TA), retain_acc (RA), logits_F (C,500,100), logits_mia_test và
    logits_mia_retain (C,500,100), loss, train_seconds_cum (thời gian train tích lũy tới từng checkpoint, loại eval và
    lưu file), stop_reason, seconds, extra. Checkpoint 0 là điểm xuất phát (U = O)."""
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

    sync()
    t_train += time.perf_counter() - t_mark              # thời gian chuẩn bị (SalUn: tính mặt nạ)
    cks = [eval_model(model, ctx)]
    ck_steps, ck_loss, ck_time = [0], [float("nan")], [t_train]
    sync()
    t_mark = time.perf_counter()
    stop, recent = "max_steps", []
    for t in range(steps):
        l = one_step(t)
        recent.append(l)
        step = t + 1
        if step % every == 0 or step == steps:
            sync()
            t_train += time.perf_counter() - t_mark
            ev = eval_model(model, ctx)
            if not (np.isfinite(ev["logits_F"]).all() and np.isfinite(recent[-1])):
                stop = "nan"
                break
            cks.append(ev)
            ck_steps.append(step)
            ck_loss.append(float(np.mean(recent)))
            ck_time.append(t_train)
            recent = []
            if method == "neggrad" and cks[-1]["retain_acc"] < cks[0]["retain_acc"] - C.V3_NEGGRAD_RETAIN_DROP:
                stop = "retain_drop"
                break
            if len(cks) - 1 >= C.V3_MAX_CKPT:
                break
            sync()
            t_mark = time.perf_counter()
    secs = t_train
    if masks is not None:                                # kiểm tra: không có trọng số ngoài mặt nạ bị đổi
        extra["unmasked_params_changed"] = int(sum(int(((p != q) & ~m).sum()) for p, m, q in
                                                   zip(model.parameters(), masks, p0)))
    del model, teacher, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(steps=np.array(ck_steps), test_acc=np.array([c["test_acc"] for c in cks]),
                retain_acc=np.array([c["retain_acc"] for c in cks]),
                logits_F=np.stack([c["logits_F"] for c in cks]).astype(np.float32),
                logits_mia_test=np.stack([c["logits_mia_test"] for c in cks]).astype(np.float32),
                logits_mia_retain=np.stack([c["logits_mia_retain"] for c in cks]).astype(np.float32),
                loss=np.array(ck_loss), train_seconds_cum=np.array(ck_time), stop_reason=stop,
                seconds=secs, extra=extra)
