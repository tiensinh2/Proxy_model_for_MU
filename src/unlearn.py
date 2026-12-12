"""v3: NegGrad, SCRUB, SalUn và đánh giá checkpoint (mục 3, 3b, 4). Cần torch.

Quy ước chung: bắt đầu từ trọng số O; forget = tập U (một phần của F); retain = D \\ F; mẫu F không thuộc U không tham gia.
BatchNorm giữ thống kê chạy (eval) khi unlearn; tham số affine của BN vẫn được cập nhật.
Sửa lỗi NaN (mục 3b): kiểm tra isfinite(loss) mỗi bước (dừng, giữ checkpoint hữu hạn gần nhất, stop_reason = nan); gradient
clipping theo norm (NegGrad, SCRUB); KHÔNG dùng AMP fp16 cho các bước tối đa hóa loss (NegGrad, bước max của SCRUB);
SCRUB tính KL bằng log_softmax (không có log(0)); lịch checkpoint dày (schedule_v3.ckpt_schedule).
Mục 5 (ngân sách bước cố định): KHÔNG có điều kiện dừng nào theo TA hay retain; chỉ dừng khi loss NaN, hoặc khi hook `on_ckpt`
(chỉ Optuna dùng) trả lý do dừng.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .data import predict
from .model import ResNet18
from .schedule_v3 import ckpt_schedule                  # noqa: F401  (giữ tên cũ ở đây cho tests và tune_v3)


def load_model(path, device, num_classes=C.V2_NUM_CLASSES):
    m = ResNet18(num_classes=num_classes, width=C.MODEL_WIDTH).to(device).to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(path, map_location=device))
    return m


def freeze_bn_stats(model):
    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()


def total_steps_of(method, hp):
    """NegGrad và SalUn: max_steps. SCRUB: pha tối đa hóa dài max_iters bước rồi pha chỉ tối thiểu hóa dài thêm
    max_iters bước (tổng 2 x max_iters; quyết định của người cài vì không gian tìm kiếm chỉ có max_iters)."""
    return 2 * int(hp["max_iters"]) if method == "scrub" else int(hp["max_steps"])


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
    """KL(softmax(t/T) || softmax(s/T)) * T^2 bằng log_softmax cho cả hai phía (không có log(0))."""
    lt = F.log_softmax(t_logits.float() / T, 1)
    ls = F.log_softmax(s_logits.float() / T, 1)
    return (lt.exp() * (lt - ls)).sum(1).mean() * T * T


# ============================================================================
# Đánh giá model
# ============================================================================
@torch.no_grad()
def eval_model(model, ctx):
    """TA (test acc trên ta_idx), TA phụ trên tune_test_idx (dùng đo TA drop ở mục 5), RA (retain_eval), logits F (fp32) và logits của 500 mẫu
    MIA-test và 500 mẫu MIA-retain (fp32). TA và RA tính tại chỗ (fp16 trên GPU), chỉ lưu số."""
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
    tt = getattr(ctx, "tune_test_idx_t", None)               # TA trên tune_test_idx (2,000 mẫu, không phải test báo cáo): mục 5
    ta_tune = acc(d.Xte[tt], d.yte[tt]) if tt is not None else float("nan")
    ids = ctx.retain_eval_ids_t
    ra = acc(d.X[ids], d.train_label[ids])
    lf = predict(model, d, d.X[d.F_ids])
    return dict(test_acc=ta, tune_test_acc=ta_tune, retain_acc=ra, logits_F=lf, finite=bool(np.isfinite(lf).all()),
                logits_mia_test=predict(model, d, d.Xte[ctx.mia_test_idx_t]),
                logits_mia_retain=predict(model, d, d.X[ctx.mia_retain_idx_t]))


# ============================================================================
# SalUn: mặt nạ saliency
# ============================================================================
def salun_mask(model, ctx, f_ids, f_lab, ratio):
    """Giữ top `ratio` trọng số theo |gradient| của loss quên (CE trên U) tại O, ngưỡng toàn cục (fp32)."""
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
def run_unlearn(method, hp, ctx, forget_mask, seed, total_steps=None, eval_fn=None, on_ckpt=None, ckpt_steps=None):
    """Chạy một lần unlearn. `eval_fn(model)` mặc định là eval_model; `on_ckpt(step, ev, cks)` (dùng cho Optuna) trả về
    chuỗi lý do để dừng sớm hoặc None. Trả dict: steps, loss, train_seconds_cum (thời gian train tích lũy tới từng
    checkpoint, loại eval và lưu file), stop_reason, seconds, extra, evals (danh sách kết quả eval, phần tử 0 là U = O);
    nếu eval là eval_model thì thêm các mảng test_acc, retain_acc, logits_F, logits_mia_test, logits_mia_retain.
    stop_reason: max_steps | nan | <lý do của on_ckpt>. Khi NaN: dừng và GIỮ checkpoint hữu hạn gần nhất.
    `ckpt_steps`: lịch checkpoint tường minh (mục 5: phải chứa các mốc theo T*); nếu None thì dùng lịch dày mặc định tới `total_steps`.
    Không có điều kiện dừng nào theo TA hay retain acc."""
    d, dev = ctx.data, ctx.device
    total = int(total_steps or total_steps_of(method, hp))
    sched = sorted({int(x) for x in ckpt_steps if int(x) <= total}) if ckpt_steps is not None else ckpt_schedule(total)
    sched_set = set(sched)
    eval_fn = eval_fn or (lambda m: eval_model(m, ctx))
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
    opt = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=hp["momentum"], weight_decay=hp["weight_decay"])
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    fc = Cycler(len(f_ids), hp["forget_bs"], gen, dev)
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
        if method == "neggrad":                          # tối đa hóa loss: fp32, không AMP
            b = fc.next()
            loss = -F.cross_entropy(fwd(d.train_input(f_ids[b], gen), False).float(), f_lab[b])
            if not torch.isfinite(loss):
                return float("nan")
            opt_step(loss, False)
            return loss.item()
        if method == "scrub":
            tot = 0.0
            if t < hp["max_iters"]:                       # bước tối đa hóa KL với teacher trên U: fp32
                b = fc.next()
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
            b = fc.next()
            rb = rc.next()
            yf = f_lab[b]
            yrand = (yf + torch.randint(1, C.V2_NUM_CLASSES, yf.shape, device=dev, generator=gen)) % C.V2_NUM_CLASSES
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
    t_train += time.perf_counter() - t_mark              # thời gian chuẩn bị (SalUn: tính mặt nạ)
    cks = [eval_fn(model)]
    ck_steps, ck_loss, ck_time = [0], [float("nan")], [t_train]
    sync()
    t_mark = time.perf_counter()
    stop, recent = "max_steps", []
    last = sched[-1] if sched else 0
    for t in range(last):
        l = one_step(t)
        if not np.isfinite(l):
            stop = "nan"
            break
        recent.append(l)
        step = t + 1
        if step in sched_set:
            sync()
            t_train += time.perf_counter() - t_mark
            ev = eval_fn(model)
            if not ev.get("finite", True):
                stop = "nan"
                break
            cks.append(ev)
            ck_steps.append(step)
            ck_loss.append(float(np.mean(recent)))
            ck_time.append(t_train)
            recent = []
            if on_ckpt is not None:
                r = on_ckpt(step, ev, cks)
                if r:
                    stop = r
                    break
            sync()
            t_mark = time.perf_counter()
    sync()
    secs = t_train
    if masks is not None:                                # kiểm tra: không có trọng số ngoài mặt nạ bị đổi
        extra["unmasked_params_changed"] = int(sum(int(((p != q) & ~m).sum()) for p, m, q in
                                                   zip(model.parameters(), masks, p0)))
    del model, teacher, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    out = dict(steps=np.array(ck_steps), loss=np.array(ck_loss), train_seconds_cum=np.array(ck_time),
               stop_reason=stop, seconds=secs, extra=extra, evals=cks)
    if "logits_F" in cks[0] and "logits_mia_test" in cks[0]:
        out.update(test_acc=np.array([c["test_acc"] for c in cks]), retain_acc=np.array([c["retain_acc"] for c in cks]),
                   tune_test_acc=np.array([c.get("tune_test_acc", float("nan")) for c in cks]),
                   logits_F=np.stack([c["logits_F"] for c in cks]).astype(np.float32),
                   logits_mia_test=np.stack([c["logits_mia_test"] for c in cks]).astype(np.float32),
                   logits_mia_retain=np.stack([c["logits_mia_retain"] for c in cks]).astype(np.float32))
    return out
