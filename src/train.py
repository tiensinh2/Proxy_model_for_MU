"""train(ids, labels, seed, batch_size) -> model, log (mục 4)."""
import os
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .data import predict
from .model import ResNet18

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_commit():
    """Commit hash của code đang chạy (thêm '+dirty' nếu có thay đổi chưa commit)."""
    try:
        h = subprocess.check_output(["git", "-C", _REPO, "rev-parse", "HEAD"],
                                    stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "-C", _REPO, "status", "--porcelain"],
                                        stderr=subprocess.DEVNULL).decode().strip()
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def set_seed(seed):
    # cuDNN không đảm bảo tái lập từng bit (kể cả khi đặt đủ seed); xem README.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def train(data, ids, labels, seed, batch_size, epochs, max_lr, device, verbose=True, tag=""):
    """Train ResNet-18 từ đầu trên các ảnh `ids` với nhãn `labels` (cùng thứ tự).

    SGD(momentum 0.9, nesterov, wd 5e-4) + OneCycle (pct_start 0.3, step theo batch,
    cycle_momentum=False để momentum giữ đúng 0.9), AMP fp16 + GradScaler, channels_last,
    xáo lại mỗi epoch, drop_last. Không label smoothing/mixup/cutmix/early stopping.
    Trả về (model, log); logits eval là fp32.
    """
    ids_t = torch.as_tensor(np.asarray(ids), device=device, dtype=torch.long)
    lab_t = torch.as_tensor(np.asarray(labels), device=device, dtype=torch.long)
    n = len(ids_t)
    steps = n // batch_size
    if steps < 1:
        raise ValueError(f"n_train={n} < batch_size={batch_size}")
    set_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    model = ResNet18(num_classes=getattr(data, "num_classes", 10), width=C.MODEL_WIDTH).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=max_lr, momentum=C.MOMENTUM,
                          nesterov=True, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, total_steps=epochs * steps, pct_start=C.PCT_START,
        cycle_momentum=False)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loss_hist, acc_hist = [], []
    model.train()
    _sync(device)
    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = torch.randperm(n, device=device, generator=gen)
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        for s in range(steps):
            b = perm[s * batch_size:(s + 1) * batch_size]
            x = data.train_input(ids_t[b], gen)
            y = lab_t[b]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach().float() * len(b)
            correct += (out.argmax(1) == y).sum()
        seen = steps * batch_size
        loss_hist.append(float(loss_sum) / seen)
        acc_hist.append(float(correct) / seen)
        if verbose and (ep == 0 or (ep + 1) % 10 == 0 or ep == epochs - 1):
            print(f"  [{tag}] ep {ep + 1}/{epochs} loss {loss_hist[-1]:.4f} "
                  f"train_acc {acc_hist[-1]:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    _sync(device)
    train_seconds = time.perf_counter() - t0

    logits_F = predict(model, data, data.X[data.F_ids])
    logits_test = predict(model, data, data.Xte)
    test_acc = float((logits_test.argmax(1) == data.yte.cpu().numpy()).mean())
    tl_F = data.train_label[data.F_ids].cpu().numpy()
    acc_F = float((logits_F.argmax(1) == tl_F).mean())
    grp = data.split.group
    names = getattr(data, "group_names", C.GROUPS)
    acc_F_group = {names[g]: float((logits_F.argmax(1)[grp == g] == tl_F[grp == g]).mean())
                   for g in range(len(names))}
    log = dict(
        loss=loss_hist, train_acc=acc_hist, test_acc=test_acc, acc_F=acc_F,
        acc_F_group=acc_F_group, train_seconds=train_seconds, n_train=int(n),
        hparams=dict(epochs=epochs, batch_size=batch_size, max_lr=max_lr,
                     momentum=C.MOMENTUM, nesterov=True, weight_decay=C.WEIGHT_DECAY,
                     pct_start=C.PCT_START, cycle_momentum=False, amp=use_amp,
                     width=C.MODEL_WIDTH, steps_per_epoch=steps),
        seed=seed, commit=get_commit(), dev=C.DEV,
        device=str(device),
        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    )
    return model, log, logits_F, logits_test
