"""Chạy theo stage (mục 11, 13).

    python run.py --stage {0..5 | 1-5 | 1,2,5} --out /kaggle/working [--resume-from <thư mục output cũ>]

Stage 0: tests + smoke (1 epoch, output ở <out>/smoke) | 1: O, R, R2 | 2: láng giềng, k=10 seed 0
(50 và 200 epoch) | 3: k=30,50 seed 0 + mix/rand2 | 4: seed 1,2 | 5: đánh giá (CPU đủ).
Mỗi run ghi vào <out>/runs/<run_id>/ và tạo file DONE sau cùng; run đã có DONE bị bỏ qua.
Không đạt cổng kiểm tra thì dừng và báo (dùng --force chỉ sau khi đã đọc kết quả và quyết định tiếp).
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as C                                   # noqa: E402
from src.neighbors import (knn_topk, load_neighbors, make_set, run_specs, save_neighbors,  # noqa: E402
                           specs_for_stage, train_ids_for)
from src.scores import kl_full, load_logits_F, run_dir, run_done    # noqa: E402


# ============================================================================
# Tiện ích
# ============================================================================
def banner(msg):
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if C.DEV:
        return torch.device("cpu")
    print("KHÔNG có GPU. Bật GPU trong Settings của Kaggle (T4 hoặc P100). Dừng.")
    sys.exit(2)


def resume_from(src, out):
    """Copy split.npz, neighbors_*, runs/ (và file cổng) từ output phiên trước."""
    if not src:
        return
    os.makedirs(out, exist_ok=True)
    n = 0
    for name in sorted(os.listdir(src)):
        s, d = os.path.join(src, name), os.path.join(out, name)
        if name == "runs" and os.path.isdir(s):
            os.makedirs(d, exist_ok=True)
            for rid in os.listdir(s):
                if not os.path.exists(os.path.join(d, rid, "DONE")) and os.path.isdir(os.path.join(s, rid)):
                    shutil.copytree(os.path.join(s, rid), os.path.join(d, rid), dirs_exist_ok=True)
                    n += 1
        elif name == "split.npz" or name.startswith("neighbors_") or name.startswith("gate_stage"):
            if not os.path.exists(d):
                shutil.copy2(s, d)
    print(f"resume-from {src}: đã copy {n} run mới")


class Timer:
    """Đo thời gian run đầu tiên rồi ước lượng tổng (giây trên mỗi mẫu-epoch, theo batch size)."""

    def __init__(self):
        self.rate = {}

    def record(self, bs, n, epochs, secs):
        self.rate.setdefault(bs, secs / (n * epochs))

    def estimate(self, items):
        """items: [(batch_size, n, epochs)]. Trả (giây, thô)."""
        if not self.rate:
            return None, True
        tot, rough = 0.0, False
        for bs, n, ep in items:
            if bs in self.rate:
                r = self.rate[bs]
            else:
                r, rough = float(np.mean(list(self.rate.values()))), True
            tot += r * n * ep
        return tot, rough


def eff_epochs(spec, ctx):
    return C.SMOKE_EPOCHS if ctx.smoke else spec.epochs


def planned_n(spec, ctx):
    """n_train của run (thật nếu đã có láng giềng, cận trên 250*k nếu chưa có)."""
    if spec.kind == "main":
        return len(ctx.split.D_all_ids if spec.run_id == "O" else ctx.split.D_r_ids)
    if spec.k in ctx.Ns:
        return len(train_ids_for(spec, ctx.split, ctx.Ns)[0])
    base = C.N_F * spec.k * (2 if spec.mode in C.MIX_MODES else 1)
    return base + (C.N_F if spec.kind == "os" else 0)


def print_estimate(ctx, spec_done):
    if ctx.smoke:
        return
    todo = [s for s in run_specs() if not run_done(ctx.out, s.run_id)]
    items = [(s.batch_size, planned_n(s, ctx), s.epochs) for s in todo]
    est, rough = ctx.timer.estimate(items)
    if est is None:
        return
    h = est / 3600
    q = ctx.gpu_quota_hours
    print(f"[ước lượng] còn {len(todo)} run chưa xong: ~{h:.2f} giờ GPU "
          f"({'thô: chưa đo batch size này, ' if rough else ''}theo n_train x epoch từ run vừa đo; "
          f"n_train của run chưa có láng giềng là cận trên). Quota GPU đang đặt: {q:.1f} giờ, "
          f"1 phiên tối đa ~{C.SESSION_LIMIT_HOURS:.0f} giờ -> "
          f"{'VƯỢT quota' if h > q else 'trong quota'}.", flush=True)


# ============================================================================
# Ngữ cảnh: dữ liệu, split, GPU
# ============================================================================
def build_context(out, smoke, force, quota, need_gpu=True):
    from src.data import GPUData, build_images, load_cifar, load_split, make_split, save_split
    os.makedirs(out, exist_ok=True)
    sp_path = os.path.join(out, "split.npz")
    if not need_gpu:                                        # stage 5: chỉ cần split.npz
        assert os.path.exists(sp_path), f"thiếu {sp_path}"
        return SimpleNamespace(out=out, smoke=smoke, force=force, device=None, data=None,
                               split=load_split(sp_path), Ns={}, timer=Timer(),
                               gpu_quota_hours=quota)
    x_tr, y_tr, x_te, y_te = load_cifar()
    if os.path.exists(sp_path):
        split = load_split(sp_path)                         # không tạo lại split
        assert (split.y_orig[:C.N_ORIG] == y_tr).all(), "split.npz không khớp nhãn CIFAR hiện tại"
    else:
        save_split(sp_path, make_split(x_tr, y_tr))
        split = load_split(sp_path)
        print(f"đã tạo {sp_path}")
    device = get_device()
    data = GPUData(build_images(x_tr, split), x_te, y_te, split, device)
    Ns = {}
    for k in C.KS:
        p = os.path.join(out, f"neighbors_k{k}.npz")
        if os.path.exists(p):
            Ns[k] = load_neighbors(out, k)[1]
    return SimpleNamespace(out=out, smoke=smoke, force=force, device=device, data=data,
                           split=split, Ns=Ns, timer=Timer(), gpu_quota_hours=quota)


# ============================================================================
# Một run
# ============================================================================
def execute_run(spec, ctx):
    import torch
    from src.train import train
    if run_done(ctx.out, spec.run_id):
        print(f"- {spec.run_id}: đã có DONE, bỏ qua")
        return
    ids, labels = train_ids_for(spec, ctx.split, ctx.Ns)
    ep = eff_epochs(spec, ctx)
    banner(f"run {spec.run_id}: n_train={len(ids)}, epochs={ep}, bs={spec.batch_size}, "
           f"max_lr={spec.max_lr}, seed={spec.seed}")
    d = run_dir(ctx.out, spec.run_id)
    os.makedirs(d, exist_ok=True)
    seed = C.MAIN_RUNS[spec.run_id][1] if spec.kind == "main" else spec.seed
    try:
        model, log, lF, lT = train(ctx.data, ids, labels, seed, spec.batch_size, ep, spec.max_lr,
                                   ctx.device, tag=spec.run_id)
        assert lF.shape == (C.N_F, 10) and lF.dtype == np.float32
        np.save(os.path.join(d, "logits_F.npy"), lF)
        np.save(os.path.join(d, "logits_test.npy"), lT)
        log.update(run_id=spec.run_id, kind=spec.kind, mode=spec.mode, k=spec.k,
                   nominal_epochs=spec.epochs, smoke=ctx.smoke)
        with open(os.path.join(d, "log.json"), "w") as fh:
            json.dump(log, fh, indent=1)
        if spec.run_id in C.MAIN_RUNS:                      # chỉ lưu trọng số của O, R, R2
            torch.save(model.state_dict(), os.path.join(d, "model.pt"))
        open(os.path.join(d, "DONE"), "w").close()
    except Exception:
        with open(os.path.join(d, "FAILED.txt"), "w") as fh:
            fh.write(traceback.format_exc())
        print(f"run {spec.run_id} LỖI, xem {d}/FAILED.txt. Dừng và báo, không tự đổi thiết kế.")
        raise
    del model
    if ctx.device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  xong {spec.run_id}: test_acc={log['test_acc']:.4f} acc_F={log['acc_F']:.4f} "
          f"{log['train_seconds']:.0f}s", flush=True)
    new_rate = spec.batch_size not in ctx.timer.rate     # run đầu tiên của mỗi batch size
    ctx.timer.record(spec.batch_size, len(ids), ep, log["train_seconds"])
    if new_rate:
        print_estimate(ctx, spec)


# ============================================================================
# Láng giềng
# ============================================================================
def ensure_neighbors(ctx):
    import torch
    from src.data import predict  # noqa: F401
    from src.model import ResNet18
    from src.neighbors import compute_features
    need = [k for k in C.KS if not os.path.exists(os.path.join(ctx.out, f"neighbors_k{k}.npz"))]
    if not need:
        return
    wpath = os.path.join(run_dir(ctx.out, "O"), "model.pt")
    if not run_done(ctx.out, "O") or not os.path.exists(wpath):
        print("Chưa có O (trọng số). Chạy stage 1 trước. Dừng.")
        sys.exit(2)
    banner("tính láng giềng từ đặc trưng của O (eval, không augment, L2)")
    model = ResNet18(width=C.MODEL_WIDTH).to(ctx.device).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(wpath, map_location=ctx.device))
    sp = ctx.split
    fF = compute_features(model, ctx.data, sp.F_ids)
    fD = compute_features(model, ctx.data, sp.D_r_ids)
    top = knn_topk(fF, fD, sp.D_r_ids, max(C.KS))
    stats = save_neighbors(ctx.out, top, sp)
    for k in C.KS:
        ctx.Ns[k] = load_neighbors(ctx.out, k)[1]
        s = stats[f"k{k}"]
        print(f"  k={k}: |N_k|={s['size_N']} (<= {s['max_possible']}), "
              f"tỉ lệ dup có bản trùng trong top-k={s['dup_copy_in_topk_rate']:.3f}, "
              f"phân bố lớp={s['class_counts']}")
    del model


# ============================================================================
# Cổng kiểm tra
# ============================================================================
def _load_log(out, rid):
    with open(os.path.join(run_dir(out, rid), "log.json")) as fh:
        return json.load(fh)


def gate1(ctx):
    """Cổng stage 1. Chỉ chặn dưới test acc, O nhớ gần hết clean và dup, s_main flip > dup.
    acc của O trên từng nhóm (kể cả flip) chỉ được in và ghi lại, không chặn."""
    out, sp = ctx.out, ctx.split
    checks = []
    for rid in ("O", "R", "R2"):
        acc = _load_log(out, rid)["test_acc"]
        checks.append((f"test acc {rid} = {acc:.4f} >= {C.GATE1_MIN_TEST_ACC}",
                       acc >= C.GATE1_MIN_TEST_ACC))
    lO = _load_log(out, "O")
    for g in ("clean", "dup"):
        a = lO["acc_F_group"][g]
        checks.append((f"O nhớ nhóm {g}: acc = {a:.4f} >= {C.GATE1_ACC_F_O_GROUP}",
                       a >= C.GATE1_ACC_F_O_GROUP))
    O, R, R2 = (load_logits_F(out, r) for r in ("O", "R", "R2"))
    s_main = (kl_full(R, O) + kl_full(R2, O)) / 2
    mf, md = s_main[sp.group == 1].mean(), s_main[sp.group == 2].mean()
    checks.append((f"s_main trung bình: flip {mf:.4f} > dup {md:.4f}", mf > md))
    # chỉ ghi lại, không chặn
    n_flip = int((sp.group == 1).sum())
    n_mem = int(round(lO["acc_F_group"]["flip"] * n_flip))
    print(f"  [ghi lại] acc của O trên F: toàn bộ {lO['acc_F']:.4f}; theo nhóm {lO['acc_F_group']}")
    print(f"  [ghi lại] flip_memorized: {n_mem}/{n_flip}, flip_not_memorized: {n_flip - n_mem}/{n_flip}")
    if n_mem < 20:
        print("  [cảnh báo] flip_memorized quá ít: AUROC flip vs dup sẽ rất nhiễu hoặc NaN")
    return checks


def gate2(ctx):
    checks = []
    for s in specs_for_stage(2):
        if s.kind != "rs":
            continue
        acc = _load_log(ctx.out, s.run_id)["test_acc"]
        checks.append((f"test acc {s.run_id} = {acc:.4f} >= {C.GATE2_MIN_RS_ACC} (gần 10% là đoán bừa)",
                       acc >= C.GATE2_MIN_RS_ACC))
    return checks


def apply_gate(name, checks, ctx):
    banner(f"Cổng kiểm tra {name}")
    ok = all(c for _, c in checks)
    for msg, c in checks:
        print(("  [ĐẠT]  " if c else "  [HỎNG] ") + msg)
    with open(os.path.join(ctx.out, f"gate_{name}.json"), "w") as fh:
        json.dump(dict(passed=ok, checks=[dict(msg=m, ok=bool(c)) for m, c in checks]), fh, indent=1)
    if not ok and not ctx.smoke:
        print(f"\nCổng {name} KHÔNG đạt. Dừng và báo. Xem kết quả rồi quyết định; "
              f"chỉ chạy tiếp bằng --force sau khi đã quyết định. "
              f"(Với max_lr: chỉ được chỉnh theo accuracy ở stage 1, KHÔNG theo kết quả KL.)")
        if not ctx.force:
            sys.exit(3)
    elif ok:
        print("Cổng đạt.")


def require_gate(name, ctx):
    if ctx.smoke or ctx.force:
        return
    p = os.path.join(ctx.out, f"gate_{name}.json")
    if not os.path.exists(p):
        print(f"Chưa có {p}: cần chạy xong stage tương ứng và đạt cổng trước. Dừng.")
        sys.exit(3)
    if not json.load(open(p))["passed"]:
        print(f"Cổng {name} đã ghi là KHÔNG đạt. Dừng (dùng --force sau khi đã quyết định).")
        sys.exit(3)


# ============================================================================
# Stage
# ============================================================================
def run_stage(stage, ctx, only=None):
    if stage == 5:
        from src.evaluate import run_evaluation
        run_evaluation(ctx.out, smoke=ctx.smoke)
        return
    if stage >= 2:
        require_gate("stage1", ctx)
    if stage >= 3:
        require_gate("stage2", ctx)
    if stage >= 2:
        ensure_neighbors(ctx)
    specs = specs_for_stage(stage)
    if only:
        specs = [s for s in specs if s.run_id in only]
    banner(f"stage {stage}: {len(specs)} run" + (" [SMOKE: 1 epoch]" if ctx.smoke else ""))
    t0 = time.time()
    for s in specs:
        execute_run(s, ctx)
    print(f"stage {stage} xong sau {(time.time() - t0) / 60:.1f} phút")
    if stage == 1:
        apply_gate("stage1", gate1(ctx), ctx)
    elif stage == 2:
        apply_gate("stage2", gate2(ctx), ctx)


def stage0(out, force, quota):
    import tests
    banner("stage 0a: tests")
    dev = None
    if C.DEV:
        import torch
        dev = torch.device("cpu")
    else:
        dev = get_device()
    tests.run_all(device=dev)
    smoke_out = os.path.join(out, "smoke")
    banner(f"stage 0b: smoke (SMOKE=True, 1 epoch) -> {smoke_out}")
    ctx = build_context(smoke_out, True, force, quota)
    for st in (1, 2, 3, 4, 5):
        run_stage(st, ctx)
    tests.check_outputs(smoke_out)
    banner("stage 0 xong: tất cả pass")


def parse_stages(text):
    """'3' -> [3]; '1-4' -> [1,2,3,4]; '1,2,5' -> [1,2,5]. Stage 0 phải chạy riêng."""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out or any(x < 0 or x > 5 for x in out):
        raise SystemExit("--stage phải nằm trong 0..5 (ví dụ 3, 1-4, hoặc 1,2,5)")
    if 0 in out and len(out) > 1:
        raise SystemExit("stage 0 (tests + smoke) phải chạy riêng")
    return sorted(set(out))


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--exp", default="v1")
    if pre.parse_known_args()[0].exp == "v4":
        import run_v4
        sys.exit(run_v4.main(sys.argv[1:]))
    if pre.parse_known_args()[0].exp == "v3":              # v3: một lệnh, tự chạy toàn bộ (docs/SETUP_v3.md)
        import run_v3
        sys.exit(run_v3.main_pipeline(sys.argv[1:]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, help="0..5, hoặc dải như 1-4, hoặc danh sách như 1,2,5")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--force", action="store_true", help="bỏ qua cổng kiểm tra đã hỏng (sau khi đã đọc kết quả)")
    ap.add_argument("--smoke", action="store_true", help="chạy stage 1-5 ở chế độ 1 epoch, output <out>/smoke")
    ap.add_argument("--only", nargs="*", help="chỉ chạy các run_id này trong stage")
    ap.add_argument("--gpu-quota-hours", type=float, default=C.DEFAULT_GPU_QUOTA_HOURS)
    a = ap.parse_args()

    out = a.out
    if C.DEV:
        print("!!! MU_DEV=1: ảnh giả + mạng hẹp, chỉ kiểm tra pipeline, kết quả vô giá trị !!!")
        if os.path.basename(out.rstrip("/")) != "dev":
            out = os.path.join(out, "dev")
    resume_from(a.resume_from, out)

    stages = parse_stages(a.stage)
    if stages == [0]:
        stage0(out, a.force, a.gpu_quota_hours)
        return
    if a.smoke:
        out = os.path.join(out, "smoke")
    ctx = build_context(out, a.smoke, a.force, a.gpu_quota_hours, need_gpu=any(x != 5 for x in stages))
    for st in stages:                       # cổng không đạt thì sys.exit(3) và dừng cả chuỗi
        run_stage(st, ctx, a.only)


if __name__ == "__main__":
    main()
