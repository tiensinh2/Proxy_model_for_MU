"""v2: CIFAR-100 (A) và CIFAR-100N (B), chỉ model phụ R_s (docs/SETUP_v2.md).

    python run_v2.py --stage {0..6 | 1-6 | 1,2,3} --out /kaggle/working [--resume-from <thư mục output cũ>]

Stage 0: tests + tải/kiểm tra CIFAR-100N + smoke (1 epoch, output ở <out>/v2_smoke)
1: A O,R,R2 | 2: A R_s seed 0 | 3: A seed 1,2 | 4: B O,R,R2 | 5: B R_s (seed 0,1,2) | 6: đánh giá cả hai (CPU)
Output: <out>/v2/{A,B}/ (split_X.npz, runs/, scores.csv, results_*.csv, figures/, summary.md) và <out>/v2/summary_v2.md.
Cổng: trần nhiễu Spearman(KL(R||O), KL(R2||O)) < 0.5 thì dừng và báo. Không có cổng nào theo acc của O trên F.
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

from src import config as C                                              # noqa: E402
from src.runs_v2 import (exp_specs, load_nn_order, save_features_v2, specs_for_stage,   # noqa: E402
                         subset_size, train_ids_for_v2)
from src.scores import kl_full, load_logits_F, run_dir, run_done         # noqa: E402

EXP_OF_STAGE = {1: "A", 2: "A", 3: "A", 4: "B", 5: "B"}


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


def parse_stages(text):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out or any(x < 0 or x > 6 for x in out):
        raise SystemExit("--stage phải nằm trong 0..6 (ví dụ 3, 1-6, hoặc 1,2,6)")
    if 0 in out and len(out) > 1:
        raise SystemExit("stage 0 (tests + smoke) phải chạy riêng")
    return sorted(set(out))


def resume_from(src, out):
    """Copy split_*.npz, nn_retain/knn, gate_*.json và runs/ của <src>/v2 (hoặc <src>) vào <out>/v2."""
    if not src:
        return
    base = os.path.join(src, "v2") if os.path.isdir(os.path.join(src, "v2")) else src
    n = 0
    for exp in ("A", "B"):
        s_dir = os.path.join(base, exp)
        if not os.path.isdir(s_dir):
            continue
        d_dir = os.path.join(out, "v2", exp)
        os.makedirs(d_dir, exist_ok=True)
        for name in sorted(os.listdir(s_dir)):
            s, d = os.path.join(s_dir, name), os.path.join(d_dir, name)
            if name == "runs" and os.path.isdir(s):
                os.makedirs(d, exist_ok=True)
                for rid in os.listdir(s):
                    if os.path.isdir(os.path.join(s, rid)) and not os.path.exists(os.path.join(d, rid, "DONE")):
                        shutil.copytree(os.path.join(s, rid), os.path.join(d, rid), dirs_exist_ok=True)
                        n += 1
            elif name.startswith(("split_", "nn_retain", "knn", "gate_")) and not os.path.exists(d):
                shutil.copy2(s, d)
    print(f"resume-from {src}: đã copy {n} run mới")


class Env:
    """Dữ liệu thô tải một lần cho cả chuỗi stage; split và GPUData theo từng thí nghiệm."""

    def __init__(self, root, smoke, force, quota, need_gpu=True):
        self.root, self.smoke, self.force, self.quota = root, smoke, force, quota
        self.device = get_device() if need_gpu else None
        self.raw = None
        self.noisy = None
        self.cur = None
        from run import Timer
        self.timer = Timer()

    def raw_data(self):
        if self.raw is None:
            from src.data_v2 import load_cifar100
            self.raw = load_cifar100()
        return self.raw

    def noisy_labels(self):
        if self.noisy is None:
            from src.data_v2 import fetch_cifar100n
            self.noisy = fetch_cifar100n(self.raw_data()[1])
        return self.noisy

    def exp(self, exp):
        if self.cur is not None and self.cur.exp == exp:
            return self.cur
        from src.data import GPUData, load_split, save_split
        from src.data_v2 import make_split_v2
        x_tr, y_tr, x_te, y_te = self.raw_data()
        d = os.path.join(self.root, exp)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"split_{exp}.npz")
        noisy = self.noisy_labels() if exp == "B" else None
        if os.path.exists(path):
            split = load_split(path)                       # không tạo lại split
            assert int(split.split_seed) == getattr(self, "split_seed", C.SPLIT_SEED), "split_seed của split.npz khác yêu cầu"
            assert (split.y_clean == y_tr).all(), "split không khớp nhãn CIFAR-100 hiện tại"
            assert (split.train_label == (noisy if exp == "B" else y_tr)).all(), "nhãn train của split không khớp"
        else:
            save_split(path, make_split_v2(exp, y_tr, noisy, seed=getattr(self, "split_seed", C.SPLIT_SEED)))
            split = load_split(path)
            print(f"đã tạo {path}")
        self.cur = None
        data = GPUData(x_tr, x_te, y_te, split, self.device, mean=C.V2_MEAN, std=C.V2_STD,
                       num_classes=C.V2_NUM_CLASSES, group_names=[str(g) for g in split.group_names])
        self.cur = SimpleNamespace(exp=exp, dir=d, split=split, data=data, nn_order=load_nn_order(d))
        return self.cur


# ============================================================================
# Một run
# ============================================================================
def eff_epochs(spec, env):
    ov = getattr(env, "epochs_override", None)           # chỉ run_v3 ở chế độ DEV đặt giá trị này
    return ov if ov else (C.SMOKE_EPOCHS if env.smoke else spec.epochs)


def planned_n(spec, split):
    if spec.kind == "main":
        return len(split.D_all_ids if spec.run_id == "O" else split.D_r_ids)
    return subset_size(spec.frac, len(split.D_r_ids))


def print_estimate(env, ctx):
    if env.smoke:
        return
    todo = []
    for exp in ("A", "B"):
        d = os.path.join(env.root, exp)
        for s in exp_specs():
            if not run_done(d, s.run_id):
                todo.append(s)
    n_main = len(ctx.split.D_r_ids)
    items = [(s.batch_size, len(ctx.split.D_all_ids) if s.run_id == "O" else n_main if s.kind == "main"
              else subset_size(s.frac, n_main), s.epochs) for s in todo]
    est, rough = env.timer.estimate(items)
    if est is None:
        return
    h = est / 3600
    print(f"[ước lượng] còn {len(todo)} run (A và B): ~{h:.2f} giờ GPU "
          f"({'thô: chưa đo batch size này, ' if rough else ''}theo n_train x epoch từ run vừa đo). "
          f"Quota đang đặt {env.quota:.1f} giờ, 1 phiên tối đa ~{C.SESSION_LIMIT_HOURS:.0f} giờ -> "
          f"{'VƯỢT quota' if h > env.quota else 'trong quota'}.", flush=True)


def execute_run(spec, env, ctx):
    import torch
    from src.train import train
    if run_done(ctx.dir, spec.run_id):
        print(f"- [{ctx.exp}] {spec.run_id}: đã có DONE, bỏ qua")
        return
    ids, labels = train_ids_for_v2(spec, ctx.split, ctx.nn_order)
    ep = eff_epochs(spec, env)
    banner(f"[{ctx.exp}] run {spec.run_id}: n_train={len(ids)}, epochs={ep}, bs={spec.batch_size}, "
           f"max_lr={spec.max_lr}, seed={(C.MAIN_RUNS[spec.run_id][1] if spec.kind == 'main' else spec.seed) + getattr(env, 'seed_offset', 0)}")
    d = run_dir(ctx.dir, spec.run_id)
    os.makedirs(d, exist_ok=True)
    seed = (C.MAIN_RUNS[spec.run_id][1] if spec.kind == "main" else spec.seed) + getattr(env, "seed_offset", 0)
    try:
        model, log, lF, lT = train(ctx.data, ids, labels, seed, spec.batch_size, ep, spec.max_lr,
                                   env.device, tag=f"{ctx.exp}:{spec.run_id}")
        assert lF.shape == (C.V2_N_F, C.V2_NUM_CLASSES) and lF.dtype == np.float32
        np.save(os.path.join(d, "logits_F.npy"), lF)
        np.save(os.path.join(d, "logits_test.npy"), lT)
        log.update(run_id=spec.run_id, exp=ctx.exp, kind=spec.kind, mode=spec.mode, frac=spec.frac,
                   nominal_epochs=spec.epochs, smoke=env.smoke,
                   label_source="noisy_label" if ctx.exp == "B" else "clean_label")
        with open(os.path.join(d, "log.json"), "w") as fh:
            json.dump(log, fh, indent=1)
        if spec.run_id in C.MAIN_RUNS:
            torch.save(model.state_dict(), os.path.join(d, "model.pt"))
        with open(os.path.join(d, "DONE"), "w") as fh:
            fh.write("ok\n")                              # không rỗng: Kaggle có thể bỏ qua file rỗng khi tạo Dataset
    except Exception:
        with open(os.path.join(d, "FAILED.txt"), "w") as fh:
            fh.write(traceback.format_exc())
        print(f"run {spec.run_id} LỖI, xem {d}/FAILED.txt. Dừng và báo, không tự đổi thiết kế.")
        raise
    del model
    if env.device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  xong [{ctx.exp}] {spec.run_id}: test_acc={log['test_acc']:.4f} acc_F={log['acc_F']:.4f} "
          f"{log['train_seconds']:.0f}s", flush=True)
    new_rate = spec.batch_size not in env.timer.rate
    env.timer.record(spec.batch_size, len(ids), ep, log["train_seconds"])
    if new_rate and not getattr(env, "no_estimate", False):
        print_estimate(env, ctx)


# ============================================================================
# Đặc trưng của O, cổng, báo cáo
# ============================================================================
def ensure_features(env, ctx):
    import torch
    from src.model import ResNet18
    from src.runs_v2 import compute_features
    if os.path.exists(os.path.join(ctx.dir, "nn_retain.npz")) and \
            os.path.exists(os.path.join(ctx.dir, f"knn{C.V2_KNN_K}.npz")):
        ctx.nn_order = load_nn_order(ctx.dir)
        return
    wpath = os.path.join(run_dir(ctx.dir, "O"), "model.pt")
    if not run_done(ctx.dir, "O") or not os.path.exists(wpath):
        print(f"[{ctx.exp}] chưa có O (trọng số). Chạy stage chính trước. Dừng.")
        sys.exit(2)
    banner(f"[{ctx.exp}] đặc trưng penultimate của O -> thứ tự nn và s_knn")
    model = ResNet18(num_classes=C.V2_NUM_CLASSES, width=C.MODEL_WIDTH).to(env.device)
    model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(wpath, map_location=env.device))
    fF = compute_features(model, ctx.data, ctx.split.F_ids)
    fD = compute_features(model, ctx.data, ctx.split.D_r_ids)
    save_features_v2(ctx.dir, fF, fD, ctx.split)
    ctx.nn_order = load_nn_order(ctx.dir)
    maxsim = np.load(os.path.join(ctx.dir, "nn_retain.npz"))["maxsim"]
    print(f"  đã lưu nn_retain.npz (cosine lớn nhất tới F: cao nhất {maxsim[0]:.3f}, "
          f"trung vị {np.median(maxsim):.3f}) và knn{C.V2_KNN_K}.npz")
    del model


def _log(d, rid):
    with open(os.path.join(run_dir(d, rid), "log.json")) as fh:
        return json.load(fh)


def gate_main(env, ctx):
    """Ghi test acc và acc theo nhóm (không chặn). Chặn duy nhất: trần nhiễu Spearman < 0.5."""
    from scipy.stats import spearmanr
    banner(f"[{ctx.exp}] kiểm tra sau model chính")
    for rid in ("O", "R", "R2"):
        lg = _log(ctx.dir, rid)
        print(f"  {rid}: test acc {lg['test_acc']:.4f}; acc trên F theo train_label {lg['acc_F']:.4f}; "
              f"theo nhóm {lg['acc_F_group']}")
    O, R, R2 = (load_logits_F(ctx.dir, r) for r in ("O", "R", "R2"))
    klRO, klR2O = kl_full(R, O), kl_full(R2, O)
    rho = float(spearmanr(klRO, klR2O)[0])
    ok = rho >= C.V2_CEIL_SPEARMAN_MIN
    print(f"  trần nhiễu: Spearman(KL(R||O), KL(R2||O)) = {rho:.4f} "
          f"({'đạt' if ok else 'THẤP hơn'} ngưỡng {C.V2_CEIL_SPEARMAN_MIN})")
    with open(os.path.join(ctx.dir, "gate_main.json"), "w") as fh:
        json.dump(dict(ceiling_spearman=rho, passed=ok), fh, indent=1)
    if not ok and not env.smoke:
        print("\nTrần nhiễu < 0.5: mốc quá nhiễu để kết luận. Dừng và báo, không tự đi tiếp. "
              "Chỉ chạy tiếp bằng --force sau khi đã đọc kết quả và quyết định.")
        if not env.force:
            sys.exit(3)


def require_gate(env, exp):
    if env.smoke or env.force:
        return
    p = os.path.join(env.root, exp, "gate_main.json")
    if not os.path.exists(p):
        print(f"Chưa có {p}: cần chạy xong model chính của thí nghiệm {exp} trước. Dừng.")
        sys.exit(3)
    if not json.load(open(p))["passed"]:
        print(f"Cổng trần nhiễu của thí nghiệm {exp} ghi là KHÔNG đạt. Dừng (--force sau khi đã quyết định).")
        sys.exit(3)


def report_rs(ctx, specs):
    print(f"\n[{ctx.exp}] test acc của R_s (ghi lại, không chặn):")
    r_acc = _log(ctx.dir, "R")["test_acc"] if run_done(ctx.dir, "R") else None
    for s in specs:
        if s.kind == "rs" and run_done(ctx.dir, s.run_id):
            a = _log(ctx.dir, s.run_id)["test_acc"]
            print(f"  {s.run_id}: {a:.4f}" + (f" ({a / r_acc:.2f} x test acc R)" if r_acc else ""))


# ============================================================================
# Stage
# ============================================================================
def run_stage(stage, env, only=None):
    if stage == 6:
        from src.evaluate_v2 import run_evaluation_v2, write_combined
        results = {}
        for exp in ("A", "B"):
            d = os.path.join(env.root, exp)
            if os.path.exists(os.path.join(d, f"split_{exp}.npz")):
                results[exp] = run_evaluation_v2(d, exp, smoke=env.smoke)
            else:
                print(f"[{exp}] chưa có split_{exp}.npz, bỏ qua")
        write_combined(env.root, results, env.smoke)
        print(f"đã ghi {os.path.join(env.root, 'summary_v2.md')}")
        return
    exp, specs = specs_for_stage(stage)
    if only:
        specs = [s for s in specs if s.run_id in only]
    if stage in (2, 3, 5):
        require_gate(env, exp)
    ctx = env.exp(exp)
    if stage in (2, 3, 5):
        ensure_features(env, ctx)
    banner(f"stage {stage}: thí nghiệm {exp}, {len(specs)} run" + (" [SMOKE: 1 epoch]" if env.smoke else ""))
    t0 = time.time()
    for s in specs:
        execute_run(s, env, ctx)
    print(f"stage {stage} xong sau {(time.time() - t0) / 60:.1f} phút")
    if stage in (1, 4):
        gate_main(env, ctx)
        ensure_features(env, ctx)
    else:
        report_rs(ctx, specs)


def stage0(out, force, quota):
    import tests_v2
    banner("stage 0a: tests")
    dev = None
    if C.DEV:
        import torch
        dev = torch.device("cpu")
    else:
        dev = get_device()
    tests_v2.run_all(device=dev)
    banner("stage 0b: tải và kiểm tra CIFAR-100N (clean_label = nhãn CIFAR-100 train)")
    probe = Env(os.path.join(out, "v2_probe"), False, force, quota, need_gpu=False)
    probe.noisy_labels()
    banner("stage 0c: smoke (SMOKE=True, 1 epoch), output riêng")
    root = os.path.join(out, "v2_smoke")
    env = Env(root, True, force, quota)
    env.raw, env.noisy = probe.raw, probe.noisy
    for st in (1, 2, 3, 4, 5, 6):
        run_stage(st, env)
    tests_v2.check_outputs(root)
    banner("stage 0 xong: tất cả pass. KẾT QUẢ SMOKE KHÔNG DÙNG LÀM KẾT QUẢ.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, help="0..6, hoặc dải như 1-6, hoặc danh sách như 1,2,6")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--force", action="store_true", help="bỏ qua cổng trần nhiễu (sau khi đã đọc kết quả)")
    ap.add_argument("--smoke", action="store_true", help="chạy stage 1-6 ở chế độ 1 epoch, output <out>/v2_smoke")
    ap.add_argument("--only", nargs="*", help="chỉ chạy các run_id này trong stage")
    ap.add_argument("--gpu-quota-hours", type=float, default=C.DEFAULT_GPU_QUOTA_HOURS)
    a = ap.parse_args()
    out = a.out
    if C.DEV:
        print("!!! MU_DEV=1: ảnh và nhãn nhiễu GIẢ, mạng hẹp, chỉ kiểm tra pipeline !!!")
        if os.path.basename(out.rstrip("/")) != "dev":
            out = os.path.join(out, "dev")
    stages = parse_stages(a.stage)
    print(f"SMOKE = {bool(a.smoke) or stages == [0]} (smoke chỉ dùng để kiểm tra pipeline, "
          f"không dùng làm kết quả; epochs thật = {C.MAIN['epochs']})", flush=True)
    resume_from(a.resume_from, out)
    if stages == [0]:
        stage0(out, a.force, a.gpu_quota_hours)
        return
    root = os.path.join(out, "v2_smoke" if a.smoke else "v2")
    env = Env(root, a.smoke, a.force, a.gpu_quota_hours, need_gpu=any(x != 6 for x in stages))
    for st in stages:
        run_stage(st, env, a.only)


if __name__ == "__main__":
    main()
