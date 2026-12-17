"""v3.1: unlearn chỉ trên top q% mẫu của forget set được chấm "cần quên" (docs/SETUP_v3.md). Chạy theo STAGE, mỗi stage một notebook:

    python run.py --exp v3 --stage prep   --datasets A,B --out /kaggle/working/v3_prep
    python run.py --exp v3 --stage method --method neggrad --prep-dir /kaggle/input/v3-prep --out /kaggle/working/v3_neggrad
    python run.py --exp v3 --stage report --inputs /kaggle/input/v3-prep,/kaggle/input/v3-neggrad,... --out /kaggle/working/v3_report
    python run.py --exp v3 --stage all    ...   (prep, cả ba method, report trong một lệnh; dùng cho DEV và máy có nhiều giờ)

- prep (nb0): split, train O, R, R2, R_s (seed 0, 1, 2), scores, chọn top q% (không dùng R), reference, `prep_manifest.json` (hash).
- method (nb1 đến nb3): kiểm tra hash khớp prep, đo `bench_<method>.json` (t_retrain_ref, t_rs_ref trên GPU của phiên), Optuna (không dùng R) hoặc nạp
  `--hparams-file`, rồi chạy mọi run của phương pháp: ALL (3 seed) và với mỗi q: s_rs, s_hybrid, conf_O, RAND (3 seed mỗi cái). Mọi chiến lược chạy đúng cùng
  số bước T_max = 1.5 T* (không dừng theo TA hay retain); đánh giá ở TA drop (nội suy) và ở các mốc {0.25, 0.5, 0.75, 1.0, 1.5} x T*.
- report (nb4): gộp các input (liên kết), đánh giá, summary.md.
Mỗi bước có DONE, dừng sạch khi còn dưới 30 phút ngân sách (`--time-budget-hours`, ghi RESUME.md). `--resume-dir` (hoặc `--reuse`) nạp lại phiên trước.
Lỗi toàn vẹn dữ liệu -> STOPPED_fs<f>_<dataset>.txt rồi chạy tiếp. Phương pháp có run NaN -> INVALID trong summary.md.
Optuna không tuning được -> TUNING_FAILED_<method>.md và dừng.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as C                                                                   # noqa: E402
from src.schedule_v3 import ckpt_schedule, milestone_steps                                      # noqa: E402
from src.select_v3 import (check_scores_columns, load_selection, make_selection, parse_extras, qpct,  # noqa: E402
                           save_selection, seed_of, strategy_ids)

HP_SOURCE = ("Do Optuna chọn (mục 3c): chỉ trên A, forget set 0, chiến lược ALL, seed 0; mục tiêu = min Avg Gap tới R (|ΔUA| trên F_cal, "
             "|ΔRA| trên tune_retain_idx, |ΔTA| trên tune_test_idx, |ΔMIA|) với ràng buộc TA giảm <= 5 điểm so với O; top-5 trial chạy lại 3 seed. "
             "T* = trung vị best_step của bộ được chọn trên 3 seed chạy lại.")


class OutOfTime(Exception):
    pass


class TuningFailed(Exception):
    pass


def banner(msg):
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


class Budget:
    """--time-budget-hours: không bắt đầu bước mới nếu còn dưới 30 phút hoặc nếu ước tính (thời gian bước cùng loại gần nhất
    x 1.15) vượt phần còn lại."""

    def __init__(self, hours):
        self.t0 = time.time()
        self.limit = None if hours is None else hours * 3600
        self.last = {}

    def remaining(self):
        return float("inf") if self.limit is None else self.limit - (time.time() - self.t0)

    def before(self, kind):
        if self.limit is None:
            return
        rem = self.remaining()
        if rem < C.V3_BUDGET_MIN_REMAINING_MIN * 60 or self.last.get(kind, 0.0) * C.V3_TIME_MARGIN > rem:
            raise OutOfTime(kind)

    def after(self, kind, secs):
        self.last[kind] = secs


class Ctx:
    """Ngữ cảnh của một (forget set, dataset)."""


def mark(d, name):
    with open(os.path.join(d, f"DONE_{name}"), "w") as fh:
        fh.write("ok\n")                                  # không rỗng: Kaggle có thể bỏ qua file rỗng khi tạo Dataset


def marked(d, name):
    return os.path.exists(os.path.join(d, f"DONE_{name}"))


def dir_done(d, files):
    """Thư mục run đã xong: có DONE, hoặc có đủ các tệp kết quả (khi DONE bị mất lúc chuyển qua Dataset)."""
    return os.path.exists(os.path.join(d, "DONE")) or all(os.path.exists(os.path.join(d, f)) for f in files)


def gpu_name(device):
    import torch
    return torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"


# ============================================================================
# Môi trường theo forget set và dữ liệu cố định
# ============================================================================
def get_fsenv(env, fs):
    """run_v2.Env riêng cho từng forget set: split_seed = fs, seed train = seed gốc + 100 x fs."""
    if fs in env.fsenvs:
        return env.fsenvs[fs]
    from run_v2 import Env
    for old in list(env.fsenvs):                          # giải phóng GPU của forget set trước
        env.fsenvs[old].cur = None
    v2 = Env(os.path.join(env.out, f"fs{fs}"), False, False, env.quota)
    v2.no_estimate = True
    v2.split_seed = fs
    v2.seed_offset = C.V3_SEED_OFFSET * fs
    if env.dev_epochs:
        v2.epochs_override = env.dev_epochs
    if env.fsenvs:                                        # dùng chung dữ liệu thô đã tải
        first = next(iter(env.fsenvs.values()))
        v2.raw, v2.noisy = first.raw, first.noisy
    env.fsenvs[fs] = v2
    return v2


def fixed_indices(d, split, n_test, seed=C.SPLIT_SEED):
    """retain_eval (10,000 từ D \\ F), tune_retain_idx (5,000 từ D \\ F, không giao retain_eval),
    mia_retain_idx (500 từ D \\ F, không giao retain_eval và tune_retain),
    tune_test_idx (2,000 từ test CIFAR-100, bị loại khỏi TA báo cáo),
    mia_test_idx (500 từ test, không giao với test dùng cho TA),
    ta_idx (phần test còn lại). `seed` = split_seed của forget set."""
    p_re = os.path.join(d, "retain_eval.npy")
    p_tr = os.path.join(d, "tune_retain_idx.npy")
    p_mr = os.path.join(d, "mia_retain_idx.npy")
    p_tt = os.path.join(d, "tune_test_idx.npy")
    p_mt = os.path.join(d, "mia_test_idx.npy")
    p_ta = os.path.join(d, "ta_idx.npy")
    if not (os.path.exists(p_re) and os.path.exists(p_tr) and os.path.exists(p_mr) and
            os.path.exists(p_tt) and os.path.exists(p_mt) and os.path.exists(p_ta)):
        rng_re = np.random.default_rng(np.random.SeedSequence([seed, 77]))
        re = np.sort(rng_re.choice(split.D_r_ids, size=C.V3_RETAIN_EVAL_N, replace=False))
        np.save(p_re, re)

        rest_r = np.setdiff1d(split.D_r_ids, re)
        rng_tr = np.random.default_rng(np.random.SeedSequence([seed, 101]))
        tr = np.sort(rng_tr.choice(rest_r, size=C.V3_TUNE_RETAIN_N, replace=False))
        np.save(p_tr, tr)

        rest_r2 = np.setdiff1d(rest_r, tr)
        rng_mr = np.random.default_rng(np.random.SeedSequence([seed, 92]))
        mr = np.sort(rng_mr.choice(rest_r2, size=C.V3_MIA_N, replace=False))
        np.save(p_mr, mr)

        rng_tt = np.random.default_rng(np.random.SeedSequence([seed, 81]))
        tt = np.sort(rng_tt.choice(n_test, size=C.V3_TUNE_TEST_N, replace=False))
        np.save(p_tt, tt)

        rest_t = np.setdiff1d(np.arange(n_test), tt)
        rng_mt = np.random.default_rng(np.random.SeedSequence([seed, 91]))
        mt = np.sort(rng_mt.choice(rest_t, size=C.V3_MIA_N, replace=False))
        np.save(p_mt, mt)

        ta = np.setdiff1d(rest_t, mt)
        np.save(p_ta, ta)

    return {k: np.load(os.path.join(d, f"{k}.npy")) for k in
            ("retain_eval", "tune_retain_idx", "mia_retain_idx", "tune_test_idx", "mia_test_idx", "ta_idx")}


def make_ctx(env, fs, exp):
    import torch
    v2 = get_fsenv(env, fs)
    c2 = v2.exp(exp)
    split, dev = c2.split, v2.device
    d = os.path.join(env.out, f"fs{fs}", exp)
    os.makedirs(d, exist_ok=True)
    prep_dir = os.path.join(getattr(env, "prep_out", env.out), f"fs{fs}", exp)           # nơi đọc O, R, scores, selection (prep)
    ix = fixed_indices(d, split, int(c2.data.Xte.shape[0]), fs)
    assert np.intersect1d(ix["mia_test_idx"], ix["ta_idx"]).size == 0
    assert np.intersect1d(ix["tune_test_idx"], ix["ta_idx"]).size == 0
    assert np.intersect1d(ix["mia_retain_idx"], ix["retain_eval"]).size == 0
    assert np.intersect1d(ix["tune_retain_idx"], ix["retain_eval"]).size == 0
    np.save(os.path.join(d, "mia_test_labels.npy"), c2.data.yte[torch.as_tensor(ix["mia_test_idx"], device=dev)].cpu().numpy())
    T = lambda a: torch.as_tensor(a, device=dev)                                              # noqa: E731
    ctx = Ctx()
    ctx.fs, ctx.exp, ctx.dir, ctx.data, ctx.split, ctx.device, ctx.smoke = fs, exp, d, c2.data, split, dev, False
    ctx.v2ctx, ctx.v2env, ctx.prep_dir = c2, v2, prep_dir
    ctx.O_path = os.path.join(prep_dir, "runs", "O", "model.pt")
    ctx.retain_ids_t = T(split.D_r_ids)
    ctx.retain_eval_ids_t, ctx.ta_idx_t = T(ix["retain_eval"]), T(ix["ta_idx"])
    ctx.mia_test_idx_t, ctx.mia_retain_idx_t = T(ix["mia_test_idx"]), T(ix["mia_retain_idx"])
    ctx.tune_test_idx_t = T(ix["tune_test_idx"])                 # TA drop của mục 5 đo trên tập này, không phải test báo cáo
    return ctx


# ============================================================================
# Reuse (chỉ khi commit, split và seed khớp hoàn toàn)
# ============================================================================
def reuse_base(reuse, fs):
    """Thư mục gốc của forget set `fs` trong output cũ (bố cục fs<f>/, hoặc bố cục cũ A/ B/ cho forget set 0)."""
    if not reuse:
        return None
    for cand in (os.path.join(reuse, f"fs{fs}"), os.path.join(reuse, "v3", f"fs{fs}")):
        if os.path.isdir(cand):
            return cand
    if fs == 0 and os.path.isdir(os.path.join(reuse, "A")):
        return reuse
    return None


def _commit_ok(c, commit):
    return c == commit and not c.endswith("+dirty") and c != "unknown"


def try_reuse_train(rbase, d, exp, spec, split, n_expected, commit, seed_offset):
    if rbase is None:
        return False
    src = os.path.join(rbase, exp)
    rd = os.path.join(src, "runs", spec.run_id)
    dst = os.path.join(d, "runs", spec.run_id)
    if os.path.exists(os.path.join(dst, "DONE")) or not dir_done(rd, ("log.json", "model.pt")):
        return False
    try:
        lg = json.load(open(os.path.join(rd, "log.json")))
        z = np.load(os.path.join(src, f"split_{exp}.npz"))
        seed = (C.MAIN_RUNS[spec.run_id][1] if spec.kind == "main" else spec.seed) + seed_offset
        ok = (_commit_ok(lg["commit"], commit) and lg["hparams"]["epochs"] == spec.epochs and not lg.get("smoke")
              and not lg.get("dev") and lg["seed"] == seed and lg["n_train"] == n_expected
              and np.array_equal(z["F_ids"], split.F_ids) and np.array_equal(z["train_label"], split.train_label)
              and int(z["split_seed"]) == int(split.split_seed))
    except Exception:
        ok = False
    if ok:
        shutil.copytree(rd, dst, dirs_exist_ok=True)
        print(f"  [reuse] {exp}/{spec.run_id}")
    return ok


def try_reuse_unlearn(rbase, d, exp, method, sid, mask, hp, commit, t_star=None, milestones=None):
    if rbase is None:
        return False
    rd = os.path.join(rbase, exp, "unlearn", method, sid)
    dst = os.path.join(d, "unlearn", method, sid)
    if os.path.exists(os.path.join(dst, "DONE")) or not dir_done(rd, ("log.json", "ckpts.npz")):
        return False
    try:
        lg = json.load(open(os.path.join(rd, "log.json")))
        ok = (_commit_ok(lg["commit"], commit) and lg["hp"] == hp and not lg.get("dev")
              and lg.get("t_star") == t_star and lg.get("milestones") == milestones
              and np.array_equal(np.load(os.path.join(rd, "forget_mask.npy")), mask))
    except Exception:
        ok = False
    if ok:
        shutil.copytree(rd, dst, dirs_exist_ok=True)
        print(f"  [reuse] {exp}/{method}/{sid}")
    return ok


def copy_optuna_state(reuse, out):
    """Chạy tiếp Optuna qua phiên Kaggle: copy hparams_<method>.json, bench và storage sqlite (không kiểm commit; xem README)."""
    if not reuse:
        return
    n = 0
    for f in sorted(os.listdir(reuse)):
        if f.startswith(("hparams_", "optuna_", "tune_", "bench_")) and os.path.isfile(os.path.join(reuse, f)):
            d = os.path.join(out, f)
            if not os.path.exists(d):
                shutil.copy2(os.path.join(reuse, f), d)
                n += 1
    if n:
        print(f"  [reuse] đã copy {n} file trạng thái Optuna")


# ============================================================================
# Huấn luyện, điểm, chọn, tham chiếu
# ============================================================================
def train_specs(only_O=False):
    from src.runs_v2 import exp_specs, rs_run_id
    want = {"O"} if only_O else {"O", "R", "R2"} | {rs_run_id("rand", 0.2, s) for s in C.V3_SEEDS}
    return [s for s in exp_specs() if s.run_id in want]


def train_stage(env, ctx, reuse, commit, only_O=False):
    import run_v2
    from src.runs_v2 import subset_size
    rbase = reuse_base(reuse, ctx.fs)
    for spec in train_specs(only_O):
        n = (len(ctx.split.D_all_ids) if spec.run_id == "O" else len(ctx.split.D_r_ids)) if spec.kind == "main" \
            else subset_size(spec.frac, len(ctx.split.D_r_ids))
        if try_reuse_train(rbase, ctx.dir, ctx.exp, spec, ctx.split, n, commit, ctx.v2env.seed_offset):
            continue
        if os.path.exists(os.path.join(ctx.dir, "runs", spec.run_id, "DONE")):
            print(f"- [fs{ctx.fs}/{ctx.exp}] {spec.run_id}: đã có DONE, bỏ qua")
            continue
        env.budget.before("train_" + spec.kind)
        t0 = time.time()
        run_v2.execute_run(spec, ctx.v2env, ctx.v2ctx)
        dt = time.time() - t0
        env.budget.after("train_" + spec.kind, dt)
        print(f"  [thời gian thật] fs{ctx.fs}/{ctx.exp}/{spec.run_id}: {dt / 60:.1f} phút", flush=True)


def measure_infer(model, ctx, reps=5):
    """Thời gian suy luận fp32 của ResNet-18 trên 500 mẫu F (cùng kiến trúc cho O và R_s)."""
    import torch
    from src.data import predict
    sync = torch.cuda.synchronize if ctx.device.type == "cuda" else (lambda: None)
    x = ctx.data.X[ctx.data.F_ids]
    predict(model, ctx.data, x)
    ts = []
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        predict(model, ctx.data, x)
        sync()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def quality_flags(ctx, logs):
    from scipy.stats import spearmanr
    from src.scores import kl_full, load_logits_F
    fl = []
    tag, thr = f"fs{ctx.fs}/{ctx.exp}", C.V3_FLAG_MIN_TEST_ACC[ctx.exp]
    for r in ("O", "R", "R2"):
        if logs[r]["test_acc"] < thr:
            fl.append(f"[{tag}] test acc của {r} = {logs[r]['test_acc']:.4f} thấp hơn ngưỡng cờ {thr} (ngưỡng của code)")
    if abs(logs["R"]["test_acc"] - logs["R2"]["test_acc"]) * 100 > C.V3_FLAG_ACC_DIFF:
        fl.append(f"[{tag}] test acc của R và R2 lệch {abs(logs['R']['test_acc'] - logs['R2']['test_acc']) * 100:.2f} điểm "
                  f"(> {C.V3_FLAG_ACC_DIFF})")
    O, R, R2 = (load_logits_F(ctx.dir, r) for r in ("O", "R", "R2"))
    rho = float(spearmanr(kl_full(R, O), kl_full(R2, O))[0])
    if rho < C.V2_CEIL_SPEARMAN_MIN:
        fl.append(f"[{tag}] trần nhiễu Spearman(KL(R||O), KL(R2||O)) = {rho:.3f} < {C.V2_CEIL_SPEARMAN_MIN}: nhãn đáp án nhiễu")
    return fl


def scores_stage(env, ctx):
    """scores.csv, selection, reference.npz, timing_ref.json, flags.json."""
    from src.scores_v2 import build_scores_v2, save_scores_v2
    from src.train import get_commit
    from src.unlearn import eval_model, load_model
    d = ctx.dir
    df, meta = build_scores_v2(d, ctx.split)
    save_scores_v2(d, df, meta)
    check_scores_columns(df)
    masks, info = make_selection(df, env.extras)
    save_selection(d, masks, info)
    banner(f"[fs{ctx.fs}/{ctx.exp}] chọn tập unlearn: top q% cố định (không dùng R), chất lượng chọn báo trên F_test")
    print(f"  nhãn đáp án chỉ để phân tích (s_main >= {C.V3_NEED_TAU}): {info['label']}")
    for q in C.V3_Q_LIST:
        for base in ("s_rs", "s_hybrid", "conf_O", "RAND"):
            i = info[f"{base}_q{qpct(q)}_k0"]
            print(f"  {base}_q{qpct(q)} (seed 0): n={i['n_selected']} (F_test {i['n_selected_test']}), precision {i['precision_test']:.3f}, "
                  f"recall {i['recall_test']:.3f}" + (f", AUROC {i['auroc_test']:.3f}, AUPRC {i['auprc_test']:.3f}" if 'auroc_test' in i else ""))
    ev, logs = [], {}
    for rid in ("O", "R", "R2"):
        m = load_model(os.path.join(d, "runs", rid, "model.pt"), ctx.device)
        e = eval_model(m, ctx)
        old = np.load(os.path.join(d, "runs", rid, "logits_F.npy"))
        diff = float(np.abs(old - e["logits_F"]).max())
        print(f"  tham chiếu {rid}: TA {e['test_acc']:.4f}, RA {e['retain_acc']:.4f}; |logits_F - logits_F lúc train|max = {diff:.2e}")
        if diff > 5e-2:
            raise AssertionError(f"logits tái tạo của {rid} lệch lúc train ({diff:.3g}): trọng số, dữ liệu hoặc chuẩn hoá không khớp")
        ev.append(e)
        logs[rid] = json.load(open(os.path.join(d, "runs", rid, "log.json")))
        if rid == "O":
            t_o = measure_infer(m, ctx)
            t_rs = measure_infer(m, ctx)                    # R_s cùng kiến trúc ResNet-18
        del m
    np.savez(os.path.join(d, "reference.npz"), logits_F=np.stack([e["logits_F"] for e in ev]),
             logits_mia_test=np.stack([e["logits_mia_test"] for e in ev]),
             logits_mia_retain=np.stack([e["logits_mia_retain"] for e in ev]),
             test_acc=np.array([e["test_acc"] for e in ev]), retain_acc=np.array([e["retain_acc"] for e in ev]))
    runs, train_rs = {}, {}
    for spec in train_specs():
        lg = json.load(open(os.path.join(d, "runs", spec.run_id, "log.json")))
        seed = (C.MAIN_RUNS[spec.run_id][1] if spec.kind == "main" else spec.seed)
        runs[spec.run_id] = dict(seed=seed, epochs=lg["hparams"]["epochs"], seconds=lg["train_seconds"],
                                 gpu=lg.get("gpu", ""), commit=lg["commit"])
        if spec.kind == "rs":
            train_rs[spec.seed] = lg["train_seconds"]
    json.dump(dict(train_R=logs["R"]["train_seconds"], train_runs=runs, train_rs=train_rs, infer_O=t_o, infer_Rs=t_rs,
                   gpu=gpu_name(ctx.device), commit=get_commit()), open(os.path.join(d, "timing_ref.json"), "w"), indent=1)
    flags = quality_flags(ctx, logs)
    json.dump(flags, open(os.path.join(d, "flags.json"), "w"), indent=1, ensure_ascii=False)
    for f in flags:
        print("  CỜ:", f)


# ============================================================================
# Unlearn
# ============================================================================
def run_plan(env, ctx, method, sid, hp):
    """Kế hoạch bước của một run (mục 5): (hp dùng cho run, T*, {mốc: bước}, tổng số bước T_max, lịch checkpoint, step_scale).
    Mọi chiến lược chạy đúng T_max = 1.5 T* của phương pháp; riêng biến thể cùng số epoch của ALL (ALL_ep) nhân số bước với
    |F| / |U(s_hybrid)| (cả độ dài pha tối đa hóa của SCRUB)."""
    t_star = env.t_star[method]
    info = (getattr(ctx, "sel_info", None) or json.load(open(os.path.join(ctx.prep_dir, "selection.json")))).get(sid, {})
    scale = float(info.get("step_scale", 1.0))
    ms = milestone_steps(t_star, scale)
    total = max(ms.values())
    if env.dev_steps:
        total = min(total, env.dev_steps)
    sched = ckpt_schedule(total, must_include=ms.values())
    hp_run = dict(hp)
    if scale != 1.0 and method == "scrub":
        hp_run["max_iters"] = int(np.ceil(hp["max_iters"] * scale))
    if method == "scrub" and 2 * hp_run["max_iters"] < total:       # spec 3d: nâng max_iters để chạm được 1.5 T*
        hp_run["max_iters"] = int(np.ceil(total / 2))
    return hp_run, t_star, ms, total, sched, scale


def execute_unlearn(env, ctx, method, sid, hp, masks, rbase, commit):
    from src.train import get_commit
    from src.unlearn import run_unlearn
    mask = masks[sid]
    d = os.path.join(ctx.dir, "unlearn", method, sid)
    if os.path.exists(os.path.join(d, "DONE")):
        return
    hp_run, t_star, ms, total, sched, scale = run_plan(env, ctx, method, sid, hp)
    if try_reuse_unlearn(rbase, ctx.dir, ctx.exp, method, sid, mask, hp_run, commit, t_star, ms):
        return
    env.budget.before("unlearn_" + method)
    os.makedirs(d, exist_ok=True)
    banner(f"[fs{ctx.fs}/{ctx.exp}/{method}] {sid}: |U|={int(mask.sum())} (F_test: {int((mask & (ctx.split.split == 1)).sum())}), "
           f"T*={t_star}, T_max={total}")
    t0 = time.time()
    try:
        res = run_unlearn(method, hp_run, ctx, mask, seed_of(sid), total_steps=total, ckpt_steps=sched)
        np.savez(os.path.join(d, "ckpts.npz"), **{k: res[k] for k in (
            "steps", "test_acc", "tune_test_acc", "retain_acc", "logits_F", "logits_mia_test", "logits_mia_retain", "loss",
            "train_seconds_cum")})
        np.save(os.path.join(d, "forget_mask.npy"), mask)
        json.dump(dict(method=method, strategy=sid, exp=ctx.exp, fs=ctx.fs, n_forget=int(mask.sum()), hp=hp_run, seconds=res["seconds"],
                       t_star=t_star, milestones=ms, total_steps=total, step_scale=scale, unlearn_seed=seed_of(sid),
                       stop_reason=res["stop_reason"], n_ckpt=len(res["steps"]) - 1, commit=get_commit(), dev=C.DEV,
                       gpu=gpu_name(ctx.device), extra=res["extra"]), open(os.path.join(d, "log.json"), "w"), indent=1)
        with open(os.path.join(d, "DONE"), "w") as fh:
            fh.write("ok\n")
    except Exception:
        open(os.path.join(d, "FAILED.txt"), "w").write(traceback.format_exc())
        print(f"run {sid} LỖI, xem {d}/FAILED.txt")
        raise
    env.budget.after("unlearn_" + method, time.time() - t0)
    n_ck = len(res["steps"]) - 1
    if res["stop_reason"] == "nan" or n_ck == 0:                  # không in "xong", không tính vào ước lượng thời gian
        env.invalid_runs.append((ctx.fs, ctx.exp, method, sid))
        print(f"  INVALID {sid}: NaN sau {n_ck} checkpoint hữu hạn (stop_reason = {res['stop_reason']})", flush=True)
        return
    drop = (res["test_acc"][0] - res["test_acc"][-1]) * 100
    print(f"  xong {sid}: {n_ck} checkpoint, dừng vì {res['stop_reason']}, TA giảm {drop:.2f} điểm, "
          f"{res['seconds']:.0f}s (train, loại eval)", flush=True)
    if method not in env.method_secs and not C.DEV:
        env.method_secs[method] = time.time() - t0            # thời gian thật của run đầu tiên, GỒM đánh giá và lưu file (mục 7)
        print_estimate(env, method)


def print_estimate(env, method):
    from src.evaluate_v3 import run_done
    left = lambda m: sum(1 for f in env.forget_sets for e in env.datasets for s in sum(strategy_ids(m, e, env.extras), [])   # noqa: E731
                         if not run_done(os.path.join(env.out, f"fs{f}"), e, m, s))
    known = sum(env.method_secs[m] * left(m) for m in env.method_secs)
    unknown = [m for m in env.methods if m not in env.method_secs]
    if unknown:
        known += sum(float(np.mean(list(env.method_secs.values()))) * left(m) for m in unknown)
    h = known / 3600
    print(f"[ước lượng] run unlearn hợp lệ đầu tiên của {method}: {env.method_secs[method]:.0f}s. Còn "
          f"{sum(left(m) for m in env.methods)} run unlearn (mọi forget set trong --forget-sets): ~{h:.2f} giờ GPU "
          f"({'thô: chưa đo ' + ', '.join(unknown) + '; ' if unknown else ''}gồm thời gian đánh giá). "
          f"Quota đặt {env.quota:.1f} giờ -> {'VƯỢT quota' if h > env.quota else 'trong quota'}. In thời gian thật sau mỗi bước.", flush=True)


def load_masks(ctx, extras):
    """Mặt nạ chọn từ thư mục prep (chỉ đọc). Nếu thiếu chiến lược (selection cũ, hoặc thiếu biến thể phụ) thì tính lại từ scores.csv của prep;
    chỉ ghi lại khi thư mục prep cũng là thư mục ghi (stage prep hoặc all). Gán ctx.sel_info."""
    import pandas as pd
    masks = load_selection(ctx.prep_dir)
    info = json.load(open(os.path.join(ctx.prep_dir, "selection.json")))
    need = set(strategy_ids(None, None, extras)[0] + strategy_ids(None, None, extras)[1] + strategy_ids(None, None, extras)[2])
    if not need <= set(masks):
        masks, info = make_selection(pd.read_csv(os.path.join(ctx.prep_dir, "scores.csv")), extras)
        if os.path.abspath(ctx.prep_dir) == os.path.abspath(ctx.dir):
            save_selection(ctx.dir, masks, info)
        print(f"  [fs{ctx.fs}/{ctx.exp}] tính lại các tập chọn cho lịch chiến lược hiện tại ({len(masks)} tập)")
    ctx.sel_info = info
    return masks


def unlearn_phase(env, ctx, method, hp, rbase, commit, phase):
    """phase 12: ALL rồi các chiến lược chọn (mọi q) cho một phương pháp; phase 3: biến thể phụ (ALL cùng số epoch)."""
    masks = load_masks(ctx, env.extras)
    p1, p2, p3 = strategy_ids(method, ctx.exp, env.extras)
    name = f"unlearn_{method}" if phase == 12 else f"extra_{method}"
    if marked(ctx.dir, name):
        return
    for sid in (p1 + p2 if phase == 12 else p3):
        execute_unlearn(env, ctx, method, sid, hp, masks, rbase, commit)
    mark(ctx.dir, name)


def prepare_dataset(env, fs, exp, reuse, commit):
    """Split và kiểm tra toàn vẹn; train đủ O, R, R2, R_s. Trả ctx (stage prep hoặc all)."""
    from tests_v2 import check_split_v2
    os.makedirs(os.path.join(env.out, f"fs{fs}", exp), exist_ok=True)
    c2 = get_fsenv(env, fs).exp(exp)                              # tạo hoặc nạp split (split_seed = fs)
    check_split_v2(c2.split, exp)                                 # toàn vẹn: |F|, nhóm, F giao (D trừ F) = rỗng, ...
    ctx = make_ctx(env, fs, exp)
    mark(ctx.dir, "split")
    train_stage(env, ctx, reuse, commit)
    return ctx


def data_hash(ctx):
    """Hash của dữ liệu và split: F, D trừ F và nhãn huấn luyện (nhãn nhiễu của B nằm trong đó)."""
    h = hashlib.sha256()
    for a in (ctx.split.F_ids, ctx.split.D_r_ids):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes())
    h.update(np.ascontiguousarray(ctx.data.train_label.detach().cpu().numpy().astype(np.int64)).tobytes())
    return h.hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_manifest(ctx, commit):
    """prep_manifest.json (mục 1): commit, split_seed, hash dữ liệu và hash trọng số O; stage method kiểm lại trước khi dùng."""
    json.dump(dict(commit=commit, split_seed=ctx.fs, dataset=ctx.exp, data_hash=data_hash(ctx), O_hash=file_hash(ctx.O_path),
                   n_forget=int(len(ctx.split.F_ids)), q_list=list(C.V3_Q_LIST), dev=C.DEV),
              open(os.path.join(ctx.dir, "prep_manifest.json"), "w"), indent=1)


def check_commit(prep_commit, commit, strict=False):
    """So commit của prep với commit hiện tại -> (lỗi chặn, cảnh báo). Mặc định (không strict) lệch commit chỉ là CẢNH BÁO được ghi vào
    summary.md: mã train O, R, R2, R_s không đổi giữa các commit sau nb0 thì không cần chạy lại prep; dữ liệu, split và trọng số O vẫn
    được kiểm bằng hash. `--strict-commit` khôi phục luật cũ (lệch là dừng)."""
    if C.DEV or _commit_ok(prep_commit, commit):
        return [], []
    msg = f"commit prep {prep_commit} khác commit hiện tại {commit}"
    return ([msg], []) if strict else ([], [msg])


def verify_manifest(ctx, commit, strict=False):
    """Kiểm tra bộ prep khớp với phiên hiện tại: split_seed, hash dữ liệu, hash trọng số O (không khớp thì DỪNG VÀ BÁO, không train lại) và
    commit (mặc định chỉ cảnh báo, xem check_commit). Trả danh sách cảnh báo."""
    p = os.path.join(ctx.prep_dir, "prep_manifest.json")
    if not os.path.exists(p):
        raise SystemExit(f"[fs{ctx.fs}/{ctx.exp}] không có prep_manifest.json trong {ctx.prep_dir}: đây không phải output của stage prep.")
    m = json.load(open(p))
    bad = []
    if m["split_seed"] != ctx.fs:
        bad.append(f"split_seed {m['split_seed']} != {ctx.fs}")
    if m["data_hash"] != data_hash(ctx):
        bad.append("hash dữ liệu/split khác (nhãn hoặc F khác)")
    if m["O_hash"] != file_hash(ctx.O_path):
        bad.append("hash trọng số O khác")
    cbad, warn = check_commit(m["commit"], commit, strict)
    bad += cbad
    if bad:
        raise SystemExit(f"[fs{ctx.fs}/{ctx.exp}] prep không khớp phiên hiện tại: {'; '.join(bad)}. Dừng và báo (không tự chạy tiếp).")
    return [f"[fs{ctx.fs}/{ctx.exp}] {w}" for w in warn]


def bench_stage(env, ctx, method, commit):
    """Mục 7b: đo trên GPU của phiên này, chỉ ở đầu notebook phương pháp. t_retrain_ref = 50 x thời gian 1 epoch train trên D trừ F (recipe của R),
    t_rs_ref = 50 x thời gian 1 epoch train R_s (20% của D trừ F). Mọi tỉ số chi phí dùng hai số này (đo cùng GPU với T_unlearn)."""
    from src.runs_v2 import subset_size
    from src.train import train
    path = os.path.join(env.out, f"bench_{method}.json")
    if os.path.exists(path):
        return json.load(open(path))
    ids = ctx.split.D_r_ids
    labels = ctx.data.train_label[__import__("torch").as_tensor(np.asarray(ids), device=ctx.device)].cpu().numpy()
    rng = np.random.default_rng(np.random.SeedSequence([ctx.fs, 55]))
    sub = np.sort(rng.choice(len(ids), size=subset_size(0.2, len(ids)), replace=False))
    def one_epoch(ii, ll, bs, lr):                                                          # noqa: E306
        ts = []
        for _ in range(2):                                                                  # lần 1 là khởi động, lấy lần 2
            _, lg = train(ctx.data, ii, ll, 0, bs, 1, lr, ctx.device, verbose=False, tag="bench")[:2]
            ts.append(float(lg["train_seconds"]))
        return ts[-1]
    t_main = one_epoch(ids, labels, 512, 0.2)
    t_rs = one_epoch(np.asarray(ids)[sub], labels[sub], 128, 0.05)
    nominal = 50
    b = dict(t_retrain_ref=nominal * t_main, t_rs_ref=nominal * t_rs, t_epoch_main=t_main, t_epoch_rs=t_rs, epochs_nominal=nominal,
             n_main=int(len(ids)), n_rs=int(len(sub)), gpu_name=gpu_name(ctx.device), commit=commit, dev=C.DEV)
    json.dump(b, open(path, "w"), indent=1)
    print(f"[bench {method}] 1 epoch D\\F: {t_main:.1f}s -> t_retrain_ref = {b['t_retrain_ref'] / 60:.1f} phút; 1 epoch R_s: {t_rs:.1f}s -> "
          f"t_rs_ref = {b['t_rs_ref'] / 60:.1f} phút (GPU {b['gpu_name']})", flush=True)
    return b


def record_stop(env, out, fs, ds, e, why):
    msg = f"{why}: {e}\n\n{traceback.format_exc()}"
    open(os.path.join(out, f"STOPPED_fs{fs}_{ds}.txt" if why == "integrity" else f"FAILED_fs{fs}_{ds}.txt"), "w",
         encoding="utf-8").write(msg)
    print(f"\n{'DỪNG' if why == 'integrity' else 'LỖI'} fs{fs}/{ds} ({why}); chạy tiếp phần còn lại.", flush=True)


# ============================================================================
# Hparams (mục 3c, 3d): nạp file đã chốt hoặc chạy Optuna (không dùng R)
# ============================================================================
def hp_file(out, method):
    return os.path.join(out, f"hparams_{method}.json")


def install_frozen_file(path, out, method):
    """Nạp bộ hparams đã chốt cho `method` -> <out>/hparams_<method>.json (frozen). Chấp nhận: file theo phương pháp {hp: {...}, t_star | T_star: n}
    hoặc file nhiều phương pháp {hp: {method: {...}}, t_star | T_star: {method: n}}. Thiếu hoặc T* không hợp lệ thì dừng và báo, không đoán.
    Nếu <out>/hparams_<method>.json đã có thì giữ nguyên (chạy tiếp nhất quán)."""
    dst = hp_file(out, method)
    if os.path.exists(dst):
        print(f"{dst} đã có: giữ nguyên (không ghi đè bằng {os.path.basename(path)})")
        return dst
    j = json.load(open(path))
    hp = j.get("hp", j)
    ts = next((j[k] for k in ("T_star", "t_star") if k in j), None)
    if isinstance(hp, dict) and method in hp and isinstance(hp[method], dict):
        hp = hp[method]
    if isinstance(ts, dict):
        ts = ts.get(method)
    if not isinstance(hp, dict) or not hp or not ts or int(ts) <= 0:
        raise SystemExit(f"{path}: không đọc được hparams và T* của {method} (khóa có: {sorted(j)}; hp = {type(hp).__name__}, T* = {ts}).")
    os.makedirs(out, exist_ok=True)
    json.dump(dict(method=method, hp=hp, t_star=int(ts), milestones=list(C.V3_MILESTONES), tmax_factor=C.V3_TMAX_FACTOR, frozen=True,
                   source=f"{os.path.basename(path)} (nạp sẵn, không chạy Optuna)"), open(dst, "w"), indent=1, ensure_ascii=False)
    print(f"đã nạp {path} -> {dst}; T* = {int(ts)}")
    return dst


def load_hparams(out, method):
    j = json.load(open(hp_file(out, method)))
    hp, ts = j["hp"], j.get("t_star")
    if not ts or int(ts) <= 0:
        raise SystemExit(f"{hp_file(out, method)}: T* không hợp lệ ({ts})")
    return hp, int(ts)


def tuning_decision(r, accept):
    """Kết quả tuning -> ('ok' | 'accepted' | 'failed', ghi chú). 'accepted': tuning bị gắn cờ nhưng người dùng chủ động chấp nhận bằng
    --accept-tuning-flags và có bộ siêu tham số để dùng; kết quả này luôn mang cờ trong summary.md. Không đổi mục tiêu hay ngưỡng cờ."""
    if r.get("status") != "failed":
        return "ok", ""
    if accept and r.get("hp") and int(r.get("t_star") or 0) > 0:
        return "accepted", ("Optuna bị gắn cờ nhưng được chấp nhận theo --accept-tuning-flags (quyết định của người dùng, không phải của "
                            "spec mục 3c): " + "; ".join(r.get("failure_reasons", [])))
    return "failed", ""


def save_method_flags(env, method):
    json.dump(sorted(set(env.commit_flags)), open(os.path.join(env.out, f"flags_method_{method}.json"), "w"), ensure_ascii=False, indent=1)


def optuna_method(env, method, reuse, commit):
    """Optuna cho một phương pháp (A, forget set 0, ALL, seed 0), không dùng R. Ghi hparams_<method>.json. Raise OutOfTime nếu hết giờ,
    TuningFailed nếu không tuning được."""
    from src.tune_v3 import Tuner, append_verify_diag, derive_t_star, run_diagnostics, tune_method
    from src.train import get_commit
    if 0 not in env.forget_sets or "A" not in env.datasets:
        raise SystemExit(f"Chưa có {hp_file(env.out, method)} và không có --hparams-file: Optuna cần forget set 0 và dataset A "
                         "trong --forget-sets và --datasets.")
    banner(f"Optuna {method} (A, forget set 0, ALL, seed 0): J không dùng R (F_cal, tune_retain_idx, tune_test_idx)")
    ctx = make_ctx(env, 0, "A")
    for w in verify_manifest(ctx, commit, env.strict_commit):
        print(f"  CẢNH BÁO: {w}", flush=True)
    run_diagnostics(ctx, env.out)
    tuner = Tuner(ctx, env.out, dev_steps=env.dev_steps)
    print(f"  J của O = {tuner.j_O:.4f} (J1 {tuner.j1_O:.4f}, J2 {tuner.j2_O:.4f}); KL(R||O) trên F_cal = {tuner.kl0:.4f}; "
          f"UA_O={tuner.ua_O:.4f}, RA_O={tuner.ra_O:.4f}, TA_O={tuner.ta_O:.4f}, MIA_O={tuner.mia_O:.4f}")
    env.budget.before("optuna_" + method)
    t0 = time.time()
    r = tune_method(method, tuner, env.out, env.budget.remaining, dev_trials=env.dev_trials)
    env.budget.after("optuna_" + method, time.time() - t0)
    if r["status"] == "incomplete":
        raise OutOfTime("optuna_" + method)
    print(f"  Optuna {method}: {r['status']}, {r['n_trials']} trial, J bộ chọn (trung bình 3 seed) {r.get('value_mean', float('nan')):.4f} "
          f"so với O {tuner.j_O:.4f} (giảm {r.get('gain_ratio', 0.0) * 100:.1f}%)", flush=True)
    append_verify_diag(env.out, method, r)
    decision, note = tuning_decision(r, env.accept_flags)
    if decision == "failed":
        open(os.path.join(env.out, f"TUNING_FAILED_{method}.md"), "w", encoding="utf-8").write(
            f"# TUNING_FAILED ({method})\n\nOptuna không tuning được; dừng và báo, không tự chạy tiếp (mục 3c).\n\n- "
            + "\n- ".join(r["failure_reasons"]) + f"\n\nBảng trial: `optuna_trials_{method}.csv`.\n\n"
            "Nếu bạn chủ động chấp nhận bộ này dù bị gắn cờ, chạy lại với `--accept-tuning-flags` (kết quả sẽ mang cờ trong summary.md).\n")
        raise TuningFailed(method)
    if decision == "accepted":
        print("  CẢNH BÁO: " + note, flush=True)
        env.commit_flags.append(f"{method}: {note}")
        save_method_flags(env, method)
        open(os.path.join(env.out, f"TUNING_ACCEPTED_{method}.md"), "w", encoding="utf-8").write(f"# TUNING_ACCEPTED ({method})\n\n{note}\n")
    t_star = derive_t_star(r)
    if not t_star or t_star <= 0:
        raise SystemExit(f"T* không hợp lệ cho {method}: {t_star}")
    json.dump(dict(method=method, hp=r["hp"], t_star=int(t_star), milestones=list(C.V3_MILESTONES), tmax_factor=C.V3_TMAX_FACTOR,
                   frozen=True, source=HP_SOURCE, commit=get_commit(), gpu=gpu_name(ctx.device), tuned_on="A, forget set 0, ALL, seed 0",
                   n_trials=r["n_trials"], j_O=tuner.j_O, best_value=r["best_value"], value_mean=r["value_mean"], value_std=r["value_std"],
                   verify=r.get("verify"), accepted_with_flags=(note or None), ckpt_max=C.V3_MAX_CKPT), open(hp_file(env.out, method), "w"), indent=1, ensure_ascii=False)
    print(f"đã đóng băng {hp_file(env.out, method)}: T* = {t_star}")


# ============================================================================
# Preflight, RESUME
# ============================================================================
def preflight(env, methods):
    """Smoke 1 bước: mỗi phương pháp chạy 1 bước unlearn từ mô hình khởi tạo ngẫu nhiên; không giữ kết quả."""
    import tempfile
    import torch
    from src.model import ResNet18
    from src.unlearn import run_unlearn
    banner("preflight: 1 bước mỗi phương pháp (không giữ kết quả)")
    os.makedirs(os.path.join(env.out, "fs0", "A"), exist_ok=True)
    ctx = make_ctx(env, 0, "A")
    tmp = os.path.join(tempfile.mkdtemp(), "O.pt")
    torch.manual_seed(0)
    torch.save(ResNet18(num_classes=C.V2_NUM_CLASSES, width=C.MODEL_WIDTH).state_dict(), tmp)
    ctx.O_path = tmp
    mask = np.zeros(C.V2_N_F, bool)
    mask[:64] = True
    for m in methods:
        r = run_unlearn(m, C.V3_HPARAMS[m], ctx, mask, 0, total_steps=1)
        assert r["logits_F"].shape == (2, C.V2_N_F, C.V2_NUM_CLASSES) and np.isfinite(r["logits_F"]).all(), m
        print(f"  {m}: ok")


def write_resume(out, why, stage, datasets, forget_sets, methods, extras):
    from src.evaluate_v3 import run_done
    lines = ["# RESUME", "", f"Dừng sạch vì: {why}. Bước đang chạy đã hoàn tất; kết quả đã ghi trong thư mục này.", "",
             "Cách tiếp tục: lưu output này thành Kaggle Dataset (Save Version, rồi Add Input) và chạy lại cùng lệnh với "
             "`--resume-dir /kaggle/input/<tên>` (và cùng `--out`). Optuna chạy tiếp được nhờ storage sqlite (`optuna_*.db`). "
             "Chỉ run có cùng commit (sạch), split, seed, siêu tham số, T* và tập forget mới được dùng lại; run khác train lại.", "",
             "Việc còn lại:"]
    for fs in forget_sets:
        for ds in datasets:
            d = os.path.join(out, f"fs{fs}", ds)
            if stage in ("prep", "all"):
                for st in ("split", "scores"):
                    if not marked(d, st):
                        lines.append(f"- [fs{fs}/{ds}] chưa xong bước `{st}`")
            for m in methods:
                if stage == "prep":
                    break
                if not os.path.exists(hp_file(out, m)):
                    lines.append(f"- [{m}] chưa có hparams_{m}.json (Optuna chưa xong hoặc chưa nạp file)")
                miss = [sid for sid in sum(strategy_ids(m, ds, extras), []) if not run_done(os.path.join(out, f"fs{fs}"), ds, m, sid)]
                if miss:
                    lines.append(f"- [fs{fs}/{ds}/{m}] thiếu {len(miss)} run unlearn: {', '.join(miss[:6])}{'...' if len(miss) > 6 else ''}")
    open(os.path.join(out, "RESUME.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ============================================================================
# Các stage
# ============================================================================
def safe_dataset(env, out, fs, ds, fn, state):
    """Chạy fn cho một (forget set, dataset); lỗi toàn vẹn hoặc lỗi chạy thì ghi file và chạy tiếp phần còn lại."""
    if (fs, ds) in state["skip"]:
        return
    try:
        fn()
    except OutOfTime:
        raise
    except (SystemExit, AssertionError) as e:
        record_stop(env, out, fs, ds, e, "integrity")
        state["stopped"].append(f"fs{fs}/{ds}")
        state["skip"].add((fs, ds))
    except Exception as e:
        record_stop(env, out, fs, ds, e, "error")
        state["failures"].append(f"fs{fs}/{ds}")
        state["skip"].add((fs, ds))


def prep_stage(env, reuse, commit, state):
    """nb0: split, train O, R, R2, R_s, scores, chọn top q%, reference, manifest."""
    for fs in env.forget_sets:
        for ds in env.datasets:
            def one(fs=fs, ds=ds):
                banner(f"prep: forget set {fs}, dataset {ds}")
                ctx = prepare_dataset(env, fs, ds, reuse, commit)
                if not marked(ctx.dir, "scores"):
                    scores_stage(env, ctx)
                    mark(ctx.dir, "scores")
                write_manifest(ctx, commit)
                mark(ctx.dir, "prep")
            safe_dataset(env, env.out, fs, ds, one, state)


def method_stage(env, method, hp_src, reuse, commit, state):
    """nb1 đến nb3: kiểm tra prep, bench, hparams (nạp file hoặc Optuna), rồi mọi run của phương pháp."""
    env.methods = [method]
    for fs in env.forget_sets:
        for ds in env.datasets:
            def check(fs=fs, ds=ds):
                for w in verify_manifest(make_ctx(env, fs, ds), commit, env.strict_commit):
                    print(f"CẢNH BÁO: {w}", flush=True)
                    env.commit_flags.append(w)
            safe_dataset(env, env.out, fs, ds, check, state)
    json.dump(sorted(set(env.commit_flags)), open(os.path.join(env.out, f"flags_method_{method}.json"), "w"), ensure_ascii=False, indent=1)
    if len(state["skip"]) == len(env.forget_sets) * len(env.datasets):
        return
    first = next((fs, ds) for fs in env.forget_sets for ds in env.datasets if (fs, ds) not in state["skip"])
    bench_stage(env, make_ctx(env, first[0], first[1]), method, commit)
    if hp_src:
        install_frozen_file(hp_src, env.out, method)
    if not os.path.exists(hp_file(env.out, method)):
        optuna_method(env, method, reuse, commit)
    hp, env.t_star[method] = load_hparams(env.out, method)
    print(f"T* của {method} (chốt trong {os.path.basename(hp_file(env.out, method))} trước mọi chiến lược chọn): {env.t_star[method]}", flush=True)
    phases = (12, 3) if parse_extras(env.extras)[0] else (12,)
    for phase in phases:
        for fs in env.forget_sets:
            for ds in env.datasets:
                def one(fs=fs, ds=ds, phase=phase):
                    banner(f"{method}: forget set {fs}, dataset {ds}, " + ("pha chính" if phase == 12 else "biến thể phụ"))
                    ctx = make_ctx(env, fs, ds)
                    unlearn_phase(env, ctx, method, hp, reuse_base(reuse, fs), commit, phase)
                safe_dataset(env, env.out, fs, ds, one, state)


def find_fs_roots(base="/kaggle/input", max_depth=7):
    """{thư mục gốc: {fs0, fs1, ...}} cho mọi thư mục dưới `base` có chứa thư mục con fs<k>. Dùng được cho cả Kaggle Dataset
    (/kaggle/input/<dataset>/fs0/...) lẫn output của notebook gắn làm input (/kaggle/input/<notebook>/<thư mục out>/fs0/...)."""
    roots = {}
    if not os.path.isdir(base):
        return roots
    for dp, dn, _ in os.walk(base):
        if dp[len(base):].count(os.sep) >= max_depth:
            dn[:] = []
            continue
        for d in dn:
            if re.fullmatch(r"fs\d+", d):
                roots.setdefault(dp, set()).add(d)
    return roots


def _listing(base):
    try:
        return "; ".join(sorted(os.listdir(base))[:20]) or "(trống)"
    except OSError:
        return "(không có thư mục)"


def resolve_prep_dir(arg, forget_sets, datasets, base="/kaggle/input", work="/kaggle/working/_prep_merged"):
    """--prep-dir: đường dẫn tường minh (nếu có) hoặc `auto` / không tồn tại: tự tìm output của stage prep (có prep_manifest.json) dưới
    /kaggle/input. Nhiều thư mục (ví dụ mỗi forget set một notebook) thì gộp bằng liên kết vào `work`."""
    if arg and arg != "auto" and os.path.isdir(arg):
        return arg
    cands = [r for r, fss in find_fs_roots(base).items()
             if any(os.path.exists(os.path.join(r, f, d, "prep_manifest.json")) for f in fss for d in datasets)]
    if not cands:
        raise SystemExit(f"Không tìm thấy output của stage prep (prep_manifest.json) dưới {base}. Add Input: Notebook Output của nb0 (hoặc "
                         f"Dataset đã tạo từ nó). Hiện có trong {base}: {_listing(base)}. Hoặc truyền --prep-dir <đường dẫn>.")
    cands = sorted(cands)
    if len(cands) == 1:
        print(f"prep-dir tự tìm: {cands[0]}", flush=True)
        return cands[0]
    os.makedirs(work, exist_ok=True)
    for r in cands:
        for f in sorted(find_fs_roots(r, 1).get(r, [])):
            dst = os.path.join(work, f)
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(os.path.join(r, f)), dst)
    print(f"prep-dir tự tìm: gộp {len(cands)} thư mục vào {work}: {cands}", flush=True)
    return work


def resolve_inputs(arg, base="/kaggle/input"):
    """--inputs: danh sách phân cách bởi dấu phẩy, hoặc `auto`: mọi thư mục dưới /kaggle/input có chứa fs<k> (prep và các phương pháp)."""
    if arg and arg != "auto":
        return [x.strip() for x in arg.split(",") if x.strip()]
    roots = sorted(find_fs_roots(base))
    if not roots:
        raise SystemExit(f"--inputs auto: không thấy thư mục fs<k> nào dưới {base}. Add Input các notebook output (hoặc Dataset) của nb0 đến nb3. "
                         f"Hiện có trong {base}: {_listing(base)}.")
    print(f"inputs tự tìm: {roots}", flush=True)
    return roots


def link_inputs(out, inputs, forget_sets, datasets):
    """Gộp các thư mục input (prep và các phương pháp) vào <out>/fs<f>/<dataset>/ bằng liên kết: tệp tham chiếu từ prep, thư mục
    unlearn/<phương pháp> từ từng input; sao chép các tệp phụ (hparams, bench, kết quả Optuna) sang <out>."""
    n_link = 0
    for inp in inputs:
        if not os.path.isdir(inp):
            raise SystemExit(f"--inputs: không có thư mục {inp}")
        for fs in forget_sets:
            for ds in datasets:
                src = os.path.join(inp, f"fs{fs}", ds)
                if not os.path.isdir(src):
                    continue
                dst = os.path.join(out, f"fs{fs}", ds)
                os.makedirs(os.path.join(dst, "unlearn"), exist_ok=True)
                for name in os.listdir(src):
                    sp, dp = os.path.join(src, name), os.path.join(dst, name)
                    if name == "unlearn":
                        for m in os.listdir(sp):                          # gộp theo từng run: một phương pháp có thể nằm ở nhiều input
                            dm = os.path.join(dst, "unlearn", m)          # (ví dụ phiên chạy tiếp), run nào đủ thì dùng run đó
                            os.makedirs(dm, exist_ok=True)
                            for sid in os.listdir(os.path.join(sp, m)):
                                rs, rl = os.path.join(sp, m, sid), os.path.join(dm, sid)
                                files = ("ckpts.npz", "log.json")
                                if os.path.lexists(rl):
                                    if dir_done(rl, files) or not dir_done(rs, files):
                                        continue
                                    os.remove(rl)
                                os.symlink(os.path.abspath(rs), rl)
                                n_link += 1
                    elif name in ("reference.npz", "scores.csv", "selection.npz", "selection.json", "timing_ref.json", "mia_test_labels.npy",
                                  "prep_manifest.json", "flags.json", "scores_meta.json") and not os.path.exists(dp):
                        os.symlink(os.path.abspath(sp), dp)
                        n_link += 1
        for f in sorted(os.listdir(inp)):
            if (f.startswith(("hparams_", "bench_", "tune_result_", "optuna_trials_", "tune_curve_", "TUNING_FAILED_", "flags_method_"))
                    or f == "diag.md") \
                    and os.path.isfile(os.path.join(inp, f)) and not os.path.exists(os.path.join(out, f)):
                shutil.copy2(os.path.join(inp, f), os.path.join(out, f))
    print(f"report: đã gộp {len(inputs)} input ({n_link} liên kết)", flush=True)


def report_stage(env, inputs, flags, status):
    """nb4: đánh giá và báo cáo trên các input đã gộp."""
    from src.evaluate_v3 import run_evaluation_v3
    if inputs:
        link_inputs(env.out, inputs, env.forget_sets, env.datasets)
    for fs in env.forget_sets:
        for ds in env.datasets:
            p = os.path.join(env.out, f"fs{fs}", ds, "flags.json")
            if os.path.exists(p):
                flags += json.load(open(p))
    for f in sorted(os.listdir(env.out)):
        if f.startswith("flags_method_") and f.endswith(".json"):
            flags += [f"{f[len('flags_method_'):-len('.json')]}: {w}" for w in json.load(open(os.path.join(env.out, f)))]
    if status != "xong":
        flags.append(f"pipeline dừng sớm: {status}; kết quả chưa đủ")
    from src.evaluate_v3 import inventory
    print("Kiểm kê dữ liệu cho report:\n  " + "\n  ".join(inventory(env.out, env.datasets, env.forget_sets, env.extras)), flush=True)
    res = run_evaluation_v3(env.out, datasets=env.datasets, forget_sets=env.forget_sets, flags=flags, extras=env.extras,
                            n_boot=C.N_BOOT_SMOKE if C.DEV else None)
    parts = [open(os.path.join(env.out, f"report_fs{fs}.md"), encoding="utf-8").read() for fs in env.forget_sets
             if os.path.exists(os.path.join(env.out, f"report_fs{fs}.md"))]
    open(os.path.join(env.out, "report.md"), "w", encoding="utf-8").write("\n\n".join(parts))
    return res["invalid"]


def method_status(out, methods, datasets, forget_sets, extras):
    """STATUS_<method>.md (và in ra log): mỗi (forget set, dataset) đã có bao nhiêu run đủ so với yêu cầu, hparams và các tệp lỗi/dừng nếu có
    (FAILED_*, STOPPED_*, TUNING_FAILED_*, RESUME.md, FAILED.txt trong thư mục run). Để biết ngay một phương pháp thiếu gì mà không phải mở từng thư mục."""
    from src.evaluate_v3 import run_done
    for m in methods:
        L = [f"# STATUS {m}", ""]
        L.append(f"- hparams_{m}.json: {'có' if os.path.exists(hp_file(out, m)) else 'CHƯA CÓ (Optuna chưa xong hoặc chưa nạp file)'}")
        L.append(f"- bench_{m}.json: {'có' if os.path.exists(os.path.join(out, f'bench_{m}.json')) else 'chưa có'}")
        for f in sorted(os.listdir(out)):
            if f in ("RESUME.md",) or f.startswith(("TUNING_FAILED_", "FAILED_", "STOPPED_")):
                first = open(os.path.join(out, f), encoding="utf-8").read().strip().split("\n")
                L.append(f"- **{f}**: {' | '.join(x for x in first if x)[:300]}")
        for fs in forget_sets:
            root = os.path.join(out, f"fs{fs}")
            for ds in datasets:
                ids = sum(strategy_ids(m, ds, extras), [])
                n_ok = sum(run_done(root, ds, m, sid) for sid in ids)
                cd = os.path.join(root, ds, "unlearn", m)
                dirs = os.listdir(cd) if os.path.isdir(cd) else []
                n_npz = sum(os.path.exists(os.path.join(cd, d, "ckpts.npz")) for d in dirs)
                L.append(f"- fs{fs}/{ds}: run đủ {n_ok}/{len(ids)}; thư mục run {len(dirs)}, có ckpts.npz {n_npz}")
                for d in sorted(dirs):
                    ff = os.path.join(cd, d, "FAILED.txt")
                    if os.path.exists(ff):
                        L.append(f"  - **{d}/FAILED.txt**: {open(ff, encoding='utf-8').read().strip().split(chr(10))[-1][:300]}")
        open(os.path.join(out, f"STATUS_{m}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
        print("\n".join(L), flush=True)


def main_pipeline(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="v3")
    ap.add_argument("--stage", default="all", choices=("all", "prep", "method", "report"))
    ap.add_argument("--method", default="", help="neggrad | scrub | salun (stage method; bỏ trống = cả ba khi --stage all)")
    ap.add_argument("--datasets", default="A,B")
    ap.add_argument("--forget-sets", "--forget-set", dest="forget_sets", default=",".join(str(f) for f in C.V3_FORGET_SETS),
                    help="split_seed của các forget set theo thứ tự ưu tiên (mục 8); mặc định 0,1,2")
    ap.add_argument("--out", default="/kaggle/working/v3")
    ap.add_argument("--prep-dir", default="", help="stage method: thư mục output của stage prep (chỉ đọc); bỏ trống hoặc `auto` = tự tìm dưới /kaggle/input")
    ap.add_argument("--inputs", default="", help="stage report: danh sách thư mục input, cách nhau bởi dấu phẩy (prep và các phương pháp), hoặc `auto` = tự tìm dưới /kaggle/input")
    ap.add_argument("--time-budget-hours", type=float, default=11.0, help="mặc định 11 (mục 1); đặt thấp hơn giới hạn phiên của bạn")
    ap.add_argument("--reuse", "--resume-dir", dest="reuse", default="", help="output của phiên trước để chạy tiếp")
    ap.add_argument("--hparams-file", default="", help="bộ hparams đã chốt kèm T_star (mục 3d): file theo phương pháp hoặc nhiều phương pháp; "
                                                       "mặc định dùng hparams_<method>.json hoặc hparams_v3_frozen.json cạnh run_v3.py nếu có")
    ap.add_argument("--strict-commit", action="store_true",
                    help="stage method: commit khác commit của prep thì dừng (mặc định chỉ cảnh báo trong summary.md; hash dữ liệu, split, O vẫn được kiểm)")
    ap.add_argument("--accept-tuning-flags", action="store_true",
                    help="Optuna bị gắn cờ (Spearman < 0.3, KL tệ hơn O, ...) nhưng vẫn dùng bộ tốt nhất để chạy tiếp; quyết định của người dùng, "
                         "ghi cờ vào summary.md. Cần tune_result_<method>.json (qua --resume-dir) hoặc chạy lại Optuna")
    ap.add_argument("--same-epoch", action="store_true",
                    help="thêm biến thể phụ ALL cùng số epoch trên forget set (mục 5; không thuộc các run chính)")
    ap.add_argument("--q-extra", action="store_true", help="thêm q = 80% cho B (trừ SCRUB), nếu còn giờ (mục 7)")
    ap.add_argument("--gpu-quota-hours", type=float, default=C.DEFAULT_GPU_QUOTA_HOURS)
    ap.add_argument("--dev-epochs", type=int, default=0, help="CHỈ MU_DEV: số epoch train")
    ap.add_argument("--dev-steps", type=int, default=0, help="CHỈ MU_DEV: số bước unlearn tối đa")
    ap.add_argument("--dev-trials", type=int, default=0, help="CHỈ MU_DEV: số trial Optuna")
    a = ap.parse_args(argv)
    if (a.dev_epochs or a.dev_steps or a.dev_trials) and not C.DEV:
        raise SystemExit("--dev-* chỉ dùng với MU_DEV=1 (không dùng cho kết quả thật)")
    datasets = [x.strip() for x in a.datasets.split(",") if x.strip()]
    forget_sets = [int(x) for x in a.forget_sets.split(",") if x.strip() != ""]
    out = a.out
    if C.DEV and os.path.basename(out.rstrip("/")) != "dev":
        print("!!! MU_DEV=1: dữ liệu giả, mạng hẹp, chỉ kiểm tra pipeline !!!")
        out = os.path.join(out, "dev")
    os.makedirs(out, exist_ok=True)
    methods = [m.strip() for m in a.method.split(",") if m.strip()] or list(C.V3_METHODS)
    if a.stage == "method" and len(methods) != 1:
        raise SystemExit("--stage method cần đúng một --method (neggrad | scrub | salun)")
    if any(m not in C.V3_METHODS for m in methods):
        raise SystemExit(f"--method phải thuộc {C.V3_METHODS}")
    prep_dir = a.prep_dir or out
    if C.DEV and a.prep_dir and os.path.basename(prep_dir.rstrip("/")) != "dev" and os.path.isdir(os.path.join(prep_dir, "dev")):
        prep_dir = os.path.join(prep_dir, "dev")
    if a.stage == "method":
        prep_dir = resolve_prep_dir(prep_dir if a.prep_dir else "auto", forget_sets, datasets)
    from src.train import get_commit
    commit = get_commit()
    print(f"v3.1 stage = {a.stage}; SMOKE = False (chạy thật; chỉ preflight 1 bước ở đầu). commit = {commit}", flush=True)
    extras = tuple(n for n, on in (("same_epoch", a.same_epoch), ("q80", a.q_extra)) if on)
    env = SimpleNamespace(out=out, prep_out=prep_dir if a.stage == "method" else out, datasets=datasets, forget_sets=forget_sets,
                          extras=extras, quota=a.gpu_quota_hours, method_secs={}, methods=methods,
                          budget=Budget(a.time_budget_hours), t_star={}, fsenvs={}, dev_steps=a.dev_steps or None,
                          dev_epochs=a.dev_epochs or None, dev_trials=a.dev_trials or None, invalid_runs=[],
                          strict_commit=a.strict_commit, commit_flags=[], accept_flags=a.accept_tuning_flags)
    inputs = resolve_inputs(a.inputs) if (a.stage == "report" and (a.inputs == "auto" or a.inputs)) else \
        [x.strip() for x in a.inputs.split(",") if x.strip()]
    if a.stage == "report":
        flags, status = [], "xong"
        invalid_any = report_stage(env, inputs, flags, status)
        banner(f"report v3.1: xong. INVALID (phương pháp có run NaN): {'có' if invalid_any else 'không'}")
        return 1 if invalid_any else 0
    from run_v2 import get_device
    get_device()
    import tests_v3
    tests_v3.run_all(device=None)
    reuse = a.reuse or None
    copy_optuna_state(reuse, out)
    state = dict(skip=set(), stopped=[], failures=[])
    flags, status, code = [], "xong", None
    try:
        if a.stage in ("all", "prep"):
            prep_stage(env, reuse, commit, state)
        if a.stage in ("all", "method"):
            preflight(env, methods)
            for m in methods:
                hp_src = a.hparams_file
                if not hp_src:
                    for cand in (os.path.join(os.path.dirname(os.path.abspath(__file__)), f"hparams_{m}.json"), FROZEN_FILE):
                        if os.path.exists(cand):
                            hp_src = cand
                            break
                method_stage(env, m, hp_src, reuse, commit, state)
    except OutOfTime as e:
        status = f"hết ngân sách thời gian ({a.time_budget_hours} giờ), không bắt đầu thêm bước `{e}`"
        write_resume(out, status, a.stage, datasets, forget_sets, methods, extras)
        print("\n" + status + ". Đã ghi RESUME.md.", flush=True)
    except TuningFailed as e:
        status = f"Optuna không tuning được ({e}); xem TUNING_FAILED_{e}.md"
        code = 2
        print("\n" + status, flush=True)
    if a.stage in ("all", "method"):
        method_status(out, methods, datasets, forget_sets, extras)
    flags += [f"{x}: STOPPED (lỗi toàn vẹn dữ liệu), không có kết quả" for x in state["stopped"]]
    flags += [f"{x}: lỗi khi chạy, kết quả không đầy đủ" for x in state["failures"]]
    invalid_any = False
    if a.stage == "all":
        try:
            invalid_any = report_stage(env, [], flags, status)
        except Exception:
            open(os.path.join(out, "FAILED_eval.txt"), "w", encoding="utf-8").write(traceback.format_exc())
            print("Đánh giá lỗi (thường do chưa đủ dữ liệu), xem FAILED_eval.txt", flush=True)
            state["failures"].append("eval")
    invalid_any = invalid_any or bool(env.invalid_runs)
    banner(f"pipeline v3.1 ({a.stage}): {status}. dừng toàn vẹn: {state['stopped'] or 'không'}; INVALID (phương pháp có run NaN): "
           f"{'có' if invalid_any else 'không'}; lỗi: {'có' if (state['failures'] or invalid_any) else 'không'}")
    if code is not None:
        return code
    return 1 if (state["failures"] or invalid_any) else 0


FROZEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hparams_v3_frozen.json")


if __name__ == "__main__":
    sys.exit(main_pipeline())
