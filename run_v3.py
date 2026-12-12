"""v3: unlearn chỉ trên các mẫu được phân loại "cần quên" (docs/SETUP_v3.md). MỘT lệnh, tự chạy toàn bộ.

    python run.py --exp v3 --datasets A,B --out /kaggle/working/v3 [--time-budget-hours 11] [--reuse <thư mục output cũ>]

Thứ tự (mục 8, mỗi bước độc lập có DONE, dừng sạch khi còn dưới 30 phút ngân sách):
  0. tests không cần GPU, preflight 1 bước mỗi phương pháp
  1. A (forget set 0): split, train O -> Optuna cho NegGrad, SCRUB, SalUn -> hparams.json (đóng băng, kèm T* của từng phương pháp)
  2. forget set 0: mọi dataset: R, R2, R_s, điểm, chọn tập, tham chiếu, 72 run unlearn (3 phương pháp x 12 run x 2 dataset; ORACLE và RAND đang tắt bằng ### trong select_v3.strategy_ids, bật lại thì 126 run;
     mọi chiến lược chạy 3 seed). Mọi chiến lược trong cùng (dataset, phương pháp) chạy đúng cùng số bước T_max = 1.5 T*, đánh giá ở các
     mốc {0.25, 0.5, 0.75, 1.0, 1.5} x T* (mục 5); không có điều kiện dừng nào theo TA hay retain, chỉ dừng khi loss NaN
  3. (chỉ khi --extras hoặc --same-epoch) biến thể phụ: top-m, ALL cùng số epoch
  4. forget set 1, 2 (--forget-sets): train lại O, R, R2, R_s với split_seed và seed khác, dùng lại hparams.json (cả T*), chạy toàn bộ chiến lược
  5. đánh giá và báo cáo
Lỗi toàn vẹn dữ liệu -> STOPPED_fs<f>_<dataset>.txt rồi chạy tiếp. Vấn đề chất lượng -> cờ trong summary.md. Phương pháp có run NaN ->
INVALID trong summary.md và pipeline kết thúc với `lỗi: có`. Optuna không tuning được -> TUNING_FAILED.md và dừng, không tự chạy tiếp.
--time-budget-hours: hết ngân sách thì hoàn tất bước đang chạy, ghi RESUME.md và thoát sạch.
Output: <out>/fs<f>/{A,B}/..., <out>/summary.md, report_fs<f>.md, report_table_fs<f>.csv, report_interp_fs<f>.csv, criteria_v3.csv, runs.csv,
timing.csv, hparams.json, optuna_*.db, optuna_trials_*.csv, tune_curve_*.csv, figures_fs<f>/.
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

from src import config as C                                                                   # noqa: E402
from src.schedule_v3 import ckpt_schedule, milestone_steps                                      # noqa: E402
from src.select_v3 import (check_scores_columns, make_selection, save_selection, seed_of,    # noqa: E402
                           strategy_ids)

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
    open(os.path.join(d, f"DONE_{name}"), "w").close()


def marked(d, name):
    return os.path.exists(os.path.join(d, f"DONE_{name}"))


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
    ix = fixed_indices(d, split, int(c2.data.Xte.shape[0]), fs)
    assert np.intersect1d(ix["mia_test_idx"], ix["ta_idx"]).size == 0
    assert np.intersect1d(ix["tune_test_idx"], ix["ta_idx"]).size == 0
    assert np.intersect1d(ix["mia_retain_idx"], ix["retain_eval"]).size == 0
    assert np.intersect1d(ix["tune_retain_idx"], ix["retain_eval"]).size == 0
    np.save(os.path.join(d, "mia_test_labels.npy"), c2.data.yte[torch.as_tensor(ix["mia_test_idx"], device=dev)].cpu().numpy())
    T = lambda a: torch.as_tensor(a, device=dev)                                              # noqa: E731
    ctx = Ctx()
    ctx.fs, ctx.exp, ctx.dir, ctx.data, ctx.split, ctx.device, ctx.smoke = fs, exp, d, c2.data, split, dev, False
    ctx.v2ctx, ctx.v2env = c2, v2
    ctx.O_path = os.path.join(d, "runs", "O", "model.pt")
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
    if os.path.exists(os.path.join(dst, "DONE")) or not os.path.exists(os.path.join(rd, "DONE")):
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
    if os.path.exists(os.path.join(dst, "DONE")) or not os.path.exists(os.path.join(rd, "DONE")):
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
    """Chạy tiếp Optuna qua phiên Kaggle: copy hparams.json và storage sqlite (không kiểm commit; xem README)."""
    if not reuse:
        return
    n = 0
    for f in sorted(os.listdir(reuse)):
        if f == "hparams.json" or f.startswith(("optuna_", "tune_")):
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
    banner(f"[fs{ctx.fs}/{ctx.exp}] chọn tập unlearn (θ trên F_cal, báo cáo trên F_test)")
    print(f"  nhãn đáp án (s_main >= {C.V3_NEED_TAU}): {info['label']}")
    for sid in strategy_ids(env.extras)[1]:
        i = info[sid]
        if "theta" in i:
            print(f"  {sid}: θ={i['theta']:.5g}, BA cal {i['ba_cal']:.3f}, BA test {i['ba_test']:.3f}, |U|={i['n_selected']} "
                  f"(F_test: {i['n_selected_test']})")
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
    info = json.load(open(os.path.join(ctx.dir, "selection.json"))).get(sid, {})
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
        open(os.path.join(d, "DONE"), "w").close()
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
        env.method_secs[method] = res["seconds"]
        print_estimate(env, method)


def print_estimate(env, method):
    from src.evaluate_v3 import run_done
    left = lambda m: sum(1 for f in env.forget_sets for e in env.datasets for s in sum(strategy_ids(env.extras), [])   # noqa: E731
                         if not run_done(os.path.join(env.out, f"fs{f}"), e, m, s))
    known = sum(env.method_secs[m] * left(m) for m in env.method_secs)
    unknown = [m for m in C.V3_METHODS if m not in env.method_secs]
    if unknown:
        known += sum(float(np.mean(list(env.method_secs.values()))) * left(m) for m in unknown)
    h = known / 3600
    print(f"[ước lượng] run unlearn hợp lệ đầu tiên của {method}: {env.method_secs[method]:.0f}s. Còn "
          f"{sum(left(m) for m in C.V3_METHODS)} run unlearn (mọi forget set trong --forget-sets): ~{h:.2f} giờ GPU "
          f"({'thô: chưa đo ' + ', '.join(unknown) + '; ' if unknown else ''}chưa tính eval). "
          f"Quota đặt {env.quota:.1f} giờ -> {'VƯỢT quota' if h > env.quota else 'trong quota'}. In thời gian thật sau mỗi bước.", flush=True)


def unlearn_phase(env, ctx, hp_all, rbase, commit, phase, first_cell):
    """phase 12: pha 1 + pha 2 (cổng ORACLE >= RAND ở ô đầu tiên: chỉ gắn cờ; bỏ qua khi ORACLE và RAND đang tắt); phase 3: biến thể phụ (top-m, ALL cùng số epoch)."""
    from src.evaluate_v3 import cell_gate
    from src.select_v3 import load_selection
    masks = load_selection(ctx.dir)
    if not set(sum(strategy_ids(env.extras), [])) <= set(masks):      # selection.npz cũ (tên chiến lược cũ hoặc thiếu biến thể phụ)
        import pandas as pd
        masks, info = make_selection(pd.read_csv(os.path.join(ctx.dir, "scores.csv")), env.extras)
        save_selection(ctx.dir, masks, info)
        print(f"  [fs{ctx.fs}/{ctx.exp}] tính lại selection.npz cho lịch chiến lược hiện tại ({len(masks)} tập)")
    p1, p2, p3 = strategy_ids(env.extras)
    for method in C.V3_METHODS:
        name = f"unlearn_{method}" if phase == 12 else f"extra_{method}"
        if marked(ctx.dir, name):
            continue
        hp = hp_all[method]
        if phase == 12:
            for sid in p1:
                execute_unlearn(env, ctx, method, sid, hp, masks, rbase, commit)
            if (ctx.fs, ctx.exp, method) == first_cell:
                ok, msg = cell_gate(os.path.join(env.out, f"fs{ctx.fs}"), ctx.exp, method, extras=env.extras)
                print(("[kiểm tra ô đầu tiên] " if ok else "[CỜ ô đầu tiên] ") + msg)
            for sid in p2:
                execute_unlearn(env, ctx, method, sid, hp, masks, rbase, commit)
        else:
            for sid in p3:
                execute_unlearn(env, ctx, method, sid, hp, masks, rbase, commit)
        mark(ctx.dir, name)


def prepare_dataset(env, fs, exp, reuse, commit, only_O=False):
    """Split và kiểm tra toàn vẹn; train (O hoặc đủ O, R, R2, R_s). Trả ctx."""
    from tests_v2 import check_split_v2
    os.makedirs(os.path.join(env.out, f"fs{fs}", exp), exist_ok=True)
    c2 = get_fsenv(env, fs).exp(exp)                              # tạo hoặc nạp split (split_seed = fs)
    check_split_v2(c2.split, exp)                                 # toàn vẹn: |F|, nhóm, F giao (D \ F) = rỗng, ...
    ctx = make_ctx(env, fs, exp)
    mark(ctx.dir, "split")
    train_stage(env, ctx, reuse, commit, only_O=only_O)
    return ctx


def core_dataset(env, fs, exp, hp_all, reuse, commit, first_cell, phase):
    """phase 12 hoặc 3 cho một (forget set, dataset). Phase 3 chỉ chạy khi phase 12 đã xong."""
    banner(f"forget set {fs}, dataset {exp}, " + ("pha chính" if phase == 12 else "seed phụ của ALL và conf_O"))
    ctx = prepare_dataset(env, fs, exp, reuse, commit)
    if not marked(ctx.dir, "scores"):
        scores_stage(env, ctx)
        mark(ctx.dir, "scores")
    unlearn_phase(env, ctx, hp_all, reuse_base(reuse, fs), commit, phase, first_cell)


def record_stop(env, out, fs, ds, e, why):
    msg = f"{why}: {e}\n\n{traceback.format_exc()}"
    open(os.path.join(out, f"STOPPED_fs{fs}_{ds}.txt" if why == "integrity" else f"FAILED_fs{fs}_{ds}.txt"), "w",
         encoding="utf-8").write(msg)
    print(f"\n{'DỪNG' if why == 'integrity' else 'LỖI'} fs{fs}/{ds} ({why}); chạy tiếp phần còn lại.", flush=True)


# ============================================================================
# Optuna (mục 3c)
# ============================================================================
def load_frozen(out, hp_path):
    """Nạp hparams.json đã đóng băng -> (hp_all, t_star). Nếu file được ghi trước khi có T* thì suy T* từ tune_result_<method>.json
    (trung vị best_step của bộ được chọn trên 3 seed chạy lại) và ghi lại vào hparams.json TRƯỚC khi chạy bất kỳ chiến lược chọn nào."""
    from src.tune_v3 import derive_t_star
    j = json.load(open(hp_path))
    ts = j.get("t_star")
    if not ts:
        ts = {}
        for m in C.V3_METHODS:
            p = os.path.join(out, f"tune_result_{m}.json")
            ts[m] = derive_t_star(json.load(open(p))) if os.path.exists(p) else None
        j.update(t_star=ts, t_star_derived_from="tune_result_<method>.json (trung vị best_step trên 3 seed chạy lại)",
                 milestones=list(C.V3_MILESTONES), tmax_factor=C.V3_TMAX_FACTOR)
        j.pop("p2_margin", None)
        j.pop("deltas", None)
        bad = [m for m in C.V3_METHODS if not ts.get(m) or int(ts[m]) <= 0]
        if bad:
            raise SystemExit(f"hparams.json đã đóng băng nhưng không suy được T* của {bad} (thiếu tune_result_<method>.json hoặc best_steps). "
                             "Chạy lại Optuna cho các phương pháp này hoặc ghi T* vào hparams.json (mục 5).")
        json.dump(j, open(hp_path, "w"), indent=1, ensure_ascii=False)
    bad = [m for m in C.V3_METHODS if not ts.get(m) or int(ts[m]) <= 0]
    if bad:
        raise SystemExit(f"T* không hợp lệ trong hparams.json cho {bad}")
    return j["hp"], {m: int(ts[m]) for m in C.V3_METHODS}


def optuna_step(env, reuse, commit):
    """Trả (hp_all, t_star) đã đóng băng. Chỉ A, forget set 0. Raise OutOfTime nếu hết giờ (chạy tiếp được), TuningFailed nếu không tuning được."""
    from src.tune_v3 import Tuner, derive_t_star, run_diagnostics, tune_method
    hp_path = os.path.join(env.out, "hparams.json")
    if os.path.exists(hp_path) and json.load(open(hp_path)).get("frozen"):
        print("hparams.json đã đóng băng: bỏ qua Optuna")
        return load_frozen(env.out, hp_path)
    banner("Optuna (A, forget set 0, ALL, seed 0): tuning theo Avg Gap tới R trên F_cal, tune_retain_idx, tune_test_idx")
    ctx = prepare_dataset(env, 0, "A", reuse, commit, only_O=False)
    run_diagnostics(ctx, env.out)
    tuner = Tuner(ctx, env.out, dev_steps=env.dev_steps)
    print(f"  Avg Gap tới R của O = {tuner.avg_gap_O:.4f}; UA_O={tuner.ua_O:.4f}, RA_O={tuner.ra_O:.4f}, TA_O={tuner.ta_O:.4f}, MIA_O={tuner.mia_O:.4f}")
    results = {}
    for m in C.V3_METHODS:
        env.budget.before("optuna_" + m)
        t0 = time.time()
        r = tune_method(m, tuner, env.out, env.budget.remaining, dev_trials=env.dev_trials)
        env.budget.after("optuna_" + m, time.time() - t0)
        if r["status"] == "incomplete":
            raise OutOfTime("optuna_" + m)
        results[m] = r
        print(f"  Optuna {m}: {r['status']}, {r['n_trials']} trial, Avg Gap bộ chọn (trung bình 3 seed) "
              f"{r.get('value_mean', float('nan')):.4f} so với O {tuner.avg_gap_O:.4f} (giảm {r.get('gain_ratio', 0.0) * 100:.1f}%)", flush=True)
    failed = {m: r for m, r in results.items() if r["status"] == "failed"}
    if failed:
        lines = ["# TUNING_FAILED", "", "Optuna không tuning được; dừng và báo, không tự chạy tiếp (mục 3c).", ""]
        for m, r in failed.items():
            lines += [f"- **{m}**: " + "; ".join(r["failure_reasons"]) + f". Bảng trial: `optuna_trials_{m}.csv`."]
        open(os.path.join(env.out, "TUNING_FAILED.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        raise TuningFailed(", ".join(failed))
    from src.train import get_commit
    hp_all = {m: results[m]["hp"] for m in C.V3_METHODS}
    t_star = {m: derive_t_star(results[m]) for m in C.V3_METHODS}
    if any(not v or v <= 0 for v in t_star.values()):
        raise SystemExit(f"T* không hợp lệ: {t_star}")
    json.dump(dict(hp=hp_all, t_star=t_star, milestones=list(C.V3_MILESTONES), tmax_factor=C.V3_TMAX_FACTOR,
                   frozen=True, source=HP_SOURCE, commit=get_commit(),
                   gpu=gpu_name(ctx.device), tuned_on="A, forget set 0, ALL, seed 0",
                   n_trials={m: results[m]["n_trials"] for m in results}, best_value={m: results[m]["best_value"] for m in results},
                   value_mean={m: results[m]["value_mean"] for m in results}, value_std={m: results[m]["value_std"] for m in results},
                   ckpt_max=C.V3_MAX_CKPT), open(hp_path, "w"), indent=1, ensure_ascii=False)
    print("đã đóng băng hparams.json:", json.dumps(hp_all), "T* =", json.dumps(t_star))
    return hp_all, {m: int(v) for m, v in t_star.items()}


# ============================================================================
# Preflight, RESUME, pipeline
# ============================================================================
def preflight(env):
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
    for m in C.V3_METHODS:
        r = run_unlearn(m, C.V3_HPARAMS[m], ctx, mask, 0, total_steps=1)
        assert r["logits_F"].shape == (2, C.V2_N_F, C.V2_NUM_CLASSES) and np.isfinite(r["logits_F"]).all(), m
        print(f"  {m}: ok")


def write_resume(out, why, datasets, forget_sets, extras):
    from src.evaluate_v3 import run_done
    lines = ["# RESUME", "", f"Dừng sạch vì: {why}. Bước đang chạy đã hoàn tất; kết quả đã ghi trong thư mục này.", "",
             "Cách tiếp tục: lưu output này thành Kaggle Dataset (Save Version, rồi Add Input) và chạy lại cùng lệnh với "
             "`--reuse /kaggle/input/<tên>` (và cùng `--out`). Optuna chạy tiếp được nhờ storage sqlite (`optuna_*.db`). "
             "Chỉ run có cùng commit (sạch), split, seed, siêu tham số và tập forget mới được dùng lại; run khác train lại.", "",
             "Việc còn lại:"]
    hp = os.path.join(out, "hparams.json")
    if not (os.path.exists(hp) and json.load(open(hp)).get("frozen")):
        lines.append("- Optuna chưa xong hoặc chưa đóng băng hparams.json")
    for fs in forget_sets:
        for ds in datasets:
            d = os.path.join(out, f"fs{fs}", ds)
            for s in ("split", "scores"):
                if not marked(d, s):
                    lines.append(f"- [fs{fs}/{ds}] chưa xong bước `{s}`")
            for m in C.V3_METHODS:
                miss = [sid for sid in sum(strategy_ids(extras), []) if not run_done(os.path.join(out, f"fs{fs}"), ds, m, sid)]
                if miss:
                    lines.append(f"- [fs{fs}/{ds}/{m}] thiếu {len(miss)} run unlearn: {', '.join(miss[:6])}{'...' if len(miss) > 6 else ''}")
    open(os.path.join(out, "RESUME.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


FROZEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hparams_v3_frozen.json")


def install_frozen_file(path, out):
    """Spec 3d: nạp bộ hparams đã chốt (không chạy lại Optuna). Chấp nhận `hp` = {phương pháp: {...}} (hoặc chính file là dict đó) và
    `T_star` / `t_star` = {phương pháp: số bước}. Ghi <out>/hparams.json (frozen) nếu chưa có; nếu đã có thì giữ file đó để chạy tiếp
    nhất quán. Thiếu phương pháp hoặc T* không hợp lệ thì dừng và báo, không đoán."""
    j = json.load(open(path))
    hp = j.get("hp", j)
    ts = next((j[k] for k in ("T_star", "t_star") if k in j), None)
    bad = [m for m in C.V3_METHODS if not isinstance(hp.get(m), dict)]
    if bad or not isinstance(ts, dict) or any(not ts.get(m) or int(ts[m]) <= 0 for m in C.V3_METHODS):
        raise SystemExit(f"{path}: không đọc được. Cần `hp` theo từng phương pháp {C.V3_METHODS} và `T_star` là dict phương pháp -> số bước "
                         f"(có: khóa {sorted(j)}, thiếu hp của {bad}, T_star = {ts}).")
    dst = os.path.join(out, "hparams.json")
    if os.path.exists(dst):
        print(f"{dst} đã có: giữ nguyên (không ghi đè bằng {os.path.basename(path)})")
        return dst
    os.makedirs(out, exist_ok=True)
    json.dump(dict(hp={m: hp[m] for m in C.V3_METHODS}, t_star={m: int(ts[m]) for m in C.V3_METHODS},
                   milestones=list(C.V3_MILESTONES), tmax_factor=C.V3_TMAX_FACTOR, frozen=True,
                   source=f"{os.path.basename(path)} (spec 3d, không chạy lại Optuna)"), open(dst, "w"), indent=1, ensure_ascii=False)
    print(f"đã nạp {path} -> {dst}; T* = {json.dumps({m: int(ts[m]) for m in C.V3_METHODS})}")
    return dst


def main_pipeline(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="v3")
    ap.add_argument("--datasets", default="A,B")
    ap.add_argument("--forget-sets", default=",".join(str(f) for f in C.V3_FORGET_SETS),
                    help="split_seed của các forget set theo thứ tự ưu tiên (mục 8); mặc định 0,1,2")
    ap.add_argument("--out", default="/kaggle/working/v3")
    ap.add_argument("--time-budget-hours", type=float, default=None)
    ap.add_argument("--reuse", default="")
    ap.add_argument("--hparams-file", default="", help="bộ hparams đã chốt kèm T_star (spec 3d); mặc định dùng hparams_v3_frozen.json "
                                                       "cạnh run_v3.py nếu có, khi đó không chạy Optuna")
    ap.add_argument("--extras", action="store_true", help="thêm chiến lược phụ top-m (không thuộc các run chính)")
    ap.add_argument("--same-epoch", action="store_true",
                    help="thêm biến thể phụ ALL cùng số epoch trên forget set (mục 5; không thuộc các run chính)")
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
    from run_v2 import get_device
    from src.train import get_commit
    commit = get_commit()
    print(f"SMOKE = False (v3 chạy thật; chỉ preflight 1 bước ở đầu). commit = {commit}", flush=True)
    extras = tuple(n for n, on in (("topm", a.extras), ("same_epoch", a.same_epoch)) if on)
    env = SimpleNamespace(out=out, datasets=datasets, forget_sets=forget_sets, extras=extras, quota=a.gpu_quota_hours,
                          method_secs={}, budget=Budget(a.time_budget_hours), t_star={}, fsenvs={},
                          dev_steps=a.dev_steps or None, dev_epochs=a.dev_epochs or None, dev_trials=a.dev_trials or None,
                          invalid_runs=[])
    get_device()
    import tests_v3
    tests_v3.run_all(device=None)
    reuse = a.reuse or None
    copy_optuna_state(reuse, out)
    failures, stopped, flags, status = [], [], [], "xong"
    first_cell = (forget_sets[0], datasets[0], C.V3_METHODS[0])
    skip = set()
    code = None
    try:
        preflight(env)
        frozen_src = a.hparams_file or (FROZEN_FILE if os.path.exists(FROZEN_FILE) else "")
        if frozen_src:
            install_frozen_file(frozen_src, out)
        hp_all, env.t_star = optuna_step(env, reuse, commit)
        print("T* (chốt trong hparams.json trước mọi chiến lược chọn):", json.dumps(env.t_star), flush=True)
        phases = (12, 3) if extras else (12,)                   # mục 8: bước 2 (72 run, 126 nếu bật lại ORACLE và RAND); pha 3 chỉ cho biến thể phụ (--extras, --same-epoch)
        for phase in phases:
            for ds in datasets:
                if (forget_sets[0], ds) in skip:
                    continue
                try:
                    core_dataset(env, forget_sets[0], ds, hp_all, reuse, commit, first_cell, phase)
                except OutOfTime:
                    raise
                except (SystemExit, AssertionError) as e:
                    record_stop(env, out, forget_sets[0], ds, e, "integrity")
                    stopped.append(f"fs{forget_sets[0]}/{ds}")
                    skip.add((forget_sets[0], ds))
                except Exception as e:
                    record_stop(env, out, forget_sets[0], ds, e, "error")
                    failures.append(f"fs{forget_sets[0]}/{ds}")
                    skip.add((forget_sets[0], ds))
        for fs in forget_sets[1:]:                              # bước 4: forget set thêm, dùng lại hparams.json
            for ds in datasets:
                if (fs, ds) in skip:
                    continue
                try:
                    for phase in phases:
                        core_dataset(env, fs, ds, hp_all, reuse, commit, first_cell, phase)
                except OutOfTime:
                    raise
                except (SystemExit, AssertionError) as e:
                    record_stop(env, out, fs, ds, e, "integrity")
                    stopped.append(f"fs{fs}/{ds}")
                    skip.add((fs, ds))
                except Exception as e:
                    record_stop(env, out, fs, ds, e, "error")
                    failures.append(f"fs{fs}/{ds}")
                    skip.add((fs, ds))
    except OutOfTime as e:
        status = f"hết ngân sách thời gian ({a.time_budget_hours} giờ), không bắt đầu thêm bước `{e}`"
        write_resume(out, status, datasets, forget_sets, extras)
        print("\n" + status + ". Đã ghi RESUME.md.", flush=True)
    except TuningFailed as e:
        status = f"Optuna không tuning được ({e}); xem TUNING_FAILED.md"
        code = 2
        print("\n" + status, flush=True)
    for fs in forget_sets:
        for ds in datasets:
            p = os.path.join(out, f"fs{fs}", ds, "flags.json")
            if os.path.exists(p):
                flags += json.load(open(p))
    flags += [f"{x}: STOPPED (lỗi toàn vẹn dữ liệu), không có kết quả" for x in stopped]
    flags += [f"{x}: lỗi khi chạy, kết quả không đầy đủ" for x in failures]
    if status != "xong":
        flags.append(f"pipeline dừng sớm: {status}; kết quả chưa đủ")
    invalid_any = False
    try:
        from src.evaluate_v3 import run_evaluation_v3
        res = run_evaluation_v3(out, datasets=datasets, forget_sets=forget_sets, flags=flags,
                                extras=extras, n_boot=C.N_BOOT_SMOKE if C.DEV else None)
        invalid_any = res["invalid"]
    except Exception:
        open(os.path.join(out, "FAILED_eval.txt"), "w", encoding="utf-8").write(traceback.format_exc())
        print("Đánh giá lỗi (thường do chưa đủ dữ liệu), xem FAILED_eval.txt", flush=True)
        failures.append("eval")
    invalid_any = invalid_any or bool(env.invalid_runs)
    banner(f"pipeline v3: {status}. dừng toàn vẹn: {stopped or 'không'}; INVALID (phương pháp có run NaN): "
           f"{'có' if invalid_any else 'không'}; lỗi: {'có' if (failures or invalid_any) else 'không'}")
    if code is not None:
        return code
    return 1 if (failures or invalid_any) else 0


if __name__ == "__main__":
    sys.exit(main_pipeline())
