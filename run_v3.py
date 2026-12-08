"""v3: unlearn chỉ trên các mẫu được phân loại "cần quên" (docs/SETUP_v3.md). MỘT lệnh, tự chạy toàn bộ.

    python run.py --exp v3 --datasets A,B --out /kaggle/working/v3 [--time-budget-hours 11] [--reuse <thư mục output cũ>]

Thứ tự: kiểm tra nhanh + smoke 1 bước -> mỗi dataset: split, O/R/R2, R_s (rand f=0.2, seed 0-2), điểm và chọn tập,
tham chiếu, rồi unlearn (3 phương pháp x 15 chiến lược) -> đánh giá. Bước nào đã có DONE (hoặc run có DONE) thì bỏ qua.
Lỗi toàn vẹn dữ liệu -> ghi STOPPED_<dataset>.txt rồi chạy tiếp dataset còn lại. Vấn đề chất lượng -> chỉ gắn cờ trong summary.md.
--time-budget-hours: hết ngân sách thì hoàn tất run đang chạy, ghi RESUME.md và thoát sạch.
Output: <out>/{A,B}/..., <out>/summary.md, report.md, report_table.csv, criteria_v3.csv, timing.csv, hparams.json, figures/.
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
from src.select_v3 import check_scores_columns, make_selection, save_selection, strategy_ids  # noqa: E402

HP_SOURCE = ("Mặc định cố định, KHÔNG chỉnh theo KL tới R. Giá trị khởi điểm của người cài; lưới trong literature đã đối chiếu "
             "(SCRUB lr {5e-4,1e-3,5e-3,1e-2}, ResNet msteps=2; SalUn lr {5e-3,1e-2,1e-1}, ngưỡng mask {0.1..1.0}). "
             "Mặc định chính xác của repo REGUN/SalUn/SCRUB chưa kiểm tra được; có thể không tối ưu cho CIFAR-100.")


class OutOfTime(Exception):
    pass


def banner(msg):
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


class Budget:
    """--time-budget-hours: không bắt đầu run mới nếu ước tính (thời gian run cùng loại gần nhất x hệ số) vượt ngân sách."""

    def __init__(self, hours):
        self.t0 = time.time()
        self.limit = None if hours is None else hours * 3600
        self.last = {}

    def before(self, kind):
        if self.limit is None:
            return
        if (time.time() - self.t0) + self.last.get(kind, 0.0) * C.V3_TIME_MARGIN > self.limit:
            raise OutOfTime(kind)

    def after(self, kind, secs):
        self.last[kind] = secs


class Ctx:
    """Ngữ cảnh của một dataset (dùng chung cho train và unlearn)."""


def mark(d, name):
    open(os.path.join(d, f"DONE_{name}"), "w").close()


def marked(d, name):
    return os.path.exists(os.path.join(d, f"DONE_{name}"))


def gpu_name(device):
    import torch
    return torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"


# ============================================================================
# Dữ liệu cố định của một dataset
# ============================================================================
def fixed_indices(d, split, n_test):
    """retain_eval (10,000 từ D \\ F), mia_test_idx (500 từ test, không giao với test dùng cho TA), mia_retain_idx (500 từ
    D \\ F, không giao với retain_eval để RA không chứa mẫu huấn luyện MIA), ta_idx (phần test còn lại)."""
    ss = C.SPLIT_SEED
    p = os.path.join(d, "retain_eval.npy")
    if not os.path.exists(p):
        rng = np.random.default_rng(np.random.SeedSequence([ss, 77]))
        np.save(p, np.sort(rng.choice(split.D_r_ids, size=C.V3_RETAIN_EVAL_N, replace=False)))
        rng = np.random.default_rng(np.random.SeedSequence([ss, 91]))
        mt = np.sort(rng.choice(n_test, size=C.V3_MIA_N, replace=False))
        np.save(os.path.join(d, "mia_test_idx.npy"), mt)
        np.save(os.path.join(d, "ta_idx.npy"), np.setdiff1d(np.arange(n_test), mt))
        rest = np.setdiff1d(split.D_r_ids, np.load(p))
        rng = np.random.default_rng(np.random.SeedSequence([ss, 92]))
        np.save(os.path.join(d, "mia_retain_idx.npy"), np.sort(rng.choice(rest, size=C.V3_MIA_N, replace=False)))
    return {k: np.load(os.path.join(d, f"{k}.npy")) for k in ("retain_eval", "mia_test_idx", "ta_idx", "mia_retain_idx")}


def make_ctx(env, exp):
    import torch
    c2 = env.v2.exp(exp)
    split, dev = c2.split, env.v2.device
    d = os.path.join(env.out, exp)
    ix = fixed_indices(d, split, int(c2.data.Xte.shape[0]))
    assert np.intersect1d(ix["mia_test_idx"], ix["ta_idx"]).size == 0
    assert np.intersect1d(ix["mia_retain_idx"], ix["retain_eval"]).size == 0
    np.save(os.path.join(d, "mia_test_labels.npy"), c2.data.yte[torch.as_tensor(ix["mia_test_idx"], device=dev)].cpu().numpy())
    T = lambda a: torch.as_tensor(a, device=dev)                                              # noqa: E731
    ctx = Ctx()
    ctx.exp, ctx.dir, ctx.data, ctx.split, ctx.device, ctx.smoke = exp, d, c2.data, split, dev, False
    ctx.v2ctx = c2
    ctx.O_path = os.path.join(d, "runs", "O", "model.pt")
    ctx.retain_ids_t = T(split.D_r_ids)
    ctx.retain_eval_ids_t, ctx.ta_idx_t = T(ix["retain_eval"]), T(ix["ta_idx"])
    ctx.mia_test_idx_t, ctx.mia_retain_idx_t = T(ix["mia_test_idx"]), T(ix["mia_retain_idx"])
    return ctx


# ============================================================================
# Reuse (chỉ khi commit, split và seed khớp hoàn toàn)
# ============================================================================
def _commit_ok(c, commit):
    return c == commit and not c.endswith("+dirty") and c != "unknown"


def try_reuse_train(reuse, d, exp, spec, split, n_expected, commit):
    src = os.path.join(reuse, exp)
    rd = os.path.join(src, "runs", spec.run_id)
    dst = os.path.join(d, "runs", spec.run_id)
    if os.path.exists(os.path.join(dst, "DONE")) or not os.path.exists(os.path.join(rd, "DONE")):
        return False
    try:
        lg = json.load(open(os.path.join(rd, "log.json")))
        z = np.load(os.path.join(src, f"split_{exp}.npz"))
        seed = C.MAIN_RUNS[spec.run_id][1] if spec.kind == "main" else spec.seed
        ok = (_commit_ok(lg["commit"], commit) and lg["hparams"]["epochs"] == spec.epochs and not lg.get("smoke")
              and not lg.get("dev") and lg["seed"] == seed and lg["n_train"] == n_expected
              and np.array_equal(z["F_ids"], split.F_ids) and np.array_equal(z["train_label"], split.train_label)
              and int(z["split_seed"]) == C.SPLIT_SEED)
    except Exception:
        ok = False
    if ok:
        shutil.copytree(rd, dst, dirs_exist_ok=True)
        print(f"  [reuse] {exp}/{spec.run_id}")
    return ok


def try_reuse_unlearn(reuse, d, exp, method, sid, mask, hp, commit):
    rd = os.path.join(reuse, exp, "unlearn", method, sid)
    dst = os.path.join(d, "unlearn", method, sid)
    if os.path.exists(os.path.join(dst, "DONE")) or not os.path.exists(os.path.join(rd, "DONE")):
        return False
    try:
        lg = json.load(open(os.path.join(rd, "log.json")))
        ok = (_commit_ok(lg["commit"], commit) and lg["hp"] == hp and not lg.get("dev")
              and np.array_equal(np.load(os.path.join(rd, "forget_mask.npy")), mask))
    except Exception:
        ok = False
    if ok:
        shutil.copytree(rd, dst, dirs_exist_ok=True)
        print(f"  [reuse] {exp}/{method}/{sid}")
    return ok


# ============================================================================
# Huấn luyện, điểm, chọn, tham chiếu
# ============================================================================
def train_specs():
    from src.runs_v2 import exp_specs, rs_run_id
    want = {"O", "R", "R2"} | {rs_run_id("rand", 0.2, s) for s in C.V3_SEEDS}
    return [s for s in exp_specs() if s.run_id in want]


def train_stage(env, ctx, reuse, commit):
    import run_v2
    from src.runs_v2 import subset_size
    for spec in train_specs():
        n = (len(ctx.split.D_all_ids) if spec.run_id == "O" else len(ctx.split.D_r_ids)) if spec.kind == "main" \
            else subset_size(spec.frac, len(ctx.split.D_r_ids))
        if reuse and try_reuse_train(reuse, ctx.dir, ctx.exp, spec, ctx.split, n, commit):
            continue
        if os.path.exists(os.path.join(ctx.dir, "runs", spec.run_id, "DONE")):
            print(f"- [{ctx.exp}] {spec.run_id}: đã có DONE, bỏ qua")
            continue
        env.budget.before("train_" + spec.kind)
        t0 = time.time()
        run_v2.execute_run(spec, env.v2, ctx.v2ctx)
        env.budget.after("train_" + spec.kind, time.time() - t0)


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
    exp, thr = ctx.exp, C.V3_FLAG_MIN_TEST_ACC[ctx.exp]
    for r in ("O", "R", "R2"):
        if logs[r]["test_acc"] < thr:
            fl.append(f"[{exp}] test acc của {r} = {logs[r]['test_acc']:.4f} thấp hơn ngưỡng cờ {thr} (ngưỡng của code)")
    if abs(logs["R"]["test_acc"] - logs["R2"]["test_acc"]) * 100 > C.V3_FLAG_ACC_DIFF:
        fl.append(f"[{exp}] test acc của R và R2 lệch {abs(logs['R']['test_acc'] - logs['R2']['test_acc']) * 100:.2f} điểm "
                  f"(> {C.V3_FLAG_ACC_DIFF})")
    O, R, R2 = (load_logits_F(ctx.dir, r) for r in ("O", "R", "R2"))
    rho = float(spearmanr(kl_full(R, O), kl_full(R2, O))[0])
    if rho < C.V2_CEIL_SPEARMAN_MIN:
        fl.append(f"[{exp}] trần nhiễu Spearman(KL(R||O), KL(R2||O)) = {rho:.3f} < {C.V2_CEIL_SPEARMAN_MIN}: nhãn đáp án nhiễu")
    return fl


def scores_stage(env, ctx, extras):
    """scores.csv, selection, reference.npz, timing_ref.json."""
    import pandas as pd
    from src.scores_v2 import build_scores_v2, save_scores_v2
    from src.unlearn import eval_model, load_model
    from src.train import get_commit
    d = ctx.dir
    df, meta = build_scores_v2(d, ctx.split)
    save_scores_v2(d, df, meta)
    check_scores_columns(df)
    masks, info = make_selection(df, extras)
    save_selection(d, masks, info)
    banner(f"[{ctx.exp}] chọn tập unlearn (θ trên F_cal, báo cáo trên F_test)")
    print(f"  nhãn đáp án (s_main >= {C.V3_NEED_TAU}): {info['label']}")
    for sid in strategy_ids(extras)[1]:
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
    runs = {}
    train_rs = {}
    for spec in train_specs():
        lg = json.load(open(os.path.join(d, "runs", spec.run_id, "log.json")))
        seed = C.MAIN_RUNS[spec.run_id][1] if spec.kind == "main" else spec.seed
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
def execute_unlearn(env, ctx, method, sid, hp, masks, reuse, commit):
    from src.train import get_commit
    from src.unlearn import run_unlearn
    mask = masks[sid]
    d = os.path.join(ctx.dir, "unlearn", method, sid)
    if os.path.exists(os.path.join(d, "DONE")):
        return
    if reuse and try_reuse_unlearn(reuse, ctx.dir, ctx.exp, method, sid, mask, hp, commit):
        return
    env.budget.before("unlearn_" + method)
    os.makedirs(d, exist_ok=True)
    banner(f"[{ctx.exp}/{method}] {sid}: |U|={int(mask.sum())} (F_test: {int((mask & (ctx.split.split == 1)).sum())})")
    seed = int(sid.rsplit("_k", 1)[1]) if "_k" in sid else 0
    t0 = time.time()
    try:
        res = run_unlearn(method, hp, ctx, mask, seed, steps=env.dev_steps, every=env.dev_every)
        np.savez(os.path.join(d, "ckpts.npz"), **{k: res[k] for k in (
            "steps", "test_acc", "retain_acc", "logits_F", "logits_mia_test", "logits_mia_retain", "loss", "train_seconds_cum")})
        np.save(os.path.join(d, "forget_mask.npy"), mask)
        json.dump(dict(method=method, strategy=sid, exp=ctx.exp, n_forget=int(mask.sum()), hp=hp, seconds=res["seconds"],
                       stop_reason=res["stop_reason"], n_ckpt=len(res["steps"]) - 1, commit=get_commit(), dev=C.DEV,
                       gpu=gpu_name(ctx.device), extra=res["extra"]), open(os.path.join(d, "log.json"), "w"), indent=1)
        open(os.path.join(d, "DONE"), "w").close()
    except Exception:
        open(os.path.join(d, "FAILED.txt"), "w").write(traceback.format_exc())
        print(f"run {sid} LỖI, xem {d}/FAILED.txt")
        raise
    env.budget.after("unlearn_" + method, time.time() - t0)
    drop = (res["test_acc"][0] - res["test_acc"][-1]) * 100
    print(f"  xong {sid}: {len(res['steps']) - 1} checkpoint, dừng vì {res['stop_reason']}, TA giảm {drop:.2f} điểm, "
          f"{res['seconds']:.0f}s (train, loại eval)", flush=True)
    if method not in env.method_secs and not C.DEV:
        env.method_secs[method] = res["seconds"]
        print_estimate(env, method)


def print_estimate(env, method):
    from src.evaluate_v3 import run_done
    left = lambda m: sum(1 for e in env.datasets for s in sum(strategy_ids(env.extras), [])             # noqa: E731
                         if not run_done(env.out, e, m, s))
    known = sum(env.method_secs[m] * left(m) for m in env.method_secs)
    unknown = [m for m in C.V3_METHODS if m not in env.method_secs]
    if unknown:
        known += sum(float(np.mean(list(env.method_secs.values()))) * left(m) for m in unknown)
    h = known / 3600
    print(f"[ước lượng] run unlearn đầu tiên của {method}: {env.method_secs[method]:.0f}s. Còn "
          f"{sum(left(m) for m in C.V3_METHODS)} run unlearn: ~{h:.2f} giờ GPU "
          f"({'thô: chưa đo ' + ', '.join(unknown) + '; ' if unknown else ''}chưa tính eval). "
          f"Quota đặt {env.quota:.1f} giờ, 1 phiên ~{C.SESSION_LIMIT_HOURS:.0f} giờ -> {'VƯỢT quota' if h > env.quota else 'trong quota'}. "
          "Spec mục 7: nếu không đủ, giảm theo thứ tự (1 seed R_s, rồi chỉ dataset A) và ghi rõ; đừng bỏ ô sau khi thấy kết quả.",
          flush=True)


def unlearn_stage(env, ctx, hp_all, reuse, commit, first_cell):
    from src.evaluate_v3 import cell_gate
    from src.select_v3 import load_selection
    masks = load_selection(ctx.dir)
    p1, p2, ex = strategy_ids(env.extras)
    for method in C.V3_METHODS:
        if marked(ctx.dir, f"unlearn_{method}"):
            continue
        hp = hp_all[method]
        for sid in p1:
            execute_unlearn(env, ctx, method, sid, hp, masks, reuse, commit)
        if (ctx.exp, method) == first_cell:
            ok, msg = cell_gate(env.out, ctx.exp, method)
            print(("[kiểm tra ô đầu tiên] " if ok else "[CỜ ô đầu tiên] ") + msg)
        for sid in p2 + ex:
            execute_unlearn(env, ctx, method, sid, hp, masks, reuse, commit)
        mark(ctx.dir, f"unlearn_{method}")


# ============================================================================
# Từng dataset, preflight, toàn pipeline
# ============================================================================
def run_dataset(env, exp, hp_all, reuse, commit, first_cell):
    from tests_v2 import check_split_v2
    os.makedirs(os.path.join(env.out, exp), exist_ok=True)
    banner(f"dataset {exp}")
    c2 = env.v2.exp(exp)                                           # tạo hoặc nạp split
    check_split_v2(c2.split, exp)                                  # toàn vẹn: |F|, nhóm, F giao (D \ F) = rỗng, ...
    ctx = make_ctx(env, exp)
    d = ctx.dir
    mark(d, "split")
    train_stage(env, ctx, reuse, commit)
    if not marked(d, "main"):
        mark(d, "main")
        mark(d, "rs")
    if not marked(d, "scores"):
        scores_stage(env, ctx, env.extras)
        mark(d, "scores")
    unlearn_stage(env, ctx, hp_all, reuse, commit, first_cell)


def preflight(env, exp):
    """Smoke 1 bước: mỗi phương pháp chạy 1 bước unlearn từ mô hình khởi tạo ngẫu nhiên; không giữ kết quả."""
    import tempfile
    import torch
    from src.model import ResNet18
    from src.unlearn import run_unlearn
    banner("preflight: 1 bước mỗi phương pháp (không giữ kết quả)")
    c2 = env.v2.exp(exp)
    os.makedirs(os.path.join(env.out, exp), exist_ok=True)
    ctx = make_ctx(env, exp)
    tmp = os.path.join(tempfile.mkdtemp(), "O.pt")
    torch.manual_seed(0)
    torch.save(ResNet18(num_classes=C.V2_NUM_CLASSES, width=C.MODEL_WIDTH).state_dict(), tmp)
    ctx.O_path = tmp
    mask = np.zeros(C.V2_N_F, bool)
    mask[:64] = True
    for m in C.V3_METHODS:
        r = run_unlearn(m, C.V3_HPARAMS[m], ctx, mask, 0, steps=1, every=1)
        assert r["logits_F"].shape == (2, C.V2_N_F, C.V2_NUM_CLASSES) and np.isfinite(r["logits_F"]).all(), m
        print(f"  {m}: ok")
    del c2


def write_resume(out, why, datasets):
    from src.evaluate_v3 import run_done
    lines = ["# RESUME", "", f"Dừng sạch vì: {why}. Run đang chạy đã hoàn tất; kết quả đã ghi trong thư mục này.", "",
             "Cách tiếp tục: lưu output này thành Kaggle Dataset (Save Version, rồi Add Input) và chạy lại cùng lệnh với "
             "`--reuse /kaggle/input/<tên>` (và cùng `--out`). Chỉ các run có cùng commit, split, seed, siêu tham số và tập forget "
             "mới được dùng lại; run khác sẽ train lại.", "", "Việc còn lại:"]
    for ds in datasets:
        d = os.path.join(out, ds)
        for s in ("split", "main", "rs", "scores"):
            if not marked(d, s):
                lines.append(f"- [{ds}] chưa xong bước `{s}`")
        for m in C.V3_METHODS:
            miss = [sid for sid in sum(strategy_ids(False), []) if not run_done(out, ds, m, sid)]
            if miss:
                lines.append(f"- [{ds}/{m}] thiếu {len(miss)} run unlearn: {', '.join(miss[:6])}{'...' if len(miss) > 6 else ''}")
    open(os.path.join(out, "RESUME.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main_pipeline(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="v3")
    ap.add_argument("--datasets", default="A,B")
    ap.add_argument("--out", default="/kaggle/working/v3")
    ap.add_argument("--time-budget-hours", type=float, default=None)
    ap.add_argument("--reuse", default="")
    ap.add_argument("--p2-margin", type=float, default=C.V3_P2_MARGIN, help="biên P2 (đề xuất 0.10; chốt trước khi chạy)")
    ap.add_argument("--extras", action="store_true", help="thêm chiến lược phụ top-m (không thuộc 15 run chính)")
    ap.add_argument("--gpu-quota-hours", type=float, default=C.DEFAULT_GPU_QUOTA_HOURS)
    ap.add_argument("--dev-epochs", type=int, default=0, help="CHỈ MU_DEV: số epoch train")
    ap.add_argument("--dev-steps", type=int, default=0, help="CHỈ MU_DEV: số bước unlearn")
    a = ap.parse_args(argv)
    if (a.dev_epochs or a.dev_steps) and not C.DEV:
        raise SystemExit("--dev-epochs/--dev-steps chỉ dùng với MU_DEV=1 (không dùng cho kết quả thật)")
    datasets = [x.strip() for x in a.datasets.split(",") if x.strip()]
    out = a.out
    if C.DEV and os.path.basename(out.rstrip("/")) != "dev":
        print("!!! MU_DEV=1: dữ liệu giả, mạng hẹp, chỉ kiểm tra pipeline !!!")
        out = os.path.join(out, "dev")
    os.makedirs(out, exist_ok=True)
    from run_v2 import Env, get_device
    from src.train import get_commit
    commit = get_commit()
    print(f"SMOKE = False (v3 chạy thật; chỉ kiểm tra preflight 1 bước ở đầu). commit = {commit}", flush=True)
    env = SimpleNamespace(out=out, datasets=datasets, extras=a.extras, quota=a.gpu_quota_hours, method_secs={},
                          budget=Budget(a.time_budget_hours), dev_steps=a.dev_steps or None,
                          dev_every=max(1, a.dev_steps // 4) if a.dev_steps else None)
    env.v2 = Env(out, False, False, a.gpu_quota_hours)
    env.v2.no_estimate = True
    if a.dev_epochs:
        env.v2.epochs_override = a.dev_epochs
    hp_all = {m: dict(C.V3_HPARAMS[m]) for m in C.V3_METHODS}
    json.dump(dict(hp=hp_all, p2_margin=a.p2_margin, source=HP_SOURCE, commit=commit, gpu=gpu_name(get_device()),
                   ckpt_every=C.V3_CKPT_EVERY, max_ckpt=C.V3_MAX_CKPT, deltas=C.V3_DELTAS),
              open(os.path.join(out, "hparams.json"), "w"), indent=1, ensure_ascii=False)
    import tests_v3
    tests_v3.run_all(device=None)
    reuse = a.reuse or None
    failures, stopped, flags = [], [], []
    first_cell = (datasets[0], C.V3_METHODS[0])
    status = "xong"
    try:
        preflight(env, datasets[0])
        for ds in datasets:
            try:
                run_dataset(env, ds, hp_all, reuse, commit, first_cell)
            except OutOfTime:
                raise
            except (SystemExit, AssertionError) as e:           # lỗi toàn vẹn dữ liệu: dừng dataset này, chạy tiếp dataset còn lại
                msg = f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"
                open(os.path.join(out, f"STOPPED_{ds}.txt"), "w", encoding="utf-8").write(msg)
                stopped.append(ds)
                print(f"\nDỪNG dataset {ds} (lỗi toàn vẹn dữ liệu), xem STOPPED_{ds}.txt; chạy tiếp dataset còn lại.", flush=True)
            except Exception:
                open(os.path.join(out, f"FAILED_{ds}.txt"), "w", encoding="utf-8").write(traceback.format_exc())
                failures.append(ds)
                print(f"\nLỖI dataset {ds}, xem FAILED_{ds}.txt; chạy tiếp dataset còn lại.", flush=True)
    except OutOfTime as e:
        status = f"hết ngân sách thời gian ({a.time_budget_hours} giờ), không bắt đầu thêm run `{e}`"
        write_resume(out, status, datasets)
        print("\n" + status + ". Đã ghi RESUME.md.", flush=True)
    for ds in datasets:
        p = os.path.join(out, ds, "flags.json")
        if os.path.exists(p):
            flags += json.load(open(p))
    flags += [f"dataset {ds}: STOPPED (lỗi toàn vẹn dữ liệu), không có kết quả" for ds in stopped]
    flags += [f"dataset {ds}: lỗi khi chạy, kết quả không đầy đủ" for ds in failures]
    if status != "xong":
        flags.append(f"pipeline dừng sớm: {status}; kết quả chưa đủ")
    try:
        from src.evaluate_v3 import run_evaluation_v3
        run_evaluation_v3(out, datasets=datasets, p2_margin=a.p2_margin, flags=flags, extras=a.extras,
                          n_boot=C.N_BOOT_SMOKE if C.DEV else None)
    except Exception:
        open(os.path.join(out, "FAILED_eval.txt"), "w", encoding="utf-8").write(traceback.format_exc())
        print("Đánh giá lỗi (thường do chưa đủ dữ liệu), xem FAILED_eval.txt", flush=True)
        failures.append("eval")
    banner(f"pipeline v3: {status}. dừng toàn vẹn: {stopped or 'không'}; lỗi: {failures or 'không'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main_pipeline())
