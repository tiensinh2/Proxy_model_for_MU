"""v3: tìm siêu tham số bằng Optuna (mục 3c). Chỉ chạy trên A, forget set 0, chiến lược ALL, seed 0.

Không dùng R, R2, s_main, test acc hay F_test. Hàm mục tiêu (tối thiểu hóa) = min của `fa_cal` (forget acc trên F_cal theo
y_train) trên các checkpoint có `rdrop` (độ giảm acc trên `tune_retain_idx`, so với O) <= 2 điểm; giá trị tại bước 0 là forget acc
của O. Trial NaN trả forget acc của O và gắn `nan = True`. Quên nhiều nhất trong ngân sách utility 2 điểm.
"""
import json
import math
import os
import subprocess
import sys
import time
import warnings

import numpy as np

from . import config as C

SPACE = dict(neggrad=dict(lr=(1e-6, 1e-3), clip_norm=(0.1, 10.0)),
             scrub=dict(lr=(1e-5, 1e-3), clip_norm=(0.1, 10.0)),
             salun=dict(lr=(1e-4, 3e-2)))


def import_optuna():
    try:
        import optuna
    except ImportError:
        print("cài optuna ...", flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "optuna", "-q"])
        except subprocess.CalledProcessError:              # môi trường quản lý bởi hệ điều hành (PEP 668)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "optuna", "-q", "--break-system-packages"])
        import optuna
    warnings.filterwarnings("ignore", module="optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna


def build_hp(method, p):
    """Đầy đủ siêu tham số từ phần Optuna chọn (p) cộng phần cố định."""
    if method == "neggrad":
        return dict(lr=p["lr"], momentum=p["momentum"], weight_decay=0.0, clip_norm=p["clip_norm"],
                    forget_bs=int(p["forget_bs"]), max_steps=int(p["max_steps"]))
    if method == "scrub":
        return dict(lr=p["lr"], momentum=0.9, weight_decay=5e-4, T=float(p["T"]), alpha=float(p["alpha"]),
                    gamma=float(p["gamma"]), clip_norm=p["clip_norm"], max_iters=int(p["max_iters"]),
                    forget_bs=64, retain_bs=128)
    if method == "salun":
        return dict(lr=p["lr"], momentum=0.9, weight_decay=5e-4, ratio=float(p["ratio"]), forget_bs=64,
                    retain_bs=128, max_steps=int(p["max_steps"]))
    raise ValueError(method)


def sample_params(method, trial, bounds):
    b = bounds[method]
    p = dict(lr=trial.suggest_float("lr", *b["lr"], log=True))
    if method == "neggrad":
        p["momentum"] = trial.suggest_categorical("momentum", [0.0, 0.9])
        p["clip_norm"] = trial.suggest_float("clip_norm", *b["clip_norm"], log=True)
        p["forget_bs"] = trial.suggest_categorical("forget_bs", [32, 64, 128])
        p["max_steps"] = trial.suggest_categorical("max_steps", [100, 300, 1000])
    elif method == "scrub":
        p["alpha"] = trial.suggest_categorical("alpha", [0.1, 0.5, 1.0])
        p["gamma"] = trial.suggest_categorical("gamma", [0.5, 0.99])
        p["T"] = trial.suggest_categorical("T", [2.0, 4.0])
        p["clip_norm"] = trial.suggest_float("clip_norm", *b["clip_norm"], log=True)
        p["max_iters"] = trial.suggest_categorical("max_iters", [100, 300, 600])
    else:
        p["ratio"] = trial.suggest_categorical("ratio", [0.3, 0.5, 0.7])
        p["max_steps"] = trial.suggest_categorical("max_steps", [100, 300, 600])
    return p


def boundary_hits(method, params, bounds):
    """Tham số liên tục nằm trong V3_TUNE_BOUNDARY của khoảng log gần biên: {tên: 'low'|'high'}."""
    hits = {}
    for name, (lo, hi) in bounds[method].items():
        x = params[name]
        pos = (math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo))
        if pos < C.V3_TUNE_BOUNDARY:
            hits[name] = "low"
        elif pos > 1 - C.V3_TUNE_BOUNDARY:
            hits[name] = "high"
    return hits


def extend_bounds(bounds, method, hits):
    """Mở biên một lần: phía chạm biên nới 10 lần."""
    nb = {m: dict(v) for m, v in bounds.items()}
    for name, side in hits.items():
        lo, hi = nb[method][name]
        nb[method][name] = (lo / 10, hi) if side == "low" else (lo, hi * 10)
    return nb


class Tuner:
    """Dữ liệu và hàm đánh giá cho tuning: forget acc trên F_cal và retain acc trên 2,000 mẫu cố định của tune_retain_idx."""

    def __init__(self, ctx, out_dir, dev_steps=None):
        import torch
        from .unlearn import load_model
        self.ctx, self.dev_steps = ctx, dev_steps
        split, dev = ctx.split, ctx.device
        p = os.path.join(out_dir, "tune_retain_idx.npy")
        if not os.path.exists(p):
            retain_eval = np.load(os.path.join(ctx.dir, "retain_eval.npy"))
            rest = np.setdiff1d(split.D_r_ids, retain_eval)
            rng = np.random.default_rng(np.random.SeedSequence([C.SPLIT_SEED, 101]))
            pick = rng.choice(rest, size=C.V3_TUNE_RETAIN_N, replace=False)
            np.save(p, np.sort(pick))
            np.save(os.path.join(out_dir, "tune_eval_idx.npy"), np.sort(pick[:C.V3_TUNE_EVAL_N]))
        self.tune_idx = np.load(p)
        self.eval_idx = np.load(os.path.join(out_dir, "tune_eval_idx.npy"))
        assert np.intersect1d(self.tune_idx, np.load(os.path.join(ctx.dir, "retain_eval.npy"))).size == 0, \
            "tune_retain_idx không được giao retain_eval"
        self.cal_pos = np.where(split.split == 0)[0]
        self.mask_all = np.ones(len(split.F_ids), bool)
        self.eval_ids_t = torch.as_tensor(self.eval_idx, device=dev)
        self.cal_ids_t = ctx.data.F_ids[torch.as_tensor(self.cal_pos, device=dev)]
        self.eval_fn = self._make_eval()
        m = load_model(ctx.O_path, dev)
        ev0 = self.eval_fn(m)
        del m
        self.fa0, self.ret0 = ev0["fa_cal"], ev0["retain_acc"]

    def _make_eval(self):
        import torch
        from .data import predict
        ctx = self.ctx
        d, dev = ctx.data, ctx.device
        use_amp = dev.type == "cuda"
        y_cal = d.train_label[self.cal_ids_t].cpu().numpy()

        def eval_fn(model):
            model.eval()
            with torch.no_grad():
                lf = predict(model, d, d.X[self.cal_ids_t])
                finite = bool(np.isfinite(lf).all())
                fa = float((lf.argmax(1) == y_cal).mean()) if finite else float("nan")
                ids, correct = self.eval_ids_t, 0
                for s in range(0, len(ids), 1000):
                    b = ids[s:s + 1000]
                    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        lg = model(d.eval_input(d.X[b]))
                    correct += int((lg.float().argmax(1) == d.train_label[b]).sum())
            return dict(fa_cal=fa, retain_acc=correct / len(ids), finite=finite)
        return eval_fn

    def run_trial(self, method, hp, seed, trial=None):
        from .unlearn import run_unlearn, total_steps_of
        best = dict(v=self.fa0, step=0)
        curve = [(0, self.fa0, 0.0)]

        def on_ckpt(step, ev, cks):
            rdrop = (cks[0]["retain_acc"] - ev["retain_acc"]) * 100
            curve.append((step, ev["fa_cal"], rdrop))
            if rdrop <= C.V3_TUNE_RDROP_BUDGET and ev["fa_cal"] < best["v"]:      # chặt "<": hòa thì giữ bước nhỏ hơn
                best.update(v=ev["fa_cal"], step=step)
            if trial is not None:
                trial.report(best["v"], step=len(cks) - 1)
                if rdrop > C.V3_TUNE_PRUNE_RDROP:
                    return "pruned_rdrop"
                if trial.should_prune():
                    return "pruned_median"
            return None
        total = total_steps_of(method, hp)
        if self.dev_steps:
            total = min(total, self.dev_steps)
        t0 = time.perf_counter()
        res = run_unlearn(method, hp, self.ctx, self.mask_all, seed, total_steps=total, eval_fn=self.eval_fn,
                          on_ckpt=on_ckpt)
        nan = res["stop_reason"] == "nan"
        return dict(value=self.fa0 if nan else best["v"], best_step=best["step"], nan=nan, stop=res["stop_reason"],
                    curve=curve, seconds=time.perf_counter() - t0)


def _finished(study):
    return [t for t in study.trials if t.state.is_finished()]


def _read_time(path):
    return json.load(open(path))["seconds"] if os.path.exists(path) else 0.0


def optimize_study(optuna, method, tuner, out, name, bounds, n_total, t_total, budget_left_s, seed):
    """Chạy tiếp một study (storage sqlite, load_if_exists). Trả (study, đã đủ trial hoặc đủ thời gian)."""
    storage = f"sqlite:///{os.path.join(out, f'optuna_{method}.db')}"
    study = optuna.create_study(study_name=name, direction="minimize", storage=storage, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=seed + 1000 * 0, multivariate=True,
                                                                   n_startup_trials=C.V3_TUNE_STARTUP),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10))
    tpath = os.path.join(out, f"optuna_time_{name}.json")
    spent = _read_time(tpath)
    done = len(_finished(study))
    # chạy tiếp: đổi seed của sampler theo số trial đã xong để không lặp lại các đề xuất khởi đầu
    study.sampler = optuna.samplers.TPESampler(seed=seed + done, multivariate=True, n_startup_trials=C.V3_TUNE_STARTUP)
    n_left, t_left = n_total - done, t_total - spent
    timeout = min(t_left, budget_left_s)

    def objective(trial):
        p = sample_params(method, trial, bounds)
        hp = build_hp(method, p)
        r = tuner.run_trial(method, hp, 0, trial)
        trial.set_user_attr("nan", bool(r["nan"]))
        trial.set_user_attr("best_step", int(r["best_step"]))
        trial.set_user_attr("stop", r["stop"])
        trial.set_user_attr("seconds", float(r["seconds"]))
        if r["stop"].startswith("pruned"):
            raise optuna.TrialPruned()
        return float(r["value"])
    if n_left > 0 and timeout > 0:
        t0 = time.perf_counter()
        study.optimize(objective, n_trials=n_left, timeout=timeout)
        spent += time.perf_counter() - t0
        json.dump(dict(seconds=spent), open(tpath, "w"))
    done = len(_finished(study))
    complete = done >= n_total or spent >= t_total - 1
    return study, complete, spent


def trials_table(study):
    rows = []
    for t in study.trials:
        r = dict(study=study.study_name, number=t.number, state=t.state.name, value=t.value,
                 nan=bool(t.user_attrs.get("nan", False)), best_step=t.user_attrs.get("best_step"),
                 stop=t.user_attrs.get("stop"), seconds=t.user_attrs.get("seconds"))
        r.update({f"param_{k}": v for k, v in t.params.items()})
        rows.append(r)
    return rows


def tune_method(method, tuner, out, budget_left_fn, dev_trials=None):
    """Optuna cho một phương pháp rồi chọn bộ cuối (top-5 x 3 seed). Trả dict kết quả; status in
    {'ok', 'incomplete', 'failed'}; 'incomplete' nghĩa là hết ngân sách thời gian, chạy tiếp được nhờ sqlite."""
    import pandas as pd
    optuna = import_optuna()
    cfg = C.V3_OPTUNA[method]
    n_total = dev_trials or cfg["n"]
    t_total = cfg["minutes"] * 60.0 if not dev_trials else 600.0
    bounds = {m: dict(v) for m, v in SPACE.items()}
    rpath = os.path.join(out, f"tune_result_{method}.json")
    if os.path.exists(rpath):
        return json.load(open(rpath))
    margin = C.V3_BUDGET_MIN_REMAINING_MIN * 60
    study, complete, spent = optimize_study(optuna, method, tuner, out, method, bounds, n_total, t_total,
                                            budget_left_fn() - margin, seed=0)
    if not complete:
        return dict(method=method, status="incomplete", n_finished=len(_finished(study)), spent=spent)
    studies = [study]
    fin = _finished(study)
    nan_frac = float(np.mean([t.user_attrs.get("nan", False) for t in fin])) if fin else 1.0
    cands = [t for t in study.trials if t.state.name == "COMPLETE" and not t.user_attrs.get("nan", False)]
    ext = dict(done=False, hits={})
    ext_path = os.path.join(out, f"optuna_ext_{method}.json")
    if cands:
        best = min(cands, key=lambda t: (t.value, t.user_attrs.get("best_step", 1e9)))
        hits = boundary_hits(method, best.params, bounds)
        if os.path.exists(ext_path):
            ext = json.load(open(ext_path))
        elif hits:
            ext = dict(done=True, hits=hits, bounds={m: {k: list(v) for k, v in d.items()} for m, d in
                                                      extend_bounds(bounds, method, hits).items()})
            json.dump(ext, open(ext_path, "w"))
        if ext["done"]:
            nb = {m: {k: tuple(v) for k, v in d.items()} for m, d in ext["bounds"].items()}
            study2, complete2, spent2 = optimize_study(optuna, method, tuner, out, f"{method}_ext", nb, max(1, n_total // 2),
                                                       t_total / 2, budget_left_fn() - margin, seed=1)
            if not complete2:
                return dict(method=method, status="incomplete", n_finished=len(_finished(study2)), spent=spent + spent2)
            studies.append(study2)
            spent += spent2
    rows = [r for s in studies for r in trials_table(s)]
    pd.DataFrame(rows).to_csv(os.path.join(out, f"optuna_trials_{method}.csv"), index=False)
    fin_all = [t for s in studies for t in _finished(s)]
    nan_frac = float(np.mean([t.user_attrs.get("nan", False) for t in fin_all])) if fin_all else 1.0
    comp = [t for s in studies for t in s.trials if t.state.name == "COMPLETE" and not t.user_attrs.get("nan", False)]
    comp.sort(key=lambda t: (t.value, t.user_attrs.get("best_step", 1e9)))
    result = dict(method=method, n_trials=len(fin_all), n_complete=len(comp), nan_frac=nan_frac, fa0=tuner.fa0,
                  boundary=ext, spent_optuna=spent)
    t0 = time.perf_counter()
    top = []
    for t in comp[:C.V3_TUNE_TOP_K]:                     # top-5: chạy lại mỗi bộ với 3 seed trên ALL (A)
        hp = build_hp(method, t.params)
        runs = [tuner.run_trial(method, hp, s) for s in C.V3_TUNE_SEEDS]
        vals = [r["value"] for r in runs]
        top.append(dict(params=t.params, hp=hp, trial_value=t.value, seed_values=vals, mean=float(np.mean(vals)),
                        std=float(np.std(vals)), any_nan=any(r["nan"] for r in runs),
                        best_steps=[r["best_step"] for r in runs], curve=runs[0]["curve"]))
    result["rerun_seconds"] = time.perf_counter() - t0
    valid = [c for c in top if not c["any_nan"]]
    if valid:
        chosen = min(valid, key=lambda c: (c["mean"], float(np.mean(c["best_steps"]))))
        result.update(hp=chosen["hp"], best_value=chosen["trial_value"], value_mean=chosen["mean"],
                      value_std=chosen["std"], seed_values=chosen["seed_values"], rerun_table=[
                          {k: v for k, v in c.items() if k != "curve"} for c in top])
        pd.DataFrame(chosen["curve"], columns=["step", "fa_cal", "rdrop_points"]).to_csv(
            os.path.join(out, f"tune_curve_{method}.csv"), index=False)
    gain = tuner.fa0 - (result.get("value_mean", tuner.fa0))
    result["gain"] = gain
    reasons = []
    if nan_frac > C.V3_TUNE_NAN_MAX_FRAC:
        reasons.append(f"tỉ lệ trial NaN {nan_frac:.2f} > {C.V3_TUNE_NAN_MAX_FRAC}")
    if not valid:
        reasons.append("không có bộ nào trong top-5 chạy đủ 3 seed mà không NaN")
    elif gain < C.V3_TUNE_MIN_GAIN:
        reasons.append(f"bộ tốt nhất chỉ hạ forget acc F_cal {gain * 100:.1f} điểm (< {C.V3_TUNE_MIN_GAIN * 100:.0f})")
    result["status"] = "failed" if reasons else "ok"
    result["failure_reasons"] = reasons
    json.dump(result, open(rpath, "w"), indent=1, default=float)
    return result
