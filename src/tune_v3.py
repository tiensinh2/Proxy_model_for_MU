"""v3: tìm siêu tham số bằng Optuna (mục 3c). Chỉ chạy trên A, forget set 0, chiến lược ALL, seed 0.

Tuning có dùng R (như các benchmark), chạy trên ALL ở A, seed 0, rồi đóng băng.
Hàm mục tiêu (tối thiểu hóa) = min Avg Gap tới R (|ΔUA| trên F_cal, |ΔRA| trên tune_retain_idx, |ΔTA| trên tune_test_idx,
|ΔMIA|) trên các checkpoint có TA giảm <= 5 điểm so với O (ràng buộc cứng).
Trial NaN trả Avg Gap của O và gắn `nan = True`. Pruner chỉ cắt khi NaN hoặc TA giảm > 15 điểm.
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
from .metrics_v3 import mia_efficacy
from .scores import kl_full

SPACE = dict(neggrad=dict(lr=(1e-6, 1e-3), clip_norm=(0.05, 5.0)),
             scrub=dict(lr=(1e-5, 1e-3), clip_norm=(0.5, 50.0)),
             salun=dict(lr=(1e-6, 1e-3), clip_norm=(0.1, 10.0)))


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
    bn_mode = p.get("bn_mode", "eval")
    if method == "neggrad":
        return dict(bn_mode=bn_mode, lr=float(p["lr"]), momentum=float(p["momentum"]), weight_decay=0.0,
                    clip_norm=float(p["clip_norm"]), forget_bs=int(p["forget_bs"]), max_steps=int(p["max_steps"]))
    if method == "scrub":
        return dict(bn_mode=bn_mode, lr=float(p["lr"]), momentum=0.9, weight_decay=5e-4, T=float(p["T"]),
                    alpha=float(p["alpha"]), gamma=float(p["gamma"]), clip_norm=float(p["clip_norm"]),
                    max_iters=int(p["max_iters"]), forget_bs=64, retain_bs=128)
    if method == "salun":
        return dict(bn_mode=bn_mode, lr=float(p["lr"]), momentum=0.9, weight_decay=5e-4, ratio=float(p["ratio"]),
                    clip_norm=float(p["clip_norm"]), forget_bs=64, retain_bs=128, max_steps=int(p["max_steps"]))
    raise ValueError(method)


def default_params(method):
    """Cấu hình mặc định của REGUN (trial đầu tiên làm baseline)."""
    if method == "neggrad":
        return dict(bn_mode="eval", lr=1e-5, momentum=0.0, clip_norm=1.0, forget_bs=64, max_steps=100)
    if method == "scrub":
        return dict(bn_mode="eval", lr=1e-4, alpha=0.5, gamma=0.99, T=4.0, clip_norm=1.0, max_iters=100)
    if method == "salun":
        return dict(bn_mode="eval", lr=1e-3, ratio=0.5, clip_norm=1.0, max_steps=100)
    raise ValueError(method)


def sample_params(method, trial, bounds):
    b = bounds[method]
    p = dict(bn_mode=trial.suggest_categorical("bn_mode", ["train", "eval"]),
             lr=trial.suggest_float("lr", *b["lr"], log=True))
    if method == "neggrad":
        p["momentum"] = trial.suggest_categorical("momentum", [0.0, 0.9])
        p["clip_norm"] = trial.suggest_float("clip_norm", *b["clip_norm"], log=True)
        p["forget_bs"] = trial.suggest_categorical("forget_bs", [32, 64, 128])
        p["max_steps"] = trial.suggest_categorical("max_steps", [100, 300, 1000])
    elif method == "scrub":
        p["alpha"] = trial.suggest_categorical("alpha", [0.01, 0.03, 0.1, 0.5])
        p["gamma"] = trial.suggest_categorical("gamma", [0.5, 0.99])
        p["T"] = trial.suggest_categorical("T", [2.0, 4.0])
        p["clip_norm"] = trial.suggest_float("clip_norm", *b["clip_norm"], log=True)
        p["max_iters"] = trial.suggest_categorical("max_iters", [100, 300, 600])
    else:
        p["ratio"] = trial.suggest_categorical("ratio", [0.3, 0.5, 0.7])
        p["clip_norm"] = trial.suggest_float("clip_norm", *b["clip_norm"], log=True)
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


def run_diagnostics(ctx, out_dir):
    """Chẩn đoán trước Optuna (5 phút, in vào diag.md):
    (1) NegGrad trên ALL với lr mặc định cũ (1e-2): in loss, norm gradient và retain acc mỗi bước;
    (2) lr = 0 nhưng forward ở chế độ train 50 bước, đo retain acc (nếu tụt thì BN là nguyên nhân)."""
    import torch
    import torch.nn.functional as F
    from .data import predict
    from .unlearn import load_model

    p_diag = os.path.join(out_dir, "diag.md")
    if os.path.exists(p_diag):
        return
    d, dev = ctx.data, ctx.device
    split = ctx.split
    retain_eval = np.load(os.path.join(ctx.dir, "retain_eval.npy"))
    ret_ids_t = torch.as_tensor(retain_eval, device=dev)
    use_amp = dev.type == "cuda"

    def get_ra(m):
        m.eval()
        correct = 0
        with torch.no_grad():
            for s in range(0, len(ret_ids_t), 1000):
                b = ret_ids_t[s:s + 1000]
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    lg = m(d.eval_input(d.X[b]))
                correct += int((lg.float().argmax(1) == d.train_label[b]).sum())
        return correct / len(ret_ids_t)

    lines = ["# Chẩn đoán trước Optuna (diag.md)\n",
             "## (1) NegGrad trên ALL với lr mặc định cũ (lr=1e-2, không clip)\n",
             "| bước | loss | grad_norm | retain_acc |",
             "|---|---|---|---|"]
    m1 = load_model(ctx.O_path, dev)
    opt1 = torch.optim.SGD(m1.parameters(), lr=1e-2, momentum=0.0)
    gen = torch.Generator(device=dev).manual_seed(0)
    f_ids = d.F_ids
    f_lab = d.train_label[f_ids]
    ra0 = get_ra(m1)
    lines.append(f"| 0 | n/a | n/a | {ra0:.4f} |")
    for step in range(1, 51):
        m1.train()
        perm = torch.randperm(len(f_ids), generator=gen, device=dev)[:64]
        loss = -F.cross_entropy(m1(d.train_input(f_ids[perm], gen)).float(), f_lab[perm])
        if not torch.isfinite(loss):
            lines.append(f"| {step} | NaN | n/a | NaN |")
            break
        opt1.zero_grad()
        loss.backward()
        gnorm = float(torch.norm(torch.stack([p.grad.norm() for p in m1.parameters() if p.grad is not None])))
        opt1.step()
        if step in (1, 2, 3, 4, 5, 10, 20, 30, 40, 50):
            ra = get_ra(m1)
            lines.append(f"| {step} | {loss.item():.4f} | {gnorm:.4f} | {ra:.4f} |")
    del m1

    lines += ["\n## (2) lr = 0, forward ở chế độ train 50 bước (kiểm tra BN drift)\n",
              "| bước | retain_acc |",
              "|---|---|"]
    m2 = load_model(ctx.O_path, dev)
    ra_start = get_ra(m2)
    lines.append(f"| 0 | {ra_start:.4f} |")
    for step in range(1, 51):
        m2.train()
        perm = torch.randperm(len(ctx.retain_ids_t), generator=gen, device=dev)[:128]
        with torch.no_grad():
            _ = m2(d.train_input(ctx.retain_ids_t[perm], gen))
        if step in (1, 5, 10, 25, 50):
            ra_step = get_ra(m2)
            lines.append(f"| {step} | {ra_step:.4f} |")
    del m2
    lines.append("")
    with open(p_diag, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


class Tuner:
    """Dữ liệu và hàm đánh giá cho tuning theo Avg Gap tới R (|ΔUA| trên F_cal, |ΔRA| trên tune_retain_idx,
    |ΔTA| trên tune_test_idx, |ΔMIA|)."""

    def __init__(self, ctx, out_dir, dev_steps=None):
        import torch
        from .unlearn import load_model
        self.ctx, self.dev_steps = ctx, dev_steps
        split, dev = ctx.split, ctx.device
        p_ret = os.path.join(out_dir, "tune_retain_idx.npy")
        p_test = os.path.join(out_dir, "tune_test_idx.npy")
        if not os.path.exists(p_ret) or not os.path.exists(p_test):
            retain_eval = np.load(os.path.join(ctx.dir, "retain_eval.npy"))
            rest = np.setdiff1d(split.D_r_ids, retain_eval)
            rng = np.random.default_rng(np.random.SeedSequence([C.SPLIT_SEED, 101]))
            pick_ret = rng.choice(rest, size=C.V3_TUNE_RETAIN_N, replace=False)
            np.save(p_ret, np.sort(pick_ret))
            rng_t = np.random.default_rng(np.random.SeedSequence([C.SPLIT_SEED, 81]))
            n_te = int(ctx.data.Xte.shape[0])
            pick_test = rng_t.choice(n_te, size=C.V3_TUNE_TEST_N, replace=False)
            np.save(p_test, np.sort(pick_test))

        self.tune_retain_idx = np.load(p_ret)
        self.tune_test_idx = np.load(p_test)
        self.cal_pos = np.where(split.split == 0)[0]
        self.mask_all = np.ones(len(split.F_ids), bool)
        self.retain_ids_t = torch.as_tensor(self.tune_retain_idx, device=dev)
        self.test_ids_t = torch.as_tensor(self.tune_test_idx, device=dev)
        self.cal_ids_t = ctx.data.F_ids[torch.as_tensor(self.cal_pos, device=dev)]

        # Nạp logits R trên F_cal làm reference
        m_R = load_model(os.path.join(ctx.dir, "runs", "R", "model.pt"), dev)
        self.eval_fn = self._make_eval(m_R)
        ev_R = self.eval_fn(m_R)
        self.ua_R, self.ra_R, self.ta_R, self.mia_R = ev_R["ua"], ev_R["ra"], ev_R["ta"], ev_R["mia"]
        self.logits_R_cal = ev_R["logits_F_cal"]
        del m_R

        m_O = load_model(ctx.O_path, dev)
        ev_O = self.eval_fn(m_O)
        del m_O
        self.ua_O, self.ra_O, self.ta_O, self.mia_O = ev_O["ua"], ev_O["ra"], ev_O["ta"], ev_O["mia"]
        self.ta0 = self.ta_O
        self.avg_gap_O = float(np.mean([abs(self.ua_O - self.ua_R), abs(self.ra_O - self.ra_R),
                                         abs(self.ta_O - self.ta_R), abs(self.mia_O - self.mia_R)]))
        self.kl0 = float(ev_O["kl"])

    def _make_eval(self, ref_model_R=None):
        import torch
        from .data import predict
        ctx = self.ctx
        d, dev = ctx.data, ctx.device
        use_amp = dev.type == "cuda"
        y_cal = d.train_label[self.cal_ids_t].cpu().numpy()
        y_test = d.yte[self.test_ids_t].cpu().numpy()

        if ref_model_R is not None:
            with torch.no_grad():
                l_R_cal = predict(ref_model_R, d, d.X[self.cal_ids_t])
        else:
            l_R_cal = None

        def eval_fn(model):
            model.eval()
            with torch.no_grad():
                lf_cal = predict(model, d, d.X[self.cal_ids_t])
                finite = bool(np.isfinite(lf_cal).all())
                ua = float((lf_cal.argmax(1) == y_cal).mean()) if finite else float("nan")

                ids_ret = self.retain_ids_t
                correct_ret = 0
                for s in range(0, len(ids_ret), 1000):
                    b = ids_ret[s:s + 1000]
                    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        lg = model(d.eval_input(d.X[b]))
                    correct_ret += int((lg.float().argmax(1) == d.train_label[b]).sum())
                ra = correct_ret / len(ids_ret)

                ids_te = self.test_ids_t
                correct_te = 0
                for s in range(0, len(ids_te), 1000):
                    b = ids_te[s:s + 1000]
                    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        lg = model(d.eval_input(d.Xte[b]))
                    correct_te += int((lg.float().argmax(1) == d.yte[b]).sum())
                ta = correct_te / len(ids_te)

                l_mia_t = predict(model, d, d.Xte[ctx.mia_test_idx_t])
                l_mia_r = predict(model, d, d.X[ctx.mia_retain_idx_t])
                mia = mia_efficacy(l_mia_r, l_mia_t, lf_cal) if finite else float("nan")

                ref_l = l_R_cal if l_R_cal is not None else getattr(self, "logits_R_cal", lf_cal)
                kl = float(kl_full(ref_l, lf_cal).mean()) if finite else float("nan")

            return dict(ua=ua, ra=ra, ta=ta, mia=mia, kl=kl, retain_acc=ra, test_acc=ta, logits_F_cal=lf_cal,
                        logits_mia_test=l_mia_t, logits_mia_retain=l_mia_r, finite=finite)
        return eval_fn

    def run_trial(self, method, hp, seed, trial=None):
        from .unlearn import run_unlearn, total_steps_of
        best = dict(v=self.avg_gap_O, step=0, kl=self.kl0)
        curve = [(0, self.avg_gap_O, 0.0, self.kl0)]

        def on_ckpt(step, ev, cks):
            test_drop = (self.ta0 - ev["ta"]) * 100
            avg_gap = float(np.mean([abs(ev["ua"] - self.ua_R), abs(ev["ra"] - self.ra_R),
                                     abs(ev["ta"] - self.ta_R), abs(ev["mia"] - self.mia_R)]))
            curve.append((step, avg_gap, test_drop, ev["kl"]))
            if test_drop <= C.V3_TUNE_TA_DROP_HARD_LIMIT and avg_gap < best["v"]:
                best.update(v=avg_gap, step=step, kl=ev["kl"])
            if trial is not None:
                trial.report(best["v"], step=len(cks) - 1)
                if test_drop > C.V3_TUNE_PRUNE_DROP:
                    return "pruned_ta_drop"
            return None

        total = total_steps_of(method, hp)
        if self.dev_steps:
            total = min(total, self.dev_steps)
        t0 = time.perf_counter()
        res = run_unlearn(method, hp, self.ctx, self.mask_all, seed, total_steps=total, eval_fn=self.eval_fn,
                          on_ckpt=on_ckpt)
        nan = res["stop_reason"] == "nan"
        return dict(value=self.avg_gap_O if nan else best["v"], best_step=best["step"], kl=best["kl"],
                    nan=nan, stop=res["stop_reason"], curve=curve, seconds=time.perf_counter() - t0)


def t_star_of(best_steps):
    """T* của một phương pháp (mục 5) = trung vị của best_step trên các seed chạy lại ALL (A) của bộ hparams đã chọn."""
    return int(np.median([int(x) for x in best_steps]))


def derive_t_star(result):
    """T* từ một tune_result_<method>.json đã có (cho hparams.json đã đóng băng trước khi có T*): lấy `t_star` nếu có,
    nếu không thì tìm bộ được chọn trong `rerun_table` theo `hp` và lấy trung vị best_steps. None nếu không tìm được."""
    if "t_star" in result:
        return int(result["t_star"])
    if "best_steps" in result:
        return t_star_of(result["best_steps"])
    for row in result.get("rerun_table", []):
        if row.get("hp") == result.get("hp") and row.get("best_steps"):
            return t_star_of(row["best_steps"])
    return None


def _finished(study):
    return [t for t in study.trials if t.state.is_finished()]


def _read_time(path):
    return json.load(open(path))["seconds"] if os.path.exists(path) else 0.0


def optimize_study(optuna, method, tuner, out, name, bounds, n_total, t_total, budget_left_s, seed):
    """Chạy tiếp một study (storage sqlite, load_if_exists). Trả (study, đã đủ trial hoặc đủ thời gian)."""
    storage = f"sqlite:///{os.path.join(out, f'optuna_{method}.db')}"
    study = optuna.create_study(study_name=name, direction="minimize", storage=storage, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True,
                                                                   n_startup_trials=C.V3_TUNE_STARTUP),
                                pruner=optuna.pruners.NopPruner())
    if len(study.trials) == 0:
        try:
            study.enqueue_trial(default_params(method))
        except Exception:
            pass
    tpath = os.path.join(out, f"optuna_time_{name}.json")
    spent = _read_time(tpath)
    done = len(_finished(study))
    study.sampler = optuna.samplers.TPESampler(seed=seed + done, multivariate=True, n_startup_trials=C.V3_TUNE_STARTUP)
    n_left, t_left = n_total - done, t_total - spent
    timeout = min(t_left, budget_left_s)

    def objective(trial):
        p = sample_params(method, trial, bounds)
        hp = build_hp(method, p)
        r = tuner.run_trial(method, hp, 0, trial)
        trial.set_user_attr("nan", bool(r["nan"]))
        trial.set_user_attr("best_step", int(r["best_step"]))
        trial.set_user_attr("kl_cal", float(r["kl"]))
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
                 kl_cal=t.user_attrs.get("kl_cal"), stop=t.user_attrs.get("stop"),
                 seconds=t.user_attrs.get("seconds"))
        r.update({f"param_{k}": v for k, v in t.params.items()})
        rows.append(r)
    return rows


def tune_method(method, tuner, out, budget_left_fn, dev_trials=None):
    """Optuna cho một phương pháp rồi chọn bộ cuối (top-5 x 3 seed). Trả dict kết quả; status in
    {'ok', 'incomplete', 'failed'}."""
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
    result = dict(method=method, n_trials=len(fin_all), n_complete=len(comp), nan_frac=nan_frac,
                  avg_gap_O=tuner.avg_gap_O, boundary=ext, spent_optuna=spent)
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
                       value_std=chosen["std"], seed_values=chosen["seed_values"],
                       best_steps=[int(x) for x in chosen["best_steps"]],
                       t_star=t_star_of(chosen["best_steps"]), rerun_table=[
                           {k: v for k, v in c.items() if k != "curve"} for c in top])
        pd.DataFrame(chosen["curve"], columns=["step", "avg_gap", "test_drop", "kl_cal"]).to_csv(
            os.path.join(out, f"tune_curve_{method}.csv"), index=False)

    gain_ratio = (tuner.avg_gap_O - result.get("value_mean", tuner.avg_gap_O)) / max(tuner.avg_gap_O, 1e-12)
    result["gain_ratio"] = gain_ratio
    reasons = []
    if nan_frac > C.V3_TUNE_NAN_MAX_FRAC:
        reasons.append(f"tỉ lệ trial NaN {nan_frac:.2f} > {C.V3_TUNE_NAN_MAX_FRAC}")
    if not valid:
        reasons.append("không có bộ nào trong top-5 chạy đủ 3 seed mà không NaN")
    elif gain_ratio < C.V3_TUNE_MIN_GAIN_RATIO:
        reasons.append(f"bộ tốt nhất chỉ giảm Avg Gap {gain_ratio * 100:.1f}% so với O (< {C.V3_TUNE_MIN_GAIN_RATIO * 100:.0f}%)")
    if valid and result.get("t_star", 0) <= 0:
        reasons.append(f"T* = {result.get('t_star')} (trung vị best_step trên 3 seed chạy lại): không có checkpoint nào tốt hơn O, "
                       "không có mốc để đánh giá (mục 5)")
    result["status"] = "failed" if reasons else "ok"
    result["failure_reasons"] = reasons
    json.dump(result, open(rpath, "w"), indent=1, default=float)
    return result
