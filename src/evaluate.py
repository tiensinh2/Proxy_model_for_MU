"""Ngưỡng, metric, bootstrap, hình, summary.md (mục 7, 8, 9). Chỉ cần CPU."""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config as C
from .neighbors import proxy_run_id, run_specs
from .scores import (build_scores, load_logits_F, run_dir, run_done, save_scores,
                     score_registry, variants)

GN = C.GROUPS
# 4 nhóm (flip tách theo việc O có nhớ nhãn đã train hay không). Mã: 0 clean, 1 flip_memorized,
# 2 dup, 3 flip_not_memorized. Các câu hỏi theo nhóm flip (Spearman, top 20%) vẫn dùng nhóm flip gộp.
GN4 = ("clean", "flip_memorized", "dup", "flip_not_memorized")
G4_CODE = {n: i for i, n in enumerate(GN4)}


# ============================================================================
# Cơ bản
# ============================================================================
def n_top(q, n):
    """round(q*n/100), làm tròn nửa lên."""
    return int(np.floor(q * n / 100.0 + 0.5))


def top_mask(score, k):
    """Mask top-k theo điểm giảm dần. Mảng đã sắp theo ID nên hoà -> ID nhỏ hơn (sắp ổn định)."""
    m = np.zeros(len(score), bool)
    if k > 0:
        m[np.argsort(-np.asarray(score), kind="stable")[:k]] = True
    return m


def conf_metrics(pos, pred, grp, force_nan=False, group_names=GN4):
    n = len(pos)
    npos, npred = int(pos.sum()), int(pred.sum())
    tp = int((pos & pred).sum())
    fp, fn = npred - tp, npos - tp
    tn = n - tp - fp - fn
    row = dict(n=n, n_pos_main=npos, n_pos_pred=npred, TP=tp, FP=fp, FN=fn, TN=tn,
               base_rate=npos / n)
    for g, name in enumerate(group_names):
        row[f"main_pos_{name}"] = int((pos & (grp == g)).sum())
        row[f"pred_pos_{name}"] = int((pred & (grp == g)).sum())
    flagged = force_nan or npos < C.MIN_POS or npos > n - C.MIN_POS
    row["flagged"] = int(flagged)
    nan = float("nan")
    if flagged:
        row.update(precision=nan, recall=nan, F1=nan, bal_acc=nan)
    else:
        prec = tp / npred if npred else nan
        rec = tp / npos
        f1 = 2 * tp / (2 * tp + fp + fn)
        bal = (rec + tn / (n - npos)) / 2
        row.update(precision=prec, recall=rec, F1=f1, bal_acc=bal)
    return row


# ============================================================================
# Bảng ngưỡng (7a, 7b, 7c)
# ============================================================================
def threshold_rows(meta_row, main, score, masks, grp, kl_scale, group_names=GN4):
    rows = []

    def add(scheme, split, pos, pred, force_nan=False, **kw):
        r = dict(meta_row)
        r.update(scheme=scheme, eval_split=split, tau_main=np.nan, tau_proxy=np.nan,
                 q=np.nan, calib_on="")
        r.update(kw)
        r.update(conf_metrics(pos, pred, grp[masks[split]], force_nan, group_names))
        rows.append(r)

    for split, msk in masks.items():
        m, s = main[msk], score[msk]
        n = len(m)
        # 7b: phân vị, áp q riêng cho từng bên
        for q in C.QS:
            kq = n_top(q, n)
            pos, pred = top_mask(m, kq), top_mask(s, kq)
            add("quantile", split, pos, pred, q=q,
                tau_main=float(m[pos].min()) if kq else np.nan,
                tau_proxy=float(s[pred].min()) if kq else np.nan)
        # 7a: lưới tuyệt đối đủ 9x9 (chỉ điểm cùng thang KL)
        if kl_scale:
            for tm in C.TAUS_ABS:
                pos = m >= tm
                for tp in C.TAUS_ABS:
                    add("abs", split, pos, s >= tp, tau_main=tm, tau_proxy=tp)

    # 7c: chọn tau_proxy trên F_cal (F1 cao nhất), báo cáo trên F_test
    cal, test = masks["cal"], masks["test"]
    keys = ([("tau_main", t) for t in C.TAUS_ABS] if kl_scale else []) + \
           [("q", q) for q in C.QS]
    for typ, val in keys:
        def posof(m):
            return (m >= val) if typ == "tau_main" else top_mask(m, n_top(val, len(m)))

        mc, sc = main[cal], score[cal]
        pos_c = posof(mc)
        npc = int(pos_c.sum())
        tp_star = np.nan
        if C.MIN_POS <= npc <= len(mc) - C.MIN_POS:
            cand = np.unique(sc)                                   # mọi giá trị điểm trên F_cal
            pred = sc[None, :] >= cand[:, None]
            tps = (pred & pos_c[None, :]).sum(1)
            f1 = 2 * tps / (pred.sum(1) + npc)
            tp_star = cand[np.where(f1 == f1.max())[0][-1]]        # hoà F1 -> tau lớn nhất
        for split in ("cal", "test"):
            msk = masks[split]
            m, s = main[msk], score[msk]
            pos = posof(m)
            pred = (s >= tp_star) if not np.isnan(tp_star) else np.zeros(len(s), bool)
            kw = dict(tau_proxy=tp_star, calib_on=typ)
            kw["tau_main" if typ == "tau_main" else "q"] = val
            add("calibrated", split, pos, pred, force_nan=np.isnan(tp_star), **kw)
    return rows


# ============================================================================
# Metric không phụ thuộc ngưỡng, vector hoá theo (R, n) để bootstrap
# ============================================================================
def _rank(X, inc):
    """Hạng trung bình (1-based) trong nhóm `inc`; mẫu ngoài nhóm có hạng 0."""
    Xm = np.where(inc, X, -np.inf)
    r = rankdata(Xm, axis=1)
    n_ex = (~inc).sum(1, keepdims=True)
    return np.where(inc, r - n_ex, 0.0)


def _spearman(X, M, inc):
    rx, rm = _rank(X, inc), _rank(M, inc)
    n = inc.sum(1, keepdims=True)
    mu = (n + 1) / 2.0
    dx = np.where(inc, rx - mu, 0.0)
    dm = np.where(inc, rm - mu, 0.0)
    with np.errstate(all="ignore"):
        return (dx * dm).sum(1) / np.sqrt((dx ** 2).sum(1) * (dm ** 2).sum(1))


def _auroc(X, pos, inc):
    r = _rank(X, inc)
    npos = pos.sum(1).astype(float)
    nneg = inc.sum(1) - npos
    with np.errstate(all="ignore"):
        a = (np.where(pos, r, 0).sum(1) - npos * (npos + 1) / 2) / (npos * nneg)
    a[(npos == 0) | (nneg == 0)] = np.nan
    return a


def _auprc(X, pos, inc):
    """Average precision; hoà được giải theo vị trí (ổn định)."""
    Xm = np.where(inc, X, -np.inf)
    order = np.argsort(-Xm, axis=1, kind="stable")
    rel = np.take_along_axis(pos, order, axis=1).astype(float)
    cum = np.cumsum(rel, axis=1)
    prec = cum / np.arange(1, X.shape[1] + 1)[None, :]
    npos = pos.sum(1).astype(float)
    with np.errstate(all="ignore"):
        ap = (prec * rel).sum(1) / npos
    ap[npos == 0] = np.nan
    return ap


def _topk(X, inc, K):
    """Mask top-K (K theo từng hàng) trong nhóm inc."""
    R, n = X.shape
    Xm = np.where(inc, X, -np.inf)
    order = np.argsort(-Xm, axis=1, kind="stable")
    pos = np.empty_like(order)
    np.put_along_axis(pos, order, np.broadcast_to(np.arange(n), (R, n)), axis=1)
    return (pos < np.asarray(K)[:, None]) & inc


def metrics_batch(X, M, G, MEM=None):
    """X: điểm phụ, M: điểm chính, G: mã nhóm (0 clean, 1 flip, 2 dup), MEM: flip có được O nhớ không;
    đều (R, n). Trả dict tên -> (R,)."""
    R, n = X.shape
    if MEM is None:
        MEM = np.ones((R, n), bool)
    allm = np.ones((R, n), bool)
    out = {}
    for gi, name in [(None, "all")] + [(i, GN[i]) for i in range(3)]:
        inc = allm if gi is None else (G == gi)
        out[f"spearman_{name}"] = _spearman(X, M, inc)
    for K in C.P_AT_K:
        Kr = np.full(R, K)
        out[f"p_at_{K}"] = (_topk(X, allm, Kr) & _topk(M, allm, Kr)).sum(1) / K
    for q in C.QS:
        K = n_top(q, n)
        Kr = np.full(R, K)
        tx, tm = _topk(X, allm, Kr), _topk(M, allm, Kr)
        out[f"prec_q{q}"] = (tx & tm).sum(1) / K
        out[f"auroc_q{q}"] = _auroc(X, tm, allm)
        out[f"auprc_q{q}"] = _auprc(X, tm, allm)
    for tau in C.TAUS_ABS:
        pos = M >= tau
        npos = pos.sum(1)
        bad = (npos < C.MIN_POS) | (npos > n - C.MIN_POS)
        for nm, fn in (("auroc", _auroc), ("auprc", _auprc)):
            v = fn(X, pos, allm)
            v[bad] = np.nan
            out[f"{nm}_tau{tau:g}"] = v
    # AUROC theo ground truth "flip là dương": chỉ tính trên flip_memorized (O đoán đúng nhãn đã train)
    # so với dup. flip_not_memorized báo riêng (KL thấp ở đó là kết quả đúng, không phải lỗi phương pháp).
    fm, fn = (G == 1) & MEM, (G == 1) & ~MEM
    out["auroc_flip_dup"] = _auroc(X, fm, fm | (G == 2))
    out["auroc_flipnm_dup"] = _auroc(X, fn, fn | (G == 2))
    out["auroc_flip_dup_allflip"] = _auroc(X, G == 1, (G == 1) | (G == 2))   # định nghĩa cũ, để tham chiếu
    for gi in (0, 1):                                  # câu hỏi phụ: top 20% trong từng nhóm
        inc = G == gi
        K = np.floor(C.PRIMARY_Q * inc.sum(1) / 100.0 + 0.5).astype(int)
        v = (_topk(X, inc, K) & _topk(M, inc, K)).sum(1) / np.maximum(K, 1)
        out[f"prec_top20_{GN[gi]}"] = v
    return out


def run_bootstrap(df, reg, n_boot, seed=C.BOOT_SEED):
    """Mọi điểm dùng chung một bộ chỉ số resample -> hiệu số ghép cặp hợp lệ.
    Hàng 0 là ước lượng điểm (không resample)."""
    n = len(df)
    rng = np.random.default_rng(seed)
    idx = np.vstack([np.arange(n), rng.integers(0, n, size=(n_boot, n))])
    grp = df["group"].map({g: i for i, g in enumerate(GN)}).to_numpy()
    G = grp[idx]
    MEM = (df["flip_memorized"].fillna(0).to_numpy() == 1)[idx]
    entries = [(r["name"], df[r["name"]].to_numpy(), df["s_main"].to_numpy()) for r in reg]
    entries.append(("noise_ceiling", df["kl_R2O"].to_numpy(), df["kl_RO"].to_numpy()))
    entries.append(("s_main", df["s_main"].to_numpy(), df["s_main"].to_numpy()))
    store = {}
    for name, s, m in entries:
        res = metrics_batch(s[idx], m[idx], G, MEM)
        for k, v in res.items():
            store[(name, k)] = v
    return store


def ci_of(arr):
    b = arr[1:]
    b = b[~np.isnan(b)]
    if len(b) < 10:
        return np.nan, np.nan
    lo, hi = np.percentile(b, C.CI)
    return float(lo), float(hi)


DIFF_METRICS = ("prec_q20", "p_at_25", "spearman_all", "auroc_flip_dup", "auroc_q20")


def pair_list(names):
    names = set(names)
    P = []

    def add(a, b, tag):
        if a in names and b in names:
            P.append((a, b, tag))

    for k in C.KS:
        add(f"s_proxy_nn_k{k}", f"s_proxy_rand_k{k}", "primary: nn vs rand")
        add(f"s_proxy_nn_k{k}", f"s_knn_k{k}", "primary: proxy nn vs s_knn")
        add(f"s_proxy_nn_k{k}", "s_conf_O", "primary: proxy nn vs s_conf_O")
        for fam in ("hybrid", "rs"):
            add(f"s_{fam}_nn_k{k}", f"s_{fam}_rand_k{k}", f"{fam}: nn vs rand")
        for mode in ("nn", "rand"):
            add(f"s_proxy_{mode}_k{k}", f"s_rs_{mode}_k{k}", f"secondary: proxy vs s_rs ({mode})")
    mk = C.MIX_K
    for mode in C.MIX_MODES:
        add(f"s_proxy_{mode}_k{mk}", f"s_rs_{mode}_k{mk}", f"secondary: proxy vs s_rs ({mode})")
    for fam in ("proxy", "hybrid", "rs"):
        add(f"s_{fam}_mix_k{mk}", f"s_{fam}_rand2_k{mk}", f"explore: mix vs rand2 ({fam})")
        for k in C.KS:
            add(f"s_{fam}_mix_k{mk}", f"s_{fam}_nn_k{k}", f"explore: mix vs nn k{k} ({fam})")
        add(f"s_{fam}_nn_k10_e200", f"s_{fam}_nn_k10_s0", f"explore: 200 vs 50 epoch, seed 0 ({fam})")
    return P


def ranking_rows(store, reg, pairs):
    info = {r["name"]: r for r in reg}
    rows = []
    names = sorted({n for n, _ in store})
    for name in names:
        r0 = info.get(name, {})
        for (nm, metric), arr in store.items():
            if nm != name:
                continue
            lo, hi = ci_of(arr)
            rows.append(dict(row_type="metric", score_name=name, vs_score="", metric=metric,
                             family=r0.get("family", ""), mode=r0.get("mode", ""),
                             k=r0.get("k", ""), point=float(arr[0]), ci_lo=lo, ci_hi=hi,
                             n_boot=len(arr) - 1, tag=""))
    for a, b, tag in pairs:
        for metric in DIFF_METRICS:
            A, B = store[(a, metric)], store[(b, metric)]
            d = A - B
            lo, hi = ci_of(d)
            rows.append(dict(row_type="diff", score_name=a, vs_score=b, metric=metric,
                             family=info[a]["family"], mode=info[a]["mode"], k=info[a]["k"],
                             point=float(d[0]), ci_lo=lo, ci_hi=hi, n_boot=len(d) - 1, tag=tag))
    # tỉ lệ so với trần nhiễu (precision ở q = 20)
    if ("noise_ceiling", "prec_q20") in store:
        C_ = store[("noise_ceiling", "prec_q20")]
        for r in reg:
            if r["family"] == "proxy" and (r["name"], "prec_q20") in store:
                with np.errstate(all="ignore"):
                    ratio = store[(r["name"], "prec_q20")] / C_
                lo, hi = ci_of(ratio)
                rows.append(dict(row_type="ratio", score_name=r["name"], vs_score="noise_ceiling",
                                 metric="prec_q20", family=r["family"], mode=r["mode"], k=r["k"],
                                 point=float(ratio[0]), ci_lo=lo, ci_hi=hi,
                                 n_boot=len(ratio) - 1, tag="primary: ratio to noise ceiling"))
    return pd.DataFrame(rows)


# ============================================================================
# Log của run, chi phí
# ============================================================================
def load_logs(out):
    logs = {}
    for s in run_specs():
        p = os.path.join(run_dir(out, s.run_id), "log.json")
        if run_done(out, s.run_id) and os.path.exists(p):
            with open(p) as fh:
                logs[s.run_id] = json.load(fh)
    return logs


def runs_summary(out, logs):
    rows = []
    for s in run_specs():
        lg = logs.get(s.run_id)
        failed = os.path.exists(os.path.join(run_dir(out, s.run_id), "FAILED.txt"))
        rows.append(dict(
            run_id=s.run_id, status="done" if lg else ("failed" if failed else "missing"),
            n_train=lg["n_train"] if lg else np.nan, epochs=lg["hparams"]["epochs"] if lg else np.nan,
            test_acc=lg["test_acc"] if lg else np.nan, acc_F=lg["acc_F"] if lg else np.nan,
            train_seconds=lg["train_seconds"] if lg else np.nan,
            commit=lg["commit"] if lg else ""))
    return pd.DataFrame(rows)


def cost_table(logs, meta):
    """proxy: (t_Rs + t_Os) / t_R; hybrid và rs: t_Rs / t_R (trung bình theo seed)."""
    rows = []
    if "R" not in logs:
        return pd.DataFrame(columns=["variant", "family", "cost"])
    tR = logs["R"]["train_seconds"]
    for vname, vm in meta["variants"].items():
        rs_t, os_t = [], []
        for s in vm["seeds_used"]:
            a = logs.get(proxy_run_id("R", vm["mode"], vm["k"], s, vm["epochs"]))
            b = logs.get(proxy_run_id("O", vm["mode"], vm["k"], s, vm["epochs"]))
            if a and b:
                rs_t.append(a["train_seconds"])
                os_t.append(b["train_seconds"])
        if not rs_t:
            continue
        rows.append(dict(variant=vname, family="proxy", cost=float(np.mean(np.add(rs_t, os_t)) / tR)))
        rows.append(dict(variant=vname, family="hybrid", cost=float(np.mean(rs_t) / tR)))
        rows.append(dict(variant=vname, family="rs", cost=float(np.mean(rs_t) / tR)))
    return pd.DataFrame(rows)


# ============================================================================
# Hình
# ============================================================================
def make_figures(out, df, reg, thr, rank, cost, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    colors = {"clean": "tab:blue", "flip_memorized": "tab:red", "dup": "tab:green",
              "flip_not_memorized": "tab:orange"}
    eps = 1e-6
    names = {r["name"] for r in reg}

    # (1) histogram s_main theo nhóm
    fig, ax = plt.subplots(figsize=(6, 4))
    v = np.maximum(df["s_main"].to_numpy(), eps)
    bins = np.logspace(np.log10(v.min()), np.log10(v.max()), 30)
    for g in GN4:
        if (df.group4 == g).any():
            ax.hist(np.maximum(df.loc[df.group4 == g, "s_main"], eps), bins=bins, alpha=0.55,
                    label=g, color=colors[g])
    ax.set_xscale("log")
    ax.set_xlabel("s_main (nats)")
    ax.set_ylabel("số mẫu")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_hist_s_main.png"), dpi=130)
    plt.close(fig)

    # (2) scatter s_main với s_proxy / s_hybrid theo k
    rows_def = [("proxy", "nn"), ("hybrid", "nn"), ("proxy", "rand"), ("hybrid", "rand")]
    fig, axes = plt.subplots(4, 3, figsize=(11, 13), squeeze=False)
    for i, (fam, mode) in enumerate(rows_def):
        for j, k in enumerate(C.KS):
            ax = axes[i][j]
            nm = f"s_{fam}_{mode}_k{k}"
            if nm not in names:
                ax.axis("off")
                continue
            for g in GN4:
                d = df[df.group4 == g]
                ax.scatter(np.maximum(d["s_main"], eps), np.maximum(d[nm], eps), s=10, alpha=0.7,
                           color=colors[g], label=g)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(nm, fontsize=9)
            ax.set_xlabel("s_main")
            ax.set_ylabel(fam)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_scatter.png"), dpi=110)
    plt.close(fig)

    # (3) heatmap F1 trên lưới tau_main x tau_proxy (toàn F)
    targets = [f"s_proxy_nn_k{k}" for k in C.KS if f"s_proxy_nn_k{k}" in names] + ["noise_ceiling"]
    fig, axes = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 4.4), squeeze=False)
    taus = list(C.TAUS_ABS)
    for ax, nm in zip(axes[0], targets):
        d = thr[(thr.score_name == nm) & (thr.scheme == "abs") & (thr.eval_split == "all")]
        mat = np.full((len(taus), len(taus)), np.nan)
        for _, r in d.iterrows():
            mat[taus.index(r.tau_main), taus.index(r.tau_proxy)] = r.F1
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis", origin="lower")
        ax.set_xticks(range(len(taus)))
        ax.set_xticklabels([f"{t:g}" for t in taus], fontsize=7)
        ax.set_yticks(range(len(taus)))
        ax.set_yticklabels([f"{t:g}" for t in taus], fontsize=7)
        ax.set_xlabel("tau_proxy")
        ax.set_ylabel("tau_main")
        ax.set_title(f"F1: {nm}", fontsize=9)
        for a in range(len(taus)):
            for b in range(len(taus)):
                if not np.isnan(mat[a, b]):
                    ax.text(b, a, f"{mat[a, b]:.2f}", ha="center", va="center", fontsize=5,
                            color="w" if mat[a, b] < 0.6 else "k")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_heatmap_f1.png"), dpi=120)
    plt.close(fig)

    # (4) precision/recall theo q
    def lines_for(k):
        L = [("proxy nn", f"s_proxy_nn_k{k}"), ("proxy rand", f"s_proxy_rand_k{k}"),
             ("s_rs nn", f"s_rs_nn_k{k}"), ("s_knn", f"s_knn_k{k}"), ("s_conf_O", "s_conf_O"),
             ("trần nhiễu", "noise_ceiling")]
        have = names | {"noise_ceiling"}
        return [(lb, nm) for lb, nm in L if nm in have]

    fig, axes = plt.subplots(2, len(C.KS), figsize=(5 * len(C.KS), 8), squeeze=False)
    for j, k in enumerate(C.KS):
        for lb, nm in lines_for(k):
            d = thr[(thr.score_name == nm) & (thr.scheme == "quantile") & (thr.eval_split == "all")]
            d = d.sort_values("q")
            axes[0][j].plot(d.q, d.precision, marker="o", label=lb)
            c = thr[(thr.score_name == nm) & (thr.scheme == "calibrated") &
                    (thr.calib_on == "q") & (thr.eval_split == "test")].sort_values("q")
            line, = axes[1][j].plot(c.q, c.precision, marker="o", label=lb)
            axes[1][j].plot(c.q, c.recall, marker="x", ls="--", color=line.get_color())
        axes[0][j].set_title(f"k={k}: precision (= recall) theo q, toàn F", fontsize=9)
        axes[1][j].set_title(f"k={k}: calibrated trên F_cal, F_test\n(liền: precision, đứt: recall)",
                             fontsize=9)
        for i in range(2):
            axes[i][j].set_xlabel("q (%)")
            axes[i][j].set_ylim(0, 1.02)
        axes[0][j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_precision_recall_q.png"), dpi=110)
    plt.close(fig)

    # (5) AUROC và precision@50 theo chi phí
    if len(cost):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        mk = {"proxy": "o", "hybrid": "s", "rs": "^"}
        mc = {"nn": "tab:red", "rand": "tab:gray", "mix": "tab:purple", "rand2": "tab:brown"}
        for ax, (metric, ylabel) in zip(axes, (("auroc_q20", "AUROC (q=20)"),
                                              ("p_at_50", "precision@50"))):
            for r in reg:
                if r["family"] not in mk or not r["variant"]:
                    continue
                c = cost[(cost.variant == r["variant"]) & (cost.family == r["family"])]
                y = rank[(rank.row_type == "metric") & (rank.score_name == r["name"]) &
                         (rank.metric == metric)]
                if c.empty or y.empty:
                    continue
                ax.scatter(c.cost.iloc[0], y.point.iloc[0], marker=mk[r["family"]],
                           color=mc.get(r["mode"], "k"), s=40)
                ax.annotate(r["variant"].replace("_", " "), (c.cost.iloc[0], y.point.iloc[0]),
                            fontsize=5, xytext=(2, 2), textcoords="offset points")
            ax.axvline(C.PRIMARY_MAX_COST, color="k", ls=":", lw=1)
            ax.set_xlabel("chi phí / một lần retrain R")
            ax.set_ylabel(ylabel)
        from matplotlib.lines import Line2D
        h = [Line2D([], [], marker=m, ls="", color="k", label=f) for f, m in mk.items()] + \
            [Line2D([], [], marker="o", ls="", color=c, label=m) for m, c in mc.items()]
        axes[1].legend(handles=h, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig5_quality_vs_cost.png"), dpi=120)
        plt.close(fig)


# ============================================================================
# summary.md (chỉ số liệu đã chạy)
# ============================================================================
def _f(x, nd=3):
    return "NaN" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _pt(rank, name, metric, row_type="metric", vs=""):
    d = rank[(rank.row_type == row_type) & (rank.score_name == name) & (rank.metric == metric) &
             (rank.vs_score == vs)]
    return None if d.empty else d.iloc[0]


def _fmt(r, nd=3):
    return "n/a" if r is None else f"{_f(r.point, nd)} [{_f(r.ci_lo, nd)}, {_f(r.ci_hi, nd)}]"


def write_summary(out, df, meta, reg, rank, cost, runs_df, logs, flags):
    L = []
    L.append("# Summary\n")
    L.append("Chỉ gồm số liệu đã chạy. Mọi giá trị do code tính ra từ `scores.csv`; không có số điền tay.\n")
    if flags.get("smoke"):
        L.append("> **SMOKE**: 1 epoch mỗi run, số liệu chỉ để kiểm tra pipeline, KHÔNG dùng làm kết quả.\n")
    if flags.get("dev"):
        L.append("> **DEV**: ảnh giả, mạng hẹp. Số liệu KHÔNG có giá trị khoa học.\n")
    commits = sorted({lg["commit"] for lg in logs.values()})
    L.append(f"- commit của các run: {', '.join(commits) if commits else 'không có run'}")
    if len(commits) > 1:
        L.append("- **CẢNH BÁO: các run đến từ nhiều commit khác nhau; so sánh có thể không hợp lệ.**")
    if any(c.endswith("+dirty") or c == "unknown" for c in commits):
        L.append("- **CẢNH BÁO: có run chạy từ code chưa commit hoặc không rõ commit.**")
    L.append("")

    st = runs_df.status.value_counts().to_dict()
    L.append(f"## Trạng thái run\n\nxong {st.get('done', 0)}/53, thiếu {st.get('missing', 0)}, "
             f"lỗi {st.get('failed', 0)}.")
    bad = runs_df[runs_df.status != "done"]
    if len(bad):
        L.append("\nChưa có: " + ", ".join(f"`{r.run_id}` ({r.status})" for r in bad.itertuples()))
    inc = [f"`{k}` (seed dùng: {v['seeds_used']}/{v['seeds_expected']})"
           for k, v in meta["variants"].items() if not v["complete"]]
    if inc:
        L.append("\nBiến thể chưa đủ seed (kết quả chỉ mang tính tạm): " + ", ".join(inc))
    L.append("")

    if "s_main" not in df:
        L.append("Thiếu O, R hoặc R2 nên chưa tính được điểm.\n")
        _w(out, L)
        return

    # ---- model chính
    L.append("## Model chính\n")
    L.append("| run | test acc | acc trên F (train_label) | giây |\n|---|---|---|---|")
    for rid in ("O", "R", "R2"):
        lg = logs.get(rid)
        if lg:
            L.append(f"| {rid} | {_f(lg['test_acc'], 4)} | {_f(lg['acc_F'], 4)} | {lg['train_seconds']:.0f} |")
    L.append("\nNhóm flip được tách theo O: `flip_memorized` (O đoán đúng nhãn đã train) và "
             "`flip_not_memorized`. AUROC flip vs dup chỉ tính trên flip_memorized; "
             "flip_not_memorized báo riêng, KL thấp ở đó là kết quả đúng, không phải lỗi của phương pháp.\n")
    L.append("| nhóm | số mẫu | s_main mean | s_main median |\n|---|---|---|---|")
    gm = df.groupby("group4")["s_main"].agg(["count", "mean", "median"])
    for g in GN4:
        if g in gm.index:
            L.append(f"| {g} | {int(gm.loc[g, 'count'])} | {_f(gm.loc[g, 'mean'])} | {_f(gm.loc[g, 'median'])} |")
    L.append("")

    # ---- tiêu chí chính
    L.append("## Tiêu chí chính (chốt trước): q = 20 (top 50), toàn F, s_proxy mode nn\n")
    L.append("Điều kiện: (a) precision >= 70% trần nhiễu; (b) hơn rand cùng k, s_knn, s_conf_O với CI "
             "của hiệu số không chứa 0 (cận dưới > 0); (c) chi phí <= 30%. "
             "Spec không chốt k cho tiêu chí chính nên báo cả ba k, KHÔNG chọn k đẹp nhất.\n")
    L.append("| k | precision@50 | trần nhiễu | tỉ lệ | (a) | hiệu số vs rand | vs s_knn | vs s_conf_O | (b) | chi phí | (c) | kết luận |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    ceil = _pt(rank, "noise_ceiling", "prec_q20")
    for k in C.KS:
        nm = f"s_proxy_nn_k{k}"
        v = meta["variants"].get(f"nn_k{k}")
        if v is None:
            continue
        p = _pt(rank, nm, "prec_q20")
        ra = _pt(rank, nm, "prec_q20", "ratio", "noise_ceiling")
        d1 = _pt(rank, nm, "prec_q20", "diff", f"s_proxy_rand_k{k}")
        d2 = _pt(rank, nm, "prec_q20", "diff", f"s_knn_k{k}")
        d3 = _pt(rank, nm, "prec_q20", "diff", "s_conf_O")
        cst = cost[(cost.variant == f"nn_k{k}") & (cost.family == "proxy")]
        cval = float(cst.cost.iloc[0]) if len(cst) else np.nan
        a_ok = ra is not None and ra.point >= C.PRIMARY_RATIO_TO_CEILING
        b_ok = all(d is not None and d.ci_lo > 0 for d in (d1, d2, d3))
        c_ok = (not np.isnan(cval)) and cval <= C.PRIMARY_MAX_COST
        concl = "ĐẠT" if (a_ok and b_ok and c_ok) else "KHÔNG ĐẠT"
        if not v["complete"]:
            concl += " (chưa đủ seed)"
        L.append(f"| {k} | {_fmt(p)} | {_fmt(ceil)} | {_fmt(ra, 2)} | {'ok' if a_ok else 'no'} | "
                 f"{_fmt(d1)} | {_fmt(d2)} | {_fmt(d3)} | {'ok' if b_ok else 'no'} | "
                 f"{_f(cval, 3)} | {'ok' if c_ok else 'no'} | {concl} |")
    L.append("\nTrần nhiễu dùng KL(R||O) làm \"chính\" và KL(R2||O) làm \"dự đoán\"; s_main là trung bình "
             "hai cái nên trần này thiên thấp so với mốc s_main.\n")

    # ---- bảng chỉ số toàn bộ điểm
    L.append("## Chỉ số theo điểm (toàn F; khám phá)\n")
    L.append("| điểm | Spearman | P@25 | P@50 | AUROC q20 | AUROC flip_mem vs dup | AUROC flip_not_mem vs dup |\n|---|---|---|---|---|---|---|")
    for r in reg + [dict(name="noise_ceiling")]:
        n_ = r["name"]
        L.append(f"| {n_} | {_fmt(_pt(rank, n_, 'spearman_all'), 2)} | {_fmt(_pt(rank, n_, 'p_at_25'), 2)} | "
                 f"{_fmt(_pt(rank, n_, 'p_at_50'), 2)} | {_fmt(_pt(rank, n_, 'auroc_q20'), 2)} | "
                 f"{_fmt(_pt(rank, n_, 'auroc_flip_dup'), 2)} | "
                 f"{_fmt(_pt(rank, n_, 'auroc_flipnm_dup'), 2)} |")
    L.append("")

    # ---- câu hỏi phụ
    L.append("## Câu hỏi phụ (chốt trước)\n")
    L.append("1) s_proxy có hơn s_rs cùng mode, k không? (hiệu số precision@50; CI chứa 0 hoặc âm: chưa có "
             "bằng chứng cần train Os)\n")
    L.append("| mode | k | hiệu số s_proxy - s_rs | kết luận |\n|---|---|---|---|")
    for mode, ks in (("nn", C.KS), ("rand", C.KS), ("mix", (C.MIX_K,)), ("rand2", (C.MIX_K,))):
        for k in ks:
            d = _pt(rank, f"s_proxy_{mode}_k{k}", "prec_q20", "diff", f"s_rs_{mode}_k{k}")
            if d is None:
                continue
            L.append(f"| {mode} | {k} | {_fmt(d)} | {'hơn' if d.ci_lo > 0 else 'chưa có bằng chứng'} |")
    L.append("\n2) Trong riêng nhóm flip và clean, thứ hạng theo s_conf_O khác s_main đến đâu:\n")
    L.append("| nhóm | Spearman | precision top 20% |\n|---|---|---|")
    for g in ("clean", "flip"):
        L.append(f"| {g} | {_fmt(_pt(rank, 's_conf_O', f'spearman_{g}'), 2)} | "
                 f"{_fmt(_pt(rank, 's_conf_O', f'prec_top20_{g}'), 2)} |")
    L.append("")

    # ---- khám phá: mix, e200
    L.append("## Phân tích khám phá (không dùng làm kết luận chính)\n")
    L.append("### mix và rand2 (k = 10), hiệu số precision@50\n")
    L.append("| so sánh | họ điểm | hiệu số [CI 95%] |\n|---|---|---|")
    for r in rank[(rank.row_type == "diff") & (rank.metric == "prec_q20") &
                  rank.tag.str.startswith("explore: mix")].itertuples():
        L.append(f"| {r.score_name} - {r.vs_score} | {r.family} | {_fmt(r)} |")
    L.append("\n### 200 epoch so với 50 epoch (cùng seed 0, một seed nên chỉ là tín hiệu)\n")
    L.append("| họ điểm | test acc Rs (50) | test acc Rs (200) | Spearman 50 -> 200 | P@50 50 -> 200 |\n|---|---|---|---|---|")
    a50 = logs.get(proxy_run_id("R", "nn", 10, 0, 50))
    a200 = logs.get(proxy_run_id("R", "nn", 10, 0, C.EPOCHS_LONG))
    for fam in ("proxy", "hybrid", "rs"):
        n50, n200 = f"s_{fam}_nn_k10_s0", f"s_{fam}_nn_k10_e200"
        if n50 not in set(df.columns) or n200 not in set(df.columns):
            continue
        L.append(f"| {fam} | {_f(a50['test_acc'], 4) if a50 else 'n/a'} | "
                 f"{_f(a200['test_acc'], 4) if a200 else 'n/a'} | "
                 f"{_f(_pt(rank, n50, 'spearman_all').point, 2)} -> {_f(_pt(rank, n200, 'spearman_all').point, 2)} | "
                 f"{_f(_pt(rank, n50, 'p_at_50').point, 2)} -> {_f(_pt(rank, n200, 'p_at_50').point, 2)} |")
    L.append("")

    # ---- chi phí
    L.append("## Chi phí (so với thời gian train của R)\n")
    L.append("| biến thể | s_proxy | s_hybrid | s_rs |\n|---|---|---|---|")
    for vname in meta["variants"]:
        row = {f: cost[(cost.variant == vname) & (cost.family == f)] for f in ("proxy", "hybrid", "rs")}
        L.append(f"| {vname} | " + " | ".join(_f(float(row[f].cost.iloc[0]), 3) if len(row[f]) else "n/a"
                                           for f in ("proxy", "hybrid", "rs")) + " |")
    L.append("\nThời gian đo trên GPU của từng phiên Kaggle nên chi phí là xấp xỉ.\n")

    L.append("## Giới hạn (mục 12)\n")
    L.append("- O đã thấy F và được dùng để chọn láng giềng.\n- Recipe model phụ (batch, lr, số bước) khác model chính.\n"
             "- Một forget set, một dataset, một kiến trúc; F_test chỉ 125 mẫu nên khoảng tin cậy rộng, "
             "nhất là ở ngưỡng cao.\n- cuDNN không đảm bảo tái lập từng bit.\n")
    _w(out, L)


def _w(out, lines):
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ============================================================================
# Điểm vào
# ============================================================================
def run_evaluation(out, smoke=False):
    from .data import load_split
    split = load_split(os.path.join(out, "split.npz"))
    df, meta = build_scores(out, split)
    save_scores(out, df, meta)
    logs = load_logs(out)
    runs_df = runs_summary(out, logs)
    runs_df.to_csv(os.path.join(out, "runs_summary.csv"), index=False)
    flags = dict(smoke=smoke, dev=C.DEV)
    if "s_main" not in df:
        write_summary(out, df, meta, [], pd.DataFrame(), pd.DataFrame(), runs_df, logs, flags)
        print("Thiếu O/R/R2: chỉ ghi runs_summary.csv và summary.md")
        return

    reg = score_registry(df, meta)
    masks = {"all": np.ones(len(df), bool), "cal": (split.split == 0), "test": (split.split == 1)}
    grp = df["group4"].map(G4_CODE).to_numpy()

    thr_rows = []
    for r in reg:
        base = dict(score_name=r["name"], mode=r["mode"], k=r["k"], main_def="s_main")
        thr_rows += threshold_rows(base, df["s_main"].to_numpy(), df[r["name"]].to_numpy(),
                                   masks, grp, r["kl_scale"])
    base = dict(score_name="noise_ceiling", mode="", k=0, main_def="KL(R||O)")
    thr_rows += threshold_rows(base, df["kl_RO"].to_numpy(), df["kl_R2O"].to_numpy(), masks, grp, True)
    thr = pd.DataFrame(thr_rows)
    thr.to_csv(os.path.join(out, "results_thresholds.csv"), index=False)

    n_boot = C.N_BOOT_SMOKE if smoke else C.N_BOOT
    print(f"bootstrap {n_boot} lần ...", flush=True)
    store = run_bootstrap(df, reg, n_boot)
    pairs = pair_list([r["name"] for r in reg])
    rank = ranking_rows(store, reg, pairs)
    rank.to_csv(os.path.join(out, "results_ranking.csv"), index=False)

    cost = cost_table(logs, meta)
    cost.to_csv(os.path.join(out, "cost.csv"), index=False)
    make_figures(out, df, reg, thr, rank, cost, os.path.join(out, "figures"))
    write_summary(out, df, meta, reg, rank, cost, runs_df, logs, flags)
    print("Đã ghi results_thresholds.csv, results_ranking.csv, runs_summary.csv, cost.csv, "
          "figures/, summary.md")
