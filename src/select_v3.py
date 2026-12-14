"""v3.1: chọn tập unlearn theo TOP q% CỐ ĐỊNH của F (mục 2), không dùng R hay R2 ở khâu chọn. Chỉ cần CPU, đọc scores.csv của v2.

n = ceil(q * |F|); mọi chiến lược chọn mẫu chọn ĐÚNG n mẫu của cả F (nên RAND khớp chính xác kích thước). Nhãn "cần quên"
(s_main >= 0.5, tính từ R và R2) chỉ dùng để ĐÁNH GIÁ chất lượng chọn (precision, AUROC, AUPRC trên F_test), không tham gia chọn.
"""
import json
import math
import os
import re

import numpy as np
from scipy.stats import rankdata

from . import config as C


def _stop(msg):
    print("\nDỪNG VÀ BÁO: " + msg, flush=True)
    raise SystemExit(4)


def parse_extras(extras):
    """`extras`: False/None/True (không có nghĩa gì thêm) hoặc tuple/set tên từ {'same_epoch', 'q80'} -> (same_epoch, q_extra)."""
    if isinstance(extras, bool) or extras is None:
        return False, False
    ex = set(extras)
    return "same_epoch" in ex, "q80" in ex


def qpct(q):
    """0.4 -> 40 (khoá ổn định trong tên chiến lược)."""
    return int(round(float(q) * 100))


def q_list(method, exp, extras=False):
    """Các q chạy cho (phương pháp, dataset) (mục 7): NegGrad và SalUn: cả A và B với {20, 40, 60}%; SCRUB: A với {20, 40, 60}%,
    B chỉ q chính 40%. q = 80% (extras 'q80') thêm cho B, trừ SCRUB."""
    _, q_extra = parse_extras(extras)
    if method == "scrub" and exp == "B":
        return tuple(C.V3_Q_SCRUB_B)
    qs = tuple(C.V3_Q_LIST)
    if q_extra and exp == "B" and method != "scrub":
        qs = qs + tuple(C.V3_Q_B_EXTRA)
    return qs


def all_qs(extras=False):
    """Mọi q mà make_selection dựng sẵn tập (không phụ thuộc phương pháp)."""
    _, q_extra = parse_extras(extras)
    return tuple(C.V3_Q_LIST) + (tuple(C.V3_Q_B_EXTRA) if q_extra else ())


def n_select(q, n_f):
    return int(math.ceil(round(float(q) * n_f, 9)))


# Thứ tự chiến lược (mục 2, 7): ALL một lần (3 seed, không phụ thuộc q); với mỗi q: s_rs (3), s_hybrid (3), conf_O (3), RAND (3).
# ORACLE đã bỏ ở v3.1. Pha 1 = ALL, pha 2 = các chiến lược chọn mẫu, pha 3 = biến thể phụ (ALL cùng số epoch với --same-epoch).
def strategy_ids(method=None, exp=None, extras=False):
    same_epoch, _ = parse_extras(extras)
    ks = C.V3_SEEDS
    qs = q_list(method, exp, extras) if method is not None else all_qs(extras)
    phase1 = [f"ALL_k{k}" for k in ks]
    phase2 = []
    for q in qs:
        p = qpct(q)
        phase2 += [f"{s}_q{p}_k{k}" for s in ("s_rs", "s_hybrid", "conf_O", "RAND") for k in ks]
    phase3 = [f"ALL_ep_k{k}" for k in ks] if same_epoch else []
    return phase1, phase2, phase3


def family_of(sid):
    """Gom theo họ chiến lược (bỏ hậu tố seed): 's_rs_q40_k2' -> 's_rs_q40', 'ALL_k1' -> 'ALL', 'ALL_ep_k0' -> 'ALL_ep'."""
    base, sep, k = sid.rpartition("_k")
    return base if sep and k.isdigit() else sid


def seed_of(sid):
    base, sep, k = sid.rpartition("_k")
    return int(k) if sep and k.isdigit() else 0


def q_of(sid):
    """q (0.4) của một chiến lược hoặc họ; None cho ALL và ALL_ep (không phụ thuộc q)."""
    m = re.search(r"_q(\d+)(?:_k\d+)?$", sid)
    return int(m.group(1)) / 100 if m else None


def base_of(fam):
    """Họ không kèm q: 's_rs_q40' -> 's_rs', 'RAND_q40' -> 'RAND'."""
    return re.sub(r"_q\d+$", "", family_of(fam))


def fam_q(base, q):
    """Tên họ của chiến lược `base` ở q: ('s_rs', 0.4) -> 's_rs_q40'."""
    return f"{base}_q{qpct(q)}"


def check_scores_columns(df):
    need = ["s_main", "split", "s_conf_O"] + [f"kl_RsO__{C.V3_RS_VARIANT}__s{k}" for k in C.V3_SEEDS] + \
           [f"om_p_Rs__{C.V3_RS_VARIANT}__s{k}" for k in C.V3_SEEDS]
    miss = [c for c in need if c not in df.columns]
    if miss:
        _stop(f"scores.csv của v2 thiếu cột {miss}. Chạy xong stage 6 của v2 (đủ R_s {C.V3_RS_VARIANT} seed 0, 1, 2).")


def average_precision(score, label):
    """AUPRC (average precision) của score dự đoán label (bool); NaN nếu thiếu một lớp."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    yy = y[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())


def auroc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def top_n_mask(score, n):
    """n mẫu có điểm cao nhất; hoà thì lấy mẫu có chỉ số nhỏ hơn (tất định)."""
    m = np.zeros(len(score), bool)
    m[np.argsort(-np.asarray(score, float), kind="stable")[:n]] = True
    return m


def make_selection(df, extras=False):
    """-> (masks: {strategy_id: bool(|F|)}, info: {...}). Điểm S lấy từ logits R_s đã lưu (qua scores.csv); không dùng R, R2.
    Chọn top n = ceil(q |F|) cho mọi q trong all_qs(extras); seed R_s k = seed unlearn k (ghép cặp); conf_O cùng một tập cho cả ba seed;
    RAND: n mẫu ngẫu nhiên, rng theo (k, q). Chất lượng chọn (precision, AUROC, AUPRC trên F_test so với s_main >= 0.5) chỉ để phân tích."""
    same_epoch, _ = parse_extras(extras)
    check_scores_columns(df)
    nF = len(df)
    test = (df["split"] == "test").to_numpy()
    label = df["s_main"].to_numpy() >= C.V3_NEED_TAU
    masks, info = {}, {}
    info["label"] = dict(n_need=int(label.sum()), n_need_test=int(label[test].sum()),
                         n_need_cal=int(label[(df["split"] == "cal").to_numpy()].sum()), need_rate=float(label.mean()))

    def quality(m, score=None):
        sel_t = m & test
        d = dict(n_selected=int(m.sum()), n_selected_test=int(sel_t.sum()),
                 precision_test=float(label[sel_t].mean()) if sel_t.any() else float("nan"),
                 recall_test=float((label & sel_t).sum() / max(label[test].sum(), 1)))
        if score is not None:
            d["auroc_test"] = auroc(np.asarray(score)[test], label[test])
            d["auprc_test"] = average_precision(np.asarray(score)[test], label[test])
        return d

    for k in C.V3_SEEDS:
        masks[f"ALL_k{k}"] = np.ones(nF, bool)
        info[f"ALL_k{k}"] = dict(n_selected=nF, n_selected_test=int(test.sum()), precision_test=float(label[test].mean()),
                                 recall_test=1.0)
    s_conf = df["s_conf_O"].to_numpy()
    for q in all_qs(extras):
        p, n = qpct(q), n_select(q, nF)
        conf = top_n_mask(s_conf, n)
        for k in C.V3_SEEDS:
            masks[f"conf_O_q{p}_k{k}"] = conf.copy()
            info[f"conf_O_q{p}_k{k}"] = quality(conf, s_conf)
            for S, pre in (("s_rs", "om_p_Rs"), ("s_hybrid", "kl_RsO")):
                score = df[f"{pre}__{C.V3_RS_VARIANT}__s{k}"].to_numpy()
                m = top_n_mask(score, n)
                masks[f"{S}_q{p}_k{k}"] = m
                info[f"{S}_q{p}_k{k}"] = quality(m, score)
            rng = np.random.default_rng(np.random.SeedSequence([k, p, 5]))
            r = np.zeros(nF, bool)
            r[rng.choice(nF, size=n, replace=False)] = True
            masks[f"RAND_q{p}_k{k}"] = r
            info[f"RAND_q{p}_k{k}"] = quality(r)
    if same_epoch:                                      # biến thể cùng số epoch (mục 5): ALL nhiều bước hơn |F| / n bước, n theo q chính
        n_main = n_select(C.V3_Q_MAIN, nF)
        for k in C.V3_SEEDS:
            masks[f"ALL_ep_k{k}"] = np.ones(nF, bool)
            info[f"ALL_ep_k{k}"] = dict(n_selected=nF, n_selected_test=int(test.sum()), step_scale=float(nF) / n_main,
                                        ref_q=C.V3_Q_MAIN, n_ref=n_main)
    return masks, info


def save_selection(d, masks, info):
    np.savez(os.path.join(d, "selection.npz"), **masks)
    with open(os.path.join(d, "selection.json"), "w") as fh:
        json.dump(info, fh, indent=1)


def load_selection(d):
    z = np.load(os.path.join(d, "selection.npz"))
    return {k: z[k] for k in z.files}
