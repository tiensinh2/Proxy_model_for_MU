"""v3: bộ phân loại "cần quên" và các chiến lược chọn tập unlearn (mục 2). Chỉ cần CPU, đọc scores.csv của v2."""
import json
import os

import numpy as np
import pandas as pd

from . import config as C


def _stop(msg):
    print("\nDỪNG VÀ BÁO: " + msg, flush=True)
    raise SystemExit(4)


def parse_extras(extras):
    """`extras`: False/True (True = top-m, tương thích bản cũ) hoặc tuple/set tên từ {'topm', 'same_epoch'} -> (topm, same_epoch)."""
    if isinstance(extras, bool) or extras is None:
        return bool(extras), False
    ex = set(extras)
    return "topm" in ex, "same_epoch" in ex


# Thứ tự chiến lược (mục 2, 5): mọi chiến lược chạy 3 seed unlearn.
# ĐANG TẮT: ORACLE và RAND (hai họ RAND cùng cỡ, cho s_rs và s_hybrid), để giảm số run từ 21 xuống 12 mỗi ô (72 run tổng).
# Muốn chạy lại: bỏ `###` ở hai dòng phase1 bên dưới (các tập của chúng vẫn được tính sẵn trong selection.npz). Khi tắt, P2, cận trên
# ORACLE, kết cục (c) và cổng ORACLE >= RAND không đánh giá được; summary.md ghi rõ điều đó.
# Pha 1 (ALL), pha 2 (s_rs, s_hybrid, conf_O). Pha 3 chỉ còn các biến thể phụ (top-m với --extras; ALL cùng số epoch với --same-epoch).
def strategy_ids(extras=False):
    topm, same_epoch = parse_extras(extras)
    ks = C.V3_SEEDS
    phase1 = [f"ALL_k{k}" for k in ks]
    ### phase1 += [f"ORACLE_k{k}" for k in ks]                                                      # cận trên, cần R
    ### phase1 += [f"RAND_{s}_k{k}" for s in ("s_rs", "s_hybrid") for k in ks]                      # đối chứng cùng cỡ (P2)
    phase2 = [f"{s}_k{k}" for s in ("s_rs", "s_hybrid") for k in ks] + [f"conf_O_k{k}" for k in ks]
    phase3 = []
    if topm:
        phase3 += [f"{s}_top{m}_k{k}" for s in ("s_rs", "s_hybrid") for m in C.V3_TOPM for k in ks]
    if same_epoch:
        phase3 += [f"ALL_ep_k{k}" for k in ks]
    return phase1, phase2, phase3


def family_of(sid):
    """Gom theo họ chiến lược: bỏ hậu tố seed _k<digit>: 's_rs_k2' -> 's_rs', 'ALL_k1' -> 'ALL', 'conf_O' -> 'conf_O'."""
    base, sep, k = sid.rpartition("_k")
    return base if sep and k.isdigit() else sid


def seed_of(sid):
    base, sep, k = sid.rpartition("_k")
    return int(k) if sep and k.isdigit() else 0


def balanced_accuracy_threshold(score, label, cal):
    """θ cực đại balanced accuracy trên F_cal khi dự đoán label bằng score >= θ. Hoà thì θ lớn nhất.
    Trả (θ, BA trên F_cal). Dừng nếu F_cal thiếu một lớp."""
    s, y = np.asarray(score)[cal], np.asarray(label)[cal]
    if y.sum() < 1 or (~y).sum() < 1:
        _stop("F_cal chỉ có một lớp nhãn đáp án; không hiệu chuẩn được θ.")
    cand = np.unique(s)
    pred = s[None, :] >= cand[:, None]
    tpr = (pred & y[None, :]).sum(1) / y.sum()
    tnr = (~pred & ~y[None, :]).sum(1) / (~y).sum()
    ba = (tpr + tnr) / 2
    j = np.where(ba == ba.max())[0][-1]
    return float(cand[j]), float(ba[j])


def balanced_accuracy(pred, label):
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    if label.sum() == 0 or (~label).sum() == 0:
        return float("nan")
    return float(((pred & label).sum() / label.sum() + (~pred & ~label).sum() / (~label).sum()) / 2)


def check_scores_columns(df):
    need = ["s_main", "split", "s_conf_O"] + [f"kl_RsO__{C.V3_RS_VARIANT}__s{k}" for k in C.V3_SEEDS] + \
           [f"om_p_Rs__{C.V3_RS_VARIANT}__s{k}" for k in C.V3_SEEDS]
    miss = [c for c in need if c not in df.columns]
    if miss:
        _stop(f"scores.csv của v2 thiếu cột {miss}. Chạy xong stage 6 của v2 (đủ R_s {C.V3_RS_VARIANT} seed 0, 1, 2).")


def make_selection(df, extras=False):
    """-> (masks: {strategy_id: bool(500)}, info: {...}). Mọi điểm S lấy từ logits R_s đã lưu (qua scores.csv);
    R và R2 chỉ dùng cho nhãn đáp án (hiệu chuẩn θ) và ORACLE. Mọi chiến lược có đủ ba seed unlearn: tập chọn của ALL, ORACLE,
    conf_O giống nhau giữa các seed (chỉ seed chạy khác); S_k và RAND_S_k dùng seed R_s = k (ghép cặp với seed unlearn k)."""
    topm, same_epoch = parse_extras(extras)
    check_scores_columns(df)
    n = len(df)
    cal = (df["split"] == "cal").to_numpy()
    test = (df["split"] == "test").to_numpy()
    label = df["s_main"].to_numpy() >= C.V3_NEED_TAU
    masks, info = {}, {}
    info["label"] = dict(n_need=int(label.sum()), n_need_cal=int(label[cal].sum()),
                         n_need_test=int(label[test].sum()))

    def thr_info(m, th, ba_cal):
        return dict(theta=th, ba_cal=ba_cal, ba_test=balanced_accuracy(m[test], label[test]),
                    n_selected=int(m.sum()), n_selected_test=int((m & test).sum()),
                    tpr_test=float((m & label)[test].sum() / max(label[test].sum(), 1)),
                    tnr_test=float((~m & ~label)[test].sum() / max((~label)[test].sum(), 1)))

    def add_threshold(sid, score):
        th, ba_cal = balanced_accuracy_threshold(score, label, cal)
        m = score >= th
        masks[sid] = m
        info[sid] = thr_info(m, th, ba_cal)

    # chiến lược không phụ thuộc seed R_s: cùng một tập cho cả ba seed unlearn
    th_c, ba_c = balanced_accuracy_threshold(df["s_conf_O"].to_numpy(), label, cal)
    conf = df["s_conf_O"].to_numpy() >= th_c
    for k in C.V3_SEEDS:
        masks[f"ALL_k{k}"] = np.ones(n, bool)
        masks[f"ORACLE_k{k}"] = label.copy()
        masks[f"conf_O_k{k}"] = conf.copy()
        info[f"ALL_k{k}"] = dict(n_selected=n, n_selected_test=int(test.sum()))
        info[f"ORACLE_k{k}"] = dict(n_selected=int(label.sum()), n_selected_test=int((label & test).sum()))
        info[f"conf_O_k{k}"] = thr_info(conf, th_c, ba_c)
    for si, (S, pre) in enumerate((("s_rs", "om_p_Rs"), ("s_hybrid", "kl_RsO"))):
        for k in C.V3_SEEDS:
            score = df[f"{pre}__{C.V3_RS_VARIANT}__s{k}"].to_numpy()
            add_threshold(f"{S}_k{k}", score)
            size = int(masks[f"{S}_k{k}"].sum())
            rng = np.random.default_rng(np.random.SeedSequence([k, si, 5]))
            r = np.zeros(n, bool)
            r[rng.choice(n, size=size, replace=False)] = True        # ngẫu nhiên cùng cỡ, rng theo k
            masks[f"RAND_{S}_k{k}"] = r
            info[f"RAND_{S}_k{k}"] = dict(n_selected=size, n_selected_test=int((r & test).sum()))
            if topm:
                for m in C.V3_TOPM:
                    t = np.zeros(n, bool)
                    t[np.argsort(-score, kind="stable")[:m]] = True
                    masks[f"{S}_top{m}_k{k}"] = t
                    info[f"{S}_top{m}_k{k}"] = dict(n_selected=m, n_selected_test=int((t & test).sum()),
                                                    ba_test=balanced_accuracy(t[test], label[test]))
    if same_epoch:                                                  # biến thể cùng số epoch trên forget set (mục 5)
        for k in C.V3_SEEDS:
            n_u = max(int(masks[f"s_hybrid_k{k}"].sum()), 1)
            masks[f"ALL_ep_k{k}"] = np.ones(n, bool)
            info[f"ALL_ep_k{k}"] = dict(n_selected=n, n_selected_test=int(test.sum()), step_scale=float(n) / n_u,
                                        ref="s_hybrid", n_ref=n_u)
    return masks, info


def save_selection(d, masks, info):
    np.savez(os.path.join(d, "selection.npz"), **masks)
    with open(os.path.join(d, "selection.json"), "w") as fh:
        json.dump(info, fh, indent=1)


def load_selection(d):
    z = np.load(os.path.join(d, "selection.npz"))
    return {k: z[k] for k in z.files}
