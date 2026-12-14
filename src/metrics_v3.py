"""v3: metric của từng checkpoint (mục 4): KL, Leak_KL, OverForget_KL, membership AUROC. float64."""
import numpy as np
from scipy.stats import rankdata

from . import config as C
from .scores import log_softmax, one_minus_p


def label_logp(logits, y):
    """log p(y), log(1 - p(y)) và p(y); 1-p tính bằng tổng xác suất các lớp khác để giữ độ chính xác."""
    lp = log_softmax(logits, axis=1)[np.arange(len(y)), np.asarray(y)]
    om = one_minus_p(logits, y)
    return lp, np.log(np.maximum(om, 1e-300)), om


def binary_kl(logits_a, logits_b, y):
    """kl(p_a(y) || p_b(y)) nhị phân trên nhãn y, từng mẫu (>= 0)."""
    lpa, loma, oma = label_logp(logits_a, y)
    lpb, lomb, _ = label_logp(logits_b, y)
    pa = np.exp(lpa)
    t1 = np.where(pa > 0, pa * (lpa - lpb), 0.0)
    t2 = np.where(oma > 0, oma * (loma - lomb), 0.0)
    return np.maximum(t1 + t2, 0.0)


def leak_overforget(logits_R, logits_U, y, need):
    """Leak_KL: trung bình trên `need` của 1[p_U(y) > p_R(y)] * kl(p_R(y) || p_U(y));
    OverForget_KL: trung bình trên `noneed` của 1[p_U(y) < p_R(y)] * kl(...). So sánh bằng log p."""
    lpr, _, _ = label_logp(logits_R, y)
    lpu, _, _ = label_logp(logits_U, y)
    kl = binary_kl(logits_R, logits_U, y)
    need = np.asarray(need, bool)
    leak = float(np.where(lpu > lpr, kl, 0.0)[need].mean()) if need.any() else float("nan")
    over = float(np.where(lpu < lpr, kl, 0.0)[~need].mean()) if (~need).any() else float("nan")
    return leak, over


def leak_over_ps(logits_R, logits_U, y):
    """Từng mẫu: (1[p_U(y) > p_R(y)] * kl, 1[p_U(y) < p_R(y)] * kl). Trung bình trên `need` / `noneed` cho Leak_KL / OverForget_KL;
    giữ theo mẫu để bootstrap."""
    lpr, _, _ = label_logp(logits_R, y)
    lpu, _, _ = label_logp(logits_U, y)
    kl = binary_kl(logits_R, logits_U, y)
    return np.where(lpu > lpr, kl, 0.0), np.where(lpu < lpr, kl, 0.0)


def membership_auc(loss_members, loss_nonmembers):
    """AUROC của điểm -loss phân biệt mẫu 'thành viên' (đã train) với 'không thành viên' (test).
    0.5 = không phân biệt được. NaN nếu một bên < V3_MIA_MIN_N."""
    a, b = np.asarray(loss_members, float), np.asarray(loss_nonmembers, float)
    if len(a) < C.V3_MIA_MIN_N or len(b) < C.V3_MIA_MIN_N:
        return float("nan")
    r = rankdata(np.concatenate([-a, -b]))
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def entropy_np(logits):
    lp = log_softmax(logits, axis=1)
    return -(np.exp(lp) * lp).sum(1)


def softmax_np(logits):
    return np.exp(log_softmax(logits, axis=1))


def js_divergence(la, lb):
    """JS divergence (nat) giữa softmax(la) và softmax(lb), từng mẫu."""
    p, q = softmax_np(la), softmax_np(lb)
    m = (p + q) / 2

    def kl(a, b):
        return np.where(a > 0, a * (np.log(np.maximum(a, 1e-300)) - np.log(np.maximum(b, 1e-300))), 0.0).sum(1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def activation_distance(la, lb):
    """Activation distance: L2 giữa softmax của hai model, từng mẫu."""
    return np.linalg.norm(softmax_np(la) - softmax_np(lb), axis=1)


def fit_logistic_1d(x, y, iters=100, l2=1e-3):
    """Hồi quy logistic một đặc trưng (có chuẩn hoá) bằng Newton; tất định, không cần sklearn."""
    x = np.asarray(x, float)
    mu, sd = x.mean(), max(x.std(), 1e-12)
    z = (x - mu) / sd
    y = np.asarray(y, float)
    w = b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(w * z + b)))
        g = np.array([((p - y) * z).sum() + l2 * w, (p - y).sum()])
        r = p * (1 - p) + 1e-9
        H = np.array([[(r * z * z).sum() + l2, (r * z).sum()], [(r * z).sum(), r.sum()]])
        step = np.linalg.solve(H, g)
        w, b = w - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return w, b, mu, sd


def mia_nonmember_flags(logits_retain, logits_test, logits_eval):
    """Từng mẫu của logits_eval: True nếu bộ phân loại membership (logistic trên entropy, huấn luyện để phân biệt retain = 1 với
    test = 0) cho là KHÔNG thuộc train. Dùng để bootstrap MIA theo mẫu (mục 6, P1)."""
    xr, xt = entropy_np(logits_retain), entropy_np(logits_test)
    x = np.concatenate([xr, xt])
    y = np.concatenate([np.ones(len(xr)), np.zeros(len(xt))])
    w, b, mu, sd = fit_logistic_1d(x, y)
    p_member = 1 / (1 + np.exp(-(w * (entropy_np(logits_eval) - mu) / sd + b)))
    return p_member < 0.5


def mia_efficacy(logits_retain, logits_test, logits_eval):
    """MIA-efficacy kiểu SalUn: huấn luyện bộ phân loại logistic trên entropy để phân biệt mẫu retain (thành viên, 1)
    với mẫu test (không thành viên, 0); trả tỉ lệ mẫu trong logits_eval bị phân loại là KHÔNG thuộc train."""
    return float(mia_nonmember_flags(logits_retain, logits_test, logits_eval).mean())
