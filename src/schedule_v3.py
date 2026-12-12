"""v3 (mục 3b, 5): lịch checkpoint và mốc đánh giá theo T*. Không cần torch.

Ngân sách bước cố định: mọi chiến lược trong cùng (dataset, phương pháp) chạy đúng T_max = 1.5 T* bước, đánh giá ở 5 mốc
{0.25, 0.5, 0.75, 1.0, 1.5} x T* (làm tròn LÊN bội của 5 bước) bắt buộc nằm trong lịch checkpoint dày.
"""
import math

from . import config as C


def round_up(x, m=None):
    """Làm tròn lên bội của m (mặc định V3_STEP_ROUND = 5). Có dung sai nhỏ để 75.0000000001 không lên 80."""
    m = m or C.V3_STEP_ROUND
    return int(math.ceil(round(float(x) / m, 9))) * m


def frac_key(frac):
    """Khoá chuỗi ổn định của một mốc, ví dụ 1.0 -> '1.0', 0.25 -> '0.25' (dùng trong log.json và csv)."""
    return repr(float(frac))


def milestone_steps(t_star, scale=1.0):
    """{khoá mốc: số bước} cho T* (đã chốt trong hparams.json). `scale` > 1 chỉ dùng cho biến thể cùng số epoch của ALL."""
    if t_star is None or float(t_star) <= 0:
        raise ValueError(f"T* không hợp lệ: {t_star!r}")
    return {frac_key(f): round_up(f * float(t_star) * float(scale)) for f in C.V3_MILESTONES}


def t_max_steps(t_star, scale=1.0):
    """T_max = 1.5 T* (làm tròn lên bội của 5)."""
    return milestone_steps(t_star, scale)[frac_key(C.V3_TMAX_FACTOR)]


def ckpt_schedule(total, max_ckpt=None, must_include=()):
    """Mỗi 1 bước trong 10 bước đầu, mỗi 5 bước tới bước 100, sau đó mỗi 25 bước; tối đa max_ckpt (60) checkpoint,
    không vượt `total` bước. Không gồm bước 0 (điểm xuất phát U = O).
    `must_include`: các bước bắt buộc có mặt (các mốc theo T*). Nếu cộng với lịch dày mà vượt max_ckpt thì bỏ bớt các
    checkpoint không bắt buộc, bắt đầu từ cuối lịch; mốc bắt buộc không bao giờ bị bỏ (có thể làm số checkpoint vượt
    max_ckpt khi bản thân số mốc đã vượt, điều không xảy ra với 5 mốc)."""
    max_ckpt = max_ckpt or C.V3_MAX_CKPT
    base, s = [], 1
    while len(base) < max_ckpt and s <= total:
        base.append(s)
        s += 1 if s < 10 else (5 if s < 100 else 25)
    must = sorted({int(m) for m in must_include if 0 < int(m) <= total})
    if not must:
        return base
    must_set = set(must)
    merged = sorted(set(base) | must_set)
    while len(merged) > max_ckpt:
        drop = [x for x in merged if x not in must_set]
        if not drop:
            break
        merged.remove(drop[-1])
    return merged
