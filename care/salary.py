"""Chuan hoa muc luong ve khoang (thap, cao) theo trieu VND / thang.

Du lieu MEDAJob ghi luong rat lon xon: "15 - 25 Triệu VND", "1800 - 2650" (khong don vi, thuong la USD),
"22000000 - 27000000", "100 - 150 USD", "Lên đến 500.000 VND", "Cạnh tranh", "Thỏa thuận"...
Tin khong ghi so (khoang 56%) tra ve None: khong biet luong chu khong phai luong thap.
"""
from __future__ import annotations

import re

from .catalog import fold

USD_TO_TRIEU = 0.026  # 1 USD ~ 26.000 VND
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _num(tok: str) -> float:
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", tok):  # 500.000 / 1,500 = dau phan cach hang nghin
        return float(re.sub(r"[.,]", "", tok))
    try:
        return float(tok.replace(",", "."))  # 9,5 triệu
    except ValueError:
        return 0.0


def parse_salary(text: str | None) -> tuple[float | None, float | None] | None:
    """(thap, cao) trieu VND/thang; mot dau co the None ("Lên đến 30 triệu" -> (None, 30)). None = khong ro."""
    if not text:
        return None
    f = fold(text)
    nums = [_num(t) for t in _NUM.findall(f)]
    nums = [x for x in nums if x > 0]
    if not nums:
        return None
    if "usd" in f or "$" in f:
        vals = [x * USD_TO_TRIEU for x in nums]
    elif "trieu" in f or re.search(r"\d\s*tr\b", f):
        vals = nums
    elif "vnd" in f or "dong" in f or max(nums) >= 1_000_000:  # ghi theo dong
        vals = [x / 1e6 for x in nums]
    elif max(nums) >= 5_000:  # "80000 - 170000": khong ro don vi/ky han, khong doan
        return None
    elif max(nums) >= 300:  # 800 - 2650 khong don vi: muc USD/thang
        vals = [x * USD_TO_TRIEU for x in nums]
    else:  # 15 - 20: trieu
        vals = nums
    vals = [round(v, 2) for v in vals[:2]]
    if re.search(r"\b(?:len den|toi da|upto|up to)\b", f):
        return None, max(vals)
    if re.search(r"\b(?:tu|tren|it nhat|toi thieu|from)\b", f) and len(vals) == 1:
        return vals[0], None
    return (min(vals), max(vals)) if len(vals) == 2 else (vals[0], vals[0])


def below_min(rng: tuple[float | None, float | None] | None, want_min: float) -> bool:
    """Tin chac chan tra thap hon muc toi thieu nguoi dung can (muc cao nhat cua tin < muc toi thieu)."""
    if rng is None:
        return False
    lo, hi = rng
    top = hi if hi is not None else lo
    return top is not None and top < want_min


def meets_min(rng: tuple[float | None, float | None] | None, want_min: float) -> bool:
    if rng is None:
        return False
    lo, hi = rng
    return (hi if hi is not None else lo or 0) >= want_min


def fmt_range(rng: tuple[float | None, float | None] | None) -> str:
    if rng is None:
        return "không ghi"
    lo, hi = rng
    g = lambda x: f"{x:g}"  # noqa: E731
    if lo is None:
        return f"đến {g(hi)} triệu"
    if hi is None:
        return f"từ {g(lo)} triệu"
    return f"{g(lo)} triệu" if lo == hi else f"{g(lo)}-{g(hi)} triệu"
