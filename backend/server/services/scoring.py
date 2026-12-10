"""Cham muc khop tieu chi cua mot tin voi yeu cau nguoi dung da neu (moi tieu chi trong [0, 1]).

Chi cham tieu chi nguoi dung co noi. Diem tong = trung binh co trong so (SAW) va duoc tinh o giao dien,
de nguoi dung doi trong so la thay ngay. Day la muc khop tieu chi, khong phai xac suat trung tuyen."""
from __future__ import annotations

from care.catalog import GENERIC_SKILLS

LEVEL_ORDER = ["fresher", "junior", "mid", "senior", "lead"]


def prefs_from_meta(meta: dict | None) -> dict[str, list[str]]:
    """meta cua cau tra loi: entities = ["role:backend", ...], avoid = ["Ha Noi"] (khu vuc muon tranh)."""
    out: dict[str, list[str]] = {}
    for name in (meta or {}).get("entities", []):
        typ, _, value = name.partition(":")
        out.setdefault(typ, []).append(value)
    if (meta or {}).get("avoid"):
        out["avoid"] = list(meta["avoid"])
    return out


def _level_score(level: str, wanted: list[str]) -> float:
    """Dung cap = 1, lech mot bac = 0.5, xa hon hoac khong ro = 0."""
    if level in wanted:
        return 1.0
    if level not in LEVEL_ORDER:
        return 0.0
    i = LEVEL_ORDER.index(level)
    return max((max(0.0, 1 - 0.5 * abs(i - LEVEL_ORDER.index(w))) for w in wanted if w in LEVEL_ORDER), default=0.0)


def criteria_scores(job, prefs: dict[str, list[str]]) -> dict[str, float]:
    out: dict[str, float] = {}
    if prefs.get("role"):
        out["role"] = float(job.role in prefs["role"])
    if prefs.get("level"):
        out["level"] = _level_score(job.level, prefs["level"])
    wanted, avoid = prefs.get("loc", []), prefs.get("avoid", [])
    if wanted or avoid:
        out["loc"] = float(job.location not in avoid and (not wanted or job.location in wanted))
    if prefs.get("skill"):
        skills = set(prefs["skill"])
        out["skill"] = round(len(skills & set(job.skills)) / len(skills), 3)
    return out


def gap_skills(job, prefs: dict[str, list[str]]) -> list[str]:
    """Ky nang tin co ghi ma nguoi dung chua nhac toi (bo ky nang chung chung nhu git, english)."""
    have = set(prefs.get("skill", []))
    return [s for s in dict.fromkeys(job.skills) if s not in have and s not in GENERIC_SKILLS]
