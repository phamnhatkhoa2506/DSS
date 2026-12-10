"""Negative constraints stated in the dialogue ("không muốn làm ở Hà Nội") and a filter that demotes jobs breaking them.

Rule based, same idea as the web app (backend/server/services/engine.py: negated_locations): a negation cue followed,
inside the same clause and within a few words, by a role / level / location phrase. Only the user's own turns are read.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .catalog import Catalog, fold
from .entities import LEVEL_PHRASES, LOC_PHRASES, ROLE_PHRASES

CUE = r"\b(?:khong|tranh|tru)\b"
GAP = r"(?:[^\W_]+[^\w.,;!?]+){0,7}?"  # up to 7 words, never across a clause break
QUOTED = re.compile(r"[\"“”][^\"“”\n]{3,200}[\"“”]")
KINDS = ("level", "role", "loc")  # level first: "trưởng nhóm kỹ thuật" (lead) contains "trưởng nhóm" (management)


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[str, str, re.Pattern]]:
    table = {"level": LEVEL_PHRASES, "role": ROLE_PHRASES,
             "loc": {k: v for k, v in LOC_PHRASES.items() if k != "Remote"}}
    out = []
    for kind in KINDS:
        for value, phrases in table[kind].items():
            forms = sorted({fold(p) for p in [*phrases, value if kind == "loc" else ""] if p}, key=len, reverse=True)
            alts = "|".join(re.escape(f) for f in forms)
            out.append((kind, value, re.compile(CUE + r"[^\w.,;!?]+" + GAP + r"(?<![a-z0-9])(?:" + alts + r")(?![a-z0-9])")))
    return out


def negated_constraints(user_text: str) -> dict[str, set[str]]:
    """{"role": {...}, "level": {...}, "loc": {...}} the user says they do not want."""
    found: dict[str, set[str]] = {k: set() for k in KINDS}
    f = QUOTED.sub(" ", fold(user_text))  # quoted job titles ("... Không Yêu Cầu Kinh Nghiệm - HCM") are not constraints
    for kind, value, pat in _patterns():
        m = pat.search(f)
        if m:
            found[kind].add(value)
            if kind == "level":  # do not read the same words again as a role
                f = f[:m.start()] + " " * (m.end() - m.start()) + f[m.end():]
    return found


def dialogue_constraints(d: dict) -> dict[str, set[str]]:
    return negated_constraints("\n".join(t["text"] for t in d["turns"] if t["role"] == "user"))


def breaks(cat: Catalog, item_idx: int, neg: dict[str, set[str]]) -> bool:
    it = cat.items[item_idx]
    return it.location in neg["loc"] or it.level in neg["level"] or it.role in neg["role"]


def demote(cat: Catalog, ranked: list[int], neg: dict[str, set[str]]) -> list[int]:
    """Stable: jobs that break a stated constraint move behind all others (nothing is dropped)."""
    if not any(neg.values()):
        return list(ranked)
    ok = [j for j in ranked if not breaks(cat, j, neg)]
    return ok + [j for j in ranked if breaks(cat, j, neg)]
