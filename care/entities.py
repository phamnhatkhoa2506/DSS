"""Entity extraction from dialogue text (paper Sec. 4.1: string matching against the KG).

`extract_entities` turns free text into an ordered, de-duplicated list of entity ids:
  * item entities: exact (diacritic-folded) match of a job label "Title - Company"
  * attribute entities: role / level / type / location / skill phrases
The same function is used when building training data and at serving time, so the
recommender never sees a train/serve mismatch.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .catalog import GENERIC_SKILLS, SKILL_LEXICON, Catalog, fold

ROLE_PHRASES: dict[str, list[str]] = {
    "ml_ai": ["machine learning engineer", "AI engineer", "kỹ sư AI", "NLP engineer", "data scientist", "trí tuệ nhân tạo"],
    "data_analyst": ["data analyst", "phân tích dữ liệu", "business intelligence"],
    "data_eng": ["data engineer", "kỹ sư dữ liệu", "ETL developer"],
    "backend": ["backend developer", "lập trình backend", "back-end engineer"],
    "frontend": ["frontend developer", "front-end engineer", "lập trình web frontend"],
    "fullstack": ["fullstack developer", "full-stack engineer"],
    "mobile": ["mobile developer", "lập trình mobile", "Flutter developer", "Android developer"],
    "devops_cloud": ["DevOps engineer", "cloud engineer", "kỹ sư hạ tầng"],
    "qa": ["QA engineer", "tester", "kiểm thử phần mềm"],
    "ba_po": ["business analyst", "product owner", "phân tích nghiệp vụ"],
    "security_network": ["security engineer", "an ninh mạng", "network engineer"],
    "it_support": ["IT helpdesk", "IT support", "nhân viên IT"],
    "software": ["software engineer", "kỹ sư phần mềm"],
    "management": ["project manager", "quản lý dự án", "trưởng nhóm"],
    "embedded": ["embedded engineer", "kỹ sư nhúng"],
    "non_it": ["nhân viên kinh doanh", "sales", "kế toán"],
}
LEVEL_PHRASES: dict[str, list[str]] = {
    "fresher": ["fresher", "sinh viên mới ra trường", "mới tốt nghiệp"],
    "junior": ["junior", "ít kinh nghiệm", "1-2 năm kinh nghiệm"],
    "mid": ["middle", "mid-level", "3 năm kinh nghiệm"],
    "senior": ["senior", "5 năm kinh nghiệm", "nhiều kinh nghiệm"],
    "lead": ["tech lead", "cấp quản lý", "trưởng nhóm kỹ thuật"],
}
TYPE_PHRASES: dict[str, list[str]] = {
    "internship": ["thực tập", "internship"],
    "remote": ["remote", "làm từ xa"],
    "hybrid": ["hybrid", "làm việc linh hoạt"],
    "full-time": ["full-time", "toàn thời gian"],
}
LOC_PHRASES: dict[str, list[str]] = {
    "Hà Nội": ["Hà Nội", "HN", "Hanoi"],
    "Hồ Chí Minh": ["Hồ Chí Minh", "Sài Gòn", "HCM", "TPHCM", "TP.HCM"],
    "Đà Nẵng": ["Đà Nẵng", "Da Nang"],
    "Cần Thơ": ["Cần Thơ"],
    "Bình Dương": ["Bình Dương"],
    "Đồng Nai": ["Đồng Nai"],
    "Remote": ["làm từ xa", "remote"],
}
SKILL_SURFACE = {  # extra surface forms -> canonical skill
    "reactjs": "react", "react.js": "react", "nodejs": "node.js", "k8s": "kubernetes", "powerbi": "power bi",
    "sklearn": "scikit-learn", "springboot": "spring boot", "postgres": "postgresql", "ml": "machine learning",
    "golang": "go",
}

_B = r"(?<![a-z0-9+#.])({})(?![a-z0-9+#])"


def _compile(phrases: dict[str, list[str]], prefix: str) -> list[tuple[str, re.Pattern]]:
    out = []
    for key, plist in phrases.items():
        alts = "|".join(re.escape(fold(p)) for p in plist)
        out.append((f"{prefix}:{key}", re.compile(_B.format(alts))))
    return out


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[str, re.Pattern]]:
    pats = _compile(ROLE_PHRASES, "role") + _compile(LEVEL_PHRASES, "level") + _compile(TYPE_PHRASES, "type")
    pats += _compile(LOC_PHRASES, "loc")
    skills = sorted(set(SKILL_LEXICON) | set(SKILL_SURFACE), key=len, reverse=True)
    for s in skills:
        canon = SKILL_SURFACE.get(s, s)
        if canon in GENERIC_SKILLS or s == "go":  # "go" is too ambiguous as a bare word
            continue
        pats.append((f"skill:{canon}", re.compile(_B.format(re.escape(fold(s))))))
    return pats


def extract_entities(text: str, cat: Catalog, with_items: bool = True) -> list[int]:
    """Ordered unique entity ids mentioned in `text` (first-occurrence order)."""
    f = fold(text)
    hits: list[tuple[int, int]] = []
    if with_items:
        # longest label first, and blank out each hit: "Data Analyst - Co" must not match inside
        # "Senior Data Analyst - Co", and a label's words must not be re-read as attribute mentions.
        for lab, idx in _label_index(cat):
            pos = f.find(lab)
            if pos >= 0:
                hits.append((pos, cat.item_eid(idx)))
                f = f.replace(lab, " " * len(lab))  # every occurrence, not just the first
    for name, pat in _patterns():
        eid = cat.ent2id.get(name)
        if eid is None:
            continue
        m = pat.search(f)
        if m:
            hits.append((m.start(), eid))
    hits.sort()
    seen: set[int] = set()
    out: list[int] = []
    for _, eid in hits:
        if eid not in seen:
            seen.add(eid)
            out.append(eid)
    return out


def _label_index(cat: Catalog) -> list[tuple[str, int]]:
    """(folded label, item idx) sorted by label length, longest first."""
    cached = getattr(cat, "_label_idx", None)
    if cached is None:
        cached = sorted(((fold(it.label), it.idx) for it in cat.items), key=lambda x: -len(x[0]))
        cat._label_idx = cached  # type: ignore[attr-defined]
    return cached


def mentioned_items(text: str, cat: Catalog) -> list[int]:
    """Item indices explicitly named in `text`."""
    return [cat.eid_to_item(e) for e in extract_entities(text, cat) if cat.eid_to_item(e) is not None]  # type: ignore[misc]
