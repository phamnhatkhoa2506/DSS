"""Cong cu tim viec cho che do agent: cham moi tin theo truy van co cau truc (care/query.py).

Diem = diem khop thuoc tinh (vi tri, cap bac, khu vuc, hinh thuc, ky nang, cong ty, luong) + diem recommender
chuan hoa ve [0, 1] (dung de phan dinh giua cac tin khop nhu nhau va mang thong tin tin nguoi dung da thich).
Tin vi pham dieu nguoi dung tranh, hoac chac chan tra thap hon muc luong toi thieu, xep sau tat ca tin khac
(khong bi loai). Tin khong ghi luong khong bi phat.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from .catalog import Catalog, Item, fold
from .query import Query
from .salary import below_min, fmt_range, meets_min, parse_salary

W = {"role": 3.0, "level": 1.5, "loc": 1.5, "type": 1.0, "skill": 0.7, "company": 2.0}
W_SALARY = 0.5
MAX_SKILLS = 3


@dataclass
class Hit:
    idx: int
    score: float
    matched: list[str] = field(default_factory=list)  # mo ta tieng Viet cac tieu chi khop
    violations: list[str] = field(default_factory=list)


def salaries(cat: Catalog) -> list:
    s = getattr(cat, "_salaries", None)
    if s is None:
        s = cat._salaries = [parse_salary(it.salary) for it in cat.items]  # type: ignore[attr-defined]
    return s


@lru_cache(maxsize=256)
def _company_re(value: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(fold(value).strip()) + r"(?![a-z0-9])")


def company_has(company: str, value: str) -> bool:
    """Cung cong ty, hoac ten nguoi dung go ("Vietcombank", "FPT Software") nam nguyen tu trong ten day du:
    danh muc ghi mot cong ty duoi nhieu ten ("VPBank", "Ngan hang TMCP Viet Nam Thinh Vuong (VPBank)")."""
    if company == value:
        return True
    return len(fold(value).strip()) >= 3 and bool(company) and bool(_company_re(value).search(fold(company)))


def has(it: Item, kind: str, value: str) -> bool:
    if kind == "role":
        return it.role == value
    if kind == "level":
        return it.level == value
    if kind == "loc":
        return it.location == value or (value == "Remote" and it.job_type == "remote")
    if kind == "type":
        return it.job_type == value or (value == "remote" and it.location == "Remote")
    if kind == "skill":
        return value in it.skills
    if kind == "company":
        return company_has(it.company, value)
    return False


def score_item(it: Item, q: Query, sal) -> Hit:
    h = Hit(it.idx, 0.0)
    for kind in W:
        vals = q.want[kind]
        if kind == "skill":
            got = [s for s in vals if has(it, kind, s)]
            if got:
                h.score += W[kind] * min(MAX_SKILLS, len(got))
                h.matched.append("kỹ năng " + ", ".join(got[:3]))
        elif any(has(it, kind, v) for v in vals):
            h.score += W[kind]
            h.matched.append({"role": "đúng vị trí", "level": f"cấp {it.level}", "loc": f"ở {it.location}",
                              "type": f"hình thức {it.job_type}", "company": f"công ty {it.company}"}[kind])
        for v in q.avoid[kind]:
            if has(it, kind, v):
                h.violations.append(f"{v} (bạn muốn tránh)")
    if q.salary_min:
        if below_min(sal, q.salary_min):
            h.violations.append(f"lương {fmt_range(sal)} thấp hơn mức bạn cần")
        elif meets_min(sal, q.salary_min):
            h.score += W_SALARY
            h.matched.append(f"lương {fmt_range(sal)}")
    return h


def search_jobs(cat: Catalog, q: Query, base: dict[int, float] | None = None,
                exclude: set[int] | None = None) -> list[Hit]:
    """Tat ca tin (tru exclude) theo thu tu: khong vi pham truoc, trong moi nhom diem giam dan."""
    base = base or {}
    top = max(base.values(), default=0.0) or 1.0
    sal = salaries(cat)
    excl = exclude or set()
    hits = []
    for it in cat.items:
        if it.idx in excl:
            continue
        h = score_item(it, q, sal[it.idx])
        h.score += max(0.0, base.get(it.idx, 0.0)) / top
        hits.append(h)
    hits.sort(key=lambda h: (bool(h.violations), -h.score))
    return hits


def reason(h: Hit) -> str:
    if h.violations:
        return "Lưu ý: " + "; ".join(h.violations)
    return "Khớp: " + "; ".join(h.matched) if h.matched else "Gợi ý dựa trên các tin tương tự bạn đã quan tâm"


# ---- noi dieu kien ---------------------------------------------------------
# Nhom dieu kien chinh. Cap bac va hinh thuc gop lam mot ("thuc tap" ~ fresher). Chi phi noi: noi nhom re truoc.
GROUPS = ("role", "loc", "exp", "salary")
DROP_COST = {"exp": 1, "salary": 1, "loc": 2, "role": 3}
GROUP_SHORT = {"role": "vị trí", "loc": "khu vực", "exp": "cấp bậc", "salary": "mức lương"}
ROLE_VI = {"ml_ai": "AI/ML", "data_analyst": "Data Analyst", "data_eng": "Data Engineer", "backend": "Backend",
           "frontend": "Frontend", "fullstack": "Fullstack", "mobile": "Mobile", "devops_cloud": "DevOps/Cloud",
           "qa": "Tester/QA", "ba_po": "BA/PO", "security_network": "Bảo mật/Mạng", "it_support": "IT Support",
           "software": "Kỹ sư phần mềm", "management": "Quản lý dự án", "embedded": "Nhúng", "non_it": "ngoài IT",
           "other": "IT khác"}


@dataclass
class Alt:
    keep: tuple[str, ...]
    dropped: tuple[str, ...]
    items: list[int]


@dataclass
class Plan:
    full: list[int]  # tin khop du cac nhom dieu kien chinh
    alts: list[Alt] = field(default_factory=list)  # phuong an noi (rong = khong can noi)
    groups: tuple[str, ...] = ()


def groups_of(q: Query) -> tuple[str, ...]:
    g = {"role": bool(q.want["role"]), "loc": bool(q.want["loc"]),
         "exp": bool(q.want["level"] or q.want["type"]), "salary": bool(q.salary_min)}
    return tuple(x for x in GROUPS if g[x])


def satisfies(it: Item, q: Query, group: str, sal) -> bool:
    if group == "exp":  # thuc tap HOAC fresher deu tinh la dung muc kinh nghiem
        return any(has(it, "level", v) for v in q.want["level"]) or any(has(it, "type", v) for v in q.want["type"])
    if group == "salary":
        return not below_min(sal, q.salary_min or 0)  # khong ghi luong: khong tinh la lech
    return any(has(it, group, v) for v in q.want[group])


def group_label(q: Query, group: str) -> str:
    if group == "role":
        return "vị trí " + "/".join(ROLE_VI.get(r, r) for r in q.want["role"])
    if group == "loc":
        return "khu vực " + "/".join(q.want["loc"])
    if group == "exp":
        lv = q.want["level"] + [{"internship": "thực tập"}.get(t, t) for t in q.want["type"]]
        return "cấp " + "/".join(lv)
    return f"lương từ {q.salary_min:g} triệu"


def mismatch(it: Item, q: Query, group: str, sal) -> str:
    if group == "role":
        return f"vị trí {ROLE_VI.get(it.role, it.role)} (bạn muốn {'/'.join(ROLE_VI.get(r, r) for r in q.want['role'])})"
    if group == "loc":
        return f"ở {it.location} (bạn muốn {'/'.join(q.want['loc'])})"
    if group == "exp":
        return f"cấp {it.level}, {it.job_type}"
    return f"lương {fmt_range(sal)}"


def relax(cat: Catalog, q: Query, hits: list[Hit], n: int, max_alts: int = 3) -> Plan:
    """Neu it hon n tin khop du cac nhom dieu kien chinh: tim cac cach noi it nhom nhat ma van co tin.

    Moi phuong an giu mot tap nhom va bo phan con lai; giu duoc nhieu nhom nhat truoc, trong do nhom re
    (cap bac, luong) duoc noi truoc vi tri / khu vuc. Tin vi pham dieu nguoi dung tranh khong bao gio duoc dung."""
    from itertools import combinations

    groups = groups_of(q)
    sal = salaries(cat)
    ok = [h.idx for h in hits if not h.violations]
    full = [j for j in ok if all(satisfies(cat.items[j], q, g, sal[j]) for g in groups)]
    if len(full) >= n or len(groups) < 2:
        return Plan(full, [], groups)
    taken = set(full)
    for size in range(len(groups) - 1, 0, -1):
        alts = []
        for keep in combinations(groups, size):
            items = [j for j in ok if j not in taken and all(satisfies(cat.items[j], q, g, sal[j]) for g in keep)]
            if items:
                alts.append(Alt(keep, tuple(g for g in groups if g not in keep), items))
        if alts:
            alts.sort(key=lambda a: (sum(DROP_COST[g] for g in a.dropped), -len(a.items)))
            return Plan(full, alts[:max_alts], groups)
    return Plan(full, [], groups)


def interleave(plan: Plan, n: int) -> list[int]:
    """Tin khop du truoc, roi lan luot lay tu moi phuong an noi (moi nhom deu co mat trong top n)."""
    out = list(plan.full[:n])
    pools = [list(a.items) for a in plan.alts]
    while len(out) < n and any(pools):
        for p in pools:
            while p and p[0] in out:
                p.pop(0)
            if p and len(out) < n:
                out.append(p.pop(0))
    return out


def alt_of(plan: Plan, j: int) -> Alt | None:
    for a in plan.alts:
        if j in a.items:
            return a
    return None


def relaxed_reason(cat: Catalog, q: Query, h: Hit, a: Alt) -> str:
    sal = salaries(cat)[h.idx]
    it = cat.items[h.idx]
    lech = "; ".join(mismatch(it, q, g, sal) for g in a.dropped if not satisfies(it, q, g, sal))
    head = "Nới " + ", ".join(group_label(q, g) for g in a.dropped) + (f": {lech}" if lech else "")
    return head + (". Khớp: " + "; ".join(h.matched) if h.matched else "")


def relax_question(q: Query, plan: Plan) -> str:
    opts = []
    for a in plan.alts:
        keep = " + ".join(group_label(q, g) for g in a.keep)
        drop = ", ".join(GROUP_SHORT[g] for g in a.dropped)
        opts.append(f"giữ {keep} (chấp nhận đổi {drop})")
    if len(opts) >= 2:
        return "Bạn muốn ưu tiên " + ", ".join(opts[:-1]) + f" hay {opts[-1]}?"
    return f"Bạn có muốn {opts[0]} không?" if opts else ""
