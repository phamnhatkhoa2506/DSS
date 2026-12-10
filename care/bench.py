"""Bo danh gia rang buoc (Buoc 3 cua che do agent): dap an cua moi tinh huong la mot dac ta rang buoc an.

Dac ta (spec):
  want:  {"role": [...], "loc": [...], "level": [...], "type": [...], "company": [ten ngan, vd "Viettel"]}
         nhieu gia tri trong mot muc = HOAC; cac muc = VA. Cap bac va hinh thuc gop thanh nhom "exp"
         ("thuc tap" = level fresher HOAC type internship), giong cach nguoi dung noi.
  avoid: {"role"|"loc"|"level"|"skill"|"company": [...]}  dieu nguoi dung noi ro la khong muon
  salary_min: trieu VND / thang (tin khong ghi luong khong tinh la vi pham, nhung duoc dem rieng)

Mot tin "dung" khi thoa moi nhom trong want, khong cham avoid va khong chac chan tra thap hon salary_min.
Dap an tinh truc tiep tren thuoc tinh cua danh muc, khong dung ham cham diem cua agent.
"""
from __future__ import annotations

import re

from .catalog import Catalog, Item, fold
from .salary import below_min, meets_min, parse_salary

GROUPS = ("role", "loc", "exp", "salary", "company")


def company_match(company: str, alias: str) -> bool:
    """Ten ngan nguoi dung go ("Viettel", "TMA Solutions") co nam trong ten day du cua cong ty khong."""
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(fold(alias)) + r"(?![a-z0-9])", fold(company)))


def groups_of(spec: dict) -> list[str]:
    w = spec["want"]
    on = {"role": bool(w.get("role")), "loc": bool(w.get("loc")), "exp": bool(w.get("level") or w.get("type")),
          "salary": bool(spec.get("salary_min")), "company": bool(w.get("company"))}
    return [g for g in GROUPS if on[g]]


def group_ok(it: Item, spec: dict, g: str, sal) -> bool:
    w = spec["want"]
    if g == "role":
        return it.role in w["role"]
    if g == "loc":
        return it.location in w["loc"]
    if g == "exp":
        return it.level in w.get("level", []) or it.job_type in w.get("type", [])
    if g == "salary":
        return not below_min(sal, spec["salary_min"])
    return any(company_match(it.company, a) for a in w["company"])


def avoid_hit(it: Item, spec: dict) -> list[str]:
    a = spec.get("avoid", {})
    out = [f"role:{it.role}"] if it.role in a.get("role", []) else []
    out += [f"loc:{it.location}"] if it.location in a.get("loc", []) else []
    out += [f"level:{it.level}"] if it.level in a.get("level", []) else []
    out += [f"skill:{s}" for s in a.get("skill", []) if s in it.skills]
    out += [f"company:{c}" for c in a.get("company", []) if company_match(it.company, c)]
    return out


class Judge:
    """Cham tin theo dac ta; tinh san tap tin dung va tap tin "gan dung" (lech dung mot nhom) cho tung tinh huong."""

    def __init__(self, cat: Catalog):
        self.cat = cat
        self.sal = [parse_salary(it.salary) for it in cat.items]

    def misses(self, j: int, spec: dict) -> list[str]:
        it = self.cat.items[j]
        return [g for g in groups_of(spec) if not group_ok(it, spec, g, self.sal[j])]

    def ok(self, j: int, spec: dict) -> bool:
        return not self.misses(j, spec) and not avoid_hit(self.cat.items[j], spec)

    def feasible(self, spec: dict) -> list[int]:
        return [it.idx for it in self.cat.items if self.ok(it.idx, spec)]

    def violates(self, j: int, spec: dict) -> bool:
        """Vi pham dieu noi ro la khong muon, hoac chac chan duoi muc luong toi thieu."""
        smin = spec.get("salary_min")
        return bool(avoid_hit(self.cat.items[j], spec)) or bool(smin and below_min(self.sal[j], smin))

    def score(self, ranked: list[int], spec: dict, k: int = 5) -> dict:
        """Chi so cho mot danh sach goi y (top-k nguoi dung thay)."""
        top = ranked[:k]
        n_feas = len(self.feasible(spec))
        good = [j for j in top if self.ok(j, spec)]
        out = {"P@5": len(good) / k if top else 0.0,
               "nP@5": len(good) / min(k, n_feas) if n_feas else None,  # chia cho so tin dung toi da co the dat
               "Viol@5": sum(self.violates(j, spec) for j in top) / k if top else 0.0,
               "n_feasible": n_feas}
        for g in groups_of(spec):
            out[f"{g}@5"] = sum(group_ok(self.cat.items[j], spec, g, self.sal[j]) for j in top) / k if top else 0.0
        if spec.get("salary_min"):  # tin ghi ro muc luong dat yeu cau (khong tinh tin "thoa thuan")
            out["sal_known@5"] = sum(meets_min(self.sal[j], spec["salary_min"]) for j in top) / k if top else 0.0
        if not n_feas:  # khong the dap ung du: tin tot nhat la tin lech dung mot nhom va khong vi pham
            near = [j for j in top if len(self.misses(j, spec)) == 1 and not self.violates(j, spec)]
            out["Near@5"] = len(near) / k if top else 0.0
            out["Options@5"] = len({self.misses(j, spec)[0] for j in near})  # so cach noi khac nhau duoc hien
        return out
