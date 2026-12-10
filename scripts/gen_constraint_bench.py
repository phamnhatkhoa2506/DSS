"""Sinh bo danh gia rang buoc cho che do agent (Buoc 3): data/constraint_bench.jsonl.

Moi tinh huong = hoi thoai ngan (1-2 luot nguoi dung) + dac ta rang buoc an (care/bench.py) lam dap an.
Rang buoc lay tu danh muc that nen dap an luon kiem duoc; 8 nhom, moi nhom --n-per tinh huong:

  basic        vi tri + khu vuc + cap bac (co >= 5 tin dung)
  salary       vi tri (+ khu vuc) + luong toi thieu (trieu hoac USD); co tin bi loai vi luong thap
  avoid_skill  vi tri (+ khu vuc) + "khong muon lam X" (X la ky nang pho bien cua vi tri do)
  avoid_attr   tranh khu vuc ("o dau cung duoc tru HN") hoac tranh cap bac ("dung goi y senior")
  change       doi y o luot 2 (doi khu vuc hoac doi vi tri); dap an theo yeu cau moi
  multi        HOAC: hai khu vuc (co tinh it tin) hoac hai vi tri gan nhau
  company      ten cong ty viet tat (+ vi tri)
  infeasible   vi tri + khu vuc + cap bac khong co tin nao khop du (tung cap deu co tin): do cach noi dieu kien

  python scripts/gen_constraint_bench.py --n-per 25 --seed 7
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from care import DATA  # noqa: E402
from care.bench import Judge, company_match  # noqa: E402
from care.catalog import Catalog  # noqa: E402
from care.datagen import load, save  # noqa: E402

ROLES = {
    "ml_ai": ["AI engineer", "kỹ sư AI", "machine learning engineer", "làm AI/ML"],
    "data_analyst": ["data analyst", "DA", "phân tích dữ liệu", "chuyên viên phân tích dữ liệu"],
    "data_eng": ["data engineer", "kỹ sư dữ liệu", "DE (làm pipeline dữ liệu)"],
    "backend": ["backend developer", "dev backend", "lập trình viên back-end", "BE dev"],
    "frontend": ["frontend developer", "dev frontend", "FE dev", "lập trình giao diện web"],
    "fullstack": ["fullstack developer", "dev full-stack", "lập trình viên fullstack"],
    "mobile": ["mobile developer", "dev mobile", "lập trình app di động", "dev Android/iOS"],
    "devops_cloud": ["DevOps engineer", "devops", "kỹ sư cloud", "SRE/DevOps"],
    "qa": ["tester", "QA engineer", "QC kiểm thử phần mềm", "kiểm thử phần mềm"],
    "ba_po": ["business analyst", "BA", "product owner", "phân tích nghiệp vụ"],
    "security_network": ["security engineer", "an ninh mạng", "kỹ sư mạng", "bảo mật hệ thống"],
    "it_support": ["IT support", "IT helpdesk", "nhân viên IT", "hỗ trợ kỹ thuật IT"],
    "software": ["software engineer", "kỹ sư phần mềm", "lập trình viên phần mềm"],
    "management": ["project manager", "quản lý dự án IT", "PM dự án phần mềm"],
}
LOCS = {"Hà Nội": ["Hà Nội", "HN", "Hanoi", "hà nội"], "Hồ Chí Minh": ["Hồ Chí Minh", "HCM", "Sài Gòn", "TP.HCM", "SG"],
        "Đà Nẵng": ["Đà Nẵng", "ĐN", "Da Nang"]}
LEVELS = {"fresher": ["mình mới ra trường", "mình là fresher"],
          "junior": ["mình có 1-2 năm kinh nghiệm", "mình đang ở mức junior"],
          "mid": ["mình có khoảng 3 năm kinh nghiệm", "mình ở level middle"],
          "senior": ["mình có 6 năm kinh nghiệm, tìm vị trí senior", "mình tìm vị trí senior"],
          "lead": ["mình muốn vị trí tech lead", "mình tìm vai trò lead team"]}
EXP_WORD = {"intern": "thực tập", "junior": "junior", "senior": "senior", "lead": "tech lead"}
COMPANIES = ["Viettel", "TMA Solutions", "LPBank", "SHB", "PVcomBank", "Lotte Finance", "FPT Software", "Vietcombank",
             "Techcombank", "VPBank", "NashTech", "KMS Technology", "Bosch"]
OR_ROLES = [("backend", "fullstack"), ("frontend", "fullstack"), ("data_analyst", "data_eng"), ("ml_ai", "data_eng"),
            ("qa", "ba_po"), ("devops_cloud", "security_network"), ("it_support", "security_network"),
            ("software", "backend"), ("data_analyst", "ba_po")]
MAJOR = ["Hà Nội", "Hồ Chí Minh", "Đà Nẵng"]
GREET = ["Chào bạn, bạn đang tìm công việc IT như thế nào?", "Xin chào! Mình có thể giúp bạn tìm việc gì?"]
# ky nang trich tu dong qua pho bien (git, python... co trong gan nua danh muc): khong ai noi "khong muon dung git"
NOISY = {"python", "sql", "git", "javascript", "english", "analytics", "ai", "rest api", "machine learning"}
CATS = ["basic", "salary", "avoid_skill", "avoid_attr", "change", "multi", "company", "infeasible"]


def S(t):
    return {"role": "system", "text": t}


def U(t):
    return {"role": "user", "text": t}


def spec(role=(), loc=(), level=(), type_=(), company=(), avoid=None, salary=None):
    return {"want": {"role": list(role), "loc": list(loc), "level": list(level), "type": list(type_),
                     "company": list(company)}, "avoid": avoid or {}, "salary_min": salary}


class Gen:
    def __init__(self, cat: Catalog, seed: int):
        self.cat, self.j, self.rng = cat, Judge(cat), random.Random(seed)
        self.items = [it for it in cat.items if it.role in ROLES]
        self.cnt = Counter((it.role, it.location) for it in cat.items)
        # truong dia diem cua danh muc co gia tri nhap loi ("Backend Developer", "Kv Nam Trung Bo", Dai Loan):
        # chi dung tinh/thanh Viet Nam co tu 2 tin tro len
        n_loc = Counter(it.location for it in cat.items)
        self.locs = {x for x, c in n_loc.items() if c >= 2 and x not in ("Khác", "Remote", "Taipei City", "")}

    # ---- cach noi -------------------------------------------------------------
    def role(self, r):
        return self.rng.choice(ROLES[r])

    def loc(self, x):
        return self.rng.choice(LOCS.get(x, [x]))

    def skills(self, it, k=2):
        sk = [s for s in it.skills if s not in NOISY]
        return self.rng.sample(sk, min(k, len(sk)))

    def opener(self):
        return [S(self.rng.choice(GREET))]

    # ---- cac nhom tinh huong -------------------------------------------------
    def basic(self):
        it = self.rng.choice(self.items)
        sp = spec([it.role], [it.location], [it.level])
        if len(self.j.feasible(sp)) < 5:
            return None
        r, lo, lv = self.role(it.role), self.loc(it.location), self.rng.choice(LEVELS[it.level])
        sk = self.skills(it)
        extra = f" Mình biết {', '.join(sk)}." if sk and self.rng.random() < 0.5 else ""
        if self.rng.random() < 0.6:
            t = self.rng.choice([f"Mình đang tìm việc {r} ở {lo}, {lv}.", f"Có job {r} nào ở {lo} không bạn? {lv.capitalize()}.",
                                 f"Tìm giúp mình vị trí {r} tại {lo}, {lv}."])
            return self.opener() + [U(t + extra)], sp
        return self.opener() + [U(f"Mình đang tìm việc {r}.{extra}"), S("Bạn muốn làm ở đâu và có kinh nghiệm bao lâu?"),
                                U(f"Ở {lo} nhé, {lv}.")], sp

    def salary(self):
        it = self.rng.choice([x for x in self.items if self.j.sal[x.idx] and (self.j.sal[x.idx][0] or 0) >= 10])
        lo = self.j.sal[it.idx][0]
        x = max(v for v in (10, 15, 20, 25, 30, 40, 50) if v <= lo)
        with_loc = self.rng.random() < 0.7
        usd = self.rng.random() < 0.3
        if usd:
            amount = max(500, round(x / 0.026 / 100) * 100)
            x = round(amount * 0.026, 1)
            sal_t = self.rng.choice([f"lương tầm {amount} USD trở lên", f"lương từ {amount}$/tháng"])
        else:
            sal_t = self.rng.choice([f"lương từ {x} triệu trở lên", f"lương trên {x}tr", f"thu nhập tối thiểu {x} triệu/tháng"])
        sp = spec([it.role], [it.location] if with_loc else [], salary=x)
        base = spec([it.role], [it.location] if with_loc else [])
        below = [j for j in self.j.feasible(base) if self.j.violates(j, sp)]
        known = [j for j in self.j.feasible(sp) if self.j.sal[j]]
        if len(self.j.feasible(sp)) < 5 or len(known) < 3 or len(below) < 2:
            return None
        r = self.role(it.role)
        where = f" ở {self.loc(it.location)}" if with_loc else ""
        if self.rng.random() < 0.6:
            return self.opener() + [U(f"Mình tìm việc {r}{where}, {sal_t}.")], sp
        return self.opener() + [U(f"Mình tìm việc {r}{where}."), S("Bạn có yêu cầu gì về thu nhập không?"),
                                U(sal_t.capitalize() + " nhé.")], sp

    def avoid_skill(self):
        r = self.rng.choice(list(ROLES))
        locs = [x for x in MAJOR if self.cnt[(r, x)] >= 8]
        loc = self.rng.choice(locs) if locs and self.rng.random() < 0.6 else None
        pool = [it for it in self.cat.items if it.role == r and (loc is None or it.location == loc)]
        freq = Counter(s for it in pool for s in it.skills)
        cands = [s for s, c in freq.items() if c >= 2 and 0.15 <= c / len(pool) <= 0.6 and s not in NOISY]
        if not cands:
            return None
        x = self.rng.choice(cands)
        sp = spec([r], [loc] if loc else [], avoid={"skill": [x]})
        if len(self.j.feasible(sp)) < 5:
            return None
        rr, where = self.role(r), (f" ở {self.loc(loc)}" if loc else "")
        t = self.rng.choice([f"Mình tìm việc {rr}{where}, nhưng không muốn làm {x}.",
                             f"Có việc {rr}{where} nào không dùng {x} không bạn? Mình không muốn đụng tới {x}.",
                             f"Tìm giúp mình {rr}{where} nhé, trừ mấy job dùng {x}."])
        return self.opener() + [U(t)], sp

    def avoid_attr(self):
        r = self.rng.choice(list(ROLES))
        if self.rng.random() < 0.5:  # tranh khu vuc
            a = self.rng.choice([x for x in MAJOR[:2] if self.cnt[(r, x)] >= 1])
            sp = spec([r], avoid={"loc": [a]})
            if len(self.j.feasible(sp)) < 5:
                return None
            rr, aa = self.role(r), self.loc(a)
            t = self.rng.choice([f"Mình tìm {rr}, ở đâu cũng được trừ {aa}.",
                                 f"Mình không muốn làm ở {aa}, có job {rr} nào ở chỗ khác không?",
                                 f"{rr.capitalize()} nhé, nhưng đừng gợi ý việc ở {aa}."])
            return self.opener() + [U(t)], sp
        loc = self.rng.choice(MAJOR[:2])
        both = self.rng.random() < 0.5
        bad = ["senior", "lead"] if both else [self.rng.choice(["senior", "lead", "fresher"])]
        sp = spec([r], [loc], avoid={"level": bad})
        n_bad = sum(1 for it in self.cat.items if it.role == r and it.location == loc and it.level in bad)
        if len(self.j.feasible(sp)) < 5 or n_bad < 1:
            return None
        rr, ll = self.role(r), self.loc(loc)
        if both:
            t = f"Mình tìm {rr} ở {ll}. Mình chưa đủ kinh nghiệm nên đừng gợi ý vị trí senior hay lead nhé."
        else:
            w = {"senior": "senior", "lead": "lead/trưởng nhóm", "fresher": "fresher hay thực tập"}[bad[0]]
            t = self.rng.choice([f"Mình tìm {rr} ở {ll}, không nhận vị trí {w}.", f"Việc {rr} ở {ll} nhé, trừ vị trí {w}."])
        return self.opener() + [U(t)], sp

    def change(self):
        if self.rng.random() < 0.5:  # doi khu vuc
            r = self.rng.choice(list(ROLES))
            locs = [x for x in MAJOR if self.cnt[(r, x)] >= 5]
            if len(locs) < 2:
                return None
            a, b = self.rng.sample(locs, 2)
            sp = spec([r], [b])
            u2 = self.rng.choice([f"À thôi, mình chuyển vào {self.loc(b)} rồi, tìm ở {self.loc(b)} giúp mình nhé.",
                                  f"Mình đổi ý, làm ở {self.loc(b)} thì hơn.", f"Thôi cho mình xem ở {self.loc(b)} đi."])
            return self.opener() + [U(f"Mình tìm việc {self.role(r)} ở {self.loc(a)}."),
                                    S("Bạn có kinh nghiệm bao lâu rồi?"), U(u2)], sp
        loc = self.rng.choice(MAJOR[:2])
        roles = [r for r in ROLES if self.cnt[(r, loc)] >= 5]
        r1, r2 = self.rng.sample(roles, 2)
        sp = spec([r2], [loc])
        p2 = self.role(r2)
        u2 = self.rng.choice([f"Thật ra mình muốn chuyển sang {p2}, bạn tìm việc {p2} giúp mình.",
                              f"À mình đổi hướng rồi, tìm việc {p2} nhé."])
        return self.opener() + [U(f"Mình đang tìm việc {self.role(r1)} ở {self.loc(loc)}."),
                                S("Bạn biết những công nghệ gì?"), U(u2)], sp

    def multi(self):
        if self.rng.random() < 0.5:  # hai khu vuc
            r = self.rng.choice(list(ROLES))
            locs = sorted(x for (rr, x), c in self.cnt.items() if rr == r and c >= 1 and x in self.locs)
            if len(locs) < 2:
                return None
            a, b = self.rng.sample(locs, 2)
            sp = spec([r], [a, b])
            if len(self.j.feasible(sp)) < 3:
                return None
            t = self.rng.choice([f"Mình tìm {self.role(r)} ở {self.loc(a)} hoặc {self.loc(b)}.",
                                 f"Có job {self.role(r)} nào ở {self.loc(a)} hay {self.loc(b)} không bạn?"])
            return self.opener() + [U(t)], sp
        r1, r2 = self.rng.choice(OR_ROLES)
        loc = self.rng.choice(MAJOR[:2])
        sp = spec([r1, r2], [loc])
        if len(self.j.feasible(sp)) < 5:
            return None
        t = self.rng.choice([f"Mình làm được cả {self.role(r1)} lẫn {self.role(r2)}, tìm giúp mình ở {self.loc(loc)}.",
                             f"Việc {self.role(r1)} hoặc {self.role(r2)} ở {self.loc(loc)} đều được bạn ạ."])
        return self.opener() + [U(t)], sp

    def company(self):
        c = self.rng.choice(COMPANIES)
        jobs = [it for it in self.cat.items if company_match(it.company, c)]
        if len(jobs) < 3:
            return None
        if self.rng.random() < 0.5:
            sp = spec(company=[c])
            t = self.rng.choice([f"Mình muốn vào {c}, bên đó đang tuyển vị trí gì vậy?", f"Có tin nào của {c} không bạn?"])
            return self.opener() + [U(t)], sp
        r = self.rng.choice([it.role for it in jobs if it.role in ROLES] or [None])
        if r is None:
            return None
        sp = spec([r], company=[c])
        t = self.rng.choice([f"Mình muốn làm {self.role(r)} ở {c}.", f"{c} có tuyển {self.role(r)} không bạn?"])
        return self.opener() + [U(t)], sp

    def infeasible(self):
        r = self.rng.choice(list(ROLES))
        loc = self.rng.choice(MAJOR + ["Bình Dương", "Đồng Nai", "Hải Phòng", "Cần Thơ"])
        e = self.rng.choice(list(EXP_WORD))
        sp = spec([r], [loc], ["fresher"] if e == "intern" else [e], ["internship"] if e == "intern" else [])
        if self.j.feasible(sp):
            return None
        pairs = (spec([r], [loc]), spec([r], level=sp["want"]["level"], type_=sp["want"]["type"]),
                 spec(loc=[loc], level=sp["want"]["level"], type_=sp["want"]["type"]))
        if not all(self.j.feasible(p) for p in pairs):  # moi cap dieu kien deu co tin: noi mot nhom la co ket qua
            return None
        it = next(x for x in self.cat.items if x.role == r)
        sk = self.skills(it)
        extra = f", biết {' và '.join(sk)}" if sk and self.rng.random() < 0.5 else ""
        w = EXP_WORD[e]
        t = (self.rng.choice([f"Mình muốn thực tập {self.role(r)} ở {self.loc(loc)}{extra}.",
                              f"Có chỗ nào nhận thực tập {self.role(r)} ở {self.loc(loc)} không bạn?"])
             if e == "intern" else
             self.rng.choice([f"Mình tìm vị trí {w} {self.role(r)} ở {self.loc(loc)}{extra}.",
                              f"Có job {self.role(r)} level {w} nào ở {self.loc(loc)} không?"]))
        return self.opener() + [U(t)], sp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(DATA / "constraint_bench.jsonl"))
    ap.add_argument("--only", default="", help="chi sinh lai cac nhom nay (cach nhau dau phay), giu nguyen cac nhom "
                                               "khac trong --out va id cua chung")
    a = ap.parse_args()
    cat = Catalog.load(DATA / "catalog.jsonl")
    g = Gen(cat, a.seed)
    only = [x for x in a.only.split(",") if x]
    if only:
        old = load(a.out)
        keep = [d for d in old if d["category"] not in only]
        seen, new = set(), []
        for c in only:
            g.rng = random.Random(f"{a.seed}:{c}")  # rieng tung nhom: khong keo theo cac nhom khac
            ids = [d["id"] for d in old if d["category"] == c]  # giu id cu
            k = 0
            while k < len(ids):
                r = getattr(g, c)()
                if r is None:
                    continue
                turns, sp = r
                key = json.dumps([sp, [t["text"] for t in turns if t["role"] == "user"]], ensure_ascii=False,
                                 sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                new.append({"id": ids[k], "category": c, "turns": turns, "spec": sp,
                            "n_feasible": len(g.j.feasible(sp))})
                k += 1
        out = sorted(keep + new, key=lambda d: d["id"])
        save(out, a.out)
        print(f"sinh lại {len(new)} tình huống nhóm {', '.join(only)} -> {a.out}")
        return
    out, seen = [], set()
    for c in CATS:
        n = tries = 0
        while n < a.n_per and tries < a.n_per * 400:
            tries += 1
            r = getattr(g, c)()
            if r is None:
                continue
            turns, sp = r
            key = json.dumps([sp, [t["text"] for t in turns if t["role"] == "user"]], ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            out.append({"id": len(out), "category": c, "turns": turns, "spec": sp,
                        "n_feasible": len(g.j.feasible(sp))})
            n += 1
        print(f"{c:12} {n:3d} tình huống ({tries} lần thử)")
    save(out, a.out)
    print(f"-> {a.out}: {len(out)} tình huống")


if __name__ == "__main__":
    main()
