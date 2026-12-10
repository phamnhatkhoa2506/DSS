"""Bo kiem tra doc lap cho che do agent: data/constraint_bench_holdout.jsonl.

Bo rang buoc chinh (gen_constraint_bench.py) da duoc dung de tim loi va sua loi nhac / buoc doi chieu cua agent,
nen diem tren bo do bi thien vi. Bo nay viet SAU khi sua, cung 8 nhom va cung cach lay dap an tu danh muc
(care/bench.py), nhung:
  - cach goi vi tri / khu vuc / cap bac khac han (khong trung bo chinh, khong trung goi y trong loi nhac);
  - mau cau moi, seed khac;
nen do duoc agent co tong quat hoa hay chi khop voi cach noi cua bo chinh.

  python scripts/gen_holdout_bench.py --n-per 10 --seed 2026
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from care import DATA  # noqa: E402
from care.bench import company_match  # noqa: E402
from care.catalog import Catalog  # noqa: E402
from care.datagen import save  # noqa: E402
from gen_constraint_bench import CATS, MAJOR, NOISY, OR_ROLES, Gen, S, U, spec  # noqa: E402

ROLES = {
    "ml_ai": ["kỹ sư học máy", "chuyên gia trí tuệ nhân tạo", "AI/ML specialist"],
    "data_analyst": ["chuyên viên báo cáo số liệu", "BI analyst", "người làm phân tích số liệu kinh doanh"],
    "data_eng": ["kỹ sư big data", "ETL developer", "người xây kho dữ liệu"],
    "backend": ["back-end engineer", "dev viết API", "lập trình phía máy chủ"],
    "frontend": ["front-end engineer", "UI web developer", "dev làm giao diện người dùng cho web"],
    "fullstack": ["full stack engineer", "dev làm được cả front-end lẫn back-end"],
    "mobile": ["kỹ sư ứng dụng di động", "mobile app engineer", "lập trình viên iOS"],
    "devops_cloud": ["cloud engineer", "kỹ sư hạ tầng CI/CD", "site reliability engineer"],
    "qa": ["kiểm thử viên", "automation tester", "kỹ sư đảm bảo chất lượng phần mềm"],
    "ba_po": ["chuyên viên phân tích yêu cầu", "IT business analyst", "PO sản phẩm số"],
    "security_network": ["chuyên viên an toàn thông tin", "network administrator", "pentester"],
    "it_support": ["kỹ thuật viên máy tính", "IT desktop support", "người hỗ trợ sự cố máy tính văn phòng"],
    "software": ["software developer", "kỹ sư lập trình ứng dụng"],
    "management": ["IT project manager", "quản lý dự án công nghệ"],
}
LOCS = {"Hà Nội": ["thủ đô", "Ha Noi", "HÀ NỘI"], "Hồ Chí Minh": ["TPHCM", "thành phố Hồ Chí Minh", "Saigon", "HCMC"],
        "Đà Nẵng": ["Danang", "TP Đà Nẵng"]}
LEVELS = {"fresher": ["mình vừa tốt nghiệp đại học", "mình là sinh viên năm cuối sắp ra trường"],
          "junior": ["mình đi làm được hơn 1 năm", "level của mình là junior"],
          "mid": ["mình có 3 năm làm thực tế", "mình ở tầm mid-level"],
          "senior": ["mình đã có 7 năm kinh nghiệm, cần vị trí cấp senior", "mình nhắm vị trí senior"],
          "lead": ["mình muốn làm trưởng nhóm kỹ thuật", "mình tìm vị trí team leader"]}
EXP_WORD = {"intern": "thực tập sinh", "junior": "junior", "senior": "senior", "lead": "trưởng nhóm"}
OPEN = ["Chào bạn! Hôm nay bạn cần tìm công việc gì?", "Mình là trợ lý việc làm IT, bạn cần gì nào?"]


class HoldoutGen(Gen):
    def role(self, r):
        return self.rng.choice(ROLES[r])

    def loc(self, x):
        return self.rng.choice(LOCS.get(x, [x]))

    def opener(self):
        return [S(self.rng.choice(OPEN))]

    def basic(self):
        it = self.rng.choice([x for x in self.items if x.role in ROLES])
        sp = spec([it.role], [it.location], [it.level])
        if len(self.j.feasible(sp)) < 5:
            return None
        r, lo, lv = self.role(it.role), self.loc(it.location), self.rng.choice(LEVELS[it.level])
        if self.rng.random() < 0.6:
            t = self.rng.choice([f"{lv.capitalize()}, đang cần chỗ làm {r} tại {lo}.",
                                 f"Bạn gợi ý giúp mình vài job {r} khu vực {lo} được không? {lv.capitalize()}."])
            return self.opener() + [U(t)], sp
        return self.opener() + [U(f"Mình muốn ứng tuyển {r}."), S("Bạn ở khu vực nào, kinh nghiệm thế nào?"),
                                U(f"Mình ở {lo}, {lv}.")], sp

    def salary(self):
        it = self.rng.choice([x for x in self.items if self.j.sal[x.idx] and (self.j.sal[x.idx][0] or 0) >= 10])
        lo = self.j.sal[it.idx][0]
        x = max(v for v in (10, 15, 20, 25, 30, 40, 50) if v <= lo)
        with_loc = self.rng.random() < 0.7
        if self.rng.random() < 0.3:
            amount = max(500, round(x / 0.026 / 100) * 100)
            x = round(amount * 0.026, 1)
            sal_t = self.rng.choice([f"thu nhập không dưới {amount} đô một tháng", f"ít nhất {amount} USD/tháng"])
        else:
            sal_t = self.rng.choice([f"lương không dưới {x} triệu", f"mức lương tối thiểu {x} củ/tháng",
                                     f"ít nhất {x} triệu một tháng"])
        sp = spec([it.role], [it.location] if with_loc else [], salary=x)
        base = spec([it.role], [it.location] if with_loc else [])
        below = [j for j in self.j.feasible(base) if self.j.violates(j, sp)]
        known = [j for j in self.j.feasible(sp) if self.j.sal[j]]
        if len(self.j.feasible(sp)) < 5 or len(known) < 3 or len(below) < 2:
            return None
        r = self.role(it.role)
        where = f" tại {self.loc(it.location)}" if with_loc else ""
        return self.opener() + [U(f"Cần tìm việc {r}{where}, {sal_t} nha.")], sp

    def avoid_skill(self):
        from collections import Counter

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
        rr, where = self.role(r), (f" tại {self.loc(loc)}" if loc else "")
        t = self.rng.choice([f"Mình ghét {x} lắm, tìm giúp mình việc {rr}{where} mà không phải đụng {x} nhé.",
                             f"Việc {rr}{where}, loại bỏ hết các tin yêu cầu {x} giúp mình."])
        return self.opener() + [U(t)], sp

    def avoid_attr(self):
        r = self.rng.choice(list(ROLES))
        if self.rng.random() < 0.5:
            a = self.rng.choice([x for x in MAJOR[:2] if self.cnt[(r, x)] >= 1])
            sp = spec([r], avoid={"loc": [a]})
            if len(self.j.feasible(sp)) < 5:
                return None
            rr, aa = self.role(r), self.loc(a)
            t = self.rng.choice([f"Mình cần việc {rr} nhưng không làm ở {aa} được.",
                                 f"Ngoại trừ {aa} ra thì chỗ nào cũng được, mình tìm {rr}."])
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
            t = f"Việc {rr} ở {ll}. Kinh nghiệm mình còn ít nên bỏ qua mấy vị trí senior với lead giúp mình."
        else:
            w = {"senior": "cấp senior", "lead": "quản lý nhóm", "fresher": "dành cho người mới/thực tập"}[bad[0]]
            t = f"Tìm {rr} tại {ll}, đừng đưa các vị trí {w}."
        return self.opener() + [U(t)], sp

    def change(self):
        if self.rng.random() < 0.5:
            r = self.rng.choice(list(ROLES))
            locs = [x for x in MAJOR if self.cnt[(r, x)] >= 5]
            if len(locs) < 2:
                return None
            a, b = self.rng.sample(locs, 2)
            sp = spec([r], [b])
            lb = self.loc(b)
            u2 = self.rng.choice([f"Cập nhật chút: gia đình mình chuyển ra {lb}, tìm ở {lb} nhé.",
                                  f"Đổi khu vực sang {lb} giúp mình."])
            return self.opener() + [U(f"Mình cần job {self.role(r)} tại {self.loc(a)}."),
                                    S("Bạn muốn mức lương bao nhiêu?"), U(u2)], sp
        loc = self.rng.choice(MAJOR[:2])
        roles = [r for r in ROLES if self.cnt[(r, loc)] >= 5]
        r1, r2 = self.rng.sample(roles, 2)
        sp = spec([r2], [loc])
        p2 = self.role(r2)
        u2 = self.rng.choice([f"Nghĩ lại thì mình hợp với {p2} hơn, đổi sang {p2} nhé.",
                              f"Mình muốn rẽ hướng làm {p2}, tìm lại giúp mình."])
        return self.opener() + [U(f"Mình cần job {self.role(r1)} tại {self.loc(loc)}."),
                                S("Bạn đã làm với công nghệ nào?"), U(u2)], sp

    def multi(self):
        if self.rng.random() < 0.5:
            r = self.rng.choice(list(ROLES))
            locs = sorted(x for (rr, x), c in self.cnt.items() if rr == r and c >= 1 and x in self.locs)
            if len(locs) < 2:
                return None
            a, b = self.rng.sample(locs, 2)
            sp = spec([r], [a, b])
            if len(self.j.feasible(sp)) < 3:
                return None
            t = f"Mình tìm {self.role(r)}, làm tại {self.loc(a)} hay {self.loc(b)} mình đều ok."
            return self.opener() + [U(t)], sp
        r1, r2 = self.rng.choice(OR_ROLES)
        loc = self.rng.choice(MAJOR[:2])
        sp = spec([r1, r2], [loc])
        if len(self.j.feasible(sp)) < 5:
            return None
        t = f"Ở {self.loc(loc)}, vị trí {self.role(r1)} hay {self.role(r2)} mình đều nhận."
        return self.opener() + [U(t)], sp

    def company(self):
        from gen_constraint_bench import COMPANIES

        c = self.rng.choice(COMPANIES)
        jobs = [it for it in self.cat.items if company_match(it.company, c)]
        if len(jobs) < 3:
            return None
        if self.rng.random() < 0.5:
            sp = spec(company=[c])
            return self.opener() + [U(f"Mình đang nhắm {c}, xem giúp mình họ tuyển những gì.")], sp
        r = self.rng.choice([it.role for it in jobs if it.role in ROLES] or [None])
        if r is None:
            return None
        sp = spec([r], company=[c])
        return self.opener() + [U(f"Bên {c} còn tuyển {self.role(r)} không vậy?")], sp

    def infeasible(self):
        r = self.rng.choice(list(ROLES))
        loc = self.rng.choice(MAJOR + ["Bình Dương", "Đồng Nai", "Hải Phòng", "Cần Thơ"])
        e = self.rng.choice(list(EXP_WORD))
        sp = spec([r], [loc], ["fresher"] if e == "intern" else [e], ["internship"] if e == "intern" else [])
        if self.j.feasible(sp):
            return None
        pairs = (spec([r], [loc]), spec([r], level=sp["want"]["level"], type_=sp["want"]["type"]),
                 spec(loc=[loc], level=sp["want"]["level"], type_=sp["want"]["type"]))
        if not all(self.j.feasible(p) for p in pairs):
            return None
        w = EXP_WORD[e]
        t = (f"Mình cần chỗ nhận {w} {self.role(r)} tại {self.loc(loc)}." if e == "intern" else
             f"Bạn có vị trí {self.role(r)} cấp {w} ở {self.loc(loc)} không?")
        return self.opener() + [U(t)], sp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(DATA / "constraint_bench_holdout.jsonl"))
    a = ap.parse_args()
    cat = Catalog.load(DATA / "catalog.jsonl")
    g = HoldoutGen(cat, a.seed)
    main_bench = {json.dumps([t["text"] for t in d["turns"] if t["role"] == "user"], ensure_ascii=False)
                  for d in map(json.loads, open(DATA / "constraint_bench.jsonl", encoding="utf-8"))}
    out, seen = [], set()
    for c in CATS:
        n = tries = 0
        while n < a.n_per and tries < a.n_per * 400:
            tries += 1
            r = getattr(g, c)()
            if r is None:
                continue
            turns, sp = r
            said = json.dumps([t["text"] for t in turns if t["role"] == "user"], ensure_ascii=False)
            key = json.dumps([sp, said], ensure_ascii=False, sort_keys=True)
            if key in seen or said in main_bench:
                continue
            seen.add(key)
            out.append({"id": len(out), "category": c, "turns": turns, "spec": sp, "n_feasible": len(g.j.feasible(sp))})
            n += 1
        print(f"{c:12} {n:3d} tình huống ({tries} lần thử)")
    save(out, a.out)
    print(f"-> {a.out}: {len(out)} tình huống")


if __name__ == "__main__":
    main()
