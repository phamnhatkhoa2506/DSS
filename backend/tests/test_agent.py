"""Che do agent: chuan hoa luong, hieu yeu cau (LLM -> JSON -> danh muc), cong cu tim viec va luong engine."""
import json

from care.query import normalize, rules_query, salary_from_text
from care.salary import below_min, parse_salary
from care.search import search_jobs
from server.services.engine import engine


def cat():
    engine.load()
    return engine.cat


def test_chuan_hoa_luong():
    assert parse_salary("15 - 25 Triệu VND") == (15.0, 25.0)
    assert parse_salary("8 - 9,5 Triệu VND") == (8.0, 9.5)
    assert parse_salary("1000 - 1650") == (26.0, 42.9)  # so tran khong don vi: USD/thang
    assert parse_salary("22000000 - 27000000") == (22.0, 27.0)
    assert parse_salary("Trên 12 Triệu VND") == (12.0, None)
    assert parse_salary("Lên đến 30 triệu") == (None, 30.0)
    assert parse_salary("80000 - 170000") is None  # khong ro don vi: khong doan
    assert parse_salary("Cạnh tranh") is None and parse_salary("Thỏa thuận") is None
    assert below_min((15.0, 18.0), 20) and not below_min((15.0, 25.0), 20) and not below_min(None, 20)


def test_luong_trong_cau():
    assert salary_from_text("backend, lương trên 20 triệu") == 20.0
    assert salary_from_text("lương tầm 1500 usd") == 39.0
    assert salary_from_text("lương 15tr, à thôi lương 25 triệu") == 25.0
    assert salary_from_text("data analyst ở Hà Nội") is None


def test_normalize_dua_ve_danh_muc():
    c = cat()
    raw = {"want": {"role": ["Backend"], "level": ["middle"], "loc": ["HCM", "Hai Phong"], "skill": ["ReactJS", "k8s"],
                    "company": ["apa tech"], "type": []},
           "avoid": {"skill": ["PHP"], "type": ["remote"], "loc": ["Sao Hỏa"]},
           "salary_min": 1500, "salary_currency": "USD", "other": ["không OT"]}
    q = normalize(raw, c)
    assert q.want["role"] == ["backend"] and q.want["level"] == ["mid"]
    assert q.want["loc"] == ["Hồ Chí Minh", "Hải Phòng"]
    assert q.want["skill"] == ["react", "kubernetes"] and q.want["company"] == ["APA Tech"]
    assert q.avoid["skill"] == ["php"] and q.avoid["type"] == ["remote"]
    assert q.salary_min == 39.0
    assert "không OT" in q.other and any("Sao Hỏa" in o for o in q.other)  # gia tri la khong bi mat


def test_tim_viec_tranh_va_luong():
    c = cat()
    q = normalize({"want": {"role": ["backend"]}, "avoid": {"skill": ["php"]}, "salary_min": 20}, c)
    hits = search_jobs(c, q)
    top = [h for h in hits[:20]]
    assert all(not h.violations for h in top)
    assert all("php" not in c.items[h.idx].skills for h in top)
    assert all(c.items[h.idx].role == "backend" for h in top[:10])
    bad = [h for h in hits if h.violations]
    assert bad and hits.index(bad[0]) == len(hits) - len(bad)  # vi pham nam sau het, khong bi loai
    low = [h for h in hits if any("lương" in v for v in h.violations)]
    assert low and all(below_min(parse_salary(c.items[h.idx].salary), 20) for h in low)


def test_rules_query_du_phong():
    q = rules_query({"role:backend", "loc:Hà Nội"}, {"loc": {"Hà Nội"}, "role": set(), "level": {"senior"}},
                    "backend, không ở Hà Nội, không senior, lương từ 20 triệu")
    assert q.want["role"] == ["backend"] and q.want["loc"] == [] and q.avoid["loc"] == ["Hà Nội"]
    assert q.avoid["level"] == ["senior"] and q.salary_min == 20.0 and q.source == "rules"


def test_noi_dieu_kien_khi_khong_du_tin():
    from care.search import interleave, relax, relax_question

    c = cat()
    q = normalize({"want": {"role": ["devops_cloud"], "loc": ["Đà Nẵng"], "level": ["internship"],
                            "type": ["internship"]}}, c)
    assert q.want["level"] == ["fresher"]  # "internship" ghi vao cap bac van duoc hieu
    hits = search_jobs(c, q)
    plan = relax(c, q, hits, 5)
    assert len(plan.full) < 5 and plan.alts
    assert {a.dropped for a in plan.alts} == {("exp",), ("loc",), ("role",)}  # chi noi mot nhom moi phuong an
    top = interleave(plan, 5)
    assert len(top) == 5 and len(set(top)) == 5
    kinds = {next(a.dropped for a in plan.alts if j in a.items) for j in top if j not in plan.full}
    assert len(kinds) == 3  # moi phuong an deu co mat de nguoi dung thay vi sao lech
    ask = relax_question(q, plan)
    assert "Đà Nẵng" in ask and "DevOps" in ask and ask.endswith("?")
    # du tin thi khong noi
    q2 = normalize({"want": {"role": ["backend"], "loc": ["Hà Nội"]}}, c)
    assert not relax(c, q2, search_jobs(c, q2), 5).alts


def test_cau_hoi_he_thong_dua_vao_bo_hieu_yeu_cau():
    from care.query import last_question, user_turns_text

    sys_text = "Mình tìm thấy 1 tin. Bạn muốn giữ khu vực Đà Nẵng hay giữ vị trí DevOps? Các tin đã gợi ý: [1] X - Y."
    assert last_question(sys_text) == "Bạn muốn giữ khu vực Đà Nẵng hay giữ vị trí DevOps?"
    txt = user_turns_text([{"role": "user", "text": "devops Đà Nẵng"}, {"role": "system", "text": sys_text},
                           {"role": "user", "text": "giữ Đà Nẵng"}])
    assert "Hệ thống hỏi: Bạn muốn giữ khu vực Đà Nẵng" in txt and "[1] X" not in txt


def test_doc_mo_ta_kiem_yeu_cau_khac():
    from care.verify import check_requirements, verdict_text

    c = cat()
    items = c.items[:3]

    class V:
        def generate(self, system, user, max_new_tokens=128):
            return '{"1": ["yes", "no"], "2": ["maybe"], "3": "unknown"}'

    out = check_requirements(V(), items, ["không OT", "có bảo hiểm"])
    assert out[items[0].idx] == ["yes", "no"] and out[items[1].idx] == ["unknown", "unknown"]
    assert out[items[2].idx] == ["unknown", "unknown"]
    assert verdict_text(["không OT", "có bảo hiểm"], ["yes", "no"]) == "không đáp ứng: có bảo hiểm; có: không OT"


def test_bo_danh_gia_rang_buoc():
    from care.bench import Judge, company_match

    c = cat()
    j = Judge(c)
    sp = {"want": {"role": ["backend"], "loc": ["Hà Nội"], "level": [], "type": [], "company": []},
          "avoid": {"skill": ["java"]}, "salary_min": None}
    feas = j.feasible(sp)
    assert feas and all(c.items[x].role == "backend" and "java" not in c.items[x].skills for x in feas)
    bad = next(it.idx for it in c.items if it.role == "backend" and it.location == "Hà Nội" and "java" in it.skills)
    m = j.score(feas[:4] + [bad], sp)
    assert m["P@5"] == 0.8 and m["Viol@5"] == 0.2 and m["role@5"] == 1.0
    # khong the dap ung du: tin lech dung mot nhom duoc tinh la "gan dung", dem so cach noi
    inf = {"want": {"role": ["devops_cloud"], "loc": ["Đà Nẵng"], "level": ["fresher"], "type": ["internship"],
                    "company": []}, "avoid": {}, "salary_min": None}
    assert not j.feasible(inf)
    near = [it.idx for it in c.items if len(j.misses(it.idx, inf)) == 1]
    kinds = {j.misses(x, inf)[0] for x in near}
    assert kinds == {"role", "loc", "exp"}
    pick = [next(x for x in near if j.misses(x, inf) == [k]) for k in sorted(kinds)]
    assert j.score(pick, inf)["Options@5"] == 3
    assert company_match("Công ty TNHH Viettel - CHT", "viettel") and not company_match("MB Bank", "SHB")


def test_cong_ty_nhieu_ten_trong_danh_muc():
    from care.search import has

    c = cat()
    q = normalize({"want": {"company": ["Vietcombank"]}}, c)
    assert q.want["company"] == ["Vietcombank"]  # ten ngan cua nhieu cong ty: giu cach viet nguoi dung
    names = {it.company for it in c.items if has(it, "company", "Vietcombank")}
    assert len(names) >= 2 and all("vietcombank" in n.lower() for n in names)
    assert normalize({"want": {"company": ["FPT Software"]}}, c).want["company"] == ["FPT Software"]
    assert not has(c.items[0], "company", "") and not any(has(it, "company", "VP") for it in c.items[:50])


def test_doi_chieu_truy_van_voi_loi_nguoi_dung():
    engine.load()
    c = engine.cat
    U = lambda t: {"role": "user", "text": t}  # noqa: E731
    S = lambda t: {"role": "system", "text": t}  # noqa: E731

    def g(raw, turns):
        return engine.ground(normalize(raw, c), turns)

    # doi y: gia tri cu khong phai dieu tranh
    q = g({"want": {"role": ["qa"], "loc": ["Hà Nội"]}, "avoid": {"loc": ["Hồ Chí Minh"]}},
          [U("Mình tìm QA engineer ở TP.HCM."), S("Bạn có kinh nghiệm bao lâu?"), U("Thôi cho mình xem ở Hà Nội đi.")])
    assert q.avoid["loc"] == [] and q.grounded
    # co phu dinh that: giu
    q = g({"want": {"role": ["qa"]}, "avoid": {"loc": ["Hà Nội"]}}, [U("Mình tìm tester, trừ Hà Nội nhé")])
    assert q.avoid["loc"] == ["Hà Nội"] and not q.grounded
    # LLM bo trong vi tri quy tac nhan ra
    q = g({"want": {"loc": ["Hà Nội"]}}, [U("Mình tìm việc nhân viên IT ở HN")])
    assert q.want["role"] == ["it_support"]
    # tra loi cau hoi noi dieu kien: LLM co y bo vi tri, khong bo sung lai
    q = g({"want": {"loc": ["Hà Nội"]}}, [U("Mình tìm backend ở Hà Nội."),
                                          S("Bạn muốn giữ vị trí Backend (chấp nhận đổi khu vực) hay giữ khu vực Hà Nội "
                                            "(chấp nhận đổi vị trí)?"), U("Giữ Hà Nội nhé")])
    assert q.want["role"] == []
    # cap bac chi suy tu dieu tranh: bo; cap bac nguoi dung noi: giu
    q = g({"want": {"role": ["data_analyst"], "level": ["fresher", "junior"]}, "avoid": {"level": ["senior", "lead"]}},
          [U("Mình tìm DA ở HN. Mình chưa đủ kinh nghiệm nên đừng gợi ý vị trí senior hay lead nhé.")])
    assert q.want["level"] == [] and q.avoid["level"] == ["senior", "lead"]
    q = g({"want": {"level": ["junior"]}, "avoid": {"level": ["senior"]}}, [U("Mình là junior, đừng gợi ý senior")])
    assert q.want["level"] == ["junior"]
    # "o dau cung duoc tru HCM": LLM liet ke moi tinh con lai -> bo; khu vuc nguoi dung that su noi -> giu
    many = ["Hà Nội", "Đà Nẵng", "Bình Dương", "Đồng Nai", "Cần Thơ", "Hải Phòng"]
    q = g({"want": {"role": ["qa"], "loc": many}, "avoid": {"loc": ["Hồ Chí Minh"]}},
          [U("Mình tìm tester, ở đâu cũng được trừ HCM")])
    assert q.want["loc"] == [] and q.avoid["loc"] == ["Hồ Chí Minh"]
    q = g({"want": {"role": ["qa"], "loc": many}, "avoid": {"loc": ["Hồ Chí Minh"]}},
          [U("Mình tìm tester ở Hà Nội hoặc Đà Nẵng, không HCM")])
    assert q.want["loc"] == ["Hà Nội", "Đà Nẵng"]
    q = g({"want": {"loc": ["Hà Nội", "Đà Nẵng"]}, "avoid": {"loc": ["Hồ Chí Minh"]}},
          [U("Tester ở HN hoặc Đà Nẵng, không HCM")])
    assert q.want["loc"] == ["Hà Nội", "Đà Nẵng"]


class FakeLLM:
    """Tra JSON cho buoc hieu yeu cau, giu thu tu cho buoc xep lai, va sai dinh dang cho buoc viet cau tra loi."""

    name = "fake"

    def generate(self, system, user, max_new_tokens=128):
        if "JSON" in system:
            return "```json\n" + json.dumps({"want": {"role": ["mobile"], "loc": ["Hà Nội"]},
                                             "avoid": {"skill": ["java"]}, "salary_min": None, "other": []}) + "\n```"
        return "[1]\n[2]\n[3]"


def test_luong_agent_day_du(monkeypatch):
    engine.load()
    monkeypatch.setattr(engine, "llm", lambda: FakeLLM())
    turns = [{"role": "user", "text": "dev mobile ở HN, không code java"}]
    res = engine.recommend(turns, set(), 5, "agent")
    assert res.mode == "agent" and res.understood and len(res.ranked) == 5
    items = [engine.cat.items[j] for j in res.ranked]
    assert all(it.role == "mobile" for it in items) and all("java" not in it.skills for it in items)
    assert "role:mobile" in res.entities and "tránh:java" in res.entities
    assert res.query["source"] == "llm" and res.reply  # LLM viet sai dinh dang: dung cau mau
    assert len(res.top) >= 5


def test_agent_khong_co_llm_dung_quy_tac(monkeypatch):
    engine.load()
    monkeypatch.setattr(engine, "llm", lambda: None)
    res = engine.recommend([{"role": "user", "text": "data analyst ở Hà Nội, lương trên 20 triệu"}], set(), 5, "agent")
    assert res.mode == "agent" and res.query["source"] == "rules" and res.query["salary_min"] == 20.0
    assert "bộ nhận diện quy tắc" in res.reply
    assert not engine.recommend([{"role": "user", "text": "xin chào"}], set(), 5, "agent").understood
