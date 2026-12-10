"""Bao boc thu vien care/ (recommender + pipeline CARE + LLM) thanh mot dich vu dung chung cho API."""
from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
import threading
import time
from dataclasses import dataclass, field

from ..config import ROOT, settings

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from care.catalog import Catalog, fold  # noqa: E402
from care.datagen import context_text  # noqa: E402
from care.entities import LOC_PHRASES, extract_entities  # noqa: E402
from care.negation import demote, negated_constraints  # noqa: E402
from care.pipeline import CarePipeline, fuse_ranks  # noqa: E402
from care.query import Query, parse_query, rules_query  # noqa: E402
from care.recommender import CARERecommender  # noqa: E402
from care.search import alt_of, group_label, has, interleave, relax, relax_question, relaxed_reason  # noqa: E402
from care.search import reason as hit_reason  # noqa: E402
from care.search import search_jobs  # noqa: E402
from care.verify import check_requirements, verdict_text  # noqa: E402

from .responder import llm_reply, template_reply  # noqa: E402


@dataclass
class EngineResult:
    ranked: list[int] = field(default_factory=list)
    reasons: dict[int, str] = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)
    mode: str = "recommender"  # che do thuc su da dung
    latency_s: float = 0.0
    understood: bool = True  # False neu hoi thoai chua chua thuc the nao
    note: str = ""
    reply: str = ""  # cau tra loi cho nguoi dung (LLM viet, hoac cau mau)
    top: list[tuple[int, str]] = field(default_factory=list)  # (job, ly do) top mo rong de xem them
    avoid: list[str] = field(default_factory=list)  # khu vuc nguoi dung muon tranh
    query: dict | None = None  # che do agent: truy van co cau truc da hieu (luu vao meta de xem lai)


class FixedCandidates:
    """Recommender gia cho CarePipeline: tra dung danh sach ung vien da tim san (che do agent)."""

    def __init__(self, cands: list[tuple[int, float]]) -> None:
        self.cands = cands

    def topk(self, entity_ids, k, exclude_items=None):  # noqa: ARG002
        excl = set(exclude_items or ())
        return [(j, s) for j, s in self.cands if j not in excl][:k]


def explain(it, names: set[str]) -> str:
    hits = []
    if "role:" + it.role in names:
        hits.append("đúng vị trí")
    sk = [s for s in it.skills if "skill:" + s in names]
    if sk:
        hits.append("kỹ năng " + ", ".join(sk[:3]))
    if "loc:" + it.location in names:
        hits.append("khu vực " + it.location)
    if "level:" + it.level in names:
        hits.append("cấp độ " + it.level)
    if "company:" + it.company in names:
        hits.append("cùng công ty bạn quan tâm")
    return "Khớp: " + "; ".join(hits) if hits else "Gợi ý dựa trên các tin tương tự bạn đã quan tâm"


_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="care-llm")
W_ROLE, W_LEVEL, W_LOC, W_SKILL, W_COMPANY, W_NEG_LOC = 3.0, 1.5, 1.5, 0.7, 1.0, 3.0
_NEG = r"(?:không|khong|tránh|tranh|trừ|tru|ngoài|ngoai)"


def negated_locations(ctx: str, locs: list[str]) -> set[str]:
    """Khu vuc bi phu dinh trong cau ("khong muon lam o Ho Chi Minh") - cach bat don gian theo cum tu."""
    f = fold(ctx)
    out = set()
    for loc in locs:
        forms = "|".join(re.escape(fold(x)) for x in {loc, *LOC_PHRASES.get(loc, [])})  # "HCM", "Sai Gon"...
        if re.search(_NEG + r"\W+(?:\w+\W+){0,5}?(?:" + forms + r")\b", f):
            out.add(loc)
    return out


OVERRIDE_TYPES = ("role", "level", "loc")  # moi loai chi giu gia tri nguoi dung neu gan nhat
_ADDITIVE = re.compile(r"\b(?:hoac|cung duoc|them|ngoai ra|va ca)\b")
# tu phu dinh / loai tru (giu dau: "dung" bo dau trung "dùng", "đúng")
_NEG_CUE = re.compile(r"(?<!\w)(?:không|chẳng|chả|đừng|tránh|trừ|khỏi|ngoài|bỏ|ko|k0|no|not|except|without|avoid)(?!\w)")


@dataclass
class Prefs:
    stale: set[str] = field(default_factory=set)  # thuc the da bi yeu cau moi thay the
    neg_locs: set[str] = field(default_factory=set)  # khu vuc nguoi dung dang tranh (theo lan nhac gan nhat)
    avoid: dict[str, set[str]] = field(default_factory=lambda: {t: set() for t in OVERRIDE_TYPES})  # vi tri/cap bac/khu vuc


def current_prefs(turns: list[dict], cat) -> Prefs:
    """Yeu cau hien tai theo tung luot nguoi dung (bo qua luot phan hoi thich/khong hop).

    Vi tri, cap bac, khu vuc: luot gan nhat co nhac loai do se thay gia tri cu ("a thoi, HCM"),
    tru khi cau co tu noi them ("hoac", "cung duoc", "them"). Ky nang, cong ty, loai hinh thi cong don.
    Gia tri bi phu dinh ("khong muon HN", "tranh vi tri tester", "khong phai senior") lay theo lan nhac gan nhat,
    nen "khong HN" roi sau do "HN cung duoc" la het tranh."""
    latest: dict[str, set[str]] = {}
    seen: dict[str, set[str]] = {t: set() for t in OVERRIDE_TYPES}
    state: dict[str, bool] = {}  # "loc:Hà Nội" -> True = dang tranh
    for t in turns:
        if t.get("role") != "user" or t.get("kind") == "feedback":
            continue
        names = {cat.entities[e] for e in extract_entities(t["text"], cat, with_items=False)}
        negc = negated_constraints(t["text"])
        negc["loc"] |= negated_locations(t["text"], [n[4:] for n in names if n.startswith("loc:")])
        neg = {f"{typ}:{v}" for typ, vals in negc.items() for v in vals}
        for n in names:
            if n.split(":", 1)[0] in OVERRIDE_TYPES:
                state[n] = n in neg
        for n in neg:
            state[n] = True
        additive = bool(_ADDITIVE.search(fold(t["text"])))
        for typ in OVERRIDE_TYPES:
            mentioned = {n for n in names if n.startswith(typ + ":")}
            pos = mentioned - neg
            seen[typ] |= mentioned
            if pos:
                latest[typ] = (latest.get(typ, set()) | pos) if additive else pos
    avoided = {n for n, on in state.items() if on}
    stale = set(avoided)
    for typ in OVERRIDE_TYPES:
        stale |= seen[typ] - latest.get(typ, set())
    avoid = {typ: {n.split(":", 1)[1] for n in avoided if n.startswith(typ + ":")} for typ in OVERRIDE_TYPES}
    return Prefs(stale, avoid["loc"], avoid)


class HybridRecommender:
    """Recommender + diem khop thuoc tinh cung (vi tri, cap bac, khu vuc, ky nang, cong ty).

    Recommender hoc tu hoi thoai tong hop nen voi cau nhieu dieu kien no co the bo sot vi tri nguoi dung neu ro.
    Diem thuoc tinh dua cac tin khop dung vi tri/cap bac/khu vuc vao danh sach ung vien (cho ca che do CARE),
    diem recommender (chuan hoa ve [0, 1]) quyet dinh thu tu giua cac tin khop nhu nhau."""

    def __init__(self, rec, cat, neg_locs: set[str], drop: set[str] | None = None) -> None:
        self.rec, self.cat, self.neg_locs = rec, cat, neg_locs
        self.drop = drop or set()  # ten thuc the bo khoi dau vao (yeu cau cu, khu vuc bi tranh, tin chi luot qua)

    def __getattr__(self, name):  # cac thuoc tinh khac chuyen cho recommender goc
        return getattr(self.rec, name)

    def topk(self, entity_ids, k, exclude_items=None):
        entity_ids = [e for e in entity_ids if self.cat.entities[e] not in self.drop]
        names = {self.cat.entities[e] for e in entity_ids}
        base = dict(self.rec.topk(entity_ids, len(self.cat.items), exclude_items))
        top = max(base.values()) if base else 1.0
        has_attr = any(n.split(":")[0] in ("role", "level", "loc", "skill", "company") for n in names)
        scored = []
        for j, p in base.items():
            it = self.cat.items[j]
            s = p / top
            if has_attr:
                if "role:" + it.role in names:
                    s += W_ROLE
                if "level:" + it.level in names:
                    s += W_LEVEL
                if "loc:" + it.location in names and it.location not in self.neg_locs:
                    s += W_LOC
                if it.location in self.neg_locs:
                    s -= W_NEG_LOC
                s += W_SKILL * min(3, sum("skill:" + x in names for x in it.skills))
                if "company:" + it.company in names:
                    s += W_COMPANY
            scored.append((j, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class Engine:
    def __init__(self) -> None:
        self.cat: Catalog | None = None
        self.rec: CARERecommender | None = None
        self._llm = None
        self.llm_error: str | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self.cat is None:
                self.cat = Catalog.load(settings.catalog_path)
                self.rec = CARERecommender.load(settings.checkpoint_path, self.cat)

    @property
    def loaded(self) -> bool:
        return self.rec is not None

    def llm(self):
        """Nap LLM theo yeu cau; neu loi thi ghi lai va quay ve recommender thuan."""
        if settings.care_llm.lower() == "none" or self.llm_error:
            return None
        with self._lock:
            if self._llm is None:
                try:
                    from care.llm import load_llm

                    self._llm = load_llm(settings.care_llm)
                    # phuc vu nguoi dung that: khong cho NIM treo hang phut, loi thi quay ve recommender
                    if hasattr(self._llm, "retries"):
                        self._llm.retries, self._llm.timeout = 2, 20.0
                except Exception as e:  # noqa: BLE001
                    self.llm_error = type(e).__name__ + ": " + str(e)
                    return None
        return self._llm

    def understand(self, turns: list[dict], llm) -> tuple[Query, str]:
        """Buoc 1 cua agent: LLM doc yeu cau thanh truy van co cau truc; LLM loi thi dung bo nhan dien quy tac."""
        note = ""
        if llm is not None:
            try:
                q = _POOL.submit(parse_query, llm, turns, self.cat).result(timeout=settings.agent_timeout)
                return self.ground(q, turns), note
            except FutureTimeout:
                note = f"LLM quá {settings.agent_timeout:.0f} giây khi đọc yêu cầu nên dùng bộ nhận diện quy tắc"
            except Exception as e:  # noqa: BLE001
                note = "LLM chưa đọc được yêu cầu (" + (str(e)[:60] or type(e).__name__) + ") nên dùng bộ nhận diện quy tắc"
        else:
            note = "LLM chưa sẵn sàng nên dùng bộ nhận diện quy tắc"
        user_text = "\n".join(t["text"] for t in turns if t.get("role") == "user" and t.get("kind") != "feedback")
        prefs = current_prefs(turns, self.cat)
        names = {self.cat.entities[e] for e in extract_entities(user_text, self.cat, with_items=False)} - prefs.stale
        return rules_query(names, prefs.avoid, user_text), note

    def ground(self, q: Query, turns: list[dict]) -> Query:
        """Doi chieu truy van cua LLM voi bang chung trong loi nguoi dung (bo nhan dien quy tac), sua 3 loi hay gap:
        - gia tri cu bi yeu cau moi thay the ("thoi cho minh xem o Ha Noi") khong phai dieu tranh -> bo khoi avoid;
        - LLM bo trong vi tri trong khi quy tac nhan ra ro rang ("nhan vien IT") -> bo sung;
        - cap bac "muon" chi suy ra tu dieu tranh ("chua du kinh nghiem, dung goi y senior") -> bo;
        - "o dau cung duoc tru HCM" bi LLM viet thanh danh sach moi tinh con lai -> chi giu khu vuc nguoi dung noi.
        Moi chinh sua ghi vao q.grounded de giai thich va do dem khi danh gia."""
        user = [t["text"] for t in turns if t.get("role") == "user" and t.get("kind") != "feedback"]
        said = "\n".join(user)
        prefs = current_prefs(turns, self.cat)
        per_turn = [{self.cat.entities[e] for e in extract_entities(t, self.cat, with_items=False)} for t in user]
        names = set().union(*per_turn) if per_turn else set()
        if not _NEG_CUE.search(said.lower()):  # khong co tu phu dinh nao: khong the co dieu tranh
            gone = [f"{k}:{v}" for k in q.avoid for v in q.avoid[k]]
            if gone:
                q.avoid = {k: [] for k in q.avoid}
                q.grounded.append("bỏ tránh " + ", ".join(gone) + " (người dùng không nói điều gì muốn tránh)")
        for k in OVERRIDE_TYPES:
            keep = []
            for v in q.avoid[k]:
                last = max((i for i, ns in enumerate(per_turn) if f"{k}:{v}" in ns), default=None)
                replaced = (f"{k}:{v}" in prefs.stale and v not in prefs.avoid.get(k, set())
                            and last is not None and not _NEG_CUE.search(user[last].lower()))
                if replaced:
                    q.grounded.append(f"bỏ tránh {k}:{v} (giá trị cũ đã được thay)")
                else:
                    keep.append(v)
            q.avoid[k] = keep
        asked_relax = any("chấp nhận đổi" in t.get("text", "") for t in turns if t.get("role") != "user")
        if not q.want["role"] and not asked_relax:  # tra loi cau hoi noi dieu kien: LLM co the co y bo vi tri
            roles = sorted(n[5:] for n in names - prefs.stale if n.startswith("role:") and n[5:] not in q.avoid["role"])
            if roles:
                q.want["role"] = roles
                q.grounded.append("thêm vị trí " + ", ".join(roles) + " (nhận ra trong lời người dùng)")
        if q.avoid["level"] and q.want["level"]:
            stated = {n[6:] for n in names if n.startswith("level:")}
            drop = [v for v in q.want["level"] if v not in stated]
            if drop:
                q.want["level"] = [v for v in q.want["level"] if v in stated]
                q.grounded.append("bỏ cấp bậc " + ", ".join(drop) + " (người dùng chỉ nói điều tránh)")
        if q.avoid["loc"] and len(q.want["loc"]) >= 5:  # "o dau cung duoc tru HCM": LLM liet ke moi tinh con lai
            stated = {n[4:] for n in names if n.startswith("loc:")} - set(q.avoid["loc"])
            keep = [v for v in q.want["loc"] if v in stated]
            q.grounded.append(f"bỏ liệt kê {len(q.want['loc']) - len(keep)} khu vực (người dùng chỉ nói khu vực muốn tránh)")
            q.want["loc"] = keep
        return q

    def recommend_agent(self, turns: list[dict], exclude: set[int], n: int) -> EngineResult:
        """Che do agent: hieu yeu cau (LLM) -> tim theo truy van + recommender -> LLM xep lai -> tra loi."""
        t0 = time.time()
        ctx = context_text({"turns": turns})
        llm = self.llm()
        q, note = self.understand(turns, llm)
        liked = [t["job"] for t in turns if t.get("kind") == "feedback" and t.get("value") == "like"]
        if q.empty() and not liked:
            return EngineResult(understood=False, query=q.to_dict())
        # recommender dong vai tro mot nguon tin hieu: thuc the trong danh muc + tin nguoi dung da thich
        # (nut Thich, hoac ten tin nguoi dung tu nhac trong loi noi - giong che do CARE)
        said = "\n".join(t["text"] for t in turns if t.get("role") == "user" and t.get("kind") != "feedback")
        named = [e for e in extract_entities(said, self.cat) if self.cat.entities[e].startswith("job:")]
        eids = [self.cat.ent2id[x] for x in q.names() if x in self.cat.ent2id] + [self.cat.item_eid(j) for j in liked]
        eids = list(dict.fromkeys(eids + named))
        base = dict(self.rec.topk(eids, len(self.cat.items), exclude)) if eids else {}
        hits = search_jobs(self.cat, q, base, exclude)
        by = {h.idx: h for h in hits}
        order = [h.idx for h in hits]
        roles = set(q.want["role"])
        # khong du tin khop moi dieu kien chinh -> cac phuong an noi; van hien tin gan dung kem ly do lech
        plan = relax(self.cat, q, hits, n)
        relaxing = bool(plan.alts)
        if relaxing:
            head = interleave(plan, n)
            order = head + [j for j in plan.full + [x for a in plan.alts for x in a.items] + order if j not in head]
            order = list(dict.fromkeys(order))

        # goi cong cu song song: LLM xep lai top-k (khi khong phai noi) va doc mo ta kiem "yeu cau khac"
        futs = {}
        if llm is not None and settings.agent_rerank and not relaxing:
            cands = [(j, by[j].score) for j in order[:settings.care_k]]
            pipe = CarePipeline(self.cat, FixedCandidates(cands), llm, settings.care_strategy, settings.care_adapt,
                                k=settings.care_k, n_out=max(n, 5))
            futs["rerank"] = _POOL.submit(pipe.run, ctx, exclude)
        checked = order[:max(n + 5, 10)]
        if llm is not None and q.other:
            futs["verify"] = _POOL.submit(check_requirements, llm, [self.cat.items[j] for j in checked], q.other)
        marks: dict[int, list[str]] = {}
        for name, fut in futs.items():
            try:
                out = fut.result(timeout=settings.care_timeout)
            except Exception as e:  # noqa: BLE001  (qua gio / NIM loi: bo qua cong cu nay)
                msg = "quá giờ" if isinstance(e, FutureTimeout) else (str(e)[:60] or type(e).__name__)
                note = note or {"rerank": "LLM chưa xếp lại được", "verify": "chưa đọc được mô tả tin"}[name] + f" ({msg})"
                continue
            if name == "rerank":
                head = fuse_ranks([j for j, _ in cands], list(out.ranked), settings.care_fuse_w, settings.care_fuse_c)
                order = head + order[len(cands):]
            else:
                marks = out
        if not relaxing:  # sort on dinh: tin vi pham xuong cuoi; tin khop du dieu kien chinh, roi dung vi tri, len truoc
            full = set(plan.full)
            order.sort(key=lambda j: (bool(by[j].violations), bool(plan.groups) and j not in full,
                                      bool(roles) and self.cat.items[j].role not in roles))
        if marks:  # mo ta tin noi ro la trai yeu cau khac: xuong sau (on dinh, khong loai)
            order.sort(key=lambda j: "no" in marks.get(j, ()))
        ranked = order[:n]

        def why(j: int) -> str:
            a = alt_of(plan, j) if relaxing and j not in plan.full else None
            r = relaxed_reason(self.cat, q, by[j], a) if a else hit_reason(by[j])
            if j in marks:
                r += " | " + verdict_text(q.other, marks[j])
            return r

        reasons = {j: why(j) for j in ranked}
        desc = q.describe()
        question = relax_question(q, plan) if relaxing else None
        if relaxing:
            full_desc = " + ".join(group_label(q, g) for g in plan.groups)
            desc += (f". Chỉ có {len(plan.full)} tin khớp đủ {full_desc}. Các tin còn lại là phương án nới điều kiện "
                     "(lý do từng tin ghi rõ lệch điều kiện nào); hãy nói rõ điều này với người dùng")
            note = note or f"chỉ có {len(plan.full)} tin khớp đủ điều kiện, các tin sau là phương án nới điều kiện"
        if q.other:
            if marks:
                desc += ". Kết quả đọc mô tả tin về yêu cầu khác: " + "; ".join(
                    f"[{i + 1}] {verdict_text(q.other, marks[j])}" for i, j in enumerate(ranked) if j in marks)
            else:
                desc += " (các yêu cầu khác chưa kiểm tra được trong mô tả tin)"
        # cong ty nguoi dung nhac nhung khong co trong ket qua (vd. cong ty khong tuyen vi tri do)
        unmet = [f"công ty {', '.join(q.want['company'])}"] if q.want["company"] and not any(
            has(self.cat.items[j], "company", v) for j in ranked for v in q.want["company"]) else []
        if unmet:
            desc += ". KHÔNG có tin nào khớp " + "; ".join(unmet) + " (hãy nói rõ điều này với người dùng)"
            note = note or ("chưa có tin nào khớp " + "; ".join(unmet))
        reply = ""
        if ranked and llm is not None and settings.care_reply:
            try:
                fut = _POOL.submit(llm_reply, llm, ctx, q.names(), set(q.avoid["loc"]),
                                   [self.cat.items[j] for j in ranked], desc, question)
                reply, llm_why = fut.result(timeout=settings.care_reply_timeout)
                for i, j in enumerate(ranked):
                    # chi thay ly do cua tin khop du; tin noi / vi pham giu ly do he thong (ghi ro lech gi)
                    if llm_why.get(i + 1) and not by[j].violations and not (relaxing and j not in plan.full):
                        reasons[j] = llm_why[i + 1] + (" | " + verdict_text(q.other, marks[j]) if j in marks else "")
            except Exception as e:  # noqa: BLE001
                reply = ""
                note = note or ("LLM chưa viết được câu trả lời: " + (str(e)[:60] or type(e).__name__))
        if ranked and not reply:
            reply = template_reply(q.names(), set(q.avoid["loc"]), len(ranked), note, prefs=q.describe(),
                                   question=question)
        top = [(j, reasons.get(j) or why(j)) for j in order[:max(settings.care_top, len(ranked))]]
        query = q.to_dict() | {"full": len(plan.full), "relaxed": [list(a.dropped) for a in plan.alts]}
        return EngineResult(ranked, reasons, q.tags(), "agent", round(time.time() - t0, 3), True, note, reply, top,
                            sorted(q.avoid["loc"]), query)

    def recommend(self, turns: list[dict], exclude: set[int], n: int, mode: str) -> EngineResult:
        self.load()
        assert self.cat is not None and self.rec is not None
        if mode == "agent":
            return self.recommend_agent(turns, exclude, n)
        ctx = context_text({"turns": turns})
        # thuc the chi lay tu loi nguoi dung (va phan hoi thich/khong hop): cau tra loi cua LLM co the nhac
        # "Da Nang", "senior"... khi hoi lai, nhung do khong phai yeu cau cua nguoi dung
        user_ctx = "\n".join(t["text"] for t in turns if t.get("role") == "user")
        names = {self.cat.entities[e] for e in extract_entities(user_ctx, self.cat)}
        if not names:
            return EngineResult(entities=[], understood=False)
        t0 = time.time()
        prefs = current_prefs(turns, self.cat)
        # tin da hien nhung nguoi dung chua bam thich/khong hop: ten co trong ngu canh cho LLM doc,
        # nhung khong dua vao recommender nhu mot tin nguoi dung quan tam
        rated = {t["job"] for t in turns if t.get("kind") == "feedback"}
        shown = {j for t in turns for j in t.get("shown", ())}
        all_names = {self.cat.entities[e] for e in extract_entities(ctx, self.cat)}
        drop = prefs.stale | {f"job:{j}" for j in shown - rated} | (all_names - names)
        names -= drop
        attr = sorted(x for x in names if not x.startswith("job:"))
        rec = HybridRecommender(self.rec, self.cat, prefs.neg_locs, drop)
        llm = self.llm() if mode == "care" else None
        used, note = "recommender", ""
        if mode == "care" and llm is None:
            note = "LLM chưa sẵn sàng nên dùng recommender thuần" + (": " + self.llm_error if self.llm_error else "")
        order: list[int] | None = None  # toan bo thu tu (top hien trong chat + phan xem them)
        if llm is not None:
            try:
                pipe = CarePipeline(self.cat, rec, llm, settings.care_strategy, settings.care_adapt,
                                    k=settings.care_k, n_out=max(n, 5))
                fut = _POOL.submit(pipe.run, ctx, exclude)
                try:
                    res = fut.result(timeout=settings.care_timeout)
                except FutureTimeout:
                    raise RuntimeError(f"quá {settings.care_timeout:.0f} giây không có phản hồi") from None
                cands = [j for j, _ in res.candidates]
                if settings.care_fuse:  # ghep thu hang recommender + LLM (tot hon dung rieng LLM, runs/eval_fusion)
                    order = fuse_ranks(cands, list(res.ranked), settings.care_fuse_w, settings.care_fuse_c)
                else:  # chi theo LLM; LLM tra it hon so can thi bu tu ung vien cua recommender, giu thu tu
                    order = list(res.ranked) + [j for j in cands if j not in res.ranked]
                used = "care"
            except Exception as e:  # noqa: BLE001  (NIM qua tai, het luot, mat mang...)
                note = "LLM đang lỗi (" + str(e)[:80] + ") nên dùng recommender thuần"
                order = None
        if order is None:
            order = CarePipeline(self.cat, rec, None, "recommender", n_out=max(n, settings.care_top)).run(ctx, exclude).ranked
        order = [j for j in order if j not in exclude]
        roles = {x[5:] for x in names if x.startswith("role:")}
        if roles and used == "care":  # LLM doi khi xep tin sai vi tri len dau: dua tin dung vi tri len truoc
            order.sort(key=lambda j: self.cat.items[j].role not in roles)  # sort on dinh, giu thu tu da ghep
        order = demote(self.cat, order, prefs.avoid)  # tin vi pham dieu nguoi dung khong muon xuong cuoi
        ranked = order[:n]
        reasons = {j: explain(self.cat.items[j], names) for j in ranked}
        reply = ""
        if ranked and used == "care" and settings.care_reply:
            # LLM viet cau tra loi + ly do tung tin; loi/qua gio thi giu cau mau va ly do theo thuoc tinh
            items = [self.cat.items[j] for j in ranked]
            try:
                fut = _POOL.submit(llm_reply, llm, ctx, attr, prefs.neg_locs, items)
                reply, why = fut.result(timeout=settings.care_reply_timeout)
                for i, j in enumerate(ranked):
                    if why.get(i + 1):
                        reasons[j] = why[i + 1]
            except Exception as e:  # noqa: BLE001
                reply = ""
                note = note or ("LLM chưa viết được câu trả lời: " + (str(e)[:60] or type(e).__name__))
        if ranked and not reply:
            reply = template_reply(attr, prefs.neg_locs, len(ranked), note)
        # top mo rong (mac dinh 30): cac tin dang hien truoc, roi phan con lai cua thu tu da ghep,
        # thieu thi bu tu ung vien tiep theo cua recommender
        top: list[tuple[int, str]] = []
        if ranked:
            rest = order[len(ranked):]
            if len(order) < settings.care_top:
                more = rec.topk(extract_entities(ctx, self.cat), settings.care_top + len(order), exclude)
                rest += demote(self.cat, [j for j, _ in more if j not in order], prefs.avoid)
            rest = rest[:max(0, settings.care_top - len(ranked))]
            top = [(j, reasons[j]) for j in ranked] + [(j, explain(self.cat.items[j], names)) for j in rest]
        return EngineResult(ranked, reasons, attr, used, round(time.time() - t0, 3), True, note, reply, top,
                            sorted(prefs.neg_locs))

    def label(self, idx: int) -> str:
        self.load()
        return self.cat.items[idx].label


engine = Engine()
