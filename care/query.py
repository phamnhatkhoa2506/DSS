"""Hieu yeu cau tim viec thanh truy van co cau truc (che do agent).

`parse_query` cho LLM doc loi nguoi dung trong ca hoi thoai va tra JSON: dieu muon, dieu tranh, luong toi thieu,
yeu cau khac. LLM chi duoc chon vi tri / cap bac / khu vuc / hinh thuc trong danh sach cua danh muc; ky nang va
cong ty viet tu do roi duoc so khop voi danh muc (`normalize`). Gia tri khong khop duoc dua vao `other` de
khong mat thong tin. `rules_query` la duong du phong khi LLM loi: dung bo nhan dien theo quy tac cu.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from rapidfuzz import fuzz

from .catalog import GENERIC_SKILLS, Catalog, fold
from .entities import LEVEL_PHRASES, LOC_PHRASES, ROLE_PHRASES, SKILL_SURFACE, TYPE_PHRASES
from .salary import USD_TO_TRIEU

KINDS = ("role", "level", "loc", "type", "skill", "company")
LABEL = {"role": "vị trí", "level": "cấp bậc", "loc": "khu vực", "type": "hình thức", "skill": "kỹ năng",
         "company": "công ty"}


@dataclass
class Query:
    want: dict[str, list[str]] = field(default_factory=lambda: {k: [] for k in KINDS})
    avoid: dict[str, list[str]] = field(default_factory=lambda: {k: [] for k in KINDS})
    salary_min: float | None = None  # trieu VND / thang
    other: list[str] = field(default_factory=list)  # yeu cau khong co trong danh muc ("khong OT", "tieng Anh")
    source: str = "llm"
    grounded: list[str] = field(default_factory=list)  # chinh sua khi doi chieu voi loi nguoi dung (engine.ground)

    def empty(self) -> bool:
        return not (any(self.want.values()) or any(self.avoid.values()) or self.salary_min or self.other)

    def names(self) -> list[str]:
        """Ten thuc the duong ("role:backend", ...) - dinh dang chung voi recommender va bang diem tieu chi."""
        return [f"{k}:{v}" for k in KINDS for v in self.want[k]]

    def tags(self) -> list[str]:
        out = self.names()
        if self.salary_min:
            out.append(f"lương:≥{self.salary_min:g} triệu")
        out += [f"tránh:{v}" for k in KINDS for v in self.avoid[k]]
        return out

    def describe(self) -> str:
        parts = []
        for k in KINDS:
            if self.want[k]:
                vals = [ROLE_PHRASES.get(v, [v])[0] if k == "role" else v for v in self.want[k]]
                parts.append(f"{LABEL[k]} {', '.join(vals)}")
        if self.salary_min:
            parts.append(f"lương từ {self.salary_min:g} triệu/tháng")
        av = [v for k in KINDS for v in self.avoid[k]]
        if av:
            parts.append("tránh " + ", ".join(av))
        if self.other:
            parts.append("yêu cầu khác: " + "; ".join(self.other))
        return "; ".join(parts)

    def to_dict(self) -> dict:
        return {"want": self.want, "avoid": self.avoid, "salary_min": self.salary_min, "other": self.other,
                "source": self.source, "grounded": self.grounded}


# ---- tu vung danh muc ------------------------------------------------------
@dataclass
class Vocab:
    role: list[str]
    level: list[str]
    loc: list[str]
    type: list[str]
    skill: dict[str, str]  # dang fold -> ten ky nang trong danh muc
    company: dict[str, str]


def _build_vocab(cat: Catalog) -> Vocab:
    items = cat.items
    roles = sorted({it.role for it in items})
    levels = [x for x in ("fresher", "junior", "mid", "senior", "lead") if any(it.level == x for it in items)]
    count: dict[str, int] = {}
    for it in items:
        count[it.location] = count.get(it.location, 0) + 1
    locs = sorted(x for x, c in count.items() if c >= 2 and x and x != "Khác")  # bo dia diem nhap loi chi co 1 tin
    types = sorted({it.job_type for it in items if it.job_type})
    skills = {fold(s): s for it in items for s in it.skills}
    comps = {fold(it.company): it.company for it in items if it.company and it.company != "N/A"}
    return Vocab(roles, levels, locs, types, skills, comps)


def vocab(cat: Catalog) -> Vocab:
    v = getattr(cat, "_query_vocab", None)  # Catalog la dataclass khong bam duoc: cache ngay tren doi tuong
    if v is None:
        v = cat._query_vocab = _build_vocab(cat)  # type: ignore[attr-defined]
    return v


def _closed(kind: str, value: str, v: Vocab) -> str | None:
    """Gia tri cua tap dong (vi tri, cap bac, khu vuc, hinh thuc) -> ten trong danh muc."""
    allowed = getattr(v, kind)
    f = fold(value).strip()
    for a in allowed:
        if fold(a) == f or fold(a.replace("_", " ")) == f:
            return a
    phrases = {"role": ROLE_PHRASES, "level": LEVEL_PHRASES, "loc": LOC_PHRASES, "type": TYPE_PHRASES}[kind]
    for key, plist in phrases.items():
        if key in allowed and any(fold(p) == f for p in plist):
            return key
    if kind == "level":
        if f in ("middle", "mid-level", "mid level"):
            return "mid"
        if f in ("intern", "internship", "thuc tap", "thuc tap sinh", "entry", "entry level", "moi ra truong"):
            return "fresher"
    if kind == "type" and f in ("intern", "thuc tap", "thuc tap sinh"):
        return "internship" if "internship" in allowed else None
    return None


def _skill(value: str, v: Vocab) -> str | None:
    f = fold(value).strip()
    f = SKILL_SURFACE.get(f, f)
    if f in v.skill:
        return v.skill[f]
    for alt in (f.replace(" ", ""), f.replace(".js", ""), f + ".js", f.replace("-", " ")):
        if alt in v.skill:
            return v.skill[alt]
    return None


def _company(value: str, v: Vocab) -> str | None:
    """Ten cong ty nguoi dung go -> gia tri loc. Ten ngan nam nguyen tu trong ten day du ("Vietcombank" trong
    "... (VCBS - Vietcombank Securities)") duoc giu nguyen cach viet: cong cu tim viec khop moi cong ty chua ten
    do, vi danh muc ghi mot cong ty duoi nhieu ten. Khong khop thi so mo (go sai chinh ta)."""
    f = fold(value).strip()
    if len(f) < 2:
        return None
    if f in v.company and len(f) < 3:
        return v.company[f]
    if len(f) >= 3:
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(f) + r"(?![a-z0-9])")
        hits = [name for fc, name in v.company.items() if pat.search(fc)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return value.strip()
    best, score = None, 0.0
    for fc, name in v.company.items():
        s = fuzz.ratio(f, fc)
        if s > score:
            best, score = name, s
    return best if score >= 90 else None


def normalize(raw: dict, cat: Catalog) -> Query:
    """JSON cua LLM -> Query voi gia tri trong danh muc; gia tri la dua vao `other`."""
    v = vocab(cat)
    q = Query()
    for side in ("want", "avoid"):
        block = raw.get(side) or {}
        if not isinstance(block, dict):
            continue
        for k in KINDS:
            vals = block.get(k) or []
            if isinstance(vals, str):
                vals = [vals]
            for val in vals:
                if not isinstance(val, str) or not val.strip():
                    continue
                if k == "skill":
                    hit = _skill(val, v)
                elif k == "company":
                    hit = _company(val, v)
                else:
                    hit = _closed(k, val, v)
                if k == "loc" and hit is None and fold(val) in ("remote", "lam tu xa"):
                    hit = "Remote"
                if hit is None:
                    q.other.append(("không muốn " if side == "avoid" else "") + f"{LABEL[k]} {val.strip()}")
                elif hit not in getattr(q, side)[k]:
                    getattr(q, side)[k].append(hit)
    for k in KINDS:  # mot gia tri vua muon vua tranh: tin dieu tranh (an toan hon)
        q.want[k] = [x for x in q.want[k] if x not in q.avoid[k]]
    q.want["skill"] = [s for s in q.want["skill"] if s not in GENERIC_SKILLS] or q.want["skill"]
    sal = raw.get("salary_min")
    try:
        sal = float(sal) if sal not in (None, "", 0) else None
    except (TypeError, ValueError):
        sal = None
    if sal:
        if str(raw.get("salary_currency", "VND")).upper().startswith("USD"):
            sal *= USD_TO_TRIEU
        elif sal >= 100_000:  # LLM ghi so dong
            sal /= 1e6
        q.salary_min = round(sal, 1)
    other = raw.get("other") or []
    q.other += [o.strip() for o in ([other] if isinstance(other, str) else other) if isinstance(o, str) and o.strip()]
    q.other = list(dict.fromkeys(q.other))[:6]
    return q


# ---- LLM -------------------------------------------------------------------
SYSTEM = ("Bạn là bộ phân tích yêu cầu tìm việc IT. Bạn chỉ trả về đúng một đối tượng JSON hợp lệ, "
          "không giải thích, không markdown.")

TASK = """Đọc các lượt của NGƯỜI DÙNG (theo thứ tự thời gian) và trích YÊU CẦU HIỆN TẠI của họ.
- Lượt sau thay thế lượt trước nếu người dùng đổi ý ("à thôi, cho mình ở HCM" thì chỉ còn HCM; "chuyển sang tester" thì chỉ còn tester). Giá trị cũ bị thay thế chỉ bị bỏ khỏi want, KHÔNG đưa vào avoid. Nếu họ nói thêm ("Đà Nẵng cũng được") thì giữ cả hai.
- "want" là điều người dùng muốn, "avoid" CHỈ gồm điều họ nói rõ là không muốn / tránh / trừ / khỏi.
- Không suy ra want từ avoid: "đừng gợi ý senior hay lead" chỉ ghi avoid.level, KHÔNG tự thêm want.level.
- "X cũng được" sau khi từng tránh X nghĩa là bỏ X khỏi avoid (và có thể thêm X vào want).
- Chỉ ghi giá trị người dùng thực sự nhắc tới; không tự thêm giá trị khác, không liệt kê các giá trị còn lại.
- Phản hồi thích / không hợp về một tin cụ thể KHÔNG phải yêu cầu mới.
- Nếu người dùng trả lời câu hỏi của hệ thống về việc ưu tiên giữ điều kiện nào, hãy giữ điều kiện họ chọn và BỎ khỏi want điều kiện họ chấp nhận đổi (không đưa vào avoid).
- role chỉ được chọn trong: {roles}
- level chỉ được chọn trong: {levels} (fresher = mới ra trường / thực tập, junior = 1-2 năm, mid = 2-4 năm, senior = 5+ năm, lead = trưởng nhóm)
- loc chỉ được chọn trong: {locs}
- type chỉ được chọn trong: {types}
- skill: tên công nghệ / kỹ năng (python, react, sql...). company: tên công ty người dùng nhắc, giữ nguyên cách viết của họ.
- Mọi vị trí người dùng nhắc đều phải được xếp vào một role trong danh sách (chọn role gần nhất theo mô tả trong ngoặc), không bỏ trống.
- salary_min: mức lương tối thiểu một tháng người dùng yêu cầu (số), salary_currency: "VND_trieu" hoặc "USD". Không nói thì null.
- other: yêu cầu khác không thuộc các mục trên, viết ngắn (vd "không OT", "công ty nước ngoài", "lương cao").

Hội thoại (lời người dùng và câu hỏi gần nhất của hệ thống):
{turns}

Trả về JSON đúng dạng:
{{"want": {{"role": [], "level": [], "loc": [], "type": [], "skill": [], "company": []}},
 "avoid": {{"role": [], "level": [], "loc": [], "type": [], "skill": [], "company": []}},
 "salary_min": null, "salary_currency": "VND_trieu", "other": []}}"""

ROLE_HINT = {"ml_ai": "AI/ML/data scientist", "data_analyst": "data analyst/BI/phân tích dữ liệu",
             "data_eng": "data engineer/kỹ sư dữ liệu", "backend": "backend/lập trình server",
             "frontend": "frontend/giao diện web", "fullstack": "fullstack", "mobile": "mobile/android/ios/flutter",
             "devops_cloud": "devops/cloud/SRE/sysadmin/hạ tầng", "qa": "tester/QA/QC/kiểm thử",
             "ba_po": "business analyst/product owner/phân tích nghiệp vụ",
             "security_network": "bảo mật/an ninh mạng/kỹ sư mạng, quản trị mạng",
             "it_support": "IT support/helpdesk/nhân viên IT, hỗ trợ kỹ thuật", "software": "kỹ sư phần mềm chung",
             "management": "quản lý dự án/PM", "embedded": "nhúng/IoT", "non_it": "ngoài IT (sales, kế toán)",
             "other": "vị trí IT khác"}


def last_question(text: str) -> str:
    """Cau hoi cuoi trong luot cua he thong (de hieu cau tra loi ngan "giu Da Nang nhe")."""
    text = re.sub(r"\s*Các tin đã gợi ý:.*$", "", text, flags=re.S)
    qs = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", text) if s.strip().endswith("?")]
    return qs[-1][:300] if qs else ""


def user_turns_text(turns: list[dict]) -> str:
    lines = []
    for t in turns:
        if t.get("role") != "user":
            q = last_question(t.get("text", ""))
            if q:
                lines.append(f"- (Hệ thống hỏi: {q})")
            continue
        tag = " (phản hồi về một tin)" if t.get("kind") == "feedback" else ""
        lines.append(f"- Người dùng{tag}: {t['text']}")
    return "\n".join(lines)


def build_prompt(turns: list[dict], cat: Catalog) -> str:
    v = vocab(cat)
    roles = ", ".join(f"{r} ({ROLE_HINT[r]})" if r in ROLE_HINT else r for r in v.role)
    return TASK.format(roles=roles, levels=", ".join(v.level), locs=", ".join(v.loc), types=", ".join(v.type),
                       turns=user_turns_text(turns))


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("LLM không trả JSON")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("JSON bị cắt")


def parse_query(llm, turns: list[dict], cat: Catalog) -> Query:
    raw = llm.generate(SYSTEM, build_prompt(turns, cat), max_new_tokens=500)
    q = normalize(extract_json(raw), cat)
    q.source = "llm"
    return q


# ---- du phong theo quy tac -------------------------------------------------
_SAL = re.compile(r"(?:luong|thu nhap|income|salary)\D{0,25}?(\d+(?:[.,]\d+)?)\s*(trieu|tr\b|m\b|usd|\$|k\b)?")


def salary_from_text(text: str) -> float | None:
    """Muc luong toi thieu trong cau, lan nhac gan nhat ("luong tren 20 trieu", "salary 1000 usd")."""
    val = None
    for m in _SAL.finditer(fold(text)):
        x = float(m.group(1).replace(",", "."))
        unit = m.group(2) or ""
        if unit in ("usd", "$"):
            x *= USD_TO_TRIEU
        elif unit == "k":
            x *= USD_TO_TRIEU * 1000 if x < 20 else USD_TO_TRIEU
        elif x >= 100_000:
            x /= 1e6
        elif x >= 300 and not unit:
            x *= USD_TO_TRIEU
        val = round(x, 1)
    return val


def rules_query(names: set[str], avoid: dict[str, set[str]], user_text: str) -> Query:
    q = Query(source="rules")
    for n in sorted(names):
        k, _, v = n.partition(":")
        if k in KINDS and v not in q.want[k]:
            q.want[k].append(v)
    for k, vals in avoid.items():
        if k in KINDS:
            q.avoid[k] = sorted(vals)
            q.want[k] = [x for x in q.want[k] if x not in vals]
    q.salary_min = salary_from_text(user_text)
    return q
