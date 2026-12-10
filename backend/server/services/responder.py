"""Soan cau tra loi cho nguoi dung sau khi da xep hang viec lam.

* `llm_reply`: LLM viet 2-4 cau tu nhien (tom tat nhu cau, noi bat tin hop nhat, luu y danh doi, hoi them
  thong tin con thieu) va mot ly do ngan cho tung tin. Chi duoc noi ve cac tin da cho, khong bia luong/phuc loi.
* `template_reply`: khi khong co LLM hoac LLM loi - tom tat yeu cau da hieu va hoi thong tin con thieu.
"""
from __future__ import annotations

import re
import unicodedata

from care.entities import LEVEL_PHRASES, ROLE_PHRASES, TYPE_PHRASES
from care.salary import fmt_range, parse_salary

SYSTEM = ("Bạn là trợ lý tư vấn việc làm IT, nói tiếng Việt thân thiện, ngắn gọn, xưng 'mình' và gọi người dùng là 'bạn'. "
          "Bạn chỉ được nói về các tin tuyển dụng được cung cấp, không bịa thêm lương, phúc lợi hay thông tin công ty. "
          "Luôn viết hoàn toàn bằng tiếng Việt, kể cả khi tin tuyển dụng viết bằng ngôn ngữ khác.")
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")  # chu Trung/Nhat/Han lot vao cau tra loi

TASK = """### Lịch sử hội thoại
{context}

### Yêu cầu hiện tại của người dùng (hệ thống đã hiểu)
{prefs}

### Các tin đã chọn cho lượt này (theo thứ tự phù hợp)
{jobs}

### Nhiệm vụ
Viết câu trả lời cho lượt cuối của người dùng, đúng định dạng sau và không thêm gì khác:
TRẢ LỜI:
<2 đến 4 câu: xác nhận ngắn nhu cầu; nêu 1-2 tin nổi bật nhất và vì sao; nếu tin nào lệch yêu cầu (cấp độ, khu vực) thì nói thẳng; kết thúc bằng đúng 1 câu hỏi giúp lọc tốt hơn{ask}>
LÝ DO:
[1] <lý do ngắn, tối đa 20 từ, cho tin [1]>
[2] <...>
(đủ {n} dòng, mỗi tin một dòng)"""


def _attr_text(names: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for n in sorted(names):
        typ, _, v = n.partition(":")
        if typ == "role":
            v = ROLE_PHRASES.get(v, [v])[0]
        elif typ == "level":
            v = LEVEL_PHRASES.get(v, [v])[0]
        elif typ == "type":
            v = TYPE_PHRASES.get(v, [v])[0]
        out.setdefault(typ, []).append(v)
    return out


def prefs_text(names: list[str], neg_locs: set[str]) -> str:
    a = _attr_text(names)
    parts = []
    for typ, label in (("role", "vị trí"), ("level", "cấp độ"), ("loc", "khu vực"), ("type", "hình thức"),
                       ("skill", "kỹ năng"), ("company", "công ty")):
        if a.get(typ):
            parts.append(f"{label} {', '.join(a[typ])}")
    if neg_locs:
        parts.append("tránh " + ", ".join(sorted(neg_locs)))
    return "; ".join(parts)


def missing_question(names: list[str]) -> str:
    types = {n.split(":")[0] for n in names}
    if "role" not in types:
        return "Bạn đang nhắm vị trí nào (backend, data analyst, tester...)?"
    if "level" not in types:
        return "Bạn có khoảng bao nhiêu năm kinh nghiệm để mình lọc đúng cấp độ hơn?"
    if "loc" not in types:
        return "Bạn muốn làm ở khu vực nào, hay làm từ xa cũng được?"
    if "skill" not in types:
        return "Bạn mạnh những kỹ năng hay công nghệ nào?"
    return "Bạn bấm Thích hoặc Không hợp ở các tin để mình tinh chỉnh tiếp nhé."


def template_reply(names: list[str], neg_locs: set[str], n: int, note: str = "", prefs: str | None = None,
                   question: str | None = None) -> str:
    p = prefs if prefs is not None else prefs_text(names, neg_locs)
    head = f"Mình hiểu bạn đang tìm: {p}." if p else "Mình đã xem yêu cầu của bạn."
    body = f" Đây là {n} việc làm phù hợp nhất" + (f" ({note})" if note else "") + "."
    return head + body + "\n" + (question or missing_question(names))


def job_line(i: int, it) -> str:
    sk = ", ".join(it.skills[:6]) or "không ghi"
    sal = (it.salary or "").strip() or "không ghi"
    rng = parse_salary(sal)
    if rng and "triệu" not in sal.lower():  # "1000 - 1800" (USD), "22000000 - 27000000": kem muc quy doi
        sal += f" (≈ {fmt_range(rng)}/tháng)"
    return (f"[{i}] {it.title} - {it.company} | {it.location} | cấp {it.level} | {it.job_type or 'không ghi'} "
            f"| kỹ năng: {sk} | lương: {sal}")


def build_prompt(context: str, names: list[str], neg_locs: set[str], items: list, prefs: str | None = None,
                 question: str | None = None) -> str:
    types = {x.split(":")[0] for x in names}
    miss = [lab for typ, lab in (("level", "cấp độ"), ("loc", "khu vực"), ("skill", "kỹ năng")) if typ not in types]
    ask = (", ưu tiên hỏi về " + " hoặc ".join(miss)) if miss else ""
    if question:  # agent da biet can hoi gi (vd. uu tien giu dieu kien nao khi phai noi)
        ask = f'; câu hỏi đó phải có nội dung: "{question}"'
    p = prefs if prefs is not None else prefs_text(names, neg_locs)
    return TASK.format(context=context, prefs=p or "(chưa rõ)",
                       jobs="\n".join(job_line(i + 1, it) for i, it in enumerate(items)), n=len(items), ask=ask)


_THINK = re.compile(r"<think>.*?</think>", re.S)
_ANS = re.compile(r"TR[ẢA]\s*L[ỜO]I\s*:", re.I)
_WHY = re.compile(r"L[ÝY]\s*DO\s*:", re.I)


def parse_reply(raw: str, n: int) -> tuple[str, dict[int, str]] | None:
    """Tach phan TRA LOI va cac dong [i] ly do. Tra ve None neu dinh dang hong."""
    text = unicodedata.normalize("NFC", _THINK.sub("", raw)).replace("**", "").replace("#", "").strip()
    a = _ANS.search(text)
    if a is None:
        return None
    w = _WHY.search(text, a.end())
    reply = text[a.end():w.start() if w else len(text)].strip()
    if not reply or len(reply) > 1500 or _CJK.search(reply):
        return None
    reasons: dict[int, str] = {}
    if w:
        for m in re.finditer(r"^\s*\[(\d+)\]\s*(.+)$", text[w.end():], flags=re.M):
            k = int(m.group(1))
            why = m.group(2).strip()[:200]
            if 1 <= k <= n and k not in reasons and not _CJK.search(why):  # dong loi ngon ngu: giu ly do mac dinh
                reasons[k] = why
    return reply, reasons


def llm_reply(llm, context: str, names: list[str], neg_locs: set[str], items: list,
              prefs: str | None = None, question: str | None = None) -> tuple[str, dict[int, str]]:
    """prefs: mo ta yeu cau da hieu (che do agent truyen san); None = dung lai tu thuc the.
    question: cau hoi agent can nguoi dung tra loi (dat cuoi cau tra loi)."""
    raw = llm.generate(SYSTEM, build_prompt(context, names, neg_locs, items, prefs, question), max_new_tokens=600)
    out = parse_reply(raw, len(items))
    if out is None:
        raise ValueError("LLM trả lời sai định dạng")
    return out
