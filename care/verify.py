"""Cong cu job_detail cua agent: LLM doc mo ta tin de kiem cac yeu cau khong co trong danh muc
("khong OT", "cong ty nuoc ngoai", "co bao hiem"...). Moi tin x moi yeu cau -> yes / no / unknown.
Chi "no" (mo ta noi ro la trai) moi bi day xuong; "unknown" giu nguyen vi tri.
"""
from __future__ import annotations

from .catalog import Item
from .query import extract_json

SYSTEM = ("Bạn kiểm tra tin tuyển dụng có đáp ứng yêu cầu của ứng viên hay không, chỉ dựa trên nội dung tin. "
          "Chỉ trả về đúng một đối tượng JSON, không giải thích.")

TASK = """Yêu cầu của ứng viên:
{reqs}

Các tin tuyển dụng:
{jobs}

Với mỗi tin, đánh giá từng yêu cầu theo đúng thứ tự trên:
"yes" = nội dung tin cho thấy đáp ứng; "no" = nội dung tin cho thấy KHÔNG đáp ứng; "unknown" = tin không nói tới.
Không đoán: thiếu thông tin thì "unknown".
Trả về JSON dạng {{"1": ["yes", "unknown"], "2": ["no", "unknown"], ...}} với đủ {n} tin."""


def job_text(i: int, it: Item) -> str:
    return f"[{i}] {it.title} - {it.company} | {it.location} | {it.job_type} | lương: {it.salary}\n{it.description[:450]}"


def check_requirements(llm, items: list[Item], reqs: list[str]) -> dict[int, list[str]]:
    """{item idx: ["yes"|"no"|"unknown", ...]} theo thu tu reqs. Thieu / sai dinh dang -> unknown."""
    if not items or not reqs:
        return {}
    user = TASK.format(reqs="\n".join(f"{k + 1}. {r}" for k, r in enumerate(reqs)),
                       jobs="\n\n".join(job_text(i + 1, it) for i, it in enumerate(items)), n=len(items))
    raw = extract_json(llm.generate(SYSTEM, user, max_new_tokens=60 + 12 * len(items) * len(reqs)))
    out: dict[int, list[str]] = {}
    for i, it in enumerate(items):
        v = raw.get(str(i + 1)) or raw.get(i + 1) or []
        v = [str(x).lower().strip() for x in (v if isinstance(v, list) else [v])]
        out[it.idx] = [(x if x in ("yes", "no") else "unknown") for x in v[:len(reqs)]] + \
            ["unknown"] * max(0, len(reqs) - len(v))
    return out


def verdict_text(reqs: list[str], marks: list[str]) -> str:
    yes = [r for r, m in zip(reqs, marks) if m == "yes"]
    no = [r for r, m in zip(reqs, marks) if m == "no"]
    unk = [r for r, m in zip(reqs, marks) if m == "unknown"]
    parts = []
    if no:
        parts.append("không đáp ứng: " + ", ".join(no))
    if yes:
        parts.append("có: " + ", ".join(yes))
    if unk:
        parts.append("tin chưa nói về: " + ", ".join(unk))
    return "; ".join(parts)
