"""Do do tre that cua mot luot goi y nhu tren web: mot nguoi dung, tuan tu, KHONG cache LLM, bat cau tra loi
LLM va dung cac nguong qua gio mac dinh cua ung dung (AGENT_TIMEOUT, CARE_TIMEOUT, CARE_REPLY_TIMEOUT).

Lay --per-cat tinh huong moi nhom tu bo rang buoc; moi tinh huong chay lan luot recommender, care, agent.
Ghi runs/latency/{rows.jsonl, REPORT.md}: trung vi, p90, trung binh, lon nhat, ti le phai dung duong du phong.

  python scripts/measure_latency.py --per-cat 2
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _s in (sys.stdout, sys.stderr):  # console Windows (cp1252) khong in duoc tieng Viet
    _s.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from care import DATA, RUNS  # noqa: E402
from care.datagen import load  # noqa: E402
from care.llm import load_llm  # noqa: E402
from server.config import settings  # noqa: E402
from server.services.engine import engine  # noqa: E402

MODES = ("recommender", "care", "agent")
RANK_FAIL = ("LLM quá", "LLM chưa đọc được", "LLM chưa xếp lại", "chưa đọc được mô tả")  # anh huong thu hang
REPLY_FAIL = "LLM chưa viết được câu trả lời"  # chi cau tra loi dung cau mau, thu hang khong doi


def kind(r: dict) -> str:
    """Loai su co cua mot luot: ok | reply (cau tra loi qua gio) | rank (LLM qua gio o buoc anh huong thu hang)
    | switched (che do chuyen sang recommender vi khong nhan ra thuc the nao) | error."""
    note = r.get("note") or ""
    if r.get("error"):
        return "error"
    if r["mode"] != "recommender" and r.get("used") and r["used"] != r["mode"]:
        return "switched"
    if any(m in note for m in RANK_FAIL) or r.get("source") == "rules":
        return "rank"
    if REPLY_FAIL in note:
        return "reply"
    return "ok"


def report(rows: list[dict], header: list[str], out: Path) -> None:
    L = header + ["", "| Chế độ | Trung vị (s) | p90 (s) | Trung bình (s) | Lớn nhất (s) | LLM quá giờ ảnh hưởng thứ hạng | "
                      "Câu trả lời quá giờ (dùng câu mẫu) | Chuyển sang recommender |", "|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        xs = np.array([r["latency"] for r in rs])
        ks = [kind(r) for r in rs]
        pct = lambda k: f"{ks.count(k) / len(ks):.0%}"  # noqa: E731
        L.append(f"| {mode} | {np.median(xs):.1f} | {np.percentile(xs, 90):.1f} | {xs.mean():.1f} | {xs.max():.1f} | "
                 f"{pct('rank')} | {pct('reply')} | {pct('switched')} |")
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=settings.care_llm)
    ap.add_argument("--bench", default=str(DATA / "constraint_bench.jsonl"))
    ap.add_argument("--per-cat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--report-only", action="store_true", help="chi tinh lai REPORT.md tu rows.jsonl da do")
    a = ap.parse_args()

    out = RUNS / "latency"
    out.mkdir(parents=True, exist_ok=True)
    header = ["# Độ trễ một lượt gợi ý (một người dùng, không cache)", "",
              f"LLM `{a.llm}`; {a.per_cat} tình huống/nhóm từ `{Path(a.bench).name}`; câu trả lời LLM bật; "
              f"timeout đọc yêu cầu {settings.agent_timeout:g}s, xếp lại {settings.care_timeout:g}s, "
              f"viết câu trả lời {settings.care_reply_timeout:g}s."]
    if a.report_only:
        report([json.loads(x) for x in open(out / "rows.jsonl", encoding="utf-8")], header, out)
        return
    settings.care_llm = a.llm
    engine.load()
    engine._llm = load_llm(a.llm)  # khong cache: moi loi goi di that toi NIM
    bench = load(a.bench)
    rng = random.Random(a.seed)
    cats = list(dict.fromkeys(d["category"] for d in bench))
    sample = [d for c in cats for d in rng.sample([x for x in bench if x["category"] == c], a.per_cat)]
    print(f"{len(sample)} tình huống x {len(MODES)} chế độ; timeout agent {settings.agent_timeout:g}s, "
          f"care {settings.care_timeout:g}s, trả lời {settings.care_reply_timeout:g}s", flush=True)
    rows = []
    with open(out / "rows.jsonl", "w", encoding="utf-8") as fo:
        for d in sample:
            for mode in MODES:
                t = time.time()
                try:
                    r = engine.recommend(d["turns"], set(), 5, mode)
                    note, used, err = r.note, r.mode, None
                    src = (r.query or {}).get("source")
                except Exception as e:  # noqa: BLE001
                    note, used, err, src = "", None, f"{type(e).__name__}: {e}"[:200], None
                dt = round(time.time() - t, 2)
                row = {"id": d["id"], "category": d["category"], "mode": mode, "used": used, "source": src,
                       "latency": dt, "note": note, "error": err}
                rows.append(row)
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                fo.flush()
                k = kind(row)
                print(f"  #{d['id']:<4} {mode:12} {dt:6.1f}s {'' if k == 'ok' else k + ': ' + (note or err or '')}",
                      flush=True)
    report(rows, header, out)


if __name__ == "__main__":
    main()
