"""Danh gia che do agent (Buoc 3) tren dung engine cua web app (backend/server/services/engine.py).

Phan A - bo rang buoc (data/constraint_bench.jsonl, scripts/gen_constraint_bench.py): top-5 nguoi dung thay co
  dung yeu cau khong (dap an = dac ta rang buoc an, care/bench.py). Chi so: P@5, nP@5, Viol@5, tung nhom dieu kien;
  voi tinh huong khong the dap ung du: Near@5 (tin lech dung mot nhom) va Options@5 (so cach noi duoc hien).
  Agent con duoc cham do hieu yeu cau: truy van JSON co dung tung muc cua dac ta khong.
Phan B - 300 hoi thoai LLM cu (cung tap test voi runs/eval_nim2, runs/eval_fusion): HIT@K / NDCG@10 theo tin dich,
  de chac agent khong lam giam chat luong goi y tren bo danh gia goc.

He thong: recommender (khong LLM), care (LLM xep lai + ghep thu hang), agent_rules (agent nhung hieu yeu cau
bang quy tac, khong LLM), agent (day du). Cau tra loi cua LLM tat di (khong doi thu hang). Moi loi goi LLM
qua cache runs/llm_cache_agent.jsonl nen chay lai mien phi.

  python scripts/eval_agent.py --workers 3
  python scripts/eval_agent.py --systems agent_rules,agent --reuse runs/eval_agent --tag agent_v2   # chi chay lai agent
  python scripts/eval_agent.py --bench data/constraint_bench_holdout.jsonl --part A --tag holdout  # bo kiem tra doc lap
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _s in (sys.stdout, sys.stderr):  # console Windows (cp1252) khong in duoc tieng Viet
    _s.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from care import DATA, RUNS  # noqa: E402
from care.bench import Judge, company_match  # noqa: E402
from care.datagen import load  # noqa: E402
from care.llm import load_llm  # noqa: E402
from care.metrics import metrics_for, paired_bootstrap_p  # noqa: E402
from evaluate import violates  # noqa: E402
from server.config import settings  # noqa: E402
from server.services.engine import engine  # noqa: E402

SYSTEMS = ("recommender", "care", "agent_rules", "agent")


def run_system(system: str, dialogues: list[dict], workers: int) -> list[dict]:
    mode = "agent" if system.startswith("agent") else system
    if system == "agent_rules":
        engine.llm = lambda: None  # type: ignore[method-assign]  (chi trong pha nay)

    def one(d):
        t = time.time()
        try:
            r = engine.recommend(d["turns"], set(), 5, mode)
        except Exception as e:  # noqa: BLE001
            return {"id": d["id"], "ranked": [], "top10": [], "error": f"{type(e).__name__}: {e}"[:200]}
        top = [j for j, _ in r.top] or list(r.ranked)
        top10 = list(dict.fromkeys(list(r.ranked) + top))[:10]
        relaxed = any(r.reasons.get(j, "").startswith("Nới") for j in r.ranked)
        return {"id": d["id"], "ranked": list(r.ranked), "top10": top10, "mode_used": r.mode, "note": r.note,
                "query": r.query, "relaxed": relaxed, "latency": round(time.time() - t, 2)}

    t0 = time.time()
    try:
        with ThreadPoolExecutor(workers) as ex:
            out = list(ex.map(one, dialogues))
    finally:
        if system == "agent_rules":
            del engine.llm
    errs = sum(1 for r in out if r.get("error"))
    print(f"  {system:12} {len(out)} hội thoại, {errs} lỗi, {time.time() - t0:.0f}s", flush=True)
    return out


# ---- phan A ----------------------------------------------------------------
def _exp(want: dict) -> set[str]:
    return set(want.get("level", [])) | {"type:" + t for t in want.get("type", [])}


def parse_fields(q: dict | None, spec: dict) -> dict:
    """Truy van agent hieu duoc co dung tung muc cua dac ta khong (1/0)."""
    if not q:
        return {}
    w, sw = q["want"], spec["want"]
    qa = {(k, v) for k in ("role", "loc", "level", "skill") for v in q["avoid"].get(k, [])}
    sa = {(k, v) for k, vs in spec.get("avoid", {}).items() for v in vs}
    qe, se = _exp(w), _exp(sw)
    sal_q, sal_s = q.get("salary_min"), spec.get("salary_min")
    out = {"role": set(w["role"]) == set(sw["role"]), "loc": set(w["loc"]) == set(sw["loc"]),
           "exp": (not qe and not se) or bool(qe and qe <= se),
           "salary": (sal_q is None and sal_s is None) or (sal_q is not None and sal_s is not None and abs(sal_q - sal_s) <= 1),
           "avoid": qa == sa,
           "company": (not sw["company"] and not w["company"]) or (
               bool(w["company"]) and all(any(company_match(c, a) for c in w["company"]) for a in sw["company"]))}
    out["all"] = all(out.values())
    return {k: float(v) for k, v in out.items()}


LLM_FAIL = ("LLM quá", "LLM chưa đọc được", "LLM chưa xếp lại", "chưa đọc được mô tả")


def llm_fail(system: str, raw: dict) -> float | None:
    """Agent co LLM phai roi ve duong du phong (LLM loi / qua gio o buoc hieu yeu cau, xep lai, doc mo ta)."""
    if system != "agent":
        return None
    q = raw.get("query") or {}
    return float(bool(raw.get("error")) or q.get("source") == "rules" or
                 any(m in (raw.get("note") or "") for m in LLM_FAIL))


def relaxed(raw: dict) -> float:
    if "relaxed" in raw:
        return float(raw["relaxed"])
    return float("nới điều kiện" in (raw.get("note") or ""))  # ket qua cu chua ghi rieng


def fmt_p(p) -> str:
    return "-" if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def part_a(judge: Judge, bench: list[dict], res: dict[str, list[dict]]) -> dict:
    cats = sorted({d["category"] for d in bench}, key=[d["category"] for d in bench].index)
    rows: dict[str, list[dict]] = {}
    for s, out in res.items():
        rows[s] = []
        for d, r in zip(bench, out):
            m = judge.score(r["ranked"], d["spec"])
            if s.startswith("agent"):
                m.update({f"parse_{k}": v for k, v in parse_fields(r.get("query"), d["spec"]).items()})
            q = r.get("query") or {}
            m.update({"category": d["category"], "latency": r.get("latency"), "llm_fail": llm_fail(s, r),
                      "relaxed": relaxed(r), "grounded": float(bool(q.get("grounded"))) if s == "agent" else None,
                      "id": d["id"]})
            rows[s].append(m)
    keys = ["P@5", "nP@5", "Viol@5", "Near@5", "Options@5", "role@5", "loc@5", "exp@5", "salary@5", "sal_known@5",
            "company@5", "latency"]
    summary: dict = {"overall": {}, "by_category": {}, "parse": {}, "tests": {}}
    for s, rs in rows.items():
        feas = [r for r in rs if r["n_feasible"]]
        summary["overall"][s] = {"P@5(feasible)": mean([r["P@5"] for r in feas]),
                                 "nP@5(feasible)": mean([r["nP@5"] for r in feas]),
                                 "Viol@5": mean([r["Viol@5"] for r in rs]),
                                 "latency": mean([r["latency"] for r in rs]),
                                 "llm_fail": mean([r["llm_fail"] for r in rs]),
                                 "relaxed": mean([r["relaxed"] for r in rs]),
                                 "grounded": mean([r["grounded"] for r in rs])}
        summary["by_category"][s] = {c: {k: mean([r.get(k) for r in rs if r["category"] == c]) for k in keys}
                                     for c in cats}
        if s.startswith("agent"):
            pk = sorted({k for r in rs for k in r if k.startswith("parse_")})
            summary["parse"][s] = {k[6:]: mean([r.get(k) for r in rs]) for k in pk}
    for a, b in (("agent", "care"), ("agent", "recommender"), ("agent", "agent_rules")):
        if a in rows and b in rows:
            fa = [x for x in rows[a] if x["n_feasible"]]
            fb = [x for x in rows[b] if x["n_feasible"]]
            summary["tests"][f"{a}>{b}"] = {
                "nP@5": paired_bootstrap_p([x["nP@5"] for x in fa], [x["nP@5"] for x in fb]),
                "Viol@5(lower)": paired_bootstrap_p([-x["Viol@5"] for x in rows[a]], [-x["Viol@5"] for x in rows[b]])}
            inf_a = [x["Near@5"] for x in rows[a] if not x["n_feasible"]]
            inf_b = [x["Near@5"] for x in rows[b] if not x["n_feasible"]]
            if inf_a:
                summary["tests"][f"{a}>{b}"]["Near@5"] = paired_bootstrap_p(inf_a, inf_b)
    return {"summary": summary, "rows": rows}


# ---- phan B ----------------------------------------------------------------
def part_b(test: list[dict], res: dict[str, list[dict]], cat) -> dict:
    rows, summary = {}, {}
    for s, out in res.items():
        rows[s] = []
        for d, r in zip(test, out):
            m = metrics_for(r["top10"], d["target"])
            ex = d["persona"]["exclude"]
            m["Viol@5"] = float(np.mean([violates(cat, j, ex) for j in r["ranked"][:5]])) if ex and r["ranked"] else None
            m["id"] = d["id"]
            rows[s].append(m)
        summary[s] = {k: mean([r[k] for r in rows[s]]) for k in ("HIT@5", "HIT@10", "NDCG@10", "MRR@10", "Viol@5")}
    tests = {}
    for a, b in (("agent", "care"), ("agent", "recommender"), ("care", "recommender")):
        if a in rows and b in rows:
            tests[f"{a}>{b}"] = {m: paired_bootstrap_p([x[m] for x in rows[a]], [x[m] for x in rows[b]])
                                 for m in ("HIT@10", "NDCG@10")}
            tests[f"{b}>{a}"] = {m: paired_bootstrap_p([x[m] for x in rows[b]], [x[m] for x in rows[a]])
                                 for m in ("HIT@10", "NDCG@10")}
    return {"summary": summary, "tests": tests, "rows": rows}


def write_report(out: Path, s: dict) -> None:
    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    L = ["# Đánh giá chế độ agent (Bước 3)", "", f"LLM `{s['llm']}`; câu trả lời LLM tắt (không đổi thứ hạng).", ""]
    if "A" in s:
        A = s["A"]
        L += [f"## A. Bộ ràng buộc ({s['n_A']} tình huống, 8 nhóm)", "",
              "| Hệ thống | P@5 (có đáp án) | nP@5 | Viol@5 | LLM lỗi → dự phòng | Có nới điều kiện | Được đối chiếu sửa |",
              "|---|---|---|---|---|---|---|"]
        for name, m in A["overall"].items():
            L.append(f"| {name} | {f(m['P@5(feasible)'])} | {f(m['nP@5(feasible)'])} | {f(m['Viol@5'])} | "
                     f"{f(m.get('llm_fail'))} | {f(m.get('relaxed'))} | {f(m.get('grounded'))} |")
        L += ["", "nP@5 = số tin đúng trong top-5 / min(5, số tin đúng có trong danh mục). Viol@5 = tỉ lệ tin vi phạm "
              "điều người dùng nói rõ không muốn hoặc chắc chắn dưới mức lương. \"LLM lỗi → dự phòng\": LLM lỗi/quá giờ "
              "nên agent dùng đường dự phòng (chỉ tính cho agent có LLM). \"Có nới điều kiện\": top-5 có tin thuộc "
              "phương án nới (không đủ tin khớp mọi điều kiện). \"Được đối chiếu sửa\": truy vấn LLM được sửa khi đối "
              "chiếu với lời người dùng. Độ trễ đo riêng (scripts/measure_latency.py) vì ở đây có cache và hàng đợi.",
              "", "### Theo nhóm (nP@5; nhóm infeasible: Near@5 / Options@5)", ""]
        cats = list(next(iter(A["by_category"].values())).keys())
        L += ["| Nhóm | " + " | ".join(A["by_category"]) + " |", "|---|" + "---|" * len(A["by_category"])]
        for c in cats:
            cells = []
            for name in A["by_category"]:
                m = A["by_category"][name][c]
                cells.append(f"{f(m['Near@5'])} / {f(m['Options@5'])}" if c == "infeasible" else
                             f"{f(m['nP@5'])}" + (f" (viol {f(m['Viol@5'])})" if m["Viol@5"] else ""))
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        if A["parse"]:
            keys = list(next(iter(A["parse"].values())).keys())
            L += ["", "### Hiểu yêu cầu (truy vấn agent đúng từng mục của đặc tả)", "",
                  "| Hệ thống | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
            for name, m in A["parse"].items():
                L.append(f"| {name} | " + " | ".join(f(m[k]) for k in keys) + " |")
        L += ["", "### Kiểm định (bootstrap ghép cặp một phía, p nhỏ = vế trái tốt hơn)", ""]
        for k, v in A["tests"].items():
            L.append(f"- {k}: " + ", ".join(f"{m} p {fmt_p(p)}" for m, p in v.items()))
    if "B" in s:
        B = s["B"]
        L += ["", f"## B. {s['n_B']} hội thoại LLM cũ (tin đích ẩn)", "",
              "| Hệ thống | HIT@5 | HIT@10 | NDCG@10 | MRR@10 | Viol@5 |", "|---|---|---|---|---|---|"]
        for name, m in B["summary"].items():
            L.append(f"| {name} | " + " | ".join(f(m[k]) for k in ("HIT@5", "HIT@10", "NDCG@10", "MRR@10", "Viol@5")) + " |")
        L += [""] + [f"- {k}: " + ", ".join(f"{m} p {fmt_p(p)}" for m, p in v.items()) for k, v in B["tests"].items()]
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=settings.care_llm)
    ap.add_argument("--bench", default=str(DATA / "constraint_bench.jsonl"))
    ap.add_argument("--dialogues", default=str(DATA / "dialogues_llm.jsonl"))
    ap.add_argument("--n-old", type=int, default=300)
    ap.add_argument("--part", default="AB")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="agent")
    ap.add_argument("--reuse", default="", help="thu muc runs/eval_* cu: lay ket qua cua cac he thong khong nam "
                                                "trong --systems (he thong khong doi, khoi chay lai)")
    a = ap.parse_args()

    out = RUNS / f"eval_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    settings.care_llm = a.llm
    settings.care_reply = False  # cau tra loi khong doi thu hang
    settings.care_timeout = settings.agent_timeout = 300.0  # danh gia: doi LLM, khong roi ve du phong vi qua gio
    engine.load()
    if a.llm.lower() != "none":
        engine._llm = load_llm(a.llm, RUNS / "llm_cache_agent.jsonl")
    cat = engine.cat
    systems = [x for x in a.systems.split(",") if x]
    summary: dict = {"llm": a.llm, "reused": {}}

    def collect(part: str, data: list[dict]) -> dict[str, list[dict]]:
        res = {s: run_system(s, data, a.workers) for s in systems}
        if a.reuse:
            old: dict[str, dict] = {}
            for r in map(json.loads, open(Path(a.reuse) / f"per_{part}.jsonl", encoding="utf-8")):
                if r["system"] not in systems:
                    r.setdefault("ranked", (r.get("top10") or [])[:5])
                    old.setdefault(r["system"], {})[r["id"]] = r
            for s, by_id in old.items():
                assert set(by_id) == {d["id"] for d in data}, f"{a.reuse}: {s} khác tập dữ liệu"
                res[s] = [by_id[d["id"]] for d in data]
                summary["reused"][f"{part}:{s}"] = a.reuse
        return {s: res[s] for s in sorted(res, key=lambda x: SYSTEMS.index(x) if x in SYSTEMS else 99)}

    if "A" in a.part:
        bench = load(a.bench)
        print(f"Phần A: {len(bench)} tình huống", flush=True)
        res = collect("A", bench)
        A = part_a(Judge(cat), bench, res)
        summary.update({"A": A["summary"], "n_A": len(bench)})
        with open(out / "per_A.jsonl", "w", encoding="utf-8") as fo:
            for s, rs in A["rows"].items():
                for r, raw in zip(rs, res[s]):
                    fo.write(json.dumps({"system": s, **r, "ranked": raw["ranked"], "query": raw.get("query"),
                                         "note": raw.get("note"), "error": raw.get("error")}, ensure_ascii=False) + "\n")
    if "B" in a.part:
        dlg = load(a.dialogues)
        test = random.Random(0).sample(dlg, min(a.n_old, len(dlg)))  # cung tap voi evaluate.py --eval-all / eval_fusion
        print(f"Phần B: {len(test)} hội thoại cũ", flush=True)
        res = collect("B", test)
        B = part_b(test, res, cat)
        summary.update({"B": {"summary": B["summary"], "tests": B["tests"]}, "n_B": len(test)})
        with open(out / "per_B.jsonl", "w", encoding="utf-8") as fo:
            for s, rs in B["rows"].items():
                for r, raw in zip(rs, res[s]):
                    fo.write(json.dumps({"system": s, **r, "top10": raw["top10"], "note": raw.get("note"),
                                         "error": raw.get("error")}, ensure_ascii=False) + "\n")
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out, summary)
    print((out / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
