"""FastAPI app: conversational IT-job recommender powered by CARE.

Run:  uvicorn app.server:app --port 8000        (from the care_jobs directory)
Env:  CARE_LLM=Qwen/Qwen2.5-1.5B-Instruct | none    CARE_STRATEGY=st3    CARE_ADAPT=m2    CARE_K=30
"""
from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from care import DATA, RUNS  # noqa: E402
from care.catalog import Catalog, Item, fold  # noqa: E402
from care.datagen import context_text  # noqa: E402
from care.entities import extract_entities  # noqa: E402
from care.pipeline import CarePipeline  # noqa: E402
from care.recommender import CARERecommender  # noqa: E402

STATIC = Path(__file__).parent / "static"
GREETING = "Xin chào! Mình là trợ lý tìm việc IT. Bạn đang quan tâm vị trí, kỹ năng và khu vực nào?"
LLM_SPEC = os.environ.get("CARE_LLM", "Qwen/Qwen2.5-1.5B-Instruct")
STRATEGY = os.environ.get("CARE_STRATEGY", "st3")
ADAPT = os.environ.get("CARE_ADAPT", "m2")
K = int(os.environ.get("CARE_K", "30"))

app = FastAPI(title="CARE Job Recommender")
cat = Catalog.load(DATA / "catalog.jsonl")
rec = CARERecommender.load(RUNS / "recommender.pt", cat)
_llm = None
_llm_error: str | None = None
_llm_lock = threading.Lock()
sessions: dict[str, dict] = {}


def get_llm():
    """Load the local LLM lazily on first CARE request; fall back to recommender-only if it cannot load."""
    global _llm, _llm_error
    if LLM_SPEC.lower() == "none" or _llm_error:
        return None
    with _llm_lock:
        if _llm is None:
            try:
                from care.llm import load_llm

                _llm = load_llm(LLM_SPEC)
            except Exception as e:  # noqa: BLE001 - surface any load failure to /api/health, keep serving
                _llm_error = f"{type(e).__name__}: {e}"
                return None
    return _llm


class ChatIn(BaseModel):
    session_id: str | None = None
    message: str = Field(min_length=1, max_length=1000)
    mode: str = "care"  # "care" | "recommender"
    n: int = Field(default=5, ge=1, le=10)


class FeedbackIn(BaseModel):
    session_id: str
    job_idx: int
    like: bool


def job_json(it: Item, rank: int, reason: str = "") -> dict:
    return {"rank": rank, "idx": it.idx, "title": it.title, "company": it.company, "location": it.location,
            "level": it.level, "type": it.job_type, "role": it.role, "skills": it.skills[:8],
            "salary": it.salary, "link": it.link, "reason": reason}


def explain(it: Item, ent_names: set[str]) -> str:
    """Deterministic, honest explanation: which stated preferences this posting matches."""
    hits = []
    if f"role:{it.role}" in ent_names:
        hits.append("đúng vị trí")
    sk = [s for s in it.skills if f"skill:{s}" in ent_names]
    if sk:
        hits.append("kỹ năng " + ", ".join(sk[:3]))
    if f"loc:{it.location}" in ent_names:
        hits.append("khu vực " + it.location)
    if f"level:{it.level}" in ent_names:
        hits.append("cấp độ " + it.level)
    if f"company:{it.company}" in ent_names:
        hits.append("cùng công ty bạn quan tâm")
    return "Khớp: " + "; ".join(hits) if hits else "Gợi ý dựa trên các tin tương tự bạn đã quan tâm"


def new_session(sid: str | None) -> tuple[str, dict]:
    sid = sid or uuid.uuid4().hex[:12]
    s = sessions.setdefault(sid, {"turns": [{"role": "system", "text": GREETING}], "shown": set(), "rejected": set()})
    return sid, s


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "jobs": cat.n_items, "llm": LLM_SPEC, "llm_loaded": _llm is not None,
            "llm_error": _llm_error, "strategy": STRATEGY, "adaptation": ADAPT, "k": K}


@app.post("/api/chat")
def chat(body: ChatIn) -> dict:
    sid, s = new_session(body.session_id)
    s["turns"].append({"role": "user", "text": body.message.strip()})
    ctx = context_text({"turns": s["turns"]})
    ents = extract_entities(ctx, cat)
    names = {cat.entities[e] for e in ents}
    attr = [n for n in names if not n.startswith("job:")]
    if not names:
        reply = ("Mình chưa nhận ra vị trí, kỹ năng hay khu vực nào. Bạn thử nói ví dụ: "
                 "\"Mình muốn tìm việc data analyst ở Hà Nội, biết sql và power bi\".")
        s["turns"].append({"role": "system", "text": reply})
        return {"session_id": sid, "reply": reply, "jobs": [], "entities": [], "mode": "none", "latency_s": 0}

    t0 = time.time()
    mode = "recommender"
    pipe_llm = get_llm() if body.mode == "care" else None
    exclude = set(s["shown"]) | set(s["rejected"])
    try:
        if pipe_llm is not None:
            pipe = CarePipeline(cat, rec, pipe_llm, STRATEGY, ADAPT, k=K, n_out=max(body.n, 5))
            res = pipe.run(ctx, exclude)
            ranked = res.ranked
            mode = "care"
            if len(ranked) < body.n:  # LLM returned too few valid ids: top up from the recommender, keep order
                ranked += [j for j, _ in res.candidates if j not in ranked]
        else:
            pipe = CarePipeline(cat, rec, None, "recommender", n_out=max(body.n, 5))
            ranked = pipe.run(ctx, exclude).ranked
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"recommendation failed: {type(e).__name__}: {e}") from e
    ranked = [j for j in ranked if j not in exclude][: body.n]
    for j in ranked:
        s["shown"].add(j)
    jobs = [job_json(cat.items[j], r + 1, explain(cat.items[j], names)) for r, j in enumerate(ranked)]
    note = "" if mode == "care" or body.mode != "care" else (
        f" (LLM chưa sẵn sàng nên dùng recommender thuần: {_llm_error})" if _llm_error else "")
    reply = (f"Dựa trên những gì bạn chia sẻ, đây là {len(jobs)} việc làm phù hợp nhất{note}. "
             "Bạn có thể bấm 👍/👎 hoặc nói thêm yêu cầu để mình tinh chỉnh.") if jobs else (
        "Mình chưa còn tin nào phù hợp hơn. Bạn thử nới điều kiện (khu vực, cấp độ) nhé.")
    s["turns"].append({"role": "system", "text": f"Mình đã gợi ý {len(jobs)} việc làm."})  # no labels: not "mentions"
    return {"session_id": sid, "reply": reply, "jobs": jobs, "entities": sorted(attr), "mode": mode,
            "latency_s": round(time.time() - t0, 2)}


@app.post("/api/feedback")
def feedback(body: FeedbackIn) -> dict:
    """A like/dislike becomes a dialogue turn using the same wording as the training data."""
    if body.session_id not in sessions or not 0 <= body.job_idx < cat.n_items:
        raise HTTPException(404, "unknown session or job")
    s, it = sessions[body.session_id], cat.items[body.job_idx]
    if body.like:
        s["turns"].append({"role": "user", "text": f"Tin {it.label} nhìn khá ổn, mình thích kiểu này."})
    else:
        s["turns"].append({"role": "user", "text": f"Mình đã xem {it.label} rồi nhưng không hợp lắm."})
        s["rejected"].add(it.idx)
    return {"ok": True}


@app.post("/api/reset")
def reset(session_id: str) -> dict:
    sessions.pop(session_id, None)
    return {"ok": True}


@app.get("/api/jobs")
def jobs(q: str = "", limit: int = 20) -> list[dict]:
    f = fold(q)
    hits = [x for x in cat.items if not f or f in fold(x.label)]
    return [job_json(it, i + 1) for i, it in enumerate(hits[: max(1, min(limit, 100))])]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
