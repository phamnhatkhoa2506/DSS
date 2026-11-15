"""Bao boc thu vien care/ (recommender + pipeline CARE + LLM) thanh mot dich vu dung chung cho API."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field

from ..config import ROOT, settings

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from care.catalog import Catalog  # noqa: E402
from care.datagen import context_text  # noqa: E402
from care.entities import extract_entities  # noqa: E402
from care.pipeline import CarePipeline  # noqa: E402
from care.recommender import CARERecommender  # noqa: E402


@dataclass
class EngineResult:
    ranked: list[int] = field(default_factory=list)
    reasons: dict[int, str] = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)
    mode: str = "recommender"  # che do thuc su da dung
    latency_s: float = 0.0
    understood: bool = True  # False neu hoi thoai chua chua thuc the nao
    note: str = ""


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
                except Exception as e:  # noqa: BLE001
                    self.llm_error = type(e).__name__ + ": " + str(e)
                    return None
        return self._llm

    def recommend(self, turns: list[dict], exclude: set[int], n: int, mode: str) -> EngineResult:
        self.load()
        assert self.cat is not None and self.rec is not None
        ctx = context_text({"turns": turns})
        ents = extract_entities(ctx, self.cat)
        names = {self.cat.entities[e] for e in ents}
        attr = sorted(x for x in names if not x.startswith("job:"))
        if not names:
            return EngineResult(entities=attr, understood=False)
        t0 = time.time()
        llm = self.llm() if mode == "care" else None
        used, note = "recommender", ""
        if mode == "care" and llm is None:
            note = "LLM chưa sẵn sàng nên dùng recommender thuần" + (": " + self.llm_error if self.llm_error else "")
        if llm is not None:
            pipe = CarePipeline(self.cat, self.rec, llm, settings.care_strategy, settings.care_adapt,
                                k=settings.care_k, n_out=max(n, 5))
            res = pipe.run(ctx, exclude)
            ranked = list(res.ranked)
            if len(ranked) < n:  # LLM tra it hon so can: bu tu ung vien cua recommender, giu thu tu
                ranked += [j for j, _ in res.candidates if j not in ranked]
            used = "care"
        else:
            ranked = CarePipeline(self.cat, self.rec, None, "recommender", n_out=max(n, 5)).run(ctx, exclude).ranked
        ranked = [j for j in ranked if j not in exclude][:n]
        reasons = {j: explain(self.cat.items[j], names) for j in ranked}
        return EngineResult(ranked, reasons, attr, used, round(time.time() - t0, 3), True, note)

    def label(self, idx: int) -> str:
        self.load()
        return self.cat.items[idx].label


engine = Engine()
