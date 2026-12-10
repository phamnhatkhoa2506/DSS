"""CARE inference pipeline (paper Fig. 4):

  dialogue --extract--> entity sequence --external recommender--> top-k candidates
           \\--------------------------- + candidates ---------> LLM prompt (P_R + P_T^m + P_T^s + P_F) --> ranked jobs

Adaptation methods m (how the recommender is introduced):  m1 direct | m2 description | m3 self-reflection
Engagement strategies s (how the LLM uses the candidates): st1 expansion | st2 reranking | st3 selection-then-reranking
Baselines: "recommender" (no LLM) and "zero_shot" (LLM only, free-text output).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

from . import RUNS
from .catalog import Catalog, Item, fold
from .datagen import context_text
from .entities import extract_entities
from .llm import LLM
from .recommender import CARERecommender

ROLE_PROMPT = (
    "You are a conversational job recommender for the IT job market in Vietnam. You read a conversation between "
    "a job seeker (Người dùng) and the assistant (Hệ thống) and recommend job postings that best fit what the job "
    "seeker wants. Respect every explicit constraint in the conversation (role, skills, seniority level, location, "
    "job type), including what the user says they do NOT want."
)

M_PROMPTS = {
    "m1": (  # direct prompting: no description of the recommender
        "To help you with the recommendation, we introduce a domain expert who provides some recommendations based "
        "on the training data and you can use the domain expert's recommendations as examples to generate your output."
    ),
    "m2": (  # description of the recommender: what it does, what it cannot do
        "To help you with the recommendation, we introduce a domain expert which is a recommender for sequential "
        "modelling that uses the entities mentioned in the dialogues (skills, role, location, level, jobs) to "
        "generate a ranking list of jobs from the job database. It knows the real job postings and which jobs are "
        "similar or popular, but it does not read the user's sentences: it ignores negations and fine-grained "
        "preferences and tends to rank popular jobs first."
    ),
    "m3": None,  # self-reflection text, loaded lazily (see load_m3)
}
M3_FALLBACK = (
    "To help you with the recommendation, you can access an advanced job recommendation system that specialises in "
    "conversational recommendation by leveraging both the sequence of entities (skills, roles, locations, seniority "
    "levels and job postings) mentioned in a conversation and external knowledge embedded in a job knowledge graph. "
    "The system returns a list of job postings that are entity-relevant, diverse, and informed by the entity sequence, "
    "but it cannot understand negations or nuanced intentions in the user's text."
)

S_PROMPTS = {
    "st1": (  # expansion: examples only, free generation allowed
        "The domain expert's recommendations below are only EXAMPLES. Use them as guidance based on the dialogue "
        "history and generate your own list of {n} jobs. You can generate jobs beyond the domain expert's recommendations."
    ),
    "st2": (  # reranking: same number in, same number out
        "Rerank the domain expert's {k} recommendations below, placing the jobs that best satisfy the dialogue "
        "history first. You cannot generate jobs beyond the given list."
    ),
    "st3": (  # selection-then-reranking
        "Select the {n} most appropriate jobs from the domain expert's {k} recommendations below and rerank them "
        "from best to worst based on the dialogue history. You cannot generate jobs beyond the given list."
    ),
}
ZERO_SHOT_TASK = "Recommend {n} real job postings that best fit the job seeker, based on the dialogue history."

FORMAT_IDS = ("Output exactly {n} lines, best first. Each line contains only the candidate number in square "
              "brackets, for example [3]. Do not write any explanation.")
FORMAT_TEXT = ("Output exactly {n} lines, best first. Each line has the form `Job title - Company`. "
               "Do not write any explanation.")

STRATEGIES = ("recommender", "zero_shot", "st1", "st2", "st3")
ST1_EXAMPLES = 5  # expansion shows fewer examples than it must output (paper Sec. 5.3.3)


def load_m3() -> str:
    p = RUNS / "m3_description.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else M3_FALLBACK


def fmt_candidate(n: int, it: Item) -> str:
    skills = [s for s in it.skills if s not in {"git", "english", "agile", "database", "cloud"}][:5]
    title = it.title if len(it.title) <= 70 else it.title[:67] + "..."
    comp = it.company if len(it.company) <= 40 else it.company[:37] + "..."
    return f"[{n}] {title} - {comp} | {it.location} | {it.level} | {', '.join(skills)}"


@dataclass
class CareResult:
    ranked: list[int]  # job indices, best first
    candidates: list[tuple[int, float]] = field(default_factory=list)
    entities: list[int] = field(default_factory=list)
    n_generated: int = 0
    n_ood: int = 0  # generated jobs that could not be mapped into the catalog (item-space discrepancy)
    raw: str = ""
    prompt: str = ""
    strategy: str = ""


class CarePipeline:
    def __init__(self, cat: Catalog, rec: CARERecommender, llm: LLM | None = None, strategy: str = "st3",
                 adaptation: str = "m2", k: int = 30, n_out: int = 10, theta: float = 80.0):
        assert strategy in STRATEGIES and adaptation in M_PROMPTS
        self.cat, self.rec, self.llm = cat, rec, llm
        self.strategy, self.adaptation, self.k, self.n_out, self.theta = strategy, adaptation, k, n_out, theta
        self._choices = [fold(it.label) for it in cat.items]
        self._m3 = None

    # ---- prompt ---------------------------------------------------------
    def task_prompt(self, k: int) -> str:
        if self.strategy == "zero_shot":
            return ZERO_SHOT_TASK.format(n=self.n_out)
        m = self.adaptation
        if m == "m3":
            self._m3 = self._m3 or load_m3()
        mt = self._m3 if m == "m3" else M_PROMPTS[m]
        return mt + " " + S_PROMPTS[self.strategy].format(n=self.n_out, k=k)

    def build_prompt(self, context: str, cands: list[tuple[int, float]]) -> tuple[str, str]:
        task = self.task_prompt(len(cands))
        fmt = (FORMAT_TEXT if self.strategy in ("zero_shot", "st1") else FORMAT_IDS).format(n=self.n_out)
        parts = [task, "### Dialogue history\n" + context]
        if self.strategy != "zero_shot":
            lines = "\n".join(fmt_candidate(i + 1, self.cat.items[j]) for i, (j, _) in enumerate(cands))
            parts.append("### Domain expert's recommendations\n" + lines)
        parts.append(fmt)
        return ROLE_PROMPT, "\n\n".join(parts)

    # ---- output mapping ---------------------------------------------------
    def parse_ids(self, text: str, k: int) -> list[int]:
        out: list[int] = []
        for m in re.finditer(r"\[(\d+)\]|^\s*(\d+)[.)]\s", text, flags=re.M):
            n = int(m.group(1) or m.group(2))
            if 1 <= n <= k and n not in out:
                out.append(n)
        return out

    def parse_text(self, text: str) -> tuple[list[int], int, int]:
        """Free-text jobs -> catalog items by edit similarity (paper Sec. 5.4.1, threshold theta)."""
        ranked, total, ood = [], 0, 0
        for line in text.splitlines():
            q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip(" `[]\"")
            if len(q) < 4:
                continue
            total += 1
            m = process.extractOne(fold(q), self._choices, scorer=fuzz.ratio)
            if m and m[1] >= self.theta:
                if m[2] not in ranked:
                    ranked.append(m[2])
            else:
                ood += 1
        return ranked, total, ood

    # ---- main entry ---------------------------------------------------------
    def run(self, context: str, exclude: set[int] | None = None) -> CareResult:
        ents = extract_entities(context, self.cat)
        excl = set(exclude or ())
        if self.strategy == "recommender":
            cands = self.rec.topk(ents, self.n_out, excl)
            return CareResult([j for j, _ in cands], cands, ents, strategy="recommender")
        if self.strategy == "zero_shot":
            cands = []
        else:
            cands = self.rec.topk(ents, ST1_EXAMPLES if self.strategy == "st1" else self.k, excl)
        system, user = self.build_prompt(context, cands)
        assert self.llm is not None, "LLM required for strategy " + self.strategy
        free = self.strategy in ("zero_shot", "st1")
        raw = self.llm.generate(system, user, max_new_tokens=260 if free else 80)
        if free:
            ranked, total, ood = self.parse_text(raw)
            ranked = [j for j in ranked if j not in excl]
        else:
            ids = self.parse_ids(raw, len(cands))
            ranked = [cands[n - 1][0] for n in ids]
            total, ood = len(ids), 0
            if self.strategy == "st2":  # a rerank is a permutation: unplaced candidates keep expert order
                ranked += [j for j, _ in cands if j not in ranked]
        return CareResult(ranked, cands, ents, total, ood, raw, user, self.strategy)

    def run_dialogue(self, d: dict) -> CareResult:
        return self.run(context_text(d))


def fuse_ranks(cands: list[int], llm_ranked: list[int], w: float = 1.5, c: float = 5.0) -> list[int]:
    """Weighted reciprocal-rank fusion of the recommender's candidate order and the LLM's order.

    score(j) = w / (c + rank_rec(j)) + 1 / (c + rank_llm(j)); ties keep the recommender's order. Keeps what the
    recommender learned about the catalog while letting the LLM pull up jobs it reads as a better fit
    (runs/eval_fusion: chosen on validation dialogues, w = 1.5 and c = 5 for ST3)."""
    rr = {j: i for i, j in enumerate(cands)}
    lr = {j: i for i, j in enumerate(llm_ranked)}
    pool = list(cands) + [j for j in llm_ranked if j not in rr]
    score = {j: (w / (c + rr[j] + 1) if j in rr else 0.0) + (1.0 / (c + lr[j] + 1) if j in lr else 0.0) for j in pool}
    return sorted(pool, key=lambda j: (-score[j], rr.get(j, len(rr))))


SELF_REFLECT_PROMPT = (
    "You are writing a short description (3-4 sentences) of an external job recommender so another LLM can "
    "collaborate with it. Current description:\n{desc}\n\nNew resource about the recommender:\n{res}\n\n"
    "Check the description against the resource, correct anything wrong and add what is missing. "
    "Output only the improved description."
)


def self_reflect(llm: LLM, resources: list[str], init: str = M3_FALLBACK) -> str:
    """Method m3: step through the recommender's resources, letting the LLM correct its own description."""
    desc = init
    for res in resources:
        out = llm.generate("You are a careful technical writer.", SELF_REFLECT_PROMPT.format(desc=desc, res=res), 220)
        if len(out) > 80:
            desc = out
    return "To help you with the recommendation, " + desc.removeprefix("To help you with the recommendation, ")
