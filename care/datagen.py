"""Synthetic conversational-recommendation data for the job domain.

The real MEDAJob export has only ~230 ratings from 17 users, far too little to train a
sequential recommender or to evaluate a CRS. We therefore *simulate* users on top of the real
catalog (1.1k postings) following the structure of ReDial/INSPIRED that CARE assumes:

  latent persona -> multi-turn dialogue mentioning attributes + liked/seen items -> held-out target job

Properties deliberately built in (they are what CARE is supposed to fix):
  * popularity bias      target ~ popularity^alpha, so an entity-level recommender over-ranks popular jobs
  * contextual cues      negative constraints ("không muốn làm ở Hà Nội") that an entity sequence cannot express
  * collaborative signal a latent company preference visible through liked items
  * item-space shift     titles/companies are real catalog strings, so free-text LLM output can be out-of-domain
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .catalog import GENERIC_SKILLS, SKILL_LEXICON, Catalog, Item
from .entities import LEVEL_PHRASES, LOC_PHRASES, ROLE_PHRASES, TYPE_PHRASES

EXTRACTABLE_SKILLS = set(SKILL_LEXICON) - {"go"}

LEVEL_ORDER = ["fresher", "junior", "mid", "senior", "lead"]
MAJOR_LOCS = ["Hà Nội", "Hồ Chí Minh", "Đà Nẵng"]


@dataclass
class Persona:
    role: str
    level: str
    location: str
    skills: list[str]
    job_type: str | None = None
    fav_company: str | None = None
    exclude: dict = field(default_factory=dict)  # {"loc": ..} | {"level": ..} | {"role": ..}


def popularity(cat: Catalog, seed: int, alpha: float = 0.7) -> np.ndarray:
    """Zipf-like item popularity on a random permutation of the catalog."""
    rng = np.random.default_rng(seed)
    ranks = rng.permutation(cat.n_items) + 1
    p = ranks.astype(float) ** (-alpha)
    return p / p.sum()


class ScoreIndex:
    """Vectorised latent utility of every catalog item for a persona (-inf = violates a stated constraint)."""

    def __init__(self, cat: Catalog):
        its = cat.items
        self.role = np.array([i.role for i in its])
        self.loc = np.array([i.location for i in its])
        self.level = np.array([i.level for i in its])
        self.level_i = np.array([LEVEL_ORDER.index(i.level) for i in its])
        self.type = np.array([i.job_type for i in its])
        self.company = np.array([i.company for i in its])
        vocab = sorted({s for i in its for s in i.skills})
        self.sk = {s: k for k, s in enumerate(vocab)}
        self.M = np.zeros((len(its), len(vocab)), dtype=np.float32)
        for r, i in enumerate(its):
            for s in i.skills:
                self.M[r, self.sk[s]] = 1.0

    def scores(self, p: Persona) -> np.ndarray:
        ex = p.exclude
        s = np.where(self.role == p.role, 3.0, 0.0)
        gap = np.abs(self.level_i - LEVEL_ORDER.index(p.level))
        s = s + np.select([gap == 0, gap == 1], [1.5, 0.5], -1.0)
        s = s + np.where(self.loc == p.location, 2.0, np.where(self.loc == "Remote", 1.0, 0.0))
        if p.skills:
            cols = [self.sk[x] for x in p.skills if x in self.sk]
            if cols:
                s = s + np.minimum(self.M[:, cols].sum(1), 3) * 0.7
        if p.job_type:
            s = s + np.where(self.type == p.job_type, 0.5, 0.0)
        if p.fav_company:
            s = s + np.where(self.company == p.fav_company, 1.5, 0.0)
        bad = np.zeros(len(s), dtype=bool)
        if ex.get("loc"):
            bad |= self.loc == ex["loc"]
        if ex.get("level"):
            bad |= self.level == ex["level"]
        if ex.get("role"):
            bad |= self.role == ex["role"]
        s[bad] = -math.inf
        return s


def sample_persona(cat: Catalog, seed_item: Item, rng: random.Random) -> Persona:
    # only skills the entity extractor can recognise from text (otherwise the cue would be invisible)
    skills_pool = [s for s in seed_item.skills if s not in GENERIC_SKILLS and s in EXTRACTABLE_SKILLS]
    skills = rng.sample(skills_pool, k=min(len(skills_pool), rng.choice([0, 1, 2, 2, 3])))
    level = seed_item.level
    if rng.random() < 0.2:
        i = LEVEL_ORDER.index(level) + rng.choice([-1, 1])
        level = LEVEL_ORDER[min(max(i, 0), len(LEVEL_ORDER) - 1)]
    loc = seed_item.location if rng.random() < 0.85 else rng.choice(MAJOR_LOCS)
    p = Persona(role=seed_item.role, level=level, location=loc, skills=skills,
                job_type=seed_item.job_type if seed_item.job_type != "full-time" else None)
    if rng.random() < 0.5:
        p.fav_company = seed_item.company
    r = rng.random()
    if r < 0.18:
        p.exclude = {"loc": rng.choice([x for x in MAJOR_LOCS if x != loc])}
    elif r < 0.30 and level not in ("fresher",):
        p.exclude = {"level": rng.choice(["senior", "lead"] if level in ("junior", "mid") else ["fresher"])}
    elif r < 0.40:
        p.exclude = {"role": rng.choice([x for x in ROLE_PHRASES if x != p.role])}
    return p


# --------------------------------------------------------------------------- text templates
GREET = [
    "Xin chào! Bạn đang tìm công việc IT như thế nào?",
    "Chào bạn, mình có thể giúp bạn tìm việc làm. Bạn quan tâm vị trí nào?",
    "Hi bạn! Bạn muốn ứng tuyển vào vị trí gì?",
]
ROLE_UTT = [
    "Mình đang tìm việc {role}.",
    "Mình muốn ứng tuyển vị trí {role}.",
    "Hiện tại mình quan tâm tới công việc {role}.",
    "Chào bạn, mình cần tìm việc {role}.",
]
SKILL_UTT = [
    "Mình có kinh nghiệm với {skills}.",
    "Skill của mình gồm {skills}.",
    "Mình quen dùng {skills}.",
    "Mình khá mạnh về {skills}.",
]
ASK_MORE = [
    "Bạn có kinh nghiệm bao lâu và muốn làm ở đâu?",
    "Bạn muốn làm việc ở thành phố nào và ở cấp độ nào?",
    "Cho mình biết thêm về cấp bậc và địa điểm bạn mong muốn nhé?",
]
LEVEL_UTT = ["Mình ở mức {level}.", "Mình đang là {level}.", "Mình tìm vị trí cho {level}."]
LOC_UTT = ["Mình muốn làm ở {loc}.", "Ưu tiên khu vực {loc}.", "Mình sống ở {loc} nên muốn làm gần đó."]
TYPE_UTT = ["Mình ưu tiên hình thức {jt}.", "Tốt nhất là {jt}."]
EXCL_LOC = ["Mình không muốn làm ở {x}.", "Đừng gợi ý việc ở {x} nhé, xa quá.", "Ngoại trừ {x} ra thì ở đâu cũng được."]
EXCL_LEVEL = ["Mình không muốn vị trí {x}.", "Đừng đưa vị trí {x}, chưa phù hợp với mình."]
EXCL_ROLE = ["Mình không thích làm {x}.", "Đừng gợi ý việc {x} nhé, mình không hợp."]
SUGGEST = [
    "Bạn đã xem tin tuyển dụng {item} chưa?",
    "Mình thấy có tin {item}, bạn có biết không?",
    "Thế còn {item} thì sao?",
]
LIKE = [
    "Tin {item} nhìn khá ổn, mình thích kiểu này.",
    "Mình đã xem {item} và thấy phù hợp.",
    "{item} thì mình quan tâm, mô tả công việc hợp ý.",
]
DISLIKE = [
    "Mình đã xem {item} rồi nhưng không hợp lắm.",
    "{item} thì mình không thích.",
]
ASK_FINAL = ["Bạn còn yêu cầu gì khác không?", "Còn điều gì bạn ưu tiên nữa không?"]
FINAL = [
    "Bạn gợi ý giúp mình việc phù hợp nhé.",
    "Vậy bạn đề xuất cho mình một vài vị trí đi.",
    "Hãy tìm giúp mình công việc thích hợp nhé.",
]
EXTRA_SKILL = ["Mình cũng muốn dùng thêm {skills} trong công việc.", "Nếu có {skills} thì càng tốt."]

LEVEL_NAME = {k: v for k, v in LEVEL_PHRASES.items()}


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " và " + xs[-1]


def build_dialogue(p: Persona, liked: list[Item], seen: list[Item], rng: random.Random) -> list[dict]:
    S = lambda t: {"role": "system", "text": t}  # noqa: E731
    U = lambda t: {"role": "user", "text": t}  # noqa: E731
    turns = [S(rng.choice(GREET))]
    first = rng.choice(ROLE_UTT).format(role=rng.choice(ROLE_PHRASES[p.role]))
    if p.skills and rng.random() < 0.7:
        first += " " + rng.choice(SKILL_UTT).format(skills=_join(p.skills))
    turns.append(U(first))
    turns.append(S(rng.choice(ASK_MORE)))
    parts = []
    if rng.random() < 0.85:
        parts.append(rng.choice(LEVEL_UTT).format(level=rng.choice(LEVEL_NAME[p.level])))
    if rng.random() < 0.9:
        parts.append(rng.choice(LOC_UTT).format(loc=rng.choice(LOC_PHRASES.get(p.location, [p.location]))))
    if p.job_type and rng.random() < 0.8:
        parts.append(rng.choice(TYPE_UTT).format(jt=rng.choice(TYPE_PHRASES[p.job_type])))
    if p.exclude:
        (k, v), = p.exclude.items()
        if k == "loc":
            parts.append(rng.choice(EXCL_LOC).format(x=rng.choice(LOC_PHRASES.get(v, [v]))))
        elif k == "level":
            parts.append(rng.choice(EXCL_LEVEL).format(x=rng.choice(LEVEL_NAME[v])))
        else:
            parts.append(rng.choice(EXCL_ROLE).format(x=rng.choice(ROLE_PHRASES[v])))
    if parts:
        turns.append(U(" ".join(parts)))
    for it in liked + seen:
        turns.append(S(rng.choice(SUGGEST).format(item=it.label)))
        tmpl = LIKE if it in liked else DISLIKE
        turns.append(U(rng.choice(tmpl).format(item=it.label)))
    turns.append(S(rng.choice(ASK_FINAL)))
    last = rng.choice(FINAL)
    if p.skills and rng.random() < 0.3:
        extra = rng.choice([s for s in p.skills])
        last = rng.choice(EXTRA_SKILL).format(skills=extra) + " " + last
    turns.append(U(last))
    return turns


def generate(cat: Catalog, n: int, seed: int = 0, alpha_pop: float = 1.0) -> list[dict]:
    rng = random.Random(seed)
    pop = popularity(cat, seed)
    seedable = np.array([it.idx for it in cat.items if it.role != "other"])
    seed_p = pop[seedable] / pop[seedable].sum()
    sidx = ScoreIndex(cat)
    out: list[dict] = []
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        g = np.random.default_rng(rng.getrandbits(32))
        seed_item = cat.items[int(g.choice(seedable, p=seed_p))]
        p = sample_persona(cat, seed_item, rng)
        scores = sidx.scores(p)
        feasible = np.where(np.isfinite(scores) & (scores >= 3.0) & (sidx.role == p.role))[0]
        if len(feasible) < 4:
            continue
        w = np.exp(scores[feasible] / 1.5) * (pop[feasible] ** alpha_pop)
        w = w / w.sum()
        target = int(g.choice(feasible, p=w))
        # liked items: similar to the persona (collaborative / sequential signal), never the target
        pool = np.array([i for i in feasible if i != target])
        n_liked = rng.choice([0, 1, 1, 2, 2, 3])
        liked: list[int] = []
        if len(pool) and n_liked:
            pw = np.exp(scores[pool] / 1.5) * (1.0 + 2.0 * np.array(
                [cat.items[i].company == p.fav_company for i in pool]))
            pw = pw / pw.sum()
            liked = [int(x) for x in g.choice(pool, size=min(n_liked, len(pool)), replace=False, p=pw)]
        # seen-and-rejected: popular but off-persona jobs (what a popularity-biased model would suggest)
        seen: list[int] = []
        if rng.random() < 0.35:
            off = np.where(~np.isfinite(scores) | (scores < 1.0))[0]
            if len(off):
                q = pop[off] / pop[off].sum()
                seen = [int(g.choice(off, p=q))]
        taken = {target, *liked, *seen}
        if len(taken) != 1 + len(liked) + len(seen):
            continue
        turns = build_dialogue(p, [cat.items[i] for i in liked], [cat.items[i] for i in seen], rng)
        out.append({"id": len(out), "turns": turns, "target": target, "liked": liked, "seen": seen,
                    "persona": asdict(p), "n_feasible": int(len(feasible))})
    # 8:1:1 split (paper Sec. 5.1.1)
    idx = list(range(len(out)))
    rng.shuffle(idx)
    cut1, cut2 = int(0.8 * len(out)), int(0.9 * len(out))
    split = {}
    for r, i in enumerate(idx):
        split[i] = "train" if r < cut1 else ("val" if r < cut2 else "test")
    for d in out:
        d["split"] = split[d["id"]]
    return out


class ScenarioSampler:
    """Deterministic, index-addressable latent scenarios (persona, target, liked, seen).

    Used by the LLM dialogue writer: the *ground truth* is fixed here, the *wording* comes from the LLM.
    Scenario `i` depends only on (seed, i), so generation is resumable and parallelisable.
    """

    def __init__(self, cat: Catalog, seed: int = 0, alpha_pop: float = 1.0):
        self.cat, self.seed, self.alpha_pop = cat, seed, alpha_pop
        self.pop = popularity(cat, seed)
        self.sidx = ScoreIndex(cat)
        self.seedable = np.array([it.idx for it in cat.items if it.role != "other"])
        self.seed_p = self.pop[self.seedable] / self.pop[self.seedable].sum()

    def make(self, i: int, persona: Persona | None = None) -> dict | None:
        cat, pop = self.cat, self.pop
        rng = random.Random(self.seed * 100003 + i)
        g = np.random.default_rng(rng.getrandbits(32))
        p = persona or sample_persona(cat, cat.items[int(g.choice(self.seedable, p=self.seed_p))], rng)
        scores = self.sidx.scores(p)
        feasible = np.where(np.isfinite(scores) & (scores >= 3.0) & (self.sidx.role == p.role))[0]
        if len(feasible) < 4:
            return None
        w = np.exp(scores[feasible] / 1.5) * (pop[feasible] ** self.alpha_pop)
        target = int(g.choice(feasible, p=w / w.sum()))
        pool = np.array([j for j in feasible if j != target])
        liked: list[int] = []
        n_liked = rng.choice([0, 1, 1, 2, 2, 3])
        if len(pool) and n_liked:
            pw = np.exp(scores[pool] / 1.5) * (1.0 + 2.0 * np.array([cat.items[j].company == p.fav_company for j in pool]))
            liked = [int(x) for x in g.choice(pool, size=min(n_liked, len(pool)), replace=False, p=pw / pw.sum())]
        seen: list[int] = []
        if rng.random() < 0.35:
            off = np.where(~np.isfinite(scores) | (scores < 1.0))[0]
            if len(off):
                seen = [int(g.choice(off, p=pop[off] / pop[off].sum()))]
        if len({target, *liked, *seen}) != 1 + len(liked) + len(seen):
            return None
        return {"persona": p, "target": target, "liked": liked, "seen": seen, "n_feasible": int(len(feasible)), "rng": rng}


def save(dialogues: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in dialogues:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def entity_sequence(d: dict, cat: Catalog) -> list[int]:
    """Entity-level input for the external recommender (target never included)."""
    from .entities import extract_entities

    tgt = cat.item_eid(d["target"])
    return [e for e in extract_entities(context_text(d), cat) if e != tgt]


def context_text(d: dict) -> str:
    """Dialogue history `Cov` as plain text (what the LLM sees)."""
    return "\n".join(("Hệ thống: " if t["role"] == "system" else "Người dùng: ") + t["text"] for t in d["turns"])
