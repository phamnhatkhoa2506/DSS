"""Step 2 (LLM version): write natural Vietnamese conversations with a large LLM, grounded on the real catalog.

For every scenario (persona + hidden target job + jobs the user liked / rejected) the LLM writes a dialogue that
stops right before the final recommendation. Then:
  1. rule-based validation  - liked/rejected jobs quoted verbatim, no other job and never the target mentioned,
                              stated role / negative constraint recoverable by the entity extractor
  2. LLM verification (--verify) - "does this posting satisfy everything the user said?" must be Yes
Resumable: scenario i depends only on (seed, i); attempted indices are stored beside the output file.

  python scripts/gen_llm_dialogues.py --llm Qwen/Qwen2.5-14B-Instruct:4bit -n 4000 --verify \
         --profiles data/user_profiles.csv
"""
import argparse
import collections
import json
import random
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from care import DATA  # noqa: E402
from care.catalog import GENERIC_SKILLS, Catalog, norm_location, parse_skills, role_family  # noqa: E402
from care.datagen import EXTRACTABLE_SKILLS, Persona, ScenarioSampler, context_text  # noqa: E402
from care.entities import LEVEL_PHRASES, LOC_PHRASES, ROLE_PHRASES, TYPE_PHRASES, extract_entities  # noqa: E402

SYSTEM = ("You are an expert dialogue writer for conversational recommender datasets. You write realistic, varied "
          "Vietnamese chat conversations (with common English tech terms) and follow every formatting rule exactly.")

STYLES = [
    "lịch sự, câu đầy đủ", "thân mật, câu ngắn", "hơi vội, hay viết tắt, thỉnh thoảng thiếu dấu câu",
    "chu đáo, hỏi lại hệ thống một câu", "ban đầu mơ hồ, sau đó nói rõ dần", "sinh viên, hơi lo lắng về kinh nghiệm",
    "người đi làm lâu năm, nói ngắn gọn và dứt khoát",
]

PROMPT = """Write a realistic Vietnamese chat between a job seeker (Người dùng) and a job-recommendation assistant (Hệ thống) on an IT job board.

## What the job seeker may reveal (in their own natural words, never as a bullet list)
{facts}
Writing style of the user: {style}

## Job postings that MUST appear, referred to ONLY by their placeholder tag written exactly like [JOB1] (never invent the title or company)
{mentions}
The assistant brings each posting up first (e.g. "Bạn đã xem tin [JOB1] chưa?"), then the user reacts as specified.
Write ONLY in Vietnamese (English tech terms are fine). Never use Russian, Chinese or any other language.
When the user states the role, location, seniority or an excluded item, reuse the exact words given in the facts above (do not paraphrase them).

## Format example (different content; yours must be longer and follow the facts above)
Hệ thống: Chào bạn, bạn đang tìm công việc gì vậy?
Người dùng: Mình muốn tìm việc backend ở Hà Nội.
Hệ thống: Bạn đã xem tin [JOB1] chưa?
Người dùng: Rồi, tin này mình thấy hợp, nhưng muốn xem thêm.
Hệ thống: Còn tin [JOB2] thì sao?
Người dùng: Tin đó không hợp với mình.
Hệ thống: Bạn có yêu cầu gì thêm về kỹ năng không?
Người dùng: Mình dùng Java và Spring, bạn gợi ý giúp mình nhé.

## Rules
- Write the COMPLETE conversation (every turn), not just the first line. Use only the placeholder tags listed above, each at least once.
- About {n_turns} turns in total, strictly alternating, starting with "Hệ thống:" and ending with "Người dùng:".
- The assistant asks short questions and brings up the postings above. It must NOT recommend or name any other job or company.
- The conversation ends right BEFORE the assistant's final recommendation: the last turn is the user asking for suggestions or adding one last preference.
- The user must not invent new requirements beyond the facts above. Do not mention the hidden context below.
- Output ONLY lines starting with "Hệ thống:" or "Người dùng:". No title, no notes.

## Hidden context (never reveal)
The assistant will finally recommend a job like: {target}
"""

VERIFY = """A job seeker had this conversation with a job-recommendation assistant.

{dialogue}

Candidate job posting: {job}

Would this posting be an acceptable recommendation, i.e. it does NOT violate any hard requirement the user stated (role, location, seniority, job type, things they explicitly do not want)? Missing nice-to-have skills or unmentioned details are fine. Answer with exactly one word: Yes or No."""


def describe_job(it) -> str:
    skills = ", ".join(s for s in it.skills if s not in GENERIC_SKILLS)[:80]
    return f"{it.title} ({it.level}, {it.location}, {it.job_type}; skills: {skills or 'n/a'})"


def build_prompt(sc: dict, cat: Catalog) -> str:
    p: Persona = sc["persona"]
    rng: random.Random = sc["rng"]
    facts = [f"- Looking for a job as: {rng.choice(ROLE_PHRASES[p.role])}"]
    if p.skills and rng.random() < 0.8:
        facts.append(f"- Skills: {', '.join(p.skills)}")
    if rng.random() < 0.8:
        facts.append(f"- Seniority: {rng.choice(LEVEL_PHRASES[p.level])}")
    if rng.random() < 0.9:
        facts.append(f"- Wants to work in: {rng.choice(LOC_PHRASES.get(p.location, [p.location]))}")
    if p.job_type and rng.random() < 0.8:
        facts.append(f"- Job type: {rng.choice(TYPE_PHRASES[p.job_type])}")
    if p.exclude:
        (k, v), = p.exclude.items()
        what = {"loc": "work in", "level": "a position at level", "role": "work as"}[k]
        shown = rng.choice(LOC_PHRASES.get(v, [v])) if k == "loc" else rng.choice(
            (LEVEL_PHRASES if k == "level" else ROLE_PHRASES)[v])
        facts.append(f"- Explicitly does NOT want to {what}: {shown} (the user must say this clearly)")
    sc["slots"] = {}  # placeholder -> exact label; the LLM writes [JOB1], we substitute the verbatim label afterwards
    mentions = []
    for j in sc["liked"]:
        tag = f"[JOB{len(sc['slots']) + 1}]"
        sc["slots"][tag] = cat.items[j].label
        mentions.append(f"- {tag}: user reacts POSITIVELY (likes it)")
    for j in sc["seen"]:
        tag = f"[JOB{len(sc['slots']) + 1}]"
        sc["slots"][tag] = cat.items[j].label
        mentions.append(f"- {tag}: user reacts NEGATIVELY (already saw it, not suitable)")
    return PROMPT.format(facts="\n".join(facts), style=rng.choice(STYLES), n_turns=rng.choice([4, 6, 6, 8, 8, 10]),
                         mentions="\n".join(mentions) or "(none - do not mention any specific posting)",
                         target=describe_job(cat.items[sc["target"]]))


LINE = re.compile(r"^\s*[*_#>\-\s]*(Hệ thống|Người dùng)\s*[*_]*\s*:\s*[*_]*\s*(.+?)\s*$", re.I)


def parse(raw: str) -> list[dict]:
    turns: list[dict] = []
    for line in raw.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        role = "system" if m.group(1).lower().startswith("h") else "user"
        text = m.group(2).strip(" *_")
        if turns and turns[-1]["role"] == role:
            turns[-1]["text"] += " " + text
        else:
            turns.append({"role": role, "text": text})
    while turns and turns[0]["role"] == "user":  # the assistant opens the chat
        turns.pop(0)
    while turns and turns[-1]["role"] == "system":  # the dialogue must end on a user turn (also fixes truncation)
        turns.pop()
    return turns


FOREIGN = re.compile(r"[Ѐ-ӿ฀-๿぀-ヿ一-鿿가-힯]")
TAG = re.compile(r"\[?\s*JOB\s*(\d+)\s*\]?", re.I)


def fill_slots(turns: list[dict], sc: dict) -> bool:
    """Replace [JOBk] placeholders by exact labels in place. False if a slot is unused or an unknown tag appears."""
    used: set[str] = set()
    ok = True

    def sub(m: re.Match) -> str:
        nonlocal ok
        tag = f"[JOB{int(m.group(1))}]"
        if tag not in sc["slots"]:
            ok = False
            return ""
        used.add(tag)
        return f'"{sc["slots"][tag]}"'

    for t in turns:
        t["text"] = TAG.sub(sub, t["text"])
    return ok and used == set(sc["slots"])


def validate(turns: list[dict], sc: dict, cat: Catalog) -> str | None:
    """Return a rejection reason, or None if the dialogue is acceptable."""
    if len(turns) < 4 or turns[0]["role"] != "system" or turns[-1]["role"] != "user":
        return "structure"
    if any(FOREIGN.search(t["text"]) for t in turns):
        return "foreign_language"
    if not fill_slots(turns, sc):
        return "missing_mention"
    joined = " ".join(t["text"] for t in turns)
    if any(joined.count(lab) > 2 for lab in sc["slots"].values()):  # the same posting dragged through the whole chat
        return "repeat_job"
    ents = extract_entities(context_text({"turns": turns}), cat)
    names = {cat.entities[e] for e in ents}
    got_items = {cat.eid_to_item(e) for e in ents if cat.eid_to_item(e) is not None}
    if cat.item_eid(sc["target"]) in ents:
        return "target_leak"
    if not set(sc["liked"] + sc["seen"]) <= got_items:
        return "missing_mention"
    if got_items - set(sc["liked"] + sc["seen"]):
        return "extra_item"
    p: Persona = sc["persona"]
    if f"role:{p.role}" not in names:
        return "role_not_stated"
    for k, v in p.exclude.items():
        if f"{k}:{v}" not in names:
            return "constraint_missing"
    if any(len(t["text"]) < 3 for t in turns):
        return "empty_turn"
    # deterministic verification: every stated location / level / job type (except the excluded ones) must hold for the target
    it = cat.items[sc["target"]]
    excluded = set(p.exclude.items())
    for k, val in (("loc", it.location), ("level", it.level), ("type", it.job_type)):
        stated = {n.split(":", 1)[1] for n in names if n.startswith(k + ":")}
        stated = {s for s in stated if (k, s) not in excluded}
        if stated and val not in stated:
            return "attr_mismatch"
    for k, v in p.exclude.items():
        if v in {"loc": it.location, "level": it.level, "role": it.role}.get(k, ""):
            return "target_excluded"
    return None


def persona_from_profile(row, cat: Catalog) -> Persona | None:
    role = role_family(str(row.get("title", "")))
    if role == "other":
        return None
    skills = [s for s in parse_skills(row.get("user_skills", "")) if s in EXTRACTABLE_SKILLS and s not in GENERIC_SKILLS]
    loc = norm_location(str(row.get("preferred_location", "")).split(",")[0])
    try:
        y = float(row.get("years_experience", 2))
    except (TypeError, ValueError):
        y = 2.0
    level = "fresher" if y < 1 else "junior" if y < 2 else "mid" if y < 5 else "senior"
    jt = "internship" if "intern" in str(row.get("preferred_job_type", "")).lower() else None
    return Persona(role=role, level=level, location=loc, skills=skills[:3], job_type=jt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="Qwen/Qwen2.5-14B-Instruct:4bit")
    ap.add_argument("--catalog", default=str(DATA / "catalog.jsonl"))
    ap.add_argument("--out", default=str(DATA / "dialogues_llm.jsonl"))
    ap.add_argument("--profiles", default="", help="user_profiles.csv: every 3rd scenario uses a real profile")
    ap.add_argument("-n", type=int, default=4000, help="accepted dialogues to produce")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=480)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-attempts", type=int, default=0, help="0 = 4 x n")
    a = ap.parse_args()

    from care.llm import HFChat

    cat = Catalog.load(a.catalog)
    sampler = ScenarioSampler(cat, a.seed)
    profiles = []
    if a.profiles and Path(a.profiles).exists():
        import pandas as pd

        profiles = pd.read_csv(a.profiles, encoding="utf-8-sig").to_dict("records")
    out, att = Path(a.out), Path(a.out + ".attempted")
    out.parent.mkdir(parents=True, exist_ok=True)
    attempted = {int(x) for x in att.read_text().split()} if att.exists() else set()
    accepted = sum(1 for _ in open(out, encoding="utf-8")) if out.exists() else 0
    print(f"resume: attempted={len(attempted)} accepted={accepted}", flush=True)
    llm = HFChat(a.llm)
    reasons: collections.Counter = collections.Counter()
    max_attempts = a.max_attempts or 4 * a.n
    i, t0 = 0, time.time()
    while accepted < a.n and i < max_attempts:
        batch: list[tuple[int, dict, str]] = []
        while len(batch) < a.batch and i < max_attempts:
            idx, i = i, i + 1
            if idx in attempted:
                continue
            attempted.add(idx)
            persona = None
            if profiles and idx % 3 == 0:
                persona = persona_from_profile(profiles[(idx // 3) % len(profiles)], cat)
            sc = sampler.make(idx, persona)
            if sc is None:
                reasons["no_scenario"] += 1
                continue
            batch.append((idx, sc, build_prompt(sc, cat)))
        if not batch:
            continue
        raws = llm.generate_batch(SYSTEM, [b[2] for b in batch], a.max_new, a.temperature)
        good = []
        for (idx, sc, _), raw in zip(batch, raws):
            turns = parse(raw)
            why = validate(turns, sc, cat)
            if why:
                reasons[why] += 1
                if reasons[why] <= 4:  # keep a few raw rejects per reason for debugging
                    with open(a.out + ".rejects.jsonl", "a", encoding="utf-8") as rf:
                        rf.write(json.dumps({"why": why, "raw": raw[:1500]}, ensure_ascii=False) + "\n")
            else:
                good.append((idx, sc, turns))
        if a.verify and good:
            qs = [VERIFY.format(dialogue=context_text({"turns": t}), job=describe_job(cat.items[sc["target"]]))
                  for _, sc, t in good]
            ans = llm.generate_batch("You are a strict recruiter.", qs, 3, 0.0)
            keep = []
            for g, r in zip(good, ans):
                if r.strip().lower().startswith("yes"):
                    keep.append(g)
                else:
                    reasons["verify_no"] += 1
            good = keep
        with open(out, "a", encoding="utf-8") as f:
            for idx, sc, turns in good:
                r = idx % 10
                f.write(json.dumps({
                    "id": idx, "scn": idx, "turns": turns, "target": sc["target"], "liked": sc["liked"],
                    "seen": sc["seen"], "persona": asdict(sc["persona"]), "n_feasible": sc["n_feasible"],
                    "split": "train" if r < 8 else ("val" if r == 8 else "test"),
                    "source": "llm", "verified": a.verify}, ensure_ascii=False) + "\n")
        accepted += len(good)
        att.write_text("\n".join(map(str, sorted(attempted))), encoding="utf-8")
        el = time.time() - t0
        Path(a.out + ".stats.json").write_text(json.dumps(
            {"accepted": accepted, "attempted": len(attempted), "minutes": round(el / 60, 1),
             "rejects": dict(reasons)}, ensure_ascii=False), encoding="utf-8")
        print(f"accepted={accepted}/{a.n} attempted={len(attempted)} rate={accepted / max(len(attempted), 1):.2f} "
              f"{el / 60:.1f}min rejects={dict(reasons)}", flush=True)
    print("done", accepted, "dialogues ->", out)


if __name__ == "__main__":
    main()
