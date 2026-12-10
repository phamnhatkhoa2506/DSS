"""Hybrid ranking on top of CARE: (1) fuse the recommender's order with the LLM's order, (2) demote jobs that break a
negative constraint the user stated. Compared with the recommender alone on the same 300 LLM dialogues as runs/eval_nim2.

  python scripts/eval_fusion.py --llm nim:nvidia/nemotron-3-ultra-550b-a55b --workers 4

Fusion weights are chosen on a validation set (other LLM dialogues, never in the test subset) and then applied once
to the test subset. Test-set LLM answers must come from runs/llm_cache.jsonl (the run stops instead of calling the API
for them, unless --allow-test-calls).
"""
import argparse
import itertools
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from care import DATA, RUNS  # noqa: E402
from care.catalog import Catalog  # noqa: E402
from care.datagen import load  # noqa: E402
from care.llm import load_llm  # noqa: E402
from care.metrics import metrics_for, paired_bootstrap_p  # noqa: E402
from care.negation import demote, dialogue_constraints  # noqa: E402
from care.pipeline import CarePipeline, fuse_ranks as fuse  # noqa: E402
from care.recommender import CARERecommender  # noqa: E402
from evaluate import summarise  # noqa: E402

W_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)  # weight of the recommender's rank (LLM rank weight = 1)
C_GRID = (5, 20, 60)  # RRF smoothing constant


def row(d, ranked):
    ranked = ranked[:10]
    return {"id": d["id"], "target": d["target"], "ranked": ranked, "in_cands": None, "gen": 0, "ood": 0,
            **metrics_for(ranked, d["target"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="nim:nvidia/nemotron-3-ultra-550b-a55b")
    ap.add_argument("--dialogues", default=str(DATA / "dialogues_llm.jsonl"))
    ap.add_argument("--n-test", type=int, default=300, help="must match the run being extended (runs/eval_nim2)")
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--strategies", default="st2,st3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-test-calls", action="store_true", help="call the API for test dialogues missing in the cache")
    ap.add_argument("--tag", default="fusion")
    a = ap.parse_args()

    out = RUNS / f"eval_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    cat = Catalog.load(DATA / "catalog.jsonl")
    rec = CARERecommender.load(RUNS / "recommender.pt", cat)
    dlg = load(a.dialogues)
    by_id = {d["id"]: d for d in dlg}
    test = random.Random(a.seed).sample(dlg, min(a.n_test, len(dlg)))  # same draw as evaluate.py --eval-all
    test_ids = {d["id"] for d in test}
    rest = [d for d in dlg if d["id"] not in test_ids]
    val = random.Random(a.seed + 1).sample(rest, min(a.n_val, len(rest)))
    freq = np.zeros(cat.n_items)
    for d in load(DATA / "dialogues.jsonl"):
        if d["split"] == "train":
            freq[d["target"]] += 1
    neg = {d["id"]: dialogue_constraints(d) for d in dlg}
    llm = load_llm(a.llm, RUNS / "llm_cache.jsonl")
    strategies = [s for s in a.strategies.split(",") if s]

    def run_llm(ds, strategy, offline):
        pipe = CarePipeline(cat, rec, llm, strategy, "m2", k=a.k)
        real, misses = llm.inner, []
        if offline:
            class _NoCall:  # cache hits only; count what would have been sent
                name = real.name

                def generate(self, *args, **kw):
                    misses.append(1)
                    return ""
            llm.inner = _NoCall()
        t0 = time.time()
        try:
            with ThreadPoolExecutor(a.workers) as ex:
                res = list(ex.map(pipe.run_dialogue, ds))
        finally:
            llm.inner = real
        print(f"  {strategy}: {len(ds)} dialogues, {len(misses)} cache misses, {time.time() - t0:.0f}s", flush=True)
        return res, len(misses)

    # ---- test answers must already be cached (same prompts as runs/eval_nim2) --------------------------------------
    test_res = {}
    print("test (cache only)", flush=True)
    for s in strategies:
        test_res[s], miss = run_llm(test, s, offline=not a.allow_test_calls)
        if miss:
            raise SystemExit(f"{miss} test prompts are not in the LLM cache, so the run would not match runs/eval_nim2. "
                             "Re-run with --allow-test-calls to query the API for them.")

    # ---- validation: choose (w, c) per strategy ------------------------------------------------------------
    choice, val_table = {}, {}
    for s in strategies:
        print(f"val [{s}]", flush=True)
        res, _ = run_llm(val, s, offline=False)
        grid = []
        for w, c in itertools.product(W_GRID, C_GRID):
            per = [row(d, fuse([j for j, _ in r.candidates], r.ranked, w, c)) for d, r in zip(val, res)]
            grid.append((float(np.mean([x["NDCG@10"] for x in per])), float(np.mean([x["HIT@10"] for x in per])), w, c))
        grid.sort(key=lambda g: (-g[0], -g[1], abs(g[2] - 1)))
        choice[s] = {"w_rec": grid[0][2], "c": grid[0][3]}
        val_table[s] = {
            "recommender_NDCG@10": float(np.mean([row(d, [j for j, _ in r.candidates])["NDCG@10"] for d, r in zip(val, res)])),
            f"care_{s}_NDCG@10": float(np.mean([row(d, r.ranked)["NDCG@10"] for d, r in zip(val, res)])),
            "fused_best_NDCG@10": grid[0][0], "grid(NDCG,HIT,w,c)": grid}
        print(f"  chosen w_rec={grid[0][2]} c={grid[0][3]}  val NDCG@10: rec={val_table[s]['recommender_NDCG@10']:.3f} "
              f"care={val_table[s][f'care_{s}_NDCG@10']:.3f} fused={grid[0][0]:.3f}", flush=True)

    # ---- test: apply the chosen settings once -------------------------------------------------------------------
    per_all: dict[str, list[dict]] = {}
    results: dict[str, dict] = {}

    def record(name, per):
        per_all[name] = per
        results[name] = summarise(cat, per, by_id, freq)

    for i, s in enumerate(strategies):
        res = test_res[s]
        if i == 0:
            record("recommender", [row(d, [j for j, _ in r.candidates]) for d, r in zip(test, res)])
            record("recommender+neg", [row(d, demote(cat, [j for j, _ in r.candidates], neg[d["id"]]))
                                       for d, r in zip(test, res)])
        w, c = choice[s]["w_rec"], choice[s]["c"]
        record(f"care_{s}_m2", [row(d, r.ranked) for d, r in zip(test, res)])
        record(f"care_{s}+neg", [row(d, demote(cat, r.ranked + [j for j, _ in r.candidates if j not in r.ranked],
                                                neg[d["id"]])) for d, r in zip(test, res)])
        record(f"fused_{s}", [row(d, fuse([j for j, _ in r.candidates], r.ranked, w, c)) for d, r in zip(test, res)])
        record(f"fused_{s}+neg", [row(d, demote(cat, fuse([j for j, _ in r.candidates], r.ranked, w, c), neg[d["id"]]))
                                  for d, r in zip(test, res)])

    base = per_all["recommender"]
    for name, per in per_all.items():
        if name != "recommender":
            for m in ("NDCG@10", "HIT@10"):
                results[name][f"p_vs_recommender({m})"] = paired_bootstrap_p([r[m] for r in per], [r[m] for r in base])

    # the filter needs no LLM: also report recommender vs recommender+filter on every LLM dialogue
    pipe_rec = CarePipeline(cat, rec, None, "recommender", n_out=a.k)
    rec_full = [pipe_rec.run_dialogue(d).ranked for d in dlg]
    plain = [row(d, r) for d, r in zip(dlg, rec_full)]
    filt = [row(d, demote(cat, r, neg[d["id"]])) for d, r in zip(dlg, rec_full)]
    results_full = {"recommender[all]": summarise(cat, plain, by_id, freq),
                    "recommender+neg[all]": summarise(cat, filt, by_id, freq)}
    results_full["recommender+neg[all]"]["p_vs_recommender(NDCG@10)"] = paired_bootstrap_p(
        [r["NDCG@10"] for r in filt], [r["NDCG@10"] for r in plain])

    def detector(ds):  # rule-based detector vs the scenario's hidden constraint
        tp = fp = fn = 0
        for d in ds:
            truth = {(k, v) for k, v in d["persona"]["exclude"].items() if v}
            pred = {(k, v) for k, vs in neg[d["id"]].items() for v in vs}
            tp, fp, fn = tp + len(truth & pred), fp + len(pred - truth), fn + len(truth - pred)
        return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}

    summary = {"choice": choice, "val": val_table, "test": results, "all_dialogues": results_full,
               "negation_detector": {"val": detector(val), "test": detector(test), "all": detector(dlg)},
               "n_test": len(test), "n_val": len(val), "llm": a.llm}
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / "per_dialogue.jsonl", "w", encoding="utf-8") as f:
        for name, per in per_all.items():
            for r in per:
                f.write(json.dumps({"config": name, **r}, ensure_ascii=False) + "\n")
    write_report(out, summary)
    print((out / "REPORT.md").read_text(encoding="utf-8"))


def write_report(out: Path, s: dict) -> None:
    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    cols = ["HIT@5", "HIT@10", "NDCG@10", "MRR@10"]
    lines = ["# Hybrid ranking: recommender + CARE fusion + negative-constraint filter", "",
             f"LLM `{s['llm']}`; test = the same {s['n_test']} LLM dialogues as runs/eval_nim2; fusion weights chosen on "
             f"{s['n_val']} other LLM dialogues: " + ", ".join(f"{k}: w_rec={v['w_rec']}, c={v['c']}"
                                                              for k, v in s["choice"].items()), "",
             "| Config | " + " | ".join(cols) + " | Viol@5 | pop@5 | p(NDCG@10) | p(HIT@10) |",
             "|---|" + "---|" * (len(cols) + 4)]
    for name, m in s["test"].items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + f" | {f(m['violation@5'])} | "
                     f"{m['mean_pop@5']:.1f} | {f(m.get('p_vs_recommender(NDCG@10)'))} | "
                     f"{f(m.get('p_vs_recommender(HIT@10)'))} |")
    lines += ["", "p: one-sided paired bootstrap that the config beats the recommender on the same dialogues.", "",
              "## Recommender + filter on all LLM dialogues (no LLM needed)", "",
              "| Config | n | " + " | ".join(cols) + " | Viol@5 | p(NDCG@10) |", "|---|---|" + "---|" * (len(cols) + 2)]
    for name, m in s["all_dialogues"].items():
        lines.append(f"| {name} | {m['n']} | " + " | ".join(f"{m[c]:.3f}" for c in cols) +
                     f" | {f(m['violation@5'])} | {f(m.get('p_vs_recommender(NDCG@10)'))} |")
    lines += ["", "## Negative-constraint detector vs the scenario's hidden constraint", "",
              "| Set | TP | FP | FN | Precision | Recall |", "|---|---|---|---|---|---|"]
    for k, v in s["negation_detector"].items():
        lines.append(f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision']:.3f} | {v['recall']:.3f} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
