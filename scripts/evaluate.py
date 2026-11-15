"""Step 4: evaluate CARE against baselines and run the paper's ablations (RQ1-RQ3).

RQ1  accuracy vs baselines             popularity | TF-IDF | recommender only | zero-shot LLM | CARE (ST1/ST2/ST3)
RQ2  adaptation m1/m2/m3, strategy ST1/ST2/ST3, number of candidates k
RQ3  out-of-domain ratio (item-space discrepancy) and popularity bias (+ constraint-violation rate)

Non-LLM baselines run on the whole test split; LLM configs run on a fixed subset (CPU inference is slow) and
the recommender is re-scored on that same subset so every comparison is paired.
"""
import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from care import DATA, RUNS  # noqa: E402
from care.catalog import Catalog, fold  # noqa: E402
from care.datagen import context_text, load  # noqa: E402
from care.entities import extract_entities  # noqa: E402
from care.llm import CachedLLM, load_llm  # noqa: E402
from care.metrics import aggregate, metrics_for, paired_bootstrap_p  # noqa: E402
from care.pipeline import CarePipeline, self_reflect  # noqa: E402
from care.recommender import CARERecommender  # noqa: E402

OUT = RUNS / "eval"


def violates(cat, item_idx, exclude):
    it = cat.items[item_idx]
    return bool((exclude.get("loc") and it.location == exclude["loc"]) or
                (exclude.get("level") and it.level == exclude["level"]) or
                (exclude.get("role") and it.role == exclude["role"]))


def mentioned(cat, d):
    return {cat.eid_to_item(e) for e in extract_entities(context_text(d), cat) if cat.eid_to_item(e) is not None}


def summarise(cat, per, dlg_by_id, train_freq):
    m = aggregate([{k: r[k] for k in r if "@" in k} for r in per])
    gen, ood = sum(r["gen"] for r in per), sum(r["ood"] for r in per)
    m["ood_ratio"] = ood / gen if gen else 0.0
    m["cand_recall"] = float(np.mean([r["in_cands"] for r in per])) if per and per[0]["in_cands"] is not None else None
    viol = [np.mean([violates(cat, j, dlg_by_id[r["id"]]["persona"]["exclude"]) for j in r["ranked"][:5]])
            for r in per if dlg_by_id[r["id"]]["persona"]["exclude"] and r["ranked"]]
    m["violation@5"] = float(np.mean(viol)) if viol else None
    m["mean_pop@5"] = float(np.mean([train_freq[j] for r in per for j in r["ranked"][:5]])) if per else None
    m["answered"] = float(np.mean([len(r["ranked"]) > 0 for r in per]))
    m["n"] = len(per)
    return m


def popularity_rank(freq, excl, k=10):
    order = np.argsort(-freq, kind="stable")
    return [int(j) for j in order if j not in excl][:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n-llm", type=int, default=60, help="test dialogues used for LLM-based configs")
    ap.add_argument("--k", type=int, default=30, help="candidates for ST2/ST3")
    ap.add_argument("--configs", default="zero_shot,st1,st2,st3", help="comma list; add m1/m3 ablations with ab_m1,ab_m3")
    ap.add_argument("--ablate-k", default="", help="e.g. 10,20,50 : extra ST3 runs with other candidate counts")
    ap.add_argument("--reflect", action="store_true", help="run self-reflection (m3) with the LLM before ab_m3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dialogues", default=str(DATA / "dialogues.jsonl"), help="e.g. data/dialogues_llm.jsonl")
    ap.add_argument("--eval-all", action="store_true",
                    help="evaluate on EVERY dialogue of --dialogues (valid when the recommender never saw them); "
                         "the popularity prior then comes from data/dialogues.jsonl train")
    ap.add_argument("--workers", type=int, default=1, help="parallel LLM requests (API backends)")
    ap.add_argument("--tag", default="", help="write to runs/eval_<tag>/ instead of runs/eval/")
    a = ap.parse_args()

    global OUT
    if a.tag:
        OUT = RUNS / f"eval_{a.tag}"
    OUT.mkdir(parents=True, exist_ok=True)
    cat = Catalog.load(DATA / "catalog.jsonl")
    rec = CARERecommender.load(RUNS / "recommender.pt", cat)
    dlg = load(a.dialogues)
    by_id = {d["id"]: d for d in dlg}
    if a.eval_all:
        train = [d for d in load(DATA / "dialogues.jsonl") if d["split"] == "train"]
        test = dlg
    else:
        train = [d for d in dlg if d["split"] == "train"]
        test = [d for d in dlg if d["split"] == "test"]
    rng = random.Random(a.seed)
    subset = rng.sample(test, min(a.n_llm, len(test)))
    freq = np.zeros(cat.n_items)
    for d in train:
        freq[d["target"]] += 1

    results: dict[str, dict] = {}
    per_all: dict[str, list[dict]] = {}

    def record(name, per):
        per_all[name] = per
        results[name] = summarise(cat, per, by_id, freq)
        m = results[name]
        print(f"{name:<22} n={m['n']:<5} HIT@5={m['HIT@5']:.3f} HIT@10={m['HIT@10']:.3f} NDCG@5={m['NDCG@5']:.3f} "
              f"NDCG@10={m['NDCG@10']:.3f} MRR@10={m['MRR@10']:.3f} ood={m['ood_ratio']:.2f} "
              f"viol@5={m['violation@5'] if m['violation@5'] is None else round(m['violation@5'], 3)}", flush=True)

    def row(d, ranked, cands=None, gen=0, ood=0):
        ranked = ranked[:10]
        return {"id": d["id"], "target": d["target"], "ranked": ranked,
                "in_cands": (d["target"] in cands) if cands is not None else None, "gen": gen, "ood": ood,
                **metrics_for(ranked, d["target"])}

    # ---- non-LLM baselines -------------------------------------------------------------------------
    from sklearn.feature_extraction.text import TfidfVectorizer

    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
    X = tf.fit_transform([fold(it.text()) for it in cat.items])

    def tfidf_rank(d):
        q = tf.transform([fold(" ".join(t["text"] for t in d["turns"] if t["role"] == "user"))])
        s = (X @ q.T).toarray().ravel()
        for j in mentioned(cat, d):
            s[j] = -1
        return [int(j) for j in np.argsort(-s)[:10]]

    pipe_rec = CarePipeline(cat, rec, None, "recommender")
    for label, ds in (("test_full", test), ("subset", subset)):
        record(f"popularity[{label}]", [row(d, popularity_rank(freq, mentioned(cat, d))) for d in ds])
        record(f"tfidf[{label}]", [row(d, tfidf_rank(d)) for d in ds])
        record(f"recommender[{label}]", [row(d, pipe_rec.run_dialogue(d).ranked) for d in ds])

    # ---- LLM configs ----------------------------------------------------------------------------------
    names = [c for c in a.configs.split(",") if c]
    if a.llm and names:
        llm = load_llm(a.llm, RUNS / "llm_cache.jsonl")
        if a.reflect and "ab_m3" in names:
            res = [(Path(__file__).resolve().parent.parent / "care" / "recommender.py").read_text(encoding="utf-8")[:1200],
                   f"Training data: {len(train)} conversations over {cat.n_items} real IT job postings; inputs are "
                   f"entity sequences of skills, roles, locations, levels and jobs; output is a ranking over the jobs. "
                   f"Top-10 hit rate on held-out conversations: {results['recommender[test_full]']['HIT@10']:.2f}.",
                   "Example: entities [role:data_analyst, skill:sql, loc:Hà Nội] -> top jobs share role/skill/location "
                   "but negated preferences (e.g. 'không muốn làm ở Hà Nội') are not understood."]
            (RUNS / "m3_description.txt").write_text(self_reflect(llm, res), encoding="utf-8")
            print("m3 description:", (RUNS / "m3_description.txt").read_text(encoding="utf-8")[:300])

        def llm_run(name, strategy, adapt="m2", k=a.k):
            pipe = CarePipeline(cat, rec, llm, strategy, adapt, k=k)
            per, t0 = [], time.time()

            def one(d):
                r = pipe.run_dialogue(d)
                return row(d, r.ranked, {j for j, _ in r.candidates} if r.candidates else None, r.n_generated, r.n_ood)

            if a.workers > 1:  # API backends: overlap requests, keep dialogue order for paired statistics
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(a.workers) as ex:
                    for i, r in enumerate(ex.map(one, subset)):
                        per.append(r)
                        if (i + 1) % 10 == 0:
                            print(f"  {name}: {i + 1}/{len(subset)} ({time.time() - t0:.0f}s)", flush=True)
            else:
                for i, d in enumerate(subset):
                    per.append(one(d))
                    if (i + 1) % 10 == 0:
                        print(f"  {name}: {i + 1}/{len(subset)} ({time.time() - t0:.0f}s)", flush=True)
            record(name, per)
            if isinstance(llm, CachedLLM) and llm.latencies:
                results[name]["latency_s"] = float(np.mean(llm.latencies))
                llm.latencies.clear()

        for c in names:
            if c == "zero_shot":
                llm_run("zero_shot", "zero_shot")
            elif c in ("st1", "st2", "st3"):
                llm_run(f"care_{c}_m2", c)
            elif c in ("ab_m1", "ab_m3"):
                llm_run(f"care_st3_{c[3:]}", "st3", c[3:])
        for k in [int(x) for x in a.ablate_k.split(",") if x]:
            llm_run(f"care_st3_m2_k{k}", "st3", "m2", k)

    # ---- significance vs recommender on the same subset ----------------------------------------------------
    base = [r["NDCG@10"] for r in per_all["recommender[subset]"]]
    for name, per in per_all.items():
        if name.startswith(("care_", "zero_shot")):
            results[name]["p_vs_recommender(NDCG@10)"] = paired_bootstrap_p([r["NDCG@10"] for r in per], base)

    # ---- popularity bias (paper Fig. 10): training frequency of the item at each rank position -----------------
    pb = {}
    for name in ("recommender[test_full]", "care_st3_m2"):
        if name in per_all:
            cols = collections.defaultdict(list)
            for r in per_all[name]:
                for pos, j in enumerate(r["ranked"][:10]):
                    cols[pos + 1].append(freq[j])
            pb[name] = {p: [float(x) for x in v] for p, v in cols.items()}

    (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "per_dialogue.jsonl", "w", encoding="utf-8") as f:
        for name, per in per_all.items():
            for r in per:
                f.write(json.dumps({"config": name, **r}, ensure_ascii=False) + "\n")
    write_report(results, pb, a)
    print(f"\nwrote {OUT / 'results.json'} and {OUT / 'REPORT.md'}")


def write_report(results, pb, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = ["HIT@5", "MRR@5", "NDCG@5", "HIT@10", "MRR@10", "NDCG@10"]
    lines = ["# CARE-Jobs evaluation", "",
             f"LLM: `{a.llm}` on a fixed subset of {a.n_llm} test dialogues; recommender-only/popularity/TF-IDF are also "
             "reported on the full test split. Data is synthetic (see README), so absolute numbers are not comparable "
             "to the paper's ReDial/INSPIRED results.", "",
             "| Config | n | " + " | ".join(cols) + " | OOD ratio | Viol@5 | Cand. recall | p(NDCG@10) |",
             "|---|---|" + "---|" * (len(cols) + 4)]
    for name, m in results.items():
        f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
        lines.append(f"| {name} | {m['n']} | " + " | ".join(f"{m[c]:.3f}" for c in cols) +
                     f" | {m['ood_ratio']:.2f} | {f(m['violation@5'])} | {f(m['cand_recall'])} | "
                     f"{f(m.get('p_vs_recommender(NDCG@10)'))} |")
    lines += ["", "p(NDCG@10): one-sided paired-bootstrap p-value that the config beats the recommender on the same "
              "dialogues. Viol@5: share of top-5 jobs that break a constraint the user stated (\"không muốn ...\"), "
              "over dialogues that contain one."]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    sub = {k: v for k, v in results.items() if k.endswith("[subset]") or k.startswith(("care_", "zero_shot"))}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    xs = np.arange(len(sub))
    ax.bar(xs - 0.2, [v["HIT@5"] for v in sub.values()], 0.4, label="HIT@5")
    ax.bar(xs + 0.2, [v["NDCG@5"] for v in sub.values()], 0.4, label="NDCG@5")
    ax.set_xticks(xs, list(sub), rotation=35, ha="right")
    ax.set_title("Recommendation accuracy on the LLM subset")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png", dpi=140)
    plt.close(fig)
    if len(pb) >= 1:
        fig, axes = plt.subplots(1, len(pb), figsize=(6 * len(pb), 4), squeeze=False)
        for ax, (name, cols_) in zip(axes[0], pb.items()):
            ax.boxplot([cols_[p] for p in sorted(cols_)], showfliers=False)
            ax.set_xlabel("rank position")
            ax.set_ylabel("item frequency in training targets")
            ax.set_title(name)
        fig.tight_layout()
        fig.savefig(OUT / "popularity_bias.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()
