"""Step 2: simulate conversational-recommendation dialogues over the job catalog."""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from care import DATA  # noqa: E402
from care.catalog import Catalog  # noqa: E402
from care.datagen import context_text, generate, save  # noqa: E402
from care.entities import extract_entities  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=str(DATA / "catalog.jsonl"))
    ap.add_argument("--out", default=str(DATA / "dialogues.jsonl"))
    ap.add_argument("-n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cat = Catalog.load(a.catalog)
    dialogues = generate(cat, a.n, seed=a.seed)
    save(dialogues, a.out)

    # --- sanity statistics -------------------------------------------------
    print(f"dialogues={len(dialogues)} -> {a.out}")
    print("splits", dict(collections.Counter(d["split"] for d in dialogues)))
    n_ent, n_item, role_hit, tgt_leak = [], [], 0, 0
    for d in dialogues:
        ents = extract_entities(context_text(d), cat)
        n_ent.append(len(ents))
        n_item.append(sum(1 for e in ents if cat.eid_to_item(e) is not None))
        role_hit += f"role:{d['persona']['role']}" in {cat.entities[e] for e in ents}
        tgt_leak += cat.item_eid(d["target"]) in ents
    n = len(dialogues)
    print(f"avg entities/dialogue={sum(n_ent) / n:.2f}  avg item entities={sum(n_item) / n:.2f}")
    print(f"persona role recovered by extractor: {role_hit / n:.1%}   target leaked into context: {tgt_leak}")
    tgt = collections.Counter(d["target"] for d in dialogues)
    print(f"distinct targets={len(tgt)} top-5 share={sum(c for _, c in tgt.most_common(5)) / n:.1%}")
    print("persona roles", collections.Counter(d["persona"]["role"] for d in dialogues).most_common(8))
    print("avg #feasible items", sum(d["n_feasible"] for d in dialogues) / n)
    d = dialogues[0]
    print("--- sample ---")
    print(context_text(d))
    print("TARGET:", cat.items[d["target"]].label, "|", cat.items[d["target"]].location, cat.items[d["target"]].level)


if __name__ == "__main__":
    main()
