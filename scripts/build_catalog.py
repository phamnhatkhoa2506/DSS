"""Step 1: clean MEDAJob job.csv -> data/catalog.jsonl and print catalog stats."""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from care import DATA, ROOT  # noqa: E402
from care.catalog import build_catalog  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-csv", default=str(ROOT.parent / "medajob-new" / "job.csv"))
    ap.add_argument("--out", default=str(DATA / "catalog.jsonl"))
    a = ap.parse_args()
    cat = build_catalog(a.job_csv)
    cat.save(a.out)
    print(f"items={cat.n_items} entities={cat.n_entities} -> {a.out}")
    for name, key in [("role", lambda i: i.role), ("location", lambda i: i.location),
                      ("level", lambda i: i.level), ("type", lambda i: i.job_type)]:
        print(name, collections.Counter(key(i) for i in cat.items).most_common(12))
    sk = collections.Counter(s for i in cat.items for s in i.skills)
    print("skills", sk.most_common(25))


if __name__ == "__main__":
    main()
