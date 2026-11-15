"""Step 3: train the external sequential recommender with the cloze objective ([MASK] = item to predict)."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from care import DATA, RUNS  # noqa: E402
from care.catalog import Catalog  # noqa: E402
from care.datagen import entity_sequence, load  # noqa: E402
from care.metrics import aggregate, metrics_for  # noqa: E402
from care.recommender import CARERecommender, pad_batch  # noqa: E402


def prepare(dialogues, cat):
    return [(entity_sequence(d, cat), d["target"]) for d in dialogues]


def item_mask(seqs, cat, n_items, device="cpu"):
    """B x n_items boolean: items already mentioned in the dialogue (never recommended again)."""
    m = torch.zeros(len(seqs), n_items, dtype=torch.bool, device=device)
    for r, s in enumerate(seqs):
        for e in s:
            j = cat.eid_to_item(e)
            if j is not None:
                m[r, j] = True
    return m


@torch.no_grad()
def evaluate(model, data, cat, batch=256):
    model.eval()
    rows = []
    for i in range(0, len(data), batch):
        chunk = data[i:i + batch]
        seqs = [s for s, _ in chunk]
        x = pad_batch([model.encode(s) for s in seqs])
        logits = model(x).masked_fill(item_mask(seqs, cat, model.n_items), -1e9)
        top = logits.topk(10, dim=1).indices.tolist()
        for t, (_, tgt) in zip(top, chunk):
            rows.append(metrics_for(t, tgt))
    return aggregate(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=str(DATA / "catalog.jsonl"))
    ap.add_argument("--dialogues", default=str(DATA / "dialogues.jsonl"))
    ap.add_argument("--out", default=str(RUNS / "recommender.pt"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="start from this checkpoint (fine-tuning)")
    ap.add_argument("--eval-only", action="store_true", help="only evaluate --init on val/test of --dialogues")
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    cat = Catalog.load(a.catalog)
    dlg = load(a.dialogues)
    split = {s: prepare([d for d in dlg if d["split"] == s], cat) for s in ("train", "val", "test")}
    print({k: len(v) for k, v in split.items()}, "entities", cat.n_entities, "items", cat.n_items)

    model = CARERecommender.load(a.init, cat) if a.init else CARERecommender(cat, dim=a.dim)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params / 1e6:.3f}M")
    if a.eval_only:
        res = {"val": evaluate(model, split["val"], cat), "test": evaluate(model, split["test"], cat)}
        print(json.dumps(res, indent=2))
        return
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    best, best_ep, bad = -1.0, 0, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        random.shuffle(split["train"])
        tot = 0.0
        for i in range(0, len(split["train"]), a.batch):
            chunk = split["train"][i:i + a.batch]
            seqs = [s for s, _ in chunk]
            x = pad_batch([model.encode(s) for s in seqs])
            y = torch.tensor([t for _, t in chunk])
            logits = model(x).masked_fill(item_mask(seqs, cat, model.n_items), -1e9)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(chunk)
        val = evaluate(model, split["val"], cat)
        print(f"ep{ep:02d} loss={tot / len(split['train']):.3f} val HIT@10={val['HIT@10']:.3f} "
              f"NDCG@10={val['NDCG@10']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if val["NDCG@10"] > best:
            best, best_ep, bad = val["NDCG@10"], ep, 0
            model.save(a.out, cat.n_entities)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop")
                break

    model = CARERecommender.load(a.out, cat)
    res = {"params": n_params, "best_epoch": best_ep,
           "val": evaluate(model, split["val"], cat), "test": evaluate(model, split["test"], cat)}
    Path(a.out).with_name(Path(a.out).stem + "_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
