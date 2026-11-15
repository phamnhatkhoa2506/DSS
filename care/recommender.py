"""External entity-level sequential recommender (paper Sec. 4.1).

Architecture (matching the paper, ~0.3M params at dim 64):
  embedding layer   h_i = h_K (graph embedding from the job/attribute KG, GCN) + h_P (position)
  self-attention    2 Transformer layers, 2 heads, dropout 0.2, cloze objective with a final [MASK]
  output layer      Out = GELU(H W1^T + b1) W2^T + b2  -> scores over the job catalog
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .catalog import Catalog

PAD_ID, MASK_ID = 0, 1


def build_adjacency(cat: Catalog) -> torch.Tensor:
    """Symmetric-normalised adjacency of the job KG (item <-> role/loc/level/type/company/skill)."""
    n = cat.n_entities
    rows, cols = [], []
    for it in cat.items:
        i = cat.item_eid(it.idx)
        for a in cat.attr_ids(it):
            rows += [i, a]
            cols += [a, i]
    rows += list(range(n))
    cols += list(range(n))  # self loops
    idx = torch.tensor([rows, cols])
    val = torch.ones(idx.shape[1])
    A = torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()
    deg = torch.sparse.sum(A, dim=1).to_dense()
    d = deg.pow(-0.5)
    i, j = A.indices()
    return torch.sparse_coo_tensor(A.indices(), A.values() * d[i] * d[j], (n, n)).coalesce()


class CARERecommender(nn.Module):
    def __init__(self, cat: Catalog, dim: int = 64, layers: int = 2, heads: int = 2, dropout: float = 0.2,
                 max_len: int = 40, gcn_layers: int = 2):
        super().__init__()
        self.cfg = dict(dim=dim, layers=layers, heads=heads, dropout=dropout, max_len=max_len, gcn_layers=gcn_layers)
        self.n_items, self.offset = cat.n_items, cat.item_offset
        self.register_buffer("adj", build_adjacency(cat), persistent=False)
        self.emb = nn.Embedding(cat.n_entities, dim, padding_idx=PAD_ID)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.gcn = nn.ModuleList([nn.Linear(dim, dim) for _ in range(gcn_layers)])
        self.pos = nn.Embedding(max_len, dim)
        enc = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, activation="gelu", batch_first=True,
                                         norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.out1 = nn.Linear(dim, dim)
        self.out2 = nn.Linear(dim, self.n_items)

    def entity_table(self) -> torch.Tensor:
        """h_K: KG embedding of every entity (GCN over the job/attribute graph, residual)."""
        h = self.emb.weight
        for lin in self.gcn:
            h = h + F.gelu(lin(torch.sparse.mm(self.adj, h)))
        return h

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: B x L entity ids, right padded with PAD; the last real token is [MASK]. Returns B x n_items logits."""
        B, L = seq.shape
        pad = seq == PAD_ID
        x = self.entity_table()[seq] + self.pos(torch.arange(L, device=seq.device))[None]
        h = self.encoder(self.drop(x), src_key_padding_mask=pad)
        mask_pos = (seq == MASK_ID).float().argmax(1)
        H = h[torch.arange(B), mask_pos]
        return self.out2(F.gelu(self.out1(H)))

    # -- helpers -----------------------------------------------------------
    def encode(self, entity_ids: list[int]) -> list[int]:
        ids = entity_ids[-(self.cfg["max_len"] - 1):]
        return ids + [MASK_ID]

    @torch.no_grad()
    def topk(self, entity_ids: list[int], k: int, exclude_items: set[int] | None = None) -> list[tuple[int, float]]:
        """Top-k (item_idx, prob) for one entity sequence, excluding items already in the dialogue."""
        self.eval()
        seq = torch.tensor([self.encode(entity_ids)])
        logits = self(seq)[0]
        excl = set(exclude_items or ()) | {e - self.offset for e in entity_ids if 0 <= e - self.offset < self.n_items}
        if excl:
            logits[list(excl)] = -1e9
        probs = torch.softmax(logits, -1)
        v, i = probs.topk(min(k, self.n_items))
        return [(int(a), float(b)) for a, b in zip(i, v)]

    def save(self, path: str | Path, n_entities: int) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "config": self.cfg, "n_entities": n_entities}, path)

    @classmethod
    def load(cls, path: str | Path, cat: Catalog) -> "CARERecommender":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["n_entities"] != cat.n_entities:
            raise ValueError("checkpoint was trained on a different catalog; retrain the recommender")
        m = cls(cat, **ck["config"])
        m.load_state_dict(ck["state_dict"], strict=False)
        return m.eval()


def pad_batch(seqs: list[list[int]]) -> torch.Tensor:
    L = max(len(s) for s in seqs)
    out = np.zeros((len(seqs), L), dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return torch.from_numpy(out)
