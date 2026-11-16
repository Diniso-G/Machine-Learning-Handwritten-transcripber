from __future__ import annotations
from typing import Sequence

def edit_distance(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(predictions: list[str], references: list[str]) -> float:
    edits = sum(edit_distance(p, r) for p, r in zip(predictions, references))
    total = sum(len(r) for r in references)
    return edits / max(1, total)

def wer(predictions: list[str], references: list[str]) -> float:
    edits = sum(edit_distance(p.split(), r.split()) for p, r in zip(predictions, references))
    total = sum(len(r.split()) for r in references)
    return edits / max(1, total)