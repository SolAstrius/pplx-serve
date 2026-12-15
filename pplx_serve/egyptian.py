"""Is a text Egyptian in transliteration? TLA's spelling, other editions' (jw.f), ASCII (nTr), scans and fonts that lost the letters.

Logistic regression over character 1-3-grams, as a table of weights: no libraries, about 10 microseconds a word. Trained and measured by
lab/embed-mlx/egyptian/detect/export.py; this file and egyptian_ngrams.json are the same in pplx-serve and the indexer.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _table() -> tuple[float, dict[str, float]]:
    d = json.loads((Path(__file__).parent / "egyptian_ngrams.json").read_text())
    return d["bias"], d["weights"]


def score(text: str) -> float:
    """Probability that the whole of `text` is Egyptian. Meant for up to a dozen words: see share()."""
    bias, weights = _table()
    grams: Counter[str] = Counter()
    for w in text.split():
        w = f" {w} "
        for n in (1, 2, 3):
            if n == 1:
                grams.update(w)
                continue
            for i in range(max(1, len(w) - n + 1)):
                grams[w[i:i + n]] += 1
    grams = Counter({g: c for g, c in grams.items() if g in weights})
    norm = math.sqrt(sum(c * c for c in grams.values())) or 1.0
    z = bias + sum(weights[g] * c for g, c in grams.items()) / norm
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, z))))


def share(text: str, threshold: float = 0.9, words: int = 8) -> float:
    """What part of the text is Egyptian: spans of `words` words, overlapping by half."""
    w = text.split()
    if not w:
        return 0.0
    spans = [w[i:i + words] for i in range(0, max(1, len(w) - words // 2), words // 2)]
    return sum(score(" ".join(s)) > threshold for s in spans) / len(spans)


def mostly(text: str, threshold: float = 0.9, words: int = 8) -> bool:
    """Two thirds Egyptian or more: what the adapter was trained on. A sentence with its translation beside it is not;
    there the base model does better (97% against 83% of English questions in the first ten)."""
    w = text.split()
    if not w:
        return False
    spans = [w[i:i + words] for i in range(0, max(1, len(w) - words // 2), words // 2)]
    spare = len(spans) // 3                     # so many may be something else: ordinary prose is settled by a third of it
    for s in spans:
        if score(" ".join(s)) <= threshold:
            spare -= 1
            if spare < 0:
                return False
    return True


# Letters only Egyptology uses, or a suffix pronoun after its dot or equals sign (jw.f, sḏm=k, pr =sn).
_SURE = re.compile(r"[\uA722\uA723\uA725\uA7BC\uA7BD\u1E96\u032F]|\w ?[.=\u2E17](?:[jikfs\u1E6F]|sn|\u1E6Fn|tn)(?!\w)")


def question(text: str) -> bool:
    """Is a search typed in Egyptian? Stricter than for a passage: a short word without vowels may be anything (ntfs, pt),
    so it takes three words, or a letter or an ending nobody else has."""
    return (len(text.split()) >= 3 or bool(_SURE.search(text))) and mostly(text)
