# SPDX-License-Identifier: Apache-2.0
"""The two models and everything computed with them. Every method runs on the GPU thread (gpu.py).

  context  pplx-embed-v2-context-0.6b (pplx-context-mlx): one vector per chunk, queries, images
  late     pplx-embed-v2-late-0.6b (vendored pplx_mlx): one vector per token, for MaxSim

Vectors from the context model are int8-valued, round(tanh(x) * 127), as the index stores them.
"""

from __future__ import annotations

import contextlib
import logging
import re
import time
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np
import numpy.typing as npt
from opentelemetry import trace
from pplx_context_mlx import load_model
from tokenizers import Tokenizer

from . import egyptian
from .adapters import Adapter, Module, load_all
from .batching import plan_batches
from .pplx_mlx.model import Encoder
from .pplx_mlx.processor import Processor
from .stopwords import STOP

if TYPE_CHECKING:
    from PIL.Image import Image

log = logging.getLogger("pplx-serve")
tracer = trace.get_tracer("pplx-serve")

Task = Literal["query", "document"]
Matrix = npt.NDArray[np.float32]
Span = list[float]  # [start, end, cosine]

_WORD = re.compile(r"\w+", re.UNICODE)


class _ContextConfig(Protocol):
    document_prefix: str
    boundary_marker: str


class _ContextEngine(Protocol):
    """The part of pplx_context_mlx.ContextualEngine used here (the package ships no type marker)."""

    model: Module
    config: _ContextConfig

    def encode(self, documents: list[list[str]], batch_size: int = ...) -> list[Matrix]: ...
    def encode_queries(self, queries: list[list[str]], batch_size: int = ...) -> list[Matrix]: ...
    def encode_images(self, images: list[Image], *, chunks: int = ..., max_pixels: int = ...) -> list[Matrix]: ...


Ids = npt.NDArray[np.int64]


class _LateProcessor(Protocol):
    """The vendored pplx_mlx Processor: model inputs for one text, and the tokens MaxSim skips."""

    tokenizer: Tokenizer
    skip: set[int]

    def __call__(self, value: str, task: str = ...) -> dict[str, Ids]: ...


class _LateEncoder(Protocol):
    def __call__(self, **inputs: Ids) -> dict[str, Any]: ...


class Models:
    def __init__(
        self,
        *,
        context_dir: Path,
        late_dir: Path,
        adapters_dir: Path,
        context_model: str,
        doc_cache: int,
        late_batch_tokens: int,
        context_batch_tokens: int = 4096,
    ) -> None:
        t = time.time()
        self.context_model = context_model
        self.context = cast("_ContextEngine", load_model(str(context_dir), dtype="float16"))
        # the document layout's tokenizer, set up as pplx_context_mlx sets up its own, for counting tokens
        self.tokenizer = Tokenizer.from_file(str(context_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.tokenizer.encode_special_tokens = True
        self.processor = cast("_LateProcessor", Processor(late_dir))
        self.late = cast("_LateEncoder", Encoder(late_dir, "float16", None))
        self.dirs = {"context": str(context_dir), "late": str(late_dir)}
        self.adapters: dict[str, Adapter] = load_all(adapters_dir, context_model, self.context.model)
        self.doc_cache: dict[str, Matrix] = {}
        self.doc_cache_size = doc_cache
        self.late_batch_tokens = late_batch_tokens
        self.context_batch_tokens = context_batch_tokens
        log.info("models loaded in %.1fs", time.time() - t)

    @property
    def context_models(self) -> list[str]:
        """The base and every adapter's full name: what a document vector may be made with."""
        return [self.context_model, *self.adapters]

    # context model

    def adapter_for(self, text: str, task: Task = "query") -> str | None:
        """The adapter whose language this text is in, or None for the base model."""
        name = next((n for n in self.adapters if "+lora:egy-translit@" in n), None)
        if name is None:
            return None
        return name if (egyptian.mostly if task == "document" else egyptian.question)(text) else None

    @contextlib.contextmanager
    def _weights(self, model: str | None) -> Generator[None]:
        if model is None or model == self.context_model:
            yield
        else:
            with self.adapters[model].on(self.context.model):
                yield

    def text_lengths(self, texts: list[list[str]]) -> list[int]:
        """Tokens of each window of chunks as the document path lays it out (prefix and separators included)."""
        prefix, marker = self.context.config.document_prefix, self.context.config.boundary_marker
        return [len(e.ids) for e in self.tokenizer.encode_batch([prefix + marker.join(w) for w in texts])]

    def text_vectors(self, texts: list[str], task: Task = "query") -> list[list[int]]:
        """One vector per text. task "document" encodes each as a one-chunk document, the way the index
        was made, for a text that is itself a passage. A text in an adapter's language goes through the
        adapter, as the passages in that language did."""
        with tracer.start_as_current_span(
            "pplx.encode_texts", attributes={"pplx.texts": len(texts), "pplx.task": task}
        ) as span:
            encode = self.context.encode if task == "document" else self.context.encode_queries
            models = [self.adapter_for(t, task) for t in texts]
            out: list[list[int]] = [[] for _ in texts]
            for model in dict.fromkeys(models):
                mine = [i for i, x in enumerate(models) if x == model]
                # the encoder is fastest at a few thousand padded tokens per batch, whatever the texts'
                # length (32 short texts, 2-4 long ones), so batches are planned by tokens, not by count
                lengths = self.text_lengths([[texts[i]] for i in mine])
                with self._weights(model):
                    for group in plan_batches(lengths, self.context_batch_tokens):
                        idx = [mine[k] for k in group]
                        rows = encode([[texts[i]] for i in idx], batch_size=len(idx))
                        for i, row in zip(idx, rows, strict=True):
                            out[i] = np.asarray(row[0]).astype(int).tolist()
            span.set_attribute("pplx.adapted", sum(m is not None for m in models))
            return out

    def window_vectors(self, windows: list[list[str]], model: str) -> list[Matrix]:
        """One (chunks, 1024) array per window of chunks; `model` is the base or an adapter's name,
        on for this call only. The caller sizes the batch."""
        with (
            tracer.start_as_current_span(
                "pplx.encode_windows",
                attributes={"pplx.windows": len(windows), "pplx.chunks": sum(map(len, windows)), "pplx.model": model},
            ),
            self._weights(model),
        ):
            return self.context.encode(windows, batch_size=len(windows))

    def image_vectors(self, images: list[Image], chunks: int, max_pixels: int) -> list[Matrix]:
        """One (strips, 1024) array per image: the vision path cuts an image into `chunks` horizontal
        strips, each a vector in the same space as text."""
        with tracer.start_as_current_span(
            "pplx.encode_images", attributes={"pplx.images": len(images), "pplx.strips": chunks}
        ):
            return self.context.encode_images(images, chunks=chunks, max_pixels=max_pixels)

    # late model

    def _tokens(self, text: str, task: Task) -> Matrix:
        b = self.processor(text, task)
        return np.asarray(self.late(**b)["embeddings"])[b["output_mask"]].astype(np.float32)

    def _encode_docs(self, texts: list[str]) -> list[Matrix]:
        """Document token vectors for many texts, in right-padded batches of similar length; the same
        vectors as one call per text (tests/test_batch.py) at a fraction of the time."""
        feats = [self.processor(t, "document") for t in texts]
        width = [int(f["input_ids"].shape[1]) for f in feats]
        out: list[Matrix] = [np.empty((0, 0), np.float32)] * len(texts)
        order = sorted(range(len(texts)), key=width.__getitem__)
        i = 0
        while i < len(order):
            batch = [order[i]]
            longest = width[order[i]]
            while i + len(batch) < len(order):
                n = width[order[i + len(batch)]]
                if max(longest, n) * (len(batch) + 1) > self.late_batch_tokens:
                    break
                batch.append(order[i + len(batch)])
                longest = max(longest, n)
            i += len(batch)
            ids = np.zeros((len(batch), longest), np.int64)
            mask = np.zeros((len(batch), longest), np.int64)
            pos = np.zeros((3, len(batch), longest), np.int64)
            for r, k in enumerate(batch):
                n = width[k]
                ids[r, :n] = feats[k]["input_ids"][0]
                mask[r, :n] = 1
                pos[:, r, :n] = feats[k]["position_ids"][:, 0, :n]
            emb = np.asarray(self.late(input_ids=ids, attention_mask=mask, position_ids=pos)["embeddings"])
            for r, k in enumerate(batch):
                out[k] = emb[r, : width[k]][feats[k]["output_mask"][0]].astype(np.float32)
        return out

    def _keep(self, text: str, vectors: Matrix) -> None:
        self.doc_cache[text] = vectors
        while len(self.doc_cache) > self.doc_cache_size:
            self.doc_cache.pop(next(iter(self.doc_cache)))

    def warm(self, texts: list[str]) -> int:
        """Put every text's token vectors in the cache, encoding the missing ones in batches; how many
        were missing. A scene search reranks the same passages once per scene."""
        missing = list(dict.fromkeys(t for t in texts if t not in self.doc_cache))
        for t, v in zip(missing, self._encode_docs(missing) if missing else [], strict=True):
            self._keep(t, v)
        return len(missing)

    def _doc_tokens(self, text: str) -> tuple[Matrix, bool]:
        hit = self.doc_cache.pop(text, None)
        vectors = self._tokens(text, "document") if hit is None else hit
        self._keep(text, vectors)
        return vectors, hit is not None

    def maxsim(self, query: str, passages: list[str], task: Task = "query", *, mean: bool = False) -> list[float]:
        """For each passage, every query token's best cosine in it, summed; with `mean` averaged, a score
        in [-1, 1] whatever the query's length (the token vectors are unit length)."""
        with tracer.start_as_current_span(
            "pplx.maxsim", attributes={"pplx.passages": len(passages), "pplx.task": task}
        ) as span:
            q = self._tokens(query, task)
            span.set_attribute("pplx.batched", self.warm(passages))
            scores: list[float] = []
            hits = doc_tokens = 0
            for p in passages:
                d, cached = self._doc_tokens(p)
                hits += cached
                doc_tokens += len(d)
                best = (q @ d.T).max(1)
                scores.append(float(best.mean() if mean else best.sum()))
            span.set_attributes(
                {
                    "pplx.cache_hits": hits,
                    "pplx.cache_misses": len(passages) - hits,
                    "pplx.query_tokens": len(q),
                    "pplx.doc_tokens": doc_tokens,
                    "pplx.cache_size": len(self.doc_cache),
                }
            )
            return scores

    def _doc_offsets(self, text: str) -> list[tuple[int, int]]:
        """Character spans in `text` of the document tokens the late model keeps, in order."""
        enc = self.processor.tokenizer.encode("[D] " + text, add_special_tokens=False)
        n = len("[D] ")
        return [
            (max(0, a - n), max(0, b - n))
            for tid, (a, b) in zip(enc.ids, enc.offsets, strict=True)
            if tid not in self.processor.skip
        ]

    def _content_rows(self, query: str) -> tuple[list[int], int, int]:
        """Query token rows that may choose a highlight: not the "[Q] " prefix, punctuation or function
        words ("why", "to", "почему"), which align with filler. Also the token count and prefix length."""
        text = "[Q] " + query
        tok = self.processor.tokenizer
        enc = tok.encode(text, add_special_tokens=False)
        prefix = len(tok.encode("[Q] ", add_special_tokens=False).ids)
        rows: list[int] = []
        for i, (a, b) in enumerate(enc.offsets[prefix:], start=prefix):
            start, end = _whole_word(text, a, b)  # so a split "почему" is caught
            word = text[start:end].strip().lower()
            if word and any(c.isalnum() for c in word) and word not in STOP:
                rows.append(i)
        return rows, len(enc.ids), prefix

    def highlight(self, query: str, passages: list[str], keep: float = 0.8) -> list[list[Span]]:
        """Each passage's tokens that query tokens matched best, as [start, end, cosine] spans. A passage
        token is kept when some query token's best match is it, with a cosine at least `keep` times the
        passage's strongest; adjacent kept tokens are merged."""
        with tracer.start_as_current_span("pplx.highlight", attributes={"pplx.passages": len(passages)}):
            q = self._tokens(query, "query")
            rows, count, prefix = self._content_rows(query)
            q = q[rows] if rows and count == len(q) else q[prefix:]
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            return [self._passage_spans(q, p, keep) for p in passages]

    def _passage_spans(self, q: Matrix, p: str, keep: float) -> list[Span]:
        d, _ = self._doc_tokens(p)
        offsets = self._doc_offsets(p)
        if len(offsets) != len(d) or not len(d):
            return []
        sim = q @ (d / np.linalg.norm(d, axis=1, keepdims=True)).T  # query tokens x passage tokens
        weight: dict[int, float] = {}
        for qi, j in enumerate(sim.argmax(1)):
            weight[int(j)] = max(weight.get(int(j), 0.0), float(sim[qi, j]))
        top = max(weight.values())
        spans: list[Span] = []
        for j, w in sorted((j, w) for j, w in weight.items() if w >= keep * top):
            a, b = _whole_word(p, *offsets[j])
            while a < b and p[a].isspace():
                a += 1
            if p[a:b].strip().lower() in STOP:  # a lone function word
                continue
            if spans and a <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], b)
                spans[-1][2] = max(spans[-1][2], w)
            else:
                spans.append([a, b, w])
        return [t for t in (_trim(p, int(a), int(b), w) for a, b, w in spans) if t]


def _whole_word(text: str, a: int, b: int) -> tuple[int, int]:
    """The span [a, b) widened to the whole words it touches."""
    while a > 0 and text[a - 1].isalnum():
        a -= 1
    while b < len(text) and text[b].isalnum():
        b += 1
    return a, b


def _trim(text: str, a: int, b: int, w: float) -> Span | None:
    """Trim function words off both ends of a span; None when nothing meaningful is left. Merged spans
    pick up the filler a content word sits next to ("of adult males"); a span of nothing but function
    words, or of words no longer than three letters, is dropped."""
    words = [(m.start() + a, m.end() + a, m.group().lower()) for m in _WORD.finditer(text[a:b])]
    while words and words[0][2] in STOP:
        words.pop(0)
    while words and words[-1][2] in STOP:
        words.pop()
    if not words or all(len(x[2]) <= 3 for x in words):
        return None
    return [words[0][0], words[-1][1], round(w, 3)]
