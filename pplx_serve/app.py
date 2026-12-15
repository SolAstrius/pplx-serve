"""Scroll v2 model endpoints for search-svc, on Apple silicon.

  POST /query   {"queries": [str, ...]}            -> {"embeddings": [[int x 1024], ...]}
                pplx-embed-v2-context-0.6b, the model's query path (encode_queries), int8 as the
                model emits it: round(tanh(x) * 127), the quantization of the stored document vectors.
  POST /rerank  {"query": str, "passages": [str]}  -> {"scores": [float, ...]}
                pplx-embed-v2-late-0.6b MaxSim: for each query token the best passage token, summed.
  Both take "task": "query" (default, the "[Q] " prefix) or "document" ("[D] "), for a searched
                text that is itself a passage.
  POST /highlight {"query": str, "passages": [str]} -> {"spans": [[[start, end, weight], ...], ...]}
                the late-interaction alignment: for each query token its best passage token; the
                passage tokens chosen, as character spans with the cosine that chose them (0-1).
  POST /documents {"windows": [[chunk, ...], ...], "model"?} -> {"embeddings": [[[int x 1024] per chunk], ...], "model": str}
                  "model": the base (default) or an adapter's full name, as /health lists them
                pplx-embed-v2-context-0.6b's document path: each window is one document, "[D] " + chunks
                joined by "<|chunk_sep|>", one int8 vector per chunk (round(tanh(x) * 127)), as the bulk
                run (pplx-embed) made the stored vectors. Windows are batched under PPLX_DOC_BATCH_TOKENS
                padded tokens, longest first; each batch is its own turn on the model thread, so a
                search waits for one batch at most, not for a whole book.
  GET  /health  -> {"ok": true, "models": {...}}
  POST /v1/embeddings, GET /v1/models: the OpenAI embeddings API over the context model (openai_api.py)

With PPLX_INDEXER_URL set it is also an index worker for indexing-svc (worker.py).
  GET/POST /worker  its power policy ({"enabled", "on_battery", "battery_floor"}) and state

Both models are MLX ports run on the GPU, on one dedicated thread: MLX ties its GPU stream to the
thread that created it, and one GPU gains nothing from concurrent graphs. Requests queue for that
thread by what waits on them (gpu.py): query vectors first, then rerank and highlight, then documents.
Long work takes several turns (a rerank encodes its passages 50 at a time), so a search that arrives
during another's rerank gets its vector within one turn. A request whose caller has gone is dropped
from the queue: search-svc gives up after 20 s, and work nobody reads only delayed the next search.

Configuration (environment):
  PPLX_CONTEXT_DIR  directory of the MLX pplx-embed-v2-context-0.6b weights
  PPLX_LATE_DIR     directory of the MLX pplx-embed-v2-late-0.6b weights, with its code/ package
  PPLX_MAX_PASSAGES largest rerank request accepted (default 512)
  PPLX_DOC_BATCH_TOKENS  padded tokens per /documents batch (default 16384)
  PPLX_CONTEXT_MODEL  the name stored with document vectors (default the pinned Hub revision)
  PPLX_DOC_CACHE    passages whose late-model token vectors are kept (default 4000, ~260 MB)
  OTEL_EXPORTER_OTLP_ENDPOINT  OTLP/HTTP collector (unset: no tracing). Spans continue the caller's
                    trace (traceparent), so a search is one trace across search-svc and this server.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import sys
import time

import numpy as np
from opentelemetry import trace
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import openai_api
from .gpu import BULK, QUERY, RANK, GpuQueue
from .stopwords import STOP

log = logging.getLogger("pplx-serve")
tracer = trace.get_tracer("pplx-serve")
DIM = 1024
MAX_PASSAGES = int(os.environ.get("PPLX_MAX_PASSAGES", "512"))
DOC_CACHE = int(os.environ.get("PPLX_DOC_CACHE", "4000"))
BATCH_TOKENS = int(os.environ.get("PPLX_BATCH_TOKENS", "8192"))   # padded tokens per late-model batch
DOC_BATCH_TOKENS = int(os.environ.get("PPLX_DOC_BATCH_TOKENS", "16384"))   # padded tokens per /documents batch
MAX_WINDOWS = int(os.environ.get("PPLX_MAX_WINDOWS", "256"))
CONTEXT_MODEL = os.environ.get("PPLX_CONTEXT_MODEL", "perplexity-ai/pplx-embed-v2-context-0.6b@91073e9a1fa6")


class Models:
    def __init__(self, context_dir: str, late_dir: str):
        from pplx_context_mlx import load_model
        t = time.time()
        self.context = load_model(context_dir, dtype="float16")
        # vendored copy of the late model's code (pplx_serve/pplx_mlx), which admits padded batches
        from .pplx_mlx.model import Encoder
        from .pplx_mlx.processor import Processor
        self.processor = Processor(late_dir)
        self.late = Encoder(late_dir, "float16", None)
        self.dirs = {"context": context_dir, "late": late_dir}
        from .adapters import load_all
        self.adapters = load_all(os.environ.get("PPLX_ADAPTERS_DIR") or os.path.join(os.path.dirname(context_dir), "adapters"),
                                 CONTEXT_MODEL, self.context.model)
        self.doc_cache: dict[str, np.ndarray] = {}
        log.info("models loaded in %.1fs", time.time() - t)

    def adapter_for(self, text: str, task: str = "query") -> str | None:
        """The adapter whose language this text is in, or None for the base model."""
        from . import egyptian
        name = next((n for n in self.adapters if "+lora:egy-translit@" in n), None)
        return name if name and (egyptian.mostly if task == "document" else egyptian.question)(text) else None

    def query_vectors(self, queries: list[str], task: str = "query") -> list[list[int]]:
        """One vector per text. task "document" encodes each as a one-chunk document, the way the
        index was made, for a text that is itself a passage rather than a question. A text in an
        adapter's language goes through the adapter, as the passages in that language did."""
        with tracer.start_as_current_span("pplx.encode_queries", attributes={
                "pplx.texts": len(queries), "pplx.task": task}) as span:
            encode = self.context.encode if task == "document" else self.context.encode_queries
            models = [self.adapter_for(q, task) for q in queries]
            out: list = [None] * len(queries)
            for m in dict.fromkeys(models):
                mine = [i for i, x in enumerate(models) if x == m]
                with self.adapters[m].on(self.context.model) if m else contextlib.nullcontext():
                    for i, row in zip(mine, encode([[queries[i]] for i in mine]), strict=True):
                        out[i] = np.asarray(row[0]).astype(int).tolist()
            span.set_attribute("pplx.adapted", sum(m is not None for m in models))
            return out

    def window_lengths(self, windows: list[list[str]]) -> list[int]:
        """Tokens of each window as the document path lays it out (prefix and separators included)."""
        tk = self.context.tokenizer
        prefix, marker = tk.config.document_prefix, tk.config.boundary_marker
        enc = tk._tokenizer.encode_batch([prefix + marker.join(w) for w in windows])
        return [len(e.ids) for e in enc]

    def document_vectors(self, windows: list[list[str]], model: str = CONTEXT_MODEL) -> list[np.ndarray]:
        """One int8-valued (chunks, 1024) array per window; the caller sizes the batch. `model` is the
        base or one of self.adapters, which is on for this call only."""
        with tracer.start_as_current_span("pplx.encode_documents", attributes={
                "pplx.windows": len(windows), "pplx.chunks": sum(map(len, windows)), "pplx.model": model}):
            if model == CONTEXT_MODEL:
                return self.context.encode(windows, batch_size=len(windows))
            with self.adapters[model].on(self.context.model):
                return self.context.encode(windows, batch_size=len(windows))

    def _tokens(self, text: str, task: str) -> np.ndarray:
        b = self.processor(text, task)
        return np.asarray(self.late(**b)["embeddings"])[b["output_mask"]].astype(np.float32)

    def _encode_docs(self, texts: list[str]) -> list[np.ndarray]:
        """Document token vectors for many texts, in right-padded batches of similar length.

        Same vectors as one call per text (tests/test_batch.py) at a fraction of the time.
        """
        feats = [self.processor(t, "document") for t in texts]
        order = sorted(range(len(texts)), key=lambda i: feats[i]["input_ids"].shape[1])
        out: list[np.ndarray | None] = [None] * len(texts)
        i = 0
        while i < len(order):
            batch = [order[i]]
            longest = feats[order[i]]["input_ids"].shape[1]
            while i + len(batch) < len(order):
                n = feats[order[i + len(batch)]]["input_ids"].shape[1]
                if max(longest, n) * (len(batch) + 1) > BATCH_TOKENS:
                    break
                batch.append(order[i + len(batch)])
                longest = max(longest, n)
            i += len(batch)
            ids = np.zeros((len(batch), longest), np.int64)
            mask = np.zeros((len(batch), longest), np.int64)
            pos = np.zeros((3, len(batch), longest), np.int64)
            for r, k in enumerate(batch):
                n = feats[k]["input_ids"].shape[1]
                ids[r, :n] = feats[k]["input_ids"][0]
                mask[r, :n] = 1
                pos[:, r, :n] = feats[k]["position_ids"][:, 0, :n]
            emb = np.asarray(self.late(input_ids=ids, attention_mask=mask, position_ids=pos)["embeddings"])
            for r, k in enumerate(batch):
                n = feats[k]["input_ids"].shape[1]
                out[k] = emb[r, :n][feats[k]["output_mask"][0]].astype(np.float32)
        return out  # type: ignore[return-value]

    def warm(self, texts: list[str]) -> int:
        """Put every text's token vectors in the cache, encoding the missing ones in batches."""
        missing = list(dict.fromkeys(t for t in texts if t not in self.doc_cache))
        if missing:
            for t, v in zip(missing, self._encode_docs(missing)):
                self.doc_cache[t] = v
            while len(self.doc_cache) > DOC_CACHE:
                self.doc_cache.pop(next(iter(self.doc_cache)))
        return len(missing)

    def _doc_tokens(self, text: str) -> tuple[np.ndarray, bool]:
        # A scene search reranks the same passages once per scene, so a passage's token vectors
        # are kept: about 65 KB each, DOC_CACHE of them at most, oldest dropped first.
        hit = self.doc_cache.pop(text, None)
        cached = hit is not None
        if hit is None:
            hit = self._tokens(text, "document")
        self.doc_cache[text] = hit
        while len(self.doc_cache) > DOC_CACHE:
            self.doc_cache.pop(next(iter(self.doc_cache)))
        return hit, cached

    def _doc_offsets(self, text: str) -> list[tuple[int, int]]:
        """Character spans in `text` of the document tokens the late model keeps, in order."""
        enc = self.processor.tokenizer.encode("[D] " + text, add_special_tokens=False)
        n = len("[D] ")
        return [(max(0, a - n), max(0, b - n)) for tid, (a, b) in zip(enc.ids, enc.offsets)
                if tid not in self.processor.skip]

    def highlight(self, query: str, passages: list[str], keep: float = 0.8) -> list[list[list[float]]]:
        """Each passage's tokens that query tokens matched best, as [start, end, cosine] spans.

        A passage token is kept when some query token's best match is it, with a cosine at
        least `keep` times the passage's strongest; adjacent kept tokens are merged.
        """
        with tracer.start_as_current_span("pplx.highlight", attributes={"pplx.passages": len(passages)}):
            q = self._tokens(query, "query")
            # Which query tokens may choose a highlight: not the "[Q] " prefix, not punctuation,
            # not function words ("why", "to", "почему"): those align with filler in the passage.
            tok = self.processor.tokenizer
            enc = tok.encode("[Q] " + query, add_special_tokens=False)
            prefix = len(tok.encode("[Q] ", add_special_tokens=False).ids)
            words = {}
            for i, (a, b) in enumerate(enc.offsets):
                if i < prefix:
                    continue
                # the whole word this token belongs to, so "почему" is caught even when split
                text = "[Q] " + query
                while a > 0 and text[a - 1].isalnum():
                    a -= 1
                while b < len(text) and text[b].isalnum():
                    b += 1
                words[i] = text[a:b].strip().lower()
            keep_rows = [i for i, w in words.items() if w and any(c.isalnum() for c in w) and w not in STOP]
            if len(keep_rows) == len(q) - 0 and not keep_rows:
                keep_rows = list(range(len(q)))
            q = q[keep_rows] if keep_rows and len(enc.ids) == len(q) else q[prefix:]
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            out = []
            for p in passages:
                d, _ = self._doc_tokens(p)
                offsets = self._doc_offsets(p)
                if len(offsets) != len(d) or not len(d):
                    out.append([])
                    continue
                dn = d / np.linalg.norm(d, axis=1, keepdims=True)
                sim = q @ dn.T                              # query tokens x passage tokens
                best = sim.argmax(1)
                weight: dict[int, float] = {}
                for qi, j in enumerate(best):
                    weight[int(j)] = max(weight.get(int(j), 0.0), float(sim[qi, j]))
                top = max(weight.values())
                chosen = sorted((j, w) for j, w in weight.items() if w >= keep * top)
                spans: list[list[float]] = []
                for j, w in chosen:
                    a, b = offsets[j]
                    while a > 0 and p[a - 1].isalnum():            # snap to whole words
                        a -= 1
                    while b < len(p) and p[b].isalnum():
                        b += 1
                    while a < b and p[a].isspace():
                        a += 1
                    if p[a:b].strip().lower() in STOP:               # a lone function word
                        continue
                    if spans and a <= spans[-1][1] + 1:
                        spans[-1][1] = max(spans[-1][1], b)
                        spans[-1][2] = max(spans[-1][2], w)
                    else:
                        spans.append([a, b, w])
                out.append([t for t in (_trim(p, a, b, w) for a, b, w in spans) if t])
            return out

    def maxsim(self, query: str, passages: list[str], task: str = "query") -> list[float]:
        with tracer.start_as_current_span("pplx.maxsim", attributes={
                "pplx.passages": len(passages), "pplx.task": task}) as span:
            q = self._tokens(query, task)
            span.set_attribute("pplx.batched", self.warm(passages))
            scores, hits, doc_tokens = [], 0, 0
            for p in passages:
                d, cached = self._doc_tokens(p)
                hits += cached
                doc_tokens += len(d)
                scores.append(float((q @ d.T).max(1).sum()))
            span.set_attributes({"pplx.cache_hits": hits, "pplx.cache_misses": len(passages) - hits,
                                 "pplx.query_tokens": len(q), "pplx.doc_tokens": doc_tokens,
                                 "pplx.cache_size": len(self.doc_cache)})
            return scores


_WORD = re.compile(r"\w+", re.UNICODE)


def _trim(text: str, a: int, b: int, w: float) -> list | None:
    """Trim function words off both ends of a span; None when nothing meaningful is left.

    Merged spans pick up the filler a content word sits next to ("of adult males"); a span of
    nothing but function words, or of words no longer than three letters, is dropped.
    """
    words = [(m.start() + a, m.end() + a, m.group().lower()) for m in _WORD.finditer(text[a:b])]
    while words and words[0][2] in STOP:
        words.pop(0)
    while words and words[-1][2] in STOP:
        words.pop()
    if not words or all(len(x[2]) <= 3 for x in words):
        return None
    return [int(words[0][0]), int(words[-1][1]), round(w, 3)]


MODELS: Models | None = None
GPU = GpuQueue()   # the one thread that touches MLX
RERANK_TURN = int(os.environ.get("PPLX_RERANK_TURN", "50"))   # passages encoded per turn of a rerank
TURN_CHARS = int(os.environ.get("PPLX_TURN_CHARS", "30000"))   # and their text: a turn cannot be interrupted


def turns(texts: list[str]) -> list[list[str]]:
    """The texts in turns of at most RERANK_TURN passages and TURN_CHARS characters, one at least."""
    out: list[list[str]] = []
    size = 0
    for t in texts:
        if not out or len(out[-1]) >= RERANK_TURN or size + len(t) > TURN_CHARS:
            out.append([])
            size = 0
        out[-1].append(t)
        size += len(t)
    return out


def _load() -> Models:
    global MODELS
    if MODELS is None:
        MODELS = Models(os.environ["PPLX_CONTEXT_DIR"], os.environ["PPLX_LATE_DIR"])
    return MODELS


def models() -> Models:
    # Loaded before the first request (main), so a handler never waits here: waiting on the GPU
    # thread from the event loop froze every other request until that thread was free.
    return MODELS or GPU.submit(_load, priority=QUERY).result()


class CallerGone(Exception):
    """The client closed the connection; what it asked for is not worth a turn."""


async def for_caller(request: Request, priority: int, fn, *args, ticket: int | None = None):
    """on_gpu, given up when the request's client disconnects before the work starts."""
    if await request.is_disconnected():
        raise CallerGone
    work = asyncio.create_task(on_gpu(fn, *args, priority=priority, ticket=ticket))
    while not (await asyncio.wait({work}, timeout=0.5))[0]:
        if await request.is_disconnected():
            work.cancel()
            raise CallerGone
    return work.result()


async def on_gpu(fn, *args, priority: int = BULK, ticket: int | None = None):
    """Run on the MLX thread, inside the caller's span; the span records the time spent queued."""
    ctx = trace.set_span_in_context(trace.get_current_span())
    queued = time.monotonic()

    def run():
        from opentelemetry import context as otel_context
        token = otel_context.attach(ctx)
        try:
            trace.get_current_span().set_attribute("pplx.gpu_queue_ms", round((time.monotonic() - queued) * 1000, 1))
            return fn(*args)
        finally:
            otel_context.detach(token)

    return await asyncio.wrap_future(GPU.submit(run, priority=priority, ticket=ticket))


def _bad(msg: str) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=400)


TASKS = ("query", "document")   # how the searched text itself is encoded


async def query(request: Request) -> JSONResponse:
    body = await request.json()
    queries = body.get("queries")
    if not isinstance(queries, list) or not queries or not all(isinstance(q, str) and q.strip() for q in queries):
        return _bad('"queries" must be a non-empty list of non-empty strings')
    task = body.get("task", "query")
    if task not in TASKS:
        return _bad('"task" must be "query" or "document"')
    t = time.time()
    vecs = await for_caller(request, QUERY, models().query_vectors, queries, task)
    log.info("query n=%d task=%s %.0fms", len(queries), task, (time.time() - t) * 1000)
    return JSONResponse({"embeddings": vecs})


async def rerank(request: Request) -> JSONResponse:
    body = await request.json()
    q, passages = body.get("query"), body.get("passages")
    if not isinstance(q, str) or not q.strip():
        return _bad('"query" must be a non-empty string')
    if not isinstance(passages, list) or not all(isinstance(p, str) for p in passages):
        return _bad('"passages" must be a list of strings')
    if len(passages) > MAX_PASSAGES:
        return _bad(f"at most {MAX_PASSAGES} passages per request")
    task = body.get("task", "query")
    if task not in TASKS:
        return _bad('"task" must be "query" or "document"')
    t = time.time()
    m, passages = models(), [p or " " for p in passages]
    place = GPU.ticket()
    for part in turns(list(dict.fromkeys(passages))):
        await for_caller(request, RANK, m.warm, part, ticket=place)
    scores = await for_caller(request, RANK, m.maxsim, q, passages, task, ticket=place)
    # The late model has no adapters: a passage in an adapter's language gets a score that means nothing.
    unread = await asyncio.to_thread(lambda: [i for i, p in enumerate(passages) if m.adapter_for(p, "document")])
    log.info("rerank n=%d %.0fms", len(passages), (time.time() - t) * 1000)
    return JSONResponse({"scores": scores, "unread": unread})


async def highlight(request: Request) -> JSONResponse:
    body = await request.json()
    q, passages = body.get("query"), body.get("passages")
    if not isinstance(q, str) or not q.strip():
        return _bad('"query" must be a non-empty string')
    if not isinstance(passages, list) or not all(isinstance(p, str) for p in passages):
        return _bad('"passages" must be a list of strings')
    if len(passages) > MAX_PASSAGES:
        return _bad(f"at most {MAX_PASSAGES} passages per request")
    spans = await for_caller(request, RANK, models().highlight, q, [p or " " for p in passages])
    return JSONResponse({"spans": spans})


def plan_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Window indices in batches, longest first, each under `max_tokens` padded tokens
    (pplx-embed core.plan_batches); a window longer than the budget goes alone."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, i = [], 0
    while i < len(order):
        take = max(1, max_tokens // max(lengths[order[i]], 1))
        out.append(order[i:i + take])
        i += take
    return out


async def documents(request: Request) -> JSONResponse:
    body = await request.json()
    windows = body.get("windows")
    model = body.get("model", CONTEXT_MODEL)
    if (not isinstance(windows, list) or not windows
            or not all(isinstance(w, list) and w and all(isinstance(c, str) and c.strip() for c in w) for w in windows)):
        return _bad('"windows" must be a non-empty list of non-empty lists of non-empty strings')
    if len(windows) > MAX_WINDOWS:
        return _bad(f"at most {MAX_WINDOWS} windows per request")
    t = time.time()
    m = models()
    if model != CONTEXT_MODEL and model not in m.adapters:
        return _bad(f'"model" must be one of {[CONTEXT_MODEL, *m.adapters]}')
    lengths = await on_gpu(m.window_lengths, windows)
    out: list[list[list[int]] | None] = [None] * len(windows)
    for batch in plan_batches(lengths, DOC_BATCH_TOKENS):
        vecs = await on_gpu(m.document_vectors, [windows[i] for i in batch], model)
        for i, v in zip(batch, vecs, strict=True):
            out[i] = np.asarray(v).astype(int).tolist()
    log.info("documents windows=%d chunks=%d tokens=%d %.0fms", len(windows), sum(map(len, windows)),
             sum(lengths), (time.time() - t) * 1000)
    return JSONResponse({"embeddings": out, "model": model, "tokens": sum(lengths)})


async def worker_status(request: Request) -> JSONResponse:
    """GET: the index worker's power policy and what it is doing. POST {"enabled"?, "on_battery"?,
    "battery_floor"?}: change the policy (kept in the policy file, read before every batch)."""
    from . import worker
    if request.method == "POST":
        body = await request.json()
        if not isinstance(body, dict):
            return _bad("expected a JSON object")
        worker.set_policy(body)
    ok, why = worker.may_work()
    return JSONResponse({"configured": bool(os.environ.get("PPLX_INDEXER_URL")), "policy": worker.policy(),
                         "power": worker.power(), "may_work": ok, "why": why, **worker.STATE})


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "models": models().dirs, "context_models": [CONTEXT_MODEL, *models().adapters]})


def _init_tracing(app: Starlette) -> None:
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return
    import socket

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.starlette import StarletteInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({
        "service.name": "pplx-serve", "host.name": socket.gethostname().split(".")[0],
    }))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")))
    trace.set_tracer_provider(provider)
    StarletteInstrumentor.instrument_app(app)
    log.info("tracing to %s", endpoint)


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    task = None
    if os.environ.get("PPLX_INDEXER_URL"):
        from . import worker
        task = asyncio.create_task(worker.run(on_gpu, _load, plan_batches, CONTEXT_MODEL, DOC_BATCH_TOKENS))
    yield
    if task:
        task.cancel()


def create_app() -> Starlette:
    async def gone(request: Request, exc: Exception) -> JSONResponse:
        log.info("%s: the caller left before its turn", request.url.path)
        return JSONResponse({"error": "client closed the request"}, status_code=499)

    app = Starlette(lifespan=lifespan, exception_handlers={CallerGone: gone}, routes=[
        Route("/query", query, methods=["POST"]),
        Route("/rerank", rerank, methods=["POST"]),
        Route("/highlight", highlight, methods=["POST"]),
        Route("/documents", documents, methods=["POST"]),
        Route("/worker", worker_status, methods=["GET", "POST"]),
        Route("/health", health, methods=["GET"]),
        Route("/v1/embeddings", openai_api.embeddings, methods=["POST"]),
        Route("/v1/models", openai_api.list_models, methods=["GET"]),
    ])
    openai_api.server = sys.modules[__name__]
    _init_tracing(app)
    return app


app = create_app()


def main() -> None:
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    models()   # load before accepting requests
    host = os.environ.get("PPLX_HOST", "127.0.0.1")
    port = int(os.environ.get("PPLX_PORT", "8711"))
    # Keep idle connections well past search-svc's pool expiry (4 s), so the client always
    # retires a connection before this side closes it; uvicorn's default is 5 s.
    uvicorn.run(app, host=host, port=port, log_level="warning", timeout_keep_alive=120)


if __name__ == "__main__":
    main()
