"""Scroll v2 model endpoints for search-svc, on Apple silicon.

  POST /query   {"queries": [str, ...]}            -> {"embeddings": [[int x 1024], ...]}
                pplx-embed-v2-context-0.6b, the model's query path (encode_queries), int8 as the
                model emits it: round(tanh(x) * 127), the quantization of the stored document vectors.
  POST /rerank  {"query": str, "passages": [str]}  -> {"scores": [float, ...]}
                pplx-embed-v2-late-0.6b MaxSim: for each query token the best passage token, summed.
  GET  /health  -> {"ok": true, "models": {...}}

Both models are MLX ports run on the GPU, on one dedicated thread: MLX ties its GPU stream to the
thread that created it, and one GPU gains nothing from concurrent graphs. Requests queue for that
thread; the HTTP side stays responsive while they wait.

Configuration (environment):
  PPLX_CONTEXT_DIR  directory of the MLX pplx-embed-v2-context-0.6b weights
  PPLX_LATE_DIR     directory of the MLX pplx-embed-v2-late-0.6b weights, with its code/ package
  PPLX_MAX_PASSAGES largest rerank request accepted (default 512)
  PPLX_DOC_CACHE    passages whose late-model token vectors are kept (default 4000, ~260 MB)
  OTEL_EXPORTER_OTLP_ENDPOINT  OTLP/HTTP collector (unset: no tracing). Spans continue the caller's
                    trace (traceparent), so a search is one trace across search-svc and this server.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from opentelemetry import trace
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

log = logging.getLogger("pplx-serve")
tracer = trace.get_tracer("pplx-serve")
DIM = 1024
MAX_PASSAGES = int(os.environ.get("PPLX_MAX_PASSAGES", "512"))
DOC_CACHE = int(os.environ.get("PPLX_DOC_CACHE", "4000"))


class Models:
    def __init__(self, context_dir: str, late_dir: str):
        from pplx_context_mlx import load_model
        t = time.time()
        self.context = load_model(context_dir, dtype="float16")
        sys.path.insert(0, os.path.join(late_dir, "code"))
        from pplx_mlx.model import Encoder
        from pplx_mlx.processor import Processor
        self.processor = Processor(late_dir)
        self.late = Encoder(late_dir, "float16", None)
        self.dirs = {"context": context_dir, "late": late_dir}
        self.doc_cache: dict[str, np.ndarray] = {}
        log.info("models loaded in %.1fs", time.time() - t)

    def query_vectors(self, queries: list[str]) -> list[list[int]]:
        with tracer.start_as_current_span("pplx.encode_queries", attributes={"pplx.texts": len(queries)}):
            out = self.context.encode_queries([[q] for q in queries])
            return [np.asarray(row[0]).astype(int).tolist() for row in out]

    def _tokens(self, text: str, task: str) -> np.ndarray:
        b = self.processor(text, task)
        return np.asarray(self.late(**b)["embeddings"])[b["output_mask"]].astype(np.float32)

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

    def maxsim(self, query: str, passages: list[str]) -> list[float]:
        with tracer.start_as_current_span("pplx.maxsim", attributes={"pplx.passages": len(passages)}) as span:
            q = self._tokens(query, "query")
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


MODELS: Models | None = None
GPU = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")   # the one thread that touches MLX


def _load() -> Models:
    global MODELS
    if MODELS is None:
        MODELS = Models(os.environ["PPLX_CONTEXT_DIR"], os.environ["PPLX_LATE_DIR"])
    return MODELS


def models() -> Models:
    return GPU.submit(_load).result()


async def on_gpu(fn, *args):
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

    return await asyncio.get_running_loop().run_in_executor(GPU, run)


def _bad(msg: str) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=400)


async def query(request: Request) -> JSONResponse:
    body = await request.json()
    queries = body.get("queries")
    if not isinstance(queries, list) or not queries or not all(isinstance(q, str) and q.strip() for q in queries):
        return _bad('"queries" must be a non-empty list of non-empty strings')
    t = time.time()
    vecs = await on_gpu(models().query_vectors, queries)
    log.info("query n=%d %.0fms", len(queries), (time.time() - t) * 1000)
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
    t = time.time()
    scores = await on_gpu(models().maxsim, q, [p or " " for p in passages])
    log.info("rerank n=%d %.0fms", len(passages), (time.time() - t) * 1000)
    return JSONResponse({"scores": scores})


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "models": models().dirs})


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


def create_app() -> Starlette:
    app = Starlette(routes=[
        Route("/query", query, methods=["POST"]),
        Route("/rerank", rerank, methods=["POST"]),
        Route("/health", health, methods=["GET"]),
    ])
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
