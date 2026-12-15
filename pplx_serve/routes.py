# SPDX-License-Identifier: Apache-2.0
"""The native endpoints, as search-svc and the indexer call them.

  POST /query     {"queries": [str], "task"?}            -> {"embeddings": [[int x 1024]]}
                  the context model's query path, int8 as the model emits it: round(tanh(x) * 127),
                  the quantization of the stored document vectors
  POST /rerank    {"query", "passages": [str], "task"?}  -> {"scores": [float], "unread": [int]}
                  the late model's MaxSim: for each query token the best passage token, summed.
                  "unread": passages in an adapter's language, which the late model cannot read
  POST /highlight {"query", "passages": [str]}           -> {"spans": [[[start, end, cosine]]]}
                  the late-interaction alignment as character spans of each passage
  POST /documents {"windows": [[chunk]], "model"?}       -> {"embeddings": [[[int x 1024]]], "model", "tokens"}
                  the document path: each window is one document, "[D] " + chunks joined by
                  "<|chunk_sep|>", one vector per chunk, as the index was made. "model": the base or an
                  adapter's full name, as /health lists them
  GET/POST /worker  the index worker's power policy and state
  GET  /health

"task": "query" (default, the "[Q] " prefix) or "document", for a searched text that is itself a passage.
"""

from __future__ import annotations

import asyncio
import time
from typing import cast

import numpy as np
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .gpu import RANK
from .models import log
from .runtime import BadRequest, Runtime
from .validation import Body
from .worker import IndexWorker


class NativeApi:
    def __init__(self, runtime: Runtime, worker: IndexWorker | None) -> None:
        self.rt, self.worker = runtime, worker

    @property
    def routes(self) -> list[Route]:
        return [
            Route("/query", self.query, methods=["POST"]),
            Route("/rerank", self.rerank, methods=["POST"]),
            Route("/highlight", self.highlight, methods=["POST"]),
            Route("/documents", self.documents, methods=["POST"]),
            Route("/worker", self.worker_status, methods=["GET", "POST"]),
            Route("/health", self.health, methods=["GET"]),
        ]

    async def query(self, request: Request) -> JSONResponse:
        body = await Body.read(request)
        queries = body.texts("queries", limit=self.rt.settings.openai_max_inputs)
        task = body.task()
        t = time.time()
        vecs = await self.rt.text_vectors(queries, task, request)
        log.info("query n=%d task=%s %.0fms", len(queries), task, (time.time() - t) * 1000)
        return JSONResponse({"embeddings": vecs})

    async def rerank(self, request: Request) -> JSONResponse:
        body = await Body.read(request)
        q = body.text("query")
        passages = body.texts("passages", limit=self.rt.settings.max_passages, allow_empty=True)
        task = body.task()
        t = time.time()
        scores = await self.rt.rerank(q, passages, task, request)
        m = self.rt.m
        unread = await asyncio.to_thread(lambda: [i for i, p in enumerate(passages) if m.adapter_for(p, "document")])
        log.info("rerank n=%d %.0fms", len(passages), (time.time() - t) * 1000)
        return JSONResponse({"scores": scores, "unread": unread})

    async def highlight(self, request: Request) -> JSONResponse:
        body = await Body.read(request)
        q = body.text("query")
        passages = body.texts("passages", limit=self.rt.settings.max_passages, allow_empty=True)
        return JSONResponse({"spans": await self.rt.highlight(q, passages, request)})

    async def documents(self, request: Request) -> JSONResponse:
        body = await Body.read(request)
        windows = self._windows(body)
        model = body.get("model", self.rt.settings.context_model)
        if model not in self.rt.m.context_models:
            raise BadRequest(f'"model" must be one of {self.rt.m.context_models}', "model")
        t = time.time()
        vecs, lengths = await self.rt.window_vectors(windows, model, RANK, request)
        log.info(
            "documents windows=%d chunks=%d tokens=%d %.0fms",
            len(windows),
            sum(map(len, windows)),
            sum(lengths),
            (time.time() - t) * 1000,
        )
        return JSONResponse(
            {"embeddings": [np.asarray(x).astype(int).tolist() for x in vecs], "model": model, "tokens": sum(lengths)}
        )

    def _windows(self, body: Body) -> list[list[str]]:
        raw = body.get("windows")
        bad = BadRequest('"windows" must be a non-empty list of non-empty lists of non-empty strings', "windows")
        if not isinstance(raw, list) or not raw:
            raise bad
        windows: list[list[str]] = []
        for w in cast("list[object]", raw):
            chunks = cast("list[object]", w) if isinstance(w, list) else []
            if not chunks or not all(isinstance(c, str) and c.strip() for c in chunks):
                raise bad
            windows.append(cast("list[str]", chunks))
        if len(windows) > self.rt.settings.max_windows:
            raise BadRequest(f"at most {self.rt.settings.max_windows} windows per request", "windows")
        return windows

    async def worker_status(self, request: Request) -> JSONResponse:
        """GET: the index worker's power policy and what it is doing. POST {"enabled"?, "on_battery"?,
        "battery_floor"?}: change the policy (kept in the policy file, read before every batch)."""
        if self.worker is None:
            return JSONResponse({"configured": False})
        if request.method == "POST":
            self.worker.policy.update((await Body.read(request)).fields)
        return JSONResponse(await asyncio.to_thread(self.worker.status))

    async def health(self, request: Request) -> JSONResponse:
        m = self.rt.m
        return JSONResponse({"ok": True, "models": m.dirs, "context_models": m.context_models})
