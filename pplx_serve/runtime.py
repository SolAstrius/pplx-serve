# SPDX-License-Identifier: Apache-2.0
"""The server's state and the operations its endpoints share, each cut into GPU turns.

Every endpoint, native or OpenAI-style, and the index worker go through here: the batching rules and
priorities live in one place.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from starlette.requests import Request

from . import weights
from .batching import plan_batches, turns
from .gpu import QUERY, RANK, GpuQueue
from .models import Matrix, Models, Span, Task

if TYPE_CHECKING:
    from PIL.Image import Image

    from .config import Settings


class BadRequest(Exception):
    def __init__(self, message: str, param: str | None = None, status: int = 400) -> None:
        super().__init__(message)
        self.message, self.param, self.status = message, param, status


@dataclass
class Runtime:
    settings: Settings
    gpu: GpuQueue = field(default_factory=GpuQueue)
    models: Models | None = None

    def _load(self) -> Models:
        s = self.settings
        context = weights.context_dir(s)
        return Models(
            context_dir=context,
            late_dir=weights.late_dir(s),
            adapters_dir=weights.adapters_dir(s, context),
            context_model=s.context_model,
            doc_cache=s.doc_cache,
            late_batch_tokens=s.late_batch_tokens,
            context_batch_tokens=s.context_batch_tokens,
        )

    def load(self) -> Models:
        """Load the models on the GPU thread (MLX ties them to it); call before serving."""
        if self.models is None:
            self.models = self.gpu.submit(self._load, priority=QUERY).result()
        return self.models

    @property
    def m(self) -> Models:
        if self.models is None:
            raise RuntimeError("models not loaded")
        return self.models

    async def lengths(self, windows: list[list[str]]) -> list[int]:
        """Tokens of each window of chunks; the tokenizer only, so off the GPU thread."""
        return await asyncio.to_thread(self.m.text_lengths, windows)

    def batches(self, lengths: list[int]) -> list[list[int]]:
        """Indices in GPU turns under doc_batch_tokens padded tokens."""
        return plan_batches(lengths, self.settings.doc_batch_tokens)

    async def text_vectors(
        self,
        texts: list[str],
        task: Task,
        request: Request | None = None,
        *,
        priority: int | None = None,
        lengths: list[int] | None = None,
    ) -> list[list[int]]:
        """One int8-valued vector per text, a turn per batch. Query-path work goes at query priority,
        documents after searches' reranks. `lengths`: the texts' tokens, when the caller has them."""
        if lengths is None:
            lengths = await self.lengths([[t] for t in texts])
        prio = priority if priority is not None else QUERY if task == "query" else RANK
        out: list[list[int]] = [[] for _ in texts]
        for batch in self.batches(lengths):
            vecs = await self.gpu.for_caller(
                request, self.m.text_vectors, [texts[i] for i in batch], task, priority=prio
            )
            for i, v in zip(batch, vecs, strict=True):
                out[i] = v
        return out

    async def window_batch(
        self, windows: list[list[str]], model: str, priority: int, request: Request | None = None
    ) -> list[Matrix]:
        """One GPU turn: a (chunks, 1024) array per window."""
        return await self.gpu.for_caller(request, self.m.window_vectors, windows, model, priority=priority)

    async def window_vectors(
        self, windows: list[list[str]], model: str, priority: int, request: Request | None = None
    ) -> tuple[list[Matrix], list[int]]:
        """One (chunks, 1024) array per window, a turn per batch, and each window's tokens."""
        lengths = await self.lengths(windows)
        out: list[Matrix] = [np.empty((0, 0), np.float32)] * len(windows)
        for batch in self.batches(lengths):
            vecs = await self.window_batch([windows[i] for i in batch], model, priority, request)
            for i, v in zip(batch, vecs, strict=True):
                out[i] = v
        return out, lengths

    async def image_vectors(self, images: list[Image], chunks: int, request: Request | None = None) -> list[Matrix]:
        """One (strips, 1024) array per image, one image per turn (~0.4 s for a page)."""
        out: list[Matrix] = []
        for image in images:
            [strips] = await self.gpu.for_caller(
                request, self.m.image_vectors, [image], chunks, self.settings.image_max_pixels, priority=RANK
            )
            out.append(strips)
        return out

    async def rerank(
        self, query: str, passages: list[str], task: Task, request: Request | None = None, *, mean: bool = False
    ) -> list[float]:
        """MaxSim of the query against each passage. New passages are encoded in bounded turns that keep
        one place in line, so a search arriving meanwhile gets its vector within one turn."""
        s, m, gpu = self.settings, self.m, self.gpu
        passages = [p or " " for p in passages]
        place = gpu.ticket()
        for part in turns(list(dict.fromkeys(passages)), s.rerank_turn, s.turn_chars):
            await gpu.for_caller(request, m.warm, part, priority=RANK, ticket=place)
        return await gpu.for_caller(
            request, lambda: m.maxsim(query, passages, task, mean=mean), priority=RANK, ticket=place
        )

    async def highlight(self, query: str, passages: list[str], request: Request | None = None) -> list[list[Span]]:
        return await self.gpu.for_caller(request, self.m.highlight, query, [p or " " for p in passages], priority=RANK)
