# SPDX-License-Identifier: Apache-2.0
"""The one thread that touches MLX, and the order work reaches it in.

MLX binds its GPU stream to the thread that created it, so every model call goes through one thread,
and one GPU gains nothing from concurrent graphs. First come first served made a search wait for
whatever stood in front of it: another search's rerank, a batch of documents, or requests whose
callers had long given up. So work waits by priority, a long job takes several short turns, and work
whose caller has left is dropped before its turn.

Never wait on this thread from the event loop: that froze every other request until it was free.
"""

from __future__ import annotations

import asyncio
import itertools
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from starlette.requests import Request

QUERY, RANK, BULK = 0, 1, 2  # a search cannot start without its vector; documents can wait

type _Item = tuple[int, int, int, Future[Any], Callable[..., Any], tuple[Any, ...]]


class CallerGone(Exception):
    """The client closed the connection; what it asked for is not worth a turn."""


class GpuQueue:
    """Runs submitted calls one at a time, lowest priority number first, in order within one."""

    def __init__(self) -> None:
        self._queue: queue.PriorityQueue[_Item] = queue.PriorityQueue()
        self._order = itertools.count()
        threading.Thread(target=self._run, name="mlx", daemon=True).start()

    def ticket(self) -> int:
        """A place in line for a job of several turns: its later turns keep the place of the first, so
        two reranks run one after the other instead of both finishing at the end."""
        return next(self._order)

    def submit[T](self, fn: Callable[..., T], *args: Any, priority: int = BULK, ticket: int | None = None) -> Future[T]:
        """The call's future. Cancelled before its turn, it never runs."""
        future: Future[T] = Future()
        order = next(self._order)
        self._queue.put((priority, order if ticket is None else ticket, order, future, fn, args))
        return future

    def _run(self) -> None:
        while True:
            *_, future, fn, args = self._queue.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn(*args))
            except BaseException as e:  # noqa: BLE001 - handed to whoever waits
                future.set_exception(e)
            del future, fn, args

    async def run[T](self, fn: Callable[..., T], *args: Any, priority: int = BULK, ticket: int | None = None) -> T:
        """Run on the GPU thread inside the caller's span; the span records the time spent queued."""
        ctx = trace.set_span_in_context(trace.get_current_span())
        queued = time.monotonic()

        def call() -> T:
            token = otel_context.attach(ctx)
            try:
                trace.get_current_span().set_attribute(
                    "pplx.gpu_queue_ms", round((time.monotonic() - queued) * 1000, 1)
                )
                return fn(*args)
            finally:
                otel_context.detach(token)

        return await asyncio.wrap_future(self.submit(call, priority=priority, ticket=ticket))

    async def for_caller[T](
        self, request: Request | None, fn: Callable[..., T], *args: Any, priority: int, ticket: int | None = None
    ) -> T:
        """run(), given up when the request's client disconnects before the work starts."""
        if request is None:
            return await self.run(fn, *args, priority=priority, ticket=ticket)
        if await request.is_disconnected():
            raise CallerGone
        work = asyncio.ensure_future(self.run(fn, *args, priority=priority, ticket=ticket))
        while not (await asyncio.wait({work}, timeout=0.5))[0]:
            if await request.is_disconnected():
                work.cancel()
                raise CallerGone
        return work.result()
