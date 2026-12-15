"""The one thread that touches MLX, and the order work reaches it in.

MLX binds its GPU stream to the thread that created it, so every model call goes through one
thread. First come first served made a search wait for whatever stood in front of it: another
search's rerank, a batch of documents, or requests whose callers had long given up.
"""

from __future__ import annotations

import itertools
import queue
import threading
from concurrent.futures import Future

QUERY, RANK, BULK = 0, 1, 2   # a search cannot start without its vector; documents can wait


class GpuQueue:
    """Runs submitted calls one at a time, lowest priority number first, in order within one."""

    def __init__(self) -> None:
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._order = itertools.count()
        threading.Thread(target=self._run, name="mlx", daemon=True).start()

    def ticket(self) -> int:
        """A place in line for a job of several turns: its later turns keep the place of the first,
        so two reranks run one after the other instead of both finishing at the end."""
        return next(self._order)

    def submit(self, fn, *args, priority: int = BULK, ticket: int | None = None) -> Future:
        """The call's future. Cancelled before its turn, it never runs."""
        future: Future = Future()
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
