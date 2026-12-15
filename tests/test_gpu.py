import threading

from pplx_serve.gpu import BULK, QUERY, RANK, GpuQueue


def test_searches_go_first_and_cancelled_work_never_runs():
    q, ran, hold, started = GpuQueue(), [], threading.Event(), threading.Event()

    def block():
        started.set()
        hold.wait(5)

    q.submit(block)
    started.wait(5)
    waiting = [
        q.submit(ran.append, name, priority=p)
        for name, p in [
            ("documents", BULK),
            ("rerank 1", RANK),
            ("abandoned", QUERY),
            ("rerank 2", RANK),
            ("query", QUERY),
        ]
    ]
    assert waiting[2].cancel()
    hold.set()
    waiting[0].result(5)
    assert ran == ["query", "rerank 1", "rerank 2", "documents"]


def test_an_error_reaches_the_caller_and_the_thread_lives_on():
    q = GpuQueue()
    assert isinstance(q.submit(lambda: 1 / 0).exception(5), ZeroDivisionError)
    assert q.submit(lambda: 7).result(5) == 7


def test_a_job_of_several_turns_keeps_its_place():
    q, ran, hold, started = GpuQueue(), [], threading.Event(), threading.Event()
    q.submit(lambda: (started.set(), hold.wait(5)))
    started.wait(5)
    first, second = q.ticket(), q.ticket()
    done = [
        q.submit(ran.append, n, priority=RANK, ticket=t)
        for n, t in [("a1", first), ("b1", second), ("a2", first), ("b2", second)]
    ]
    hold.set()
    done[3].result(5)
    assert ran == ["a1", "a2", "b1", "b2"]
