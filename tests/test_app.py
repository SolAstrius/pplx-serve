"""The native endpoints' contracts."""

import pytest

from pplx_serve.batching import plan_batches, turns
from pplx_serve.config import Settings

MAX_PASSAGES = Settings().max_passages


def test_query_one_vector_per_text_in_order(client):
    r = client.post("/query", json={"queries": ["ab", "abcd"]})
    assert r.status_code == 200
    e = r.json()["embeddings"]
    assert [len(v) for v in e] == [1024, 1024] and [v[0] for v in e] == [2, 4]


def test_rerank_one_score_per_passage(client):
    r = client.post("/rerank", json={"query": "q", "passages": ["a", "abc", "", "EGY x"]})
    assert r.status_code == 200
    assert r.json() == {"scores": [1.0, 3.0, 1.0, 5.0], "unread": [3]}  # empty passage scored as " "


@pytest.mark.parametrize(
    "path,body",
    [
        ("/query", {"queries": []}),
        ("/query", {"queries": ["ok", " "]}),
        ("/query", {}),
        ("/query", {"queries": ["q"], "task": "x"}),
        ("/rerank", {"query": "q", "passages": [], "task": "x"}),
        ("/rerank", {"query": "", "passages": []}),
        ("/rerank", {"query": "q", "passages": "x"}),
        ("/rerank", {"query": "q", "passages": ["p"] * (MAX_PASSAGES + 1)}),
        ("/documents", {"windows": []}),
        ("/documents", {"windows": [["a", ""]]}),
        ("/documents", {"windows": ["a"]}),
        ("/documents", {"windows": [["a"]], "model": "other"}),
    ],
)
def test_bad_requests_are_400(client, path, body):
    r = client.post(path, json=body)
    assert r.status_code == 400 and isinstance(r.json()["error"], str)


def test_not_json_is_400(client):
    assert client.post("/query", content=b"{").status_code == 400


def test_task_document_reaches_the_models(client):
    assert client.post("/query", json={"queries": ["ab"], "task": "document"}).json()["embeddings"][0][1] == 3
    assert client.post("/rerank", json={"query": "q", "passages": ["a"], "task": "document"}).json()["scores"] == [
        101.0
    ]


def test_documents_one_vector_per_chunk(client):
    r = client.post("/documents", json={"windows": [["abc", "d"], ["ab"]]}).json()
    assert [len(w) for w in r["embeddings"]] == [2, 1] and r["embeddings"][0][1][0] == 3 and r["tokens"] == 6


def test_health(client):
    assert client.get("/health").json() == {
        "ok": True,
        "models": {"context": "c", "late": "l"},
        "context_models": [Settings().context_model],
    }


def test_worker_unconfigured(client):
    assert client.get("/worker").json() == {"configured": False}


def test_highlight_one_span_list_per_passage(client):
    r = client.post("/highlight", json={"query": "q", "passages": ["ab", "cd"]})
    assert r.status_code == 200 and r.json()["spans"] == [[[0, 1, 0.9]], [[0, 1, 0.9]]]
    assert client.post("/highlight", json={"query": "", "passages": []}).status_code == 400


def test_a_turn_is_bounded_by_count_and_by_text():
    assert [len(t) for t in turns(["x" * 100] * 120, 50, 30000)] == [50, 50, 20]
    assert [len(t) for t in turns(["x" * 20_000] * 3, 50, 30000)] == [1, 1, 1]
    assert turns([], 50, 30000) == []


def test_batches_longest_first_under_the_budget():
    assert plan_batches([10, 40, 20, 100], 80) == [[3], [1, 2], [0]]
