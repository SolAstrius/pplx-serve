"""Request contracts, with the models replaced by fakes (no weights needed)."""
import pytest
from starlette.testclient import TestClient

from pplx_serve import app as appmod


class FakeModels:
    adapters: dict = {}

    def adapter_for(self, text, task="query"):
        return "egy" if text.startswith("EGY") else None
    dirs = {"context": "c", "late": "l"}

    def query_vectors(self, queries, task="query"):
        return [[len(q) + 100 * (task == "document")] + [0] * 1023 for q in queries]

    def warm(self, texts):
        return len(texts)

    def maxsim(self, query, passages, task="query"):
        return [float(len(p)) + 100 * (task == "document") for p in passages]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(appmod, "MODELS", FakeModels())
    return TestClient(appmod.app)


def test_query_one_vector_per_text_in_order(client):
    r = client.post("/query", json={"queries": ["ab", "abcd"]})
    assert r.status_code == 200
    e = r.json()["embeddings"]
    assert [len(v) for v in e] == [1024, 1024] and [v[0] for v in e] == [2, 4]


def test_rerank_one_score_per_passage(client):
    r = client.post("/rerank", json={"query": "q", "passages": ["a", "abc", ""]})
    assert r.status_code == 200 and r.json()["scores"] == [1.0, 3.0, 1.0]   # empty passage scored as " "


@pytest.mark.parametrize("path,body", [
    ("/query", {"queries": []}), ("/query", {"queries": ["ok", " "]}), ("/query", {}),
    ("/query", {"queries": ["q"], "task": "x"}), ("/rerank", {"query": "q", "passages": [], "task": "x"}),
    ("/rerank", {"query": "", "passages": []}), ("/rerank", {"query": "q", "passages": "x"}),
    ("/rerank", {"query": "q", "passages": ["p"] * (appmod.MAX_PASSAGES + 1)}),
])
def test_bad_requests_are_400(client, path, body):
    assert client.post(path, json=body).status_code == 400


def test_task_document_reaches_the_models(client):
    r = client.post("/query", json={"queries": ["ab"], "task": "document"})
    assert r.json()["embeddings"][0][0] == 102
    r = client.post("/rerank", json={"query": "q", "passages": ["a"], "task": "document"})
    assert r.json()["scores"] == [101.0]


def test_health(client):
    assert client.get("/health").json() == {
        "ok": True, "models": {"context": "c", "late": "l"}, "context_models": [appmod.CONTEXT_MODEL]}


def test_highlight_one_span_list_per_passage(client, monkeypatch):
    FakeModels.highlight = lambda self, q, ps: [[[0, 1, 0.9]] for _ in ps]
    r = client.post("/highlight", json={"query": "q", "passages": ["ab", "cd"]})
    assert r.status_code == 200 and r.json()["spans"] == [[[0, 1, 0.9]], [[0, 1, 0.9]]]
    assert client.post("/highlight", json={"query": "", "passages": []}).status_code == 400


def test_a_turn_is_bounded_by_count_and_by_text():
    assert [len(t) for t in appmod.turns(["x" * 100] * 120)] == [50, 50, 20]
    assert [len(t) for t in appmod.turns(["x" * 20_000] * 3)] == [1, 1, 1]
    assert appmod.turns([]) == []
