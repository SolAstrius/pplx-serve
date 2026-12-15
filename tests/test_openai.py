"""The OpenAI embeddings contract, with fake models (no weights needed)."""
import base64

import numpy as np
import pytest
from starlette.testclient import TestClient

from pplx_serve import app as appmod
from pplx_serve import openai_api


class FakeModels:
    adapters: dict = {}
    dirs = {"context": "c", "late": "l"}

    def window_lengths(self, windows):
        return [len(w[0]) for w in windows]

    def query_vectors(self, queries, task="query"):
        return [[len(q), 3 if task == "document" else 4] + [0] * 1022 for q in queries]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(appmod, "MODELS", FakeModels())
    monkeypatch.delenv("PPLX_API_KEY", raising=False)
    return TestClient(appmod.app)


def test_list_and_string_input_unit_vectors_in_order(client):
    r = client.post("/v1/embeddings", json={"input": ["abcd", "abc"], "model": "pplx-embed-v2-context-0.6b"})
    assert r.status_code == 200
    j = r.json()
    assert [d["index"] for d in j["data"]] == [0, 1] and j["usage"]["prompt_tokens"] == 7
    v0 = np.array(j["data"][0]["embedding"])
    assert len(v0) == 1024 and abs(np.linalg.norm(v0) - 1) < 1e-6
    assert v0[0] == pytest.approx(4 / 5) and v0[1] == pytest.approx(3 / 5)   # document path
    one = client.post("/v1/embeddings", json={"input": "abcd"}).json()
    assert one["data"][0]["embedding"] == j["data"][0]["embedding"] and one["model"] == openai_api.BASE


def test_query_path_by_model_name_or_input_type(client):
    by_name = client.post("/v1/embeddings", json={"input": "abc", "model": "pplx-embed-v2-context-0.6b-query"})
    by_type = client.post("/v1/embeddings", json={"input": "abc", "input_type": "search_query"})
    assert by_name.json()["data"][0]["embedding"][1] == pytest.approx(4 / 5)
    assert by_type.json()["data"][0]["embedding"] == by_name.json()["data"][0]["embedding"]


def test_base64_is_little_endian_float32(client):
    f = client.post("/v1/embeddings", json={"input": "abcd"}).json()["data"][0]["embedding"]
    b = client.post("/v1/embeddings", json={"input": "abcd", "encoding_format": "base64"}).json()["data"][0]["embedding"]
    assert np.allclose(np.frombuffer(base64.b64decode(b), "<f4"), f)


@pytest.mark.parametrize("body,status", [
    ({"input": []}, 400), ({"input": [[1, 2, 3]]}, 400), ({"input": ["ok", " "]}, 400),
    ({"input": "x", "model": "text-embedding-3-small"}, 404), ({"input": "x", "dimensions": 256}, 400),
    ({"input": "x", "encoding_format": "int8"}, 400), ({"input": "x", "input_type": "code"}, 400),
    ({"input": "x" * (openai_api.MAX_TOKENS + 1)}, 400),
])
def test_bad_requests_get_openai_errors(client, body, status):
    r = client.post("/v1/embeddings", json=body)
    assert r.status_code == status and "message" in r.json()["error"]


def test_models_and_api_key(client, monkeypatch):
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == list(openai_api.MODELS)
    monkeypatch.setenv("PPLX_API_KEY", "k")
    assert client.post("/v1/embeddings", json={"input": "x"}).status_code == 401
    ok = client.post("/v1/embeddings", json={"input": "x"}, headers={"Authorization": "Bearer k"})
    assert ok.status_code == 200
    assert client.post("/query", json={"queries": ["x"]}).status_code == 200   # only /v1 is guarded
