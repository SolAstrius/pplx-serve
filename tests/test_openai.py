"""The OpenAI embeddings contract, with fake models (no weights needed)."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

from pplx_serve import openai_api
from pplx_serve.config import Settings


def test_list_and_string_input_unit_vectors_in_order(client):
    r = client.post("/v1/embeddings", json={"input": ["abcd", "abc"], "model": "pplx-embed-v2-context-0.6b"})
    assert r.status_code == 200
    j = r.json()
    assert [d["index"] for d in j["data"]] == [0, 1] and j["usage"]["prompt_tokens"] == 7
    v0 = np.array(j["data"][0]["embedding"])
    assert len(v0) == 1024 and abs(np.linalg.norm(v0) - 1) < 1e-6
    assert v0[0] == pytest.approx(4 / 5) and v0[1] == pytest.approx(3 / 5)  # document path
    one = client.post("/v1/embeddings", json={"input": "abcd"}).json()
    assert one["data"][0]["embedding"] == j["data"][0]["embedding"] and one["model"] == openai_api.BASE


def test_query_path_by_model_name_or_input_type(client):
    by_name = client.post("/v1/embeddings", json={"input": "abc", "model": "pplx-embed-v2-context-0.6b-query"})
    by_type = client.post("/v1/embeddings", json={"input": "abc", "input_type": "search_query"})
    assert by_name.json()["data"][0]["embedding"][1] == pytest.approx(4 / 5)
    assert by_type.json()["data"][0]["embedding"] == by_name.json()["data"][0]["embedding"]


def test_base64_is_little_endian_float32(client):
    f = client.post("/v1/embeddings", json={"input": "abcd"}).json()["data"][0]["embedding"]
    b = client.post("/v1/embeddings", json={"input": "abcd", "encoding_format": "base64"}).json()["data"][0][
        "embedding"
    ]
    assert np.allclose(np.frombuffer(base64.b64decode(b), "<f4"), f)


@pytest.mark.parametrize(
    "body,status",
    [
        ({"input": []}, 400),
        ({"input": [[1, 2, 3]]}, 400),
        ({"input": ["ok", " "]}, 400),
        ({"input": "x", "model": "text-embedding-3-small"}, 404),
        ({"input": "x", "dimensions": 256}, 400),
        ({"input": "x", "encoding_format": "int8"}, 400),
        ({"input": "x", "input_type": "code"}, 400),
        ({"input": "x" * (Settings().openai_max_tokens + 1)}, 400),
    ],
)
def test_bad_requests_get_openai_errors(client, body, status):
    r = client.post("/v1/embeddings", json=body)
    assert r.status_code == status and "message" in r.json()["error"]


def test_models_and_api_key(client, make_client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == [*openai_api.MODELS, openai_api.LATE]
    client = make_client(api_key="k")
    assert client.get("/v1/models").status_code == 401
    assert client.post("/v1/embeddings", json={"input": "x"}).status_code == 401
    ok = client.post("/v1/embeddings", json={"input": "x"}, headers={"Authorization": "Bearer k"})
    assert ok.status_code == 200
    assert client.post("/query", json={"queries": ["x"]}).status_code == 200  # only /v1 is guarded


def _png(w=40, h=80):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 10, 10)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_images_mean_of_strips_and_strips_on_request(client):
    png = _png()
    r = client.post(
        "/v1/embeddings",
        json={
            "input": ["abcd", {"image": "data:image/png;base64," + png}, {"image": png}, {"text": "abc"}],
            "image_chunks": 4,
            "return_strips": True,
        },
    )
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert [x["index"] for x in d] == [0, 1, 2, 3]
    img = np.array(d[1]["embedding"])
    assert np.allclose(img[:4], 0.5) and abs(np.linalg.norm(img) - 1) < 1e-6
    assert len(d[1]["strips"]) == 4 and np.allclose(d[1]["strips"][2][2], 1.0)
    assert "strips" not in d[0] and d[2]["embedding"] == d[1]["embedding"]
    assert np.array(d[3]["embedding"])[0] == pytest.approx(2**-0.5)  # "abc": [3, 3]


@pytest.mark.parametrize(
    "item",
    [
        {"image": "https://example.com/a.png"},
        {"image": "bm90IGFuIGltYWdl"},
        {"image": "x", "text": "y"},
        {"video": "x"},
    ],
)
def test_bad_images_are_400(client, item):
    r = client.post("/v1/embeddings", json={"input": [item]})
    assert r.status_code == 400 and r.json()["error"]["param"] == "input"


def test_image_chunks_bounds(client):
    assert client.post("/v1/embeddings", json={"input": {"image": _png()}, "image_chunks": 0}).status_code == 400


def test_rerank_best_first_with_top_n_and_documents(client):
    r = client.post(
        "/v1/rerank",
        json={"query": "q", "documents": ["a", {"text": "abcd"}, "ab"], "top_n": 2, "return_documents": True},
    )
    assert r.status_code == 200, r.text
    res = r.json()["results"]
    assert [x["index"] for x in res] == [1, 2] and res[0]["relevance_score"] == pytest.approx(0.4)
    assert res[0]["document"] == {"text": "abcd"}
    plain = client.post("/v1/rerank", json={"query": "q", "documents": ["a", "ab"]}).json()["results"]
    assert [x["index"] for x in plain] == [1, 0] and "document" not in plain[0]


@pytest.mark.parametrize(
    "body,status",
    [
        ({"query": "", "documents": ["a"]}, 400),
        ({"query": "q", "documents": []}, 400),
        ({"query": "q", "documents": [1]}, 400),
        ({"query": "q", "documents": ["a"], "top_n": 0}, 400),
        ({"query": "q", "documents": ["a"], "model": "rerank-english-v3.0"}, 404),
    ],
)
def test_bad_rerank_requests(client, body, status):
    assert client.post("/v1/rerank", json=body).status_code == status


def test_rerank_empty_document_last(client):
    res = client.post("/v1/rerank", json={"query": "q", "documents": ["", "a"]}).json()["results"]
    assert [x["index"] for x in res] == [1, 0] and res[1]["relevance_score"] == -1.0
