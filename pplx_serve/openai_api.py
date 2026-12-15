"""OpenAI-compatible embeddings: POST /v1/embeddings, GET /v1/models.

For clients that speak only the OpenAI embeddings API (Obsidian plugins, LangChain, LlamaIndex,
anything with a "custom OpenAI base URL" field): base URL http://<host>:8711/v1.

The model is asymmetric: a question and the passage that answers it are encoded differently.
The OpenAI request has no field for that, so the model name chooses:

  pplx-embed-v2-context-0.6b         the document path ("[D] "), the default: notes, passages,
                                     note-to-note similarity
  pplx-embed-v2-context-0.6b-query   the query path ("[Q] "): questions typed into a search box

"input_type" (Cohere/Voyage/NIM style: "query", "search_query", "document", "passage",
"search_document") overrides the name, for clients that can send it.

Each text is one chunk, encoded whole; the vector is the model's int8 output as unit-length floats,
so dot product and cosine agree. "encoding_format": "float" or "base64" (little-endian float32, what
the openai JS SDK asks for by default). "dimensions" is accepted only as 1024. Token-id inputs are
refused: they are another tokenizer's ids. A text over PPLX_OPENAI_MAX_TOKENS (default 8192) is
refused, as OpenAI does, rather than cut.

Texts are batched under PPLX_DOC_BATCH_TOKENS, one GPU turn per batch: query-path requests at query
priority, documents after searches' reranks and before the index worker's windows.

PPLX_API_KEY, when set, is required as "Authorization: Bearer <key>" on /v1/*.
"""
from __future__ import annotations

import base64
import hmac
import os
import time

import numpy as np
from starlette.requests import Request
from starlette.responses import JSONResponse

from .gpu import QUERY, RANK

BASE = "pplx-embed-v2-context-0.6b"
MODELS = {BASE: "document", BASE + "-query": "query"}
INPUT_TYPES = {"query": "query", "search_query": "query",
               "document": "document", "passage": "document", "search_document": "document"}
MAX_TOKENS = int(os.environ.get("PPLX_OPENAI_MAX_TOKENS", "8192"))
MAX_INPUTS = int(os.environ.get("PPLX_OPENAI_MAX_INPUTS", "2048"))
server = None   # the app module (its GPU queue, models, plan_batches), set by app.create_app:
                # importing it here would load a second copy when it runs as __main__


def _error(msg: str, status: int = 400, kind: str = "invalid_request_error", param: str | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "type": kind, "param": param, "code": None}}, status_code=status)


def _unauthorized(request: Request) -> JSONResponse | None:
    key = os.environ.get("PPLX_API_KEY")
    if not key:
        return None
    given = request.headers.get("authorization", "")
    if given.startswith("Bearer ") and hmac.compare_digest(given[7:].encode(), key.encode()):
        return None
    return _error("invalid API key", 401, "authentication_error")


def unit_floats(vec: list[int]) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n else v


async def list_models(request: Request) -> JSONResponse:
    if (denied := _unauthorized(request)):
        return denied
    now = int(time.time())
    return JSONResponse({"object": "list", "data": [
        {"id": m, "object": "model", "created": now, "owned_by": "perplexity-ai"} for m in MODELS]})


async def embeddings(request: Request) -> JSONResponse:
    if (denied := _unauthorized(request)):
        return denied
    try:
        body = await request.json()
    except ValueError:
        return _error("the body is not JSON")
    if not isinstance(body, dict):
        return _error("expected a JSON object")

    model = body.get("model") or BASE
    if model not in MODELS:
        return _error(f"model must be one of {list(MODELS)}", 404, param="model")
    task = MODELS[model]
    if "input_type" in body and body["input_type"] is not None:
        if body["input_type"] not in INPUT_TYPES:
            return _error(f"input_type must be one of {list(INPUT_TYPES)}", param="input_type")
        task = INPUT_TYPES[body["input_type"]]

    texts = body.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not texts:
        return _error("input must be a string or a non-empty list of strings", param="input")
    if not all(isinstance(t, str) for t in texts):
        return _error("input must be text: token ids from another tokenizer cannot be read", param="input")
    if not all(t.strip() for t in texts):
        return _error("input must not contain empty strings", param="input")
    if len(texts) > MAX_INPUTS:
        return _error(f"at most {MAX_INPUTS} inputs per request", param="input")

    fmt = body.get("encoding_format") or "float"
    if fmt not in ("float", "base64"):
        return _error('encoding_format must be "float" or "base64"', param="encoding_format")
    dims = body.get("dimensions")
    if dims is not None and dims != server.DIM:
        return _error(f"dimensions: this model has {server.DIM} only", param="dimensions")

    m = server.models()
    lengths = await server.on_gpu(m.window_lengths, [[t] for t in texts])
    if (long := next((i for i, n in enumerate(lengths) if n > MAX_TOKENS), None)) is not None:
        return _error(f"input[{long}] has {lengths[long]} tokens, at most {MAX_TOKENS}", param="input")

    priority = QUERY if task == "query" else RANK
    out: list[np.ndarray | None] = [None] * len(texts)
    t0 = time.time()
    for batch in server.plan_batches(lengths, server.DOC_BATCH_TOKENS):
        vecs = await server.for_caller(request, priority, m.query_vectors, [texts[i] for i in batch], task)
        for i, v in zip(batch, vecs, strict=True):
            out[i] = unit_floats(v)
    server.log.info("v1/embeddings n=%d task=%s tokens=%d %.0fms", len(texts), task, sum(lengths),
                    (time.time() - t0) * 1000)

    def encode(v: np.ndarray):
        if fmt == "base64":
            return base64.b64encode(v.astype("<f4").tobytes()).decode()
        return [round(float(x), 7) for x in v]

    return JSONResponse({
        "object": "list",
        "data": [{"object": "embedding", "index": i, "embedding": encode(v)} for i, v in enumerate(out)],
        "model": model,
        "usage": {"prompt_tokens": sum(lengths), "total_tokens": sum(lengths)},
    })
