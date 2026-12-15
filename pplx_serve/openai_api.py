# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible embeddings and a Cohere/Jina-style rerank, under /v1.

For clients with a "custom OpenAI base URL" field (Obsidian plugins, LangChain, LlamaIndex, the
openai SDKs): base URL http://<host>:8711/v1. With PPLX_API_KEY set, every /v1 request needs
"Authorization: Bearer <key>". Errors come in OpenAI's shape: {"error": {"message", "type", "param"}}.

POST /v1/embeddings
  The model is asymmetric: a question and the passage that answers it are encoded differently, and
  the OpenAI request has no field for that, so the model name chooses:
    pplx-embed-v2-context-0.6b         the document path ("[D] "), the default: notes, passages,
                                       note-to-note similarity
    pplx-embed-v2-context-0.6b-query   the query path ("[Q] "): questions typed into a search box
  "input_type" (Cohere/Voyage/NIM style: query, search_query, document, passage, search_document)
  overrides the name. The prefixes are the server's: send bare text.

  "input" is a string or a list of strings, {"text": str} and {"image": str}. An image is a data URI
  or bare base64; URLs are not fetched. The vision path cuts an image into "image_chunks" horizontal
  strips (default 8, as Scroll's page vectors), a vector each; "embedding" is their mean, and
  "return_strips": true adds the strips' vectors as "strips".

  Each text is one chunk encoded whole, up to PPLX_OPENAI_MAX_TOKENS (refused beyond, as OpenAI does,
  not cut). Vectors are unit-length floats, so dot product and cosine agree; "encoding_format" float or
  base64 (little-endian float32, the openai JS SDK's default); "dimensions" only 1024. Token-id inputs
  are refused: they are another tokenizer's ids.

POST /v1/rerank
  {"query", "documents": [str | {"text": str}], "top_n"?, "return_documents"?} ->
  {"results": [{"index", "relevance_score", "document"?: {"text"}}]}, best first. The score is the late
  model's MaxSim averaged over the query's tokens: the mean of each query token's best cosine in the
  passage, in [-1, 1] and comparable across queries of different lengths; an empty document scores -1.

GET /v1/models
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import io
import time
import uuid
from typing import Any, cast

import numpy as np
from PIL import Image
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .models import Matrix, Task, log
from .runtime import BadRequest, Runtime
from .validation import Body

BASE = "pplx-embed-v2-context-0.6b"
LATE = "pplx-embed-v2-late-0.6b"
MODELS: dict[str, Task] = {BASE: "document", f"{BASE}-query": "query"}
INPUT_TYPES: dict[str, Task] = {
    "query": "query",
    "search_query": "query",
    "document": "document",
    "passage": "document",
    "search_document": "document",
}
MAX_IMAGE_CHUNKS = 32


def error(message: str, status: int = 400, param: str | None = None) -> JSONResponse:
    kind = {401: "authentication_error", 404: "not_found_error"}.get(status, "invalid_request_error")
    return JSONResponse({"error": {"message": message, "type": kind, "param": param, "code": None}}, status_code=status)


def unit(x: Matrix) -> Matrix:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.where(n == 0, 1, n)).astype(np.float32)


def encode_vector(x: Matrix, fmt: str) -> str | list[float]:
    if fmt == "base64":
        return base64.b64encode(x.astype("<f4").tobytes()).decode()
    return [round(float(f), 7) for f in x]


def decode_image(value: str, where: str, max_bytes: int) -> Image.Image:
    """An RGB image from a data URI or bare base64."""
    if value.startswith(("http://", "https://")):
        raise BadRequest(f"{where}: image URLs are not fetched; send a data URI or base64", "input")
    data = value.split(",", 1)[1] if value.startswith("data:") else value
    if len(data) * 3 // 4 > max_bytes:
        raise BadRequest(f"{where}: image larger than {max_bytes // (1024 * 1024)} MB", "input")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(data)))
        image.load()
        return image.convert("RGB")
    except (binascii.Error, ValueError, OSError, Image.DecompressionBombError) as e:
        raise BadRequest(f"{where}: not a readable image ({e})", "input") from None


def parse_inputs(raw: object, limit: int) -> list[tuple[str, str]]:
    """[(kind, value)], kind "text" or "image", in input order."""
    if isinstance(raw, str | dict):
        items: list[object] = [raw]
    elif isinstance(raw, list):
        items = cast("list[object]", raw)
    else:
        items = []
    if not items:
        raise BadRequest("input must be a string or a non-empty list", "input")
    if len(items) > limit:
        raise BadRequest(f"at most {limit} inputs per request", "input")
    out: list[tuple[str, str]] = []
    for i, item in enumerate(items):
        if isinstance(item, list):
            raise BadRequest(f"input[{i}]: text expected; token ids from another tokenizer cannot be read", "input")
        fields = cast("dict[str, object]", item) if isinstance(item, dict) else {"text": item}
        text, image = fields.get("text"), fields.get("image")
        if isinstance(text, str) and image is None:
            if not text.strip():
                raise BadRequest(f"input[{i}] is empty", "input")
            out.append(("text", text))
        elif isinstance(image, str) and text is None:
            out.append(("image", image))
        else:
            raise BadRequest(f'input[{i}]: a string, {{"text": str}} or {{"image": str}}', "input")
    return out


class OpenAIApi:
    def __init__(self, runtime: Runtime) -> None:
        self.rt = runtime

    @property
    def routes(self) -> list[Route]:
        return [
            Route("/v1/embeddings", self.embeddings, methods=["POST"]),
            Route("/v1/rerank", self.rerank, methods=["POST"]),
            Route("/v1/models", self.list_models, methods=["GET"]),
        ]

    def _authorize(self, request: Request) -> None:
        key = self.rt.settings.api_key
        given = request.headers.get("authorization", "")
        if key and not (given.startswith("Bearer ") and hmac.compare_digest(given[7:].encode(), key.encode())):
            raise BadRequest("invalid API key", status=401)

    async def _body(self, request: Request) -> Body:
        self._authorize(request)
        return await Body.read(request)

    @staticmethod
    def _model_task(body: Body) -> tuple[str, Task]:
        model = body.get("model") or BASE
        if model not in MODELS:
            raise BadRequest(f"model must be one of {list(MODELS)}", "model", 404)
        input_type = body.get("input_type")
        if input_type is None:
            return model, MODELS[model]
        if input_type not in INPUT_TYPES:
            raise BadRequest(f"input_type must be one of {list(INPUT_TYPES)}", "input_type")
        return model, INPUT_TYPES[input_type]

    async def embeddings(self, request: Request) -> JSONResponse:
        body = await self._body(request)
        rt, s = self.rt, self.rt.settings
        model, task = self._model_task(body)
        fmt = body.get("encoding_format") or "float"
        if fmt not in ("float", "base64"):
            raise BadRequest('encoding_format must be "float" or "base64"', "encoding_format")
        if body.get("dimensions") not in (None, 1024):
            raise BadRequest("dimensions: this model has 1024 only", "dimensions")
        chunks = body.integer("image_chunks", 8, 1, MAX_IMAGE_CHUNKS) or 8
        items = parse_inputs(body.get("input"), s.openai_max_inputs)

        texts = [(i, x) for i, (kind, x) in enumerate(items) if kind == "text"]
        images = [(i, x) for i, (kind, x) in enumerate(items) if kind == "image"]
        decoded = await asyncio.to_thread(
            lambda: [decode_image(x, f"input[{i}]", s.max_image_bytes) for i, x in images]
        )
        lengths = await rt.lengths([[x] for _, x in texts])
        if (k := next((k for k, n in enumerate(lengths) if n > s.openai_max_tokens), None)) is not None:
            raise BadRequest(f"input[{texts[k][0]}] has {lengths[k]} tokens, at most {s.openai_max_tokens}", "input")

        t0 = time.time()
        vectors: list[Matrix] = [np.empty(0, np.float32)] * len(items)
        strips: dict[int, Matrix] = {}
        if texts:
            text_vecs = await rt.text_vectors([x for _, x in texts], task, request, lengths=lengths)
            for (i, _), vec in zip(texts, text_vecs, strict=True):
                vectors[i] = unit(np.asarray(vec, np.float32))
        for (i, _), bands in zip(images, await rt.image_vectors(decoded, chunks, request), strict=True):
            strips[i] = unit(bands)
            vectors[i] = unit(strips[i].mean(0))
        log.info(
            "v1/embeddings texts=%d images=%d task=%s tokens=%d %.0fms",
            len(texts),
            len(images),
            task,
            sum(lengths),
            (time.time() - t0) * 1000,
        )

        data: list[dict[str, Any]] = []
        for i, vec in enumerate(vectors):
            row: dict[str, Any] = {"object": "embedding", "index": i, "embedding": encode_vector(vec, fmt)}
            if body.get("return_strips") and i in strips:
                row["strips"] = [encode_vector(x, fmt) for x in strips[i]]
            data.append(row)
        return JSONResponse(
            {
                "object": "list",
                "data": data,
                "model": model,
                "usage": {"prompt_tokens": sum(lengths), "total_tokens": sum(lengths)},
            }
        )

    async def rerank(self, request: Request) -> JSONResponse:
        body = await self._body(request)
        if (body.get("model") or LATE) != LATE:
            raise BadRequest(f"model must be {LATE!r}", "model", 404)
        query = body.text("query")
        documents = body.texts("documents", limit=self.rt.settings.max_passages, allow_empty=True)
        if not documents:
            raise BadRequest('"documents" must not be empty', "documents")
        top_n = body.integer("top_n", None, 1)
        t0 = time.time()
        scores = await self.rt.rerank(query, documents, "query", request, mean=True)
        scores = [score if doc.strip() else -1.0 for score, doc in zip(scores, documents, strict=True)]
        log.info("v1/rerank n=%d %.0fms", len(documents), (time.time() - t0) * 1000)
        results: list[dict[str, Any]] = []
        for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:top_n]:
            row: dict[str, Any] = {"index": i, "relevance_score": round(scores[i], 6)}
            if body.get("return_documents"):
                row["document"] = {"text": documents[i]}
            results.append(row)
        return JSONResponse({"id": str(uuid.uuid4()), "model": LATE, "results": results})

    async def list_models(self, request: Request) -> JSONResponse:
        self._authorize(request)
        now = int(time.time())
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {"id": m, "object": "model", "created": now, "owned_by": "perplexity-ai"} for m in [*MODELS, LATE]
                ],
            }
        )
