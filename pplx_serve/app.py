# SPDX-License-Identifier: Apache-2.0
"""pplx-serve: pplx-embed-v2 embeddings and late-interaction rerank on Apple silicon (MLX).

config      every setting, from the environment
weights     local directories or pinned Hugging Face snapshots
models      the two models and what is computed with them, on the GPU thread
gpu         that thread, and the priority order work reaches it in
runtime     the operations the endpoints share, cut into GPU turns
routes      the native endpoints (/query, /rerank, /highlight, /documents, /worker, /health)
openai_api  /v1/embeddings, /v1/rerank, /v1/models
worker      the optional index worker, pulling windows from an indexer
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
from collections.abc import AsyncGenerator

import uvicorn
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.starlette import StarletteInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse

from .config import Settings
from .gpu import CallerGone
from .openai_api import OpenAIApi, error
from .routes import NativeApi
from .runtime import BadRequest, Runtime
from .worker import IndexWorker

log = logging.getLogger("pplx-serve")


def _tracing(app: Starlette, endpoint: str) -> None:
    """Spans continue the caller's trace (traceparent), so a search is one trace across services."""
    provider = TracerProvider(
        resource=Resource.create({"service.name": "pplx-serve", "host.name": socket.gethostname().split(".")[0]})
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")))
    trace.set_tracer_provider(provider)
    StarletteInstrumentor.instrument_app(app)
    log.info("tracing to %s", endpoint)


async def _bad_request(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, BadRequest)
    if request.url.path.startswith("/v1/"):
        return error(exc.message, exc.status, exc.param)
    return JSONResponse({"error": exc.message}, status_code=exc.status)


async def _caller_gone(request: Request, exc: Exception) -> JSONResponse:
    log.info("%s: the caller left before its turn", request.url.path)
    return JSONResponse({"error": "client closed the request"}, status_code=499)


def create_app(runtime: Runtime) -> Starlette:
    s = runtime.settings
    worker = IndexWorker(runtime, s.worker) if s.worker else None

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncGenerator[None]:
        task = asyncio.create_task(worker.run()) if worker else None
        yield
        if task:
            task.cancel()

    app = Starlette(
        lifespan=lifespan,
        routes=[*NativeApi(runtime, worker).routes, *OpenAIApi(runtime).routes],
        exception_handlers={BadRequest: _bad_request, CallerGone: _caller_gone},
    )
    if s.otel_endpoint:
        _tracing(app, s.otel_endpoint)
    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings.from_env()
    runtime = Runtime(settings)
    runtime.load()  # before accepting requests
    # Keep idle connections past clients' pool expiry (search-svc: 4 s), so the client always retires
    # a connection before this side closes it; uvicorn's default is 5 s.
    uvicorn.run(
        create_app(runtime), host=settings.host, port=settings.port, log_level="warning", timeout_keep_alive=120
    )


if __name__ == "__main__":
    main()
