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
import sys
import threading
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


class Listener:
    """Listens on each configured address that is up, so a machine on whichever of several VPNs is
    connected stays reachable. An address that comes up later makes the process exit (status 75), and
    launchd's KeepAlive starts it again on the new set; one that goes away keeps its socket, which serves
    again if the address comes back. With none up, it exits at once and launchd retries."""

    RESTART = 75
    POLL_S = 10.0

    def __init__(self, hosts: tuple[str, ...], port: int) -> None:
        self.hosts, self.port = hosts, port

    @staticmethod
    def _family(host: str) -> socket.AddressFamily:
        return socket.AF_INET6 if ":" in host else socket.AF_INET

    def up(self) -> list[str]:
        """The configured addresses this machine has now: a bind to port 0 succeeds only on those."""
        found = []
        for h in self.hosts:
            with socket.socket(self._family(h), socket.SOCK_STREAM) as s:
                try:
                    s.bind((h, 0))
                except OSError:
                    continue
            found.append(h)
        return found

    def sockets(self, hosts: list[str]) -> list[socket.socket]:
        socks = []
        for h in hosts:
            s = socket.socket(self._family(h), socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((h, self.port))
            s.listen(2048)
            socks.append(s)
        return socks

    def watch(self, bound: list[str], server: uvicorn.Server, restart: threading.Event) -> None:
        while not server.should_exit:
            restart.wait(self.POLL_S)
            if new := [h for h in self.up() if h not in bound]:
                log.info("address %s came up; restarting to listen there too", ", ".join(new))
                restart.set()
                server.should_exit = True
                return


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings.from_env()
    listener = Listener(settings.hosts, settings.port)
    if not (hosts := listener.up()):
        log.error("none of %s is up; exiting", ", ".join(settings.hosts))
        sys.exit(1)
    runtime = Runtime(settings)
    runtime.load()  # before accepting requests
    hosts = listener.up() or hosts  # loading takes a while; take what is up now
    # Keep idle connections past clients' pool expiry (search-svc: 4 s), so the client always retires
    # a connection before this side closes it; uvicorn's default is 5 s.
    server = uvicorn.Server(
        uvicorn.Config(create_app(runtime), port=settings.port, log_level="warning", timeout_keep_alive=120)
    )
    socks = listener.sockets(hosts)
    log.info("listening on %s, port %d", ", ".join(hosts), settings.port)
    restart = threading.Event()
    threading.Thread(target=listener.watch, args=(hosts, server, restart), daemon=True).start()
    server.run(sockets=socks)
    if restart.is_set():
        sys.exit(Listener.RESTART)


if __name__ == "__main__":
    main()
