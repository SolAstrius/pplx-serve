# SPDX-License-Identifier: Apache-2.0
"""Every setting, read from the environment once.

Weights are a local directory or a Hugging Face repository at a pinned revision (weights.py).
"""

from __future__ import annotations

import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

CONTEXT_REPO = "perplexity-ai/pplx-embed-v2-context-0.6b"
CONTEXT_REVISION = "91073e9a1fa6f797033647ee7acc6ff27aad77fb"
LATE_REPO = "Nurymanau/pplx-embed-v2-late-0.6b-MLX"
LATE_REVISION = "5cb121dd72cbb394205a11414dc1305597a6c054"
LATE_SUBFOLDER = "weights/base-fp16"


@dataclass(frozen=True, slots=True)
class WorkerSettings:
    """The index worker (worker.py); present when PPLX_INDEXER_URL is set."""

    url: str
    token_file: Path
    name: str
    policy_file: Path
    max_windows: int = 32
    max_tokens: int = 49152
    max_job_chunks: int | None = None  # None: any size (leases are windows, never a whole book)
    idle_s: int = 60
    on_battery: bool = False
    battery_floor: int = 15
    # OCR recognizers this machine offers (ocr.py); empty = no OCR. Needs the `ocr` extra.
    ocr_recognizers: tuple[str, ...] = ()
    ocr_kraken_model: Path | None = None  # the CLLG polytonic Greek weights (.safetensors)
    ocr_max_pages: int = 2


@dataclass(frozen=True, slots=True)
class Settings:
    hosts: tuple[str, ...] = ("127.0.0.1",)  # listen on each of these that is up; see app.Listener
    port: int = 8711
    context_dir: str | None = None  # None: CONTEXT_REPO at CONTEXT_REVISION
    late_dir: str | None = None  # None: LATE_REPO at LATE_REVISION, LATE_SUBFOLDER
    adapters_dir: str | None = None  # None: "adapters" beside the context weights
    context_model: str = f"{CONTEXT_REPO}@{CONTEXT_REVISION[:12]}"  # the name stored with document vectors
    max_passages: int = 512  # largest rerank request
    doc_cache: int = 4000  # passages whose late token vectors are kept, ~65 KB each
    late_batch_tokens: int = 8192  # padded tokens per late-model batch
    doc_batch_tokens: int = 16384  # padded tokens per context-model turn
    context_batch_tokens: int = 4096  # padded tokens per GPU batch of texts within a turn (M1 Max peak)
    max_windows: int = 256  # largest /documents request
    rerank_turn: int = 50  # passages encoded per GPU turn of a rerank
    turn_chars: int = 30000  # and their text: a turn cannot be interrupted
    openai_max_tokens: int = 8192
    openai_max_inputs: int = 2048
    max_image_bytes: int = 20 * 1024 * 1024
    image_max_pixels: int = 1_800_000
    api_key: str | None = None  # required on /v1/* when set
    otel_endpoint: str | None = None
    worker: WorkerSettings | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Settings:
        def num(name: str, default: int) -> int:
            return int(env.get(name, default))

        def path(name: str, default: str) -> Path:
            return Path(env.get(name, default)).expanduser()

        worker = None
        if url := env.get("PPLX_INDEXER_URL"):
            worker = WorkerSettings(
                url=url.rstrip("/"),
                token_file=path("PPLX_INDEXER_TOKEN_FILE", "~/.config/pplx-serve/indexer-token"),
                name=env.get("PPLX_WORKER_NAME") or socket.gethostname().split(".")[0],
                policy_file=path("PPLX_WORKER_POLICY_FILE", "~/.config/pplx-serve/worker.json"),
                max_windows=num("PPLX_WORKER_MAX_WINDOWS", 32),
                max_tokens=num("PPLX_WORKER_MAX_TOKENS", 49152),
                max_job_chunks=num("PPLX_WORKER_MAX_JOB_CHUNKS", 0) or None,
                idle_s=num("PPLX_WORKER_IDLE_S", 60),
                on_battery=env.get("PPLX_WORKER_ON_BATTERY") == "1",
                battery_floor=num("PPLX_WORKER_BATTERY_FLOOR", 15),
                ocr_recognizers=tuple(r.strip() for r in env.get("PPLX_OCR_RECOGNIZERS", "").split(",") if r.strip()),
                ocr_kraken_model=path("PPLX_OCR_KRAKEN_MODEL", "") if env.get("PPLX_OCR_KRAKEN_MODEL") else None,
                ocr_max_pages=num("PPLX_OCR_MAX_PAGES", 2),
            )
        d = cls()
        return cls(
            hosts=tuple(h.strip() for h in env.get("PPLX_HOST", ",".join(d.hosts)).split(",") if h.strip()),
            port=num("PPLX_PORT", d.port),
            context_dir=env.get("PPLX_CONTEXT_DIR") or None,
            late_dir=env.get("PPLX_LATE_DIR") or None,
            adapters_dir=env.get("PPLX_ADAPTERS_DIR") or None,
            context_model=env.get("PPLX_CONTEXT_MODEL", d.context_model),
            max_passages=num("PPLX_MAX_PASSAGES", d.max_passages),
            doc_cache=num("PPLX_DOC_CACHE", d.doc_cache),
            late_batch_tokens=num("PPLX_BATCH_TOKENS", d.late_batch_tokens),
            doc_batch_tokens=num("PPLX_DOC_BATCH_TOKENS", d.doc_batch_tokens),
            context_batch_tokens=num("PPLX_CONTEXT_BATCH_TOKENS", d.context_batch_tokens),
            max_windows=num("PPLX_MAX_WINDOWS", d.max_windows),
            rerank_turn=num("PPLX_RERANK_TURN", d.rerank_turn),
            turn_chars=num("PPLX_TURN_CHARS", d.turn_chars),
            openai_max_tokens=num("PPLX_OPENAI_MAX_TOKENS", d.openai_max_tokens),
            openai_max_inputs=num("PPLX_OPENAI_MAX_INPUTS", d.openai_max_inputs),
            max_image_bytes=int(float(env.get("PPLX_OPENAI_MAX_IMAGE_MB", "20")) * 1024 * 1024),
            image_max_pixels=num("PPLX_IMAGE_MAX_PIXELS", d.image_max_pixels),
            api_key=env.get("PPLX_API_KEY") or None,
            otel_endpoint=env.get("OTEL_EXPORTER_OTLP_ENDPOINT") or None,
            worker=worker,
        )
