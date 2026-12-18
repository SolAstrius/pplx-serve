# SPDX-License-Identifier: Apache-2.0
"""Index worker: leases windows of chunks from an indexer's /work API, embeds them here, sends the
vectors back.

Runs inside the server when PPLX_INDEXER_URL is set, on the same model and GPU thread as search: each
batch of windows is one turn at the lowest priority, so a search waits behind one batch (about a
second), never behind a book. With no windows to embed it leases short texts (book names) and embeds
them with the query path, since names are compared name to name.

Protocol (bearer token from PPLX_INDEXER_TOKEN_FILE):
  POST /work/book                    {worker, model, models, max_windows, max_tokens, max_job_chunks, info}
                                     -> 204, or {lease_id, model, windows: [{job_id, window_index, chunks}]}
  POST /work/leases/<id>/vectors     {worker, windows: [{job_id, window_index, vectors: base64 int8}]}
                                     -> {accepted, refused}; partial results extend the lease
  POST /work/leases/<id>/release     hands back what was not sent
  POST /work/texts/book, /work/texts/<id>/vectors, /work/texts/<id>/release: the same for texts

The power policy (PowerPolicy) is read before every lease and every batch, so a change takes effect
within a second or two and needs no restart: edit the file or POST /worker.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import socket
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import numpy as np

from .config import WorkerSettings
from .gpu import BULK
from .runtime import Runtime

log = logging.getLogger("pplx-serve.worker")

TEXTS_PER_TURN = 128


@dataclass(frozen=True, slots=True)
class Power:
    ac: bool
    percent: int | None

    @classmethod
    def read(cls) -> Power:
        """From pmset; a Mac without a battery reads as on AC."""
        try:
            out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5, check=False).stdout
        except (OSError, subprocess.SubprocessError):
            return cls(ac=True, percent=None)
        m = re.search(r"(\d+)%", out)
        return cls(ac="Battery Power" not in out, percent=int(m.group(1)) if m else None)


class PowerPolicy:
    """{"enabled", "on_battery", "battery_floor"}, kept in a JSON file. On AC the worker works whenever it
    is enabled; on battery only with "on_battery", and never at or below "battery_floor" percent: it then
    stops between two batches, sends what it has and hands the rest of the lease back."""

    def __init__(self, settings: WorkerSettings) -> None:
        self.file = settings.policy_file
        self.defaults: dict[str, Any] = {
            "enabled": True,
            "on_battery": settings.on_battery,
            "battery_floor": settings.battery_floor,
        }

    def read(self) -> dict[str, Any]:
        try:
            return {**self.defaults, **json.loads(self.file.read_text())}
        except FileNotFoundError:
            return dict(self.defaults)
        except (OSError, ValueError) as e:
            log.warning("policy file %s unreadable (%s); not working until it is fixed", self.file, e)
            return {**self.defaults, "enabled": False}

    def update(self, changes: dict[str, Any]) -> dict[str, Any]:
        p = self.read()
        for k in ("enabled", "on_battery"):
            if k in changes:
                p[k] = bool(changes[k])
        if "battery_floor" in changes:
            p["battery_floor"] = max(0, min(100, int(changes["battery_floor"])))
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(p))
        tmp.replace(self.file)
        return p

    def may_work(self) -> tuple[bool, str]:
        p, pw = self.read(), Power.read()
        if not p["enabled"]:
            return False, "disabled"
        if pw.ac:
            return True, "on AC power"
        if not p["on_battery"]:
            return False, "on battery"
        if pw.percent is not None and pw.percent <= p["battery_floor"]:
            return False, f"battery {pw.percent}% <= floor {p['battery_floor']}%"
        return True, f"on battery {pw.percent}%"


class IndexWorker:
    def __init__(self, runtime: Runtime, settings: WorkerSettings) -> None:
        self.rt, self.settings = runtime, settings
        self.policy = PowerPolicy(settings)
        self.state: dict[str, Any] = {"working": False, "reason": "starting", "last_lease": None}
        self.ocr: Any = None
        if settings.ocr_recognizers:
            from .ocr import Recognizers  # noqa: PLC0415 - the optional `ocr` extra

            self.ocr = Recognizers(runtime.gpu, settings.ocr_recognizers, settings.ocr_kraken_model)

    def status(self) -> dict[str, Any]:
        ok, why = self.policy.may_work()
        return {
            "configured": True,
            "policy": self.policy.read(),
            "power": asdict(Power.read()),
            "may_work": ok,
            "why": why,
            **self.state,
        }

    def _offer(self) -> dict[str, Any]:
        s, m = self.settings, self.rt.m
        return {
            "worker": s.name,
            "model": m.context_model,
            "models": m.context_models,
            "max_windows": s.max_windows,
            "max_tokens": s.max_tokens,
            "max_job_chunks": s.max_job_chunks,
            "info": {"runtime": "mlx", "dtype": "float16", "host": socket.gethostname()},
        }

    async def _may_work(self) -> bool:
        ok, why = await asyncio.to_thread(self.policy.may_work)
        self.state["reason"] = why
        if not ok:
            self.state["working"] = False
        return ok

    async def run(self) -> None:
        s = self.settings
        log.info("index worker %s -> %s", s.name, s.url)
        while True:
            try:
                token = s.token_file.read_text().strip()
                async with httpx.AsyncClient(
                    base_url=s.url,
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=httpx.Timeout(120.0, connect=10.0),
                ) as client:
                    await self._serve(client)
            except Exception as e:  # noqa: BLE001 - the worker must outlive the indexer's outages
                log.warning("index worker: %s: %s; retrying in %ds", type(e).__name__, e, s.idle_s)
                await asyncio.sleep(s.idle_s)

    async def _serve(self, client: httpx.AsyncClient) -> None:
        offer = self._offer()
        while True:
            if not await self._may_work():
                await asyncio.sleep(min(self.settings.idle_s, 30))
                continue
            r = await client.post("/work/book", json=offer)
            if r.status_code != 204:
                r.raise_for_status()
                await self._windows(client, r.json())
                continue
            if self.ocr is not None:
                o = await client.post("/work/ocr/book", json={
                    "worker": self.settings.name, "recognizers": self.ocr.names,
                    "max_pages": self.settings.ocr_max_pages, "info": offer["info"]})
                if o.status_code != 204:
                    o.raise_for_status()
                    await self._ocr_pages(client, o.json())
                    continue
            t = await client.post("/work/texts/book", json={**offer, "max_texts": 512})
            if t.status_code == 204:
                await asyncio.sleep(self.settings.idle_s)
                continue
            t.raise_for_status()
            await self._texts(client, t.json())

    async def _windows(self, client: httpx.AsyncClient, lease: dict[str, Any]) -> None:
        lid, windows, model = lease["lease_id"], lease["windows"], lease["model"]
        t, sent, tokens = time.time(), 0, 0
        self.state.update(working=True, last_lease=lid)
        try:
            chunks = [w["chunks"] for w in windows]
            lengths = await self.rt.lengths(chunks)
            for batch in self.rt.batches(lengths):
                if not await self._may_work():
                    log.info("lease %s: stopping, %s; handing back the rest", lid[:8], self.state["reason"])
                    break
                vecs = await self.rt.window_batch([chunks[i] for i in batch], model, BULK)
                tokens += sum(lengths[i] for i in batch)
                items = [
                    {"job_id": windows[i]["job_id"], "window_index": windows[i]["window_index"], "vectors": _b64(v)}
                    for i, v in zip(batch, vecs, strict=True)
                ]
                r = await client.post(
                    f"/work/leases/{lid}/vectors", json={"worker": self.settings.name, "windows": items}
                )
                r.raise_for_status()
                out = r.json()
                sent += out["accepted"]
                if out["refused"] and not out["accepted"]:
                    log.warning("lease %s: refused %s; dropping it", lid, out["refused"][:2])
                    break
            log.info(
                "lease %s: %d/%d windows, %d tokens, %.1fs%s",
                lid[:8],
                sent,
                len(windows),
                tokens,
                time.time() - t,
                f", {model.partition('+')[2]}" if "+" in model else "",
            )
        finally:
            self.state["working"] = False
            await client.post(f"/work/leases/{lid}/release")

    async def _ocr_pages(self, client: httpx.AsyncClient, lease: dict[str, Any]) -> None:
        """Read leased pages one at a time, sending each as it is done; hand back the rest on a stop."""
        lid, pages = lease["lease_id"], lease["pages"]
        t, sent = time.time(), 0
        self.state.update(working=True, last_lease=lid)
        try:
            for p in pages:
                if not await self._may_work():
                    log.info("ocr lease %s: stopping, %s; handing back the rest", lid[:8], self.state["reason"])
                    break
                img = await client.get(p["image"], timeout=httpx.Timeout(300.0, connect=10.0))
                if img.status_code != 200:
                    item: dict[str, Any] = {"run_id": p["run_id"], "sheet": p["sheet"],
                                            "error": f"page image: {img.status_code} {img.text[:200]}"}
                else:
                    async def larger(dpi: int, url: str = p["image"]) -> bytes:
                        r = await client.get(url, params={"dpi": dpi}, timeout=httpx.Timeout(300.0, connect=10.0))
                        r.raise_for_status()
                        return r.content

                    try:
                        page = await self.ocr.read(p["recognizer"], img.content, dpi=p.get("dpi"), refetch=larger,
                                                   lines_high=p.get("lines_high"))
                        used = page.dpi or p["dpi"]
                        prep = f"reader-svc render {used}dpi" + (
                            f", lines {page.pitch:.0f}px apart" if page.pitch else "") + (
                            ", sized by the book's other pages" if page.sized_by == "book" else "")
                        item = {"run_id": p["run_id"], "sheet": p["sheet"], "seconds": round(page.seconds, 2),
                                "fragments": page.fragments, "dpi": used, "prep": prep,
                                "height": page.image.height, "pitch": page.pitch}
                    except Exception as e:  # one bad page must not end the lease
                        log.exception("ocr %s page %s", p["urn"], p["sheet"])
                        item = {"run_id": p["run_id"], "sheet": p["sheet"], "error": f"{type(e).__name__}: {e}"}
                r = await client.post(f"/work/ocr/{lid}/pages", json={"worker": self.settings.name, "pages": [item]})
                r.raise_for_status()
                sent += r.json()["accepted"]
            log.info("ocr lease %s: %d/%d pages, %.1fs", lid[:8], sent, len(pages), time.time() - t)
        finally:
            self.state["working"] = False
            await client.post(f"/work/ocr/{lid}/release")

    async def _texts(self, client: httpx.AsyncClient, lease: dict[str, Any]) -> None:
        lid, texts = lease["lease_id"], lease["texts"]
        t, sent = time.time(), 0
        try:
            for i in range(0, len(texts), TEXTS_PER_TURN):
                if not await self._may_work():
                    break
                part = texts[i : i + TEXTS_PER_TURN]
                vecs = await self.rt.text_vectors([x["text"] for x in part], "query", priority=BULK)
                items = [{"id": x["id"], "vector": _b64(v)} for x, v in zip(part, vecs, strict=True)]
                r = await client.post(f"/work/texts/{lid}/vectors", json={"worker": self.settings.name, "items": items})
                r.raise_for_status()
                sent += r.json()["accepted"]
            log.info("texts %s: %d/%d names, %.1fs", lid[:8], sent, len(texts), time.time() - t)
        finally:
            await client.post(f"/work/texts/{lid}/release")


def _b64(vectors: Any) -> str:
    return base64.b64encode(np.asarray(vectors).astype(np.int8).tobytes()).decode()
