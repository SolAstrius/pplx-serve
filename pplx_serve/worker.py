"""Index worker: book context windows from indexing-svc, embed them here, send the vectors back.

Runs inside pplx-serve when PPLX_INDEXER_URL is set, on the same model and the
same GPU thread as search. Each batch of windows is one turn on that thread,
so a search waits behind one batch (about a second), never behind a book.

  PPLX_INDEXER_URL          https://index.books.sol.moe (the /work API)
  PPLX_INDEXER_TOKEN_FILE   file holding the bearer token (default ~/.config/pplx-serve/indexer-token)
  PPLX_WORKER_NAME          default: this host's short name
  PPLX_WORKER_MAX_WINDOWS   windows per lease (default 32)
  PPLX_WORKER_MAX_TOKENS    tokens per lease (default 49152)
  PPLX_WORKER_MAX_JOB_CHUNKS  leave documents larger than this to other workers (default 20000)
  PPLX_WORKER_IDLE_S        wait between asks when there is nothing (default 60)

With no windows to embed it books names (`texts` leases): short strings embedded with the query
path, since names are compared name to name.
  PPLX_WORKER_POLICY_FILE   the power policy (default ~/.config/pplx-serve/worker.json)

Power policy, read before every lease and every batch, so a change takes effect within a
second or two and needs no restart (edit the file, or POST /worker on pplx-serve):

  {"enabled": true, "on_battery": false, "battery_floor": 15}

On AC power the worker works whenever it is enabled. On battery it works only with
"on_battery": true, and never at or below "battery_floor" percent: it stops between two
batches, sends what it has, and hands the rest of the lease back.
Defaults: enabled, AC only, floor 15. PPLX_WORKER_ON_BATTERY=1 and PPLX_WORKER_BATTERY_FLOOR
set the defaults the file overrides.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import socket
import re
import subprocess
import time

import httpx
import numpy as np

log = logging.getLogger("pplx-serve.worker")


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


POLICY_FILE = os.path.expanduser(os.environ.get("PPLX_WORKER_POLICY_FILE", "~/.config/pplx-serve/worker.json"))
DEFAULT_POLICY = {
    "enabled": True,
    "on_battery": os.environ.get("PPLX_WORKER_ON_BATTERY") == "1",
    "battery_floor": int(os.environ.get("PPLX_WORKER_BATTERY_FLOOR", "15")),
}


def policy() -> dict:
    try:
        with open(POLICY_FILE) as f:
            return {**DEFAULT_POLICY, **json.load(f)}
    except FileNotFoundError:
        return dict(DEFAULT_POLICY)
    except (OSError, ValueError) as e:
        log.warning("policy file %s unreadable (%s); not working until it is fixed", POLICY_FILE, e)
        return {**DEFAULT_POLICY, "enabled": False}


def set_policy(changes: dict) -> dict:
    p = policy()
    for k in ("enabled", "on_battery"):
        if k in changes:
            p[k] = bool(changes[k])
    if "battery_floor" in changes:
        p["battery_floor"] = max(0, min(100, int(changes["battery_floor"])))
    os.makedirs(os.path.dirname(POLICY_FILE), exist_ok=True)
    tmp = POLICY_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(p, f)
    os.replace(tmp, POLICY_FILE)
    return p


def power() -> dict:
    """{"ac": bool, "percent": int | None} from pmset; a Mac without a battery reads as AC."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return {"ac": True, "percent": None}
    m = re.search(r"(\d+)%", out)
    return {"ac": "Battery Power" not in out, "percent": int(m.group(1)) if m else None}


def may_work() -> tuple[bool, str]:
    p, pw = policy(), power()
    if not p["enabled"]:
        return False, "disabled"
    if pw["ac"]:
        return True, "on AC power"
    if not p["on_battery"]:
        return False, "on battery"
    if pw["percent"] is not None and pw["percent"] <= p["battery_floor"]:
        return False, f"battery {pw['percent']}% <= floor {p['battery_floor']}%"
    return True, f"on battery {pw['percent']}%"


STATE = {"working": False, "reason": "starting", "last_lease": None}


async def run(on_gpu, models, plan_batches, model_name: str, batch_tokens: int) -> None:
    loaded = await on_gpu(models)
    url = os.environ["PPLX_INDEXER_URL"].rstrip("/")
    token_file = os.path.expanduser(os.environ.get("PPLX_INDEXER_TOKEN_FILE", "~/.config/pplx-serve/indexer-token"))
    name = os.environ.get("PPLX_WORKER_NAME") or socket.gethostname().split(".")[0]
    want = {
        "worker": name, "model": model_name, "models": [model_name, *loaded.adapters],
        "max_windows": _env_int("PPLX_WORKER_MAX_WINDOWS", 32),
        "max_tokens": _env_int("PPLX_WORKER_MAX_TOKENS", 49152),
        "max_job_chunks": _env_int("PPLX_WORKER_MAX_JOB_CHUNKS", 20000),
        "info": {"runtime": "mlx", "dtype": "float16", "host": socket.gethostname()},
    }
    idle = _env_int("PPLX_WORKER_IDLE_S", 60)
    log.info("index worker %s -> %s", name, url)
    while True:
        try:
            with open(token_file) as f:
                token = f.read().strip()
            async with httpx.AsyncClient(base_url=url, headers={"Authorization": f"Bearer {token}"},
                                         timeout=httpx.Timeout(120.0, connect=10.0)) as c:
                while True:
                    ok, why = await asyncio.to_thread(may_work)
                    STATE.update(working=False, reason=why)
                    if not ok:
                        await asyncio.sleep(min(idle, 30))
                        continue
                    r = await c.post("/work/book", json=want)
                    if r.status_code == 204:
                        # no windows: embed names (short texts, query path) if there are any
                        t = await c.post("/work/texts/book", json={**want, "max_texts": 512})
                        if t.status_code == 204:
                            await asyncio.sleep(idle)
                            continue
                        t.raise_for_status()
                        await _texts(c, t.json(), name, on_gpu, models)
                        continue
                    r.raise_for_status()
                    await _lease(c, r.json(), name, on_gpu, models, plan_batches, batch_tokens)
        except Exception as e:  # noqa: BLE001
            log.warning("index worker: %s: %s; retrying in %ds", type(e).__name__, e, idle)
            await asyncio.sleep(idle)


async def _lease(c: httpx.AsyncClient, lease: dict, name: str, on_gpu, models, plan_batches, batch_tokens) -> None:
    lid, windows = lease["lease_id"], lease["windows"]
    t = time.time()
    m = await on_gpu(models)
    try:
        lengths = await on_gpu(m.window_lengths, [w["chunks"] for w in windows])
        sent = 0
        STATE.update(working=True, last_lease=lid)
        for batch in plan_batches(lengths, batch_tokens):
            ok, why = await asyncio.to_thread(may_work)
            if not ok:
                log.info("lease %s: stopping, %s; handing back the rest", lid[:8], why)
                STATE.update(working=False, reason=why)
                break
            vecs = await on_gpu(m.document_vectors, [windows[i]["chunks"] for i in batch], lease["model"])
            items = [{"job_id": windows[i]["job_id"], "window_index": windows[i]["window_index"],
                      "vectors": base64.b64encode(np.asarray(v).astype(np.int8).tobytes()).decode()}
                     for i, v in zip(batch, vecs, strict=True)]
            r = await c.post(f"/work/leases/{lid}/vectors", json={"worker": name, "windows": items})
            r.raise_for_status()
            out = r.json()
            sent += out["accepted"]
            if out["refused"] and not out["accepted"]:
                log.warning("lease %s: refused %s; dropping it", lid, out["refused"][:2])
                break
        log.info("lease %s: %d/%d windows, %d tokens, %.1fs%s", lid[:8], sent, len(windows), sum(lengths),
                 time.time() - t, f", {lease['model'].partition('+')[2]}" if "+" in lease["model"] else "")
    finally:
        STATE["working"] = False
        await c.post(f"/work/leases/{lid}/release")


async def _texts(c: httpx.AsyncClient, lease: dict, name: str, on_gpu, models) -> None:
    """Embed a lease of short texts (names) with the query path and send the vectors back."""
    lid, texts = lease["lease_id"], lease["texts"]
    t = time.time()
    m = await on_gpu(models)
    sent = 0
    try:
        for i in range(0, len(texts), 128):
            part = texts[i:i + 128]
            ok, why = await asyncio.to_thread(may_work)
            if not ok:
                STATE.update(working=False, reason=why)
                break
            vecs = await on_gpu(m.query_vectors, [x["text"] for x in part])
            items = [{"id": x["id"], "vector": base64.b64encode(np.asarray(v, dtype=np.int8).tobytes()).decode()}
                     for x, v in zip(part, vecs, strict=True)]
            r = await c.post(f"/work/texts/{lid}/vectors", json={"worker": name, "items": items})
            r.raise_for_status()
            sent += r.json()["accepted"]
        log.info("texts %s: %d/%d names, %.1fs", lid[:8], sent, len(texts), time.time() - t)
    finally:
        await c.post(f"/work/texts/{lid}/release")
