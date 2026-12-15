# SPDX-License-Identifier: Apache-2.0
"""LoRA adapters of the context model: one language each, switched on for one batch at a time.

An adapter is <dir>/<name>.safetensors: `<module>.a` (in, r) and `<module>.b` (r, out) for every module it
changes, weight += (a @ b).T, and metadata
  base           the model it was trained on, as the index names it (<repo>@<revision>)
  name, sha256   its name, and the digest of the weights as trained
Its full name is `<base>+lora:<name>@<sha256, 12 hex>`; that is what the index stores beside each vector.

The merged weights are kept ready, so switching swaps array references and costs nothing. Everything here
runs on the one GPU thread, inside the call that embeds the batch: no search can meet the wrong weights.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, Protocol, cast

import mlx.core as mx
import mlx.utils

# mlx ships these untyped; their types, once, at the boundary
_flatten = cast("Callable[[Any], list[tuple[str, mx.array]]]", mlx.utils.tree_flatten)  # pyright: ignore[reportUnknownMemberType]
_unflatten = cast("Callable[[list[tuple[str, mx.array]]], Any]", mlx.utils.tree_unflatten)  # pyright: ignore[reportUnknownMemberType]
_eval = cast("Callable[..., None]", mx.eval)  # pyright: ignore[reportUnknownMemberType]

log = logging.getLogger("pplx-serve.adapters")


class Module(Protocol):
    def parameters(self) -> Any: ...
    def update(self, parameters: Any) -> Any: ...


class Adapter:
    def __init__(self, path: Path, base: str, model: Module) -> None:
        weights, meta = cast("tuple[dict[str, mx.array], dict[str, str]]", mx.load(str(path), return_metadata=True))
        if meta.get("base") != base:
            raise ValueError(f"trained on {meta.get('base')}, this is {base}")
        self.name = f"{base}+lora:{meta['name']}@{meta['sha256'][:12]}"
        params = dict(_flatten(model.parameters()))
        self.base_weights: dict[str, mx.array] = {}
        self.merged: dict[str, mx.array] = {}
        for module in sorted(k[:-2] for k in weights if k.endswith(".a")):
            w = params[f"{module}.weight"]
            delta = (weights[f"{module}.a"].astype(mx.float32) @ weights[f"{module}.b"].astype(mx.float32)).T
            if delta.shape != w.shape:
                raise ValueError(f"{module}: {delta.shape} does not fit {w.shape}")
            self.base_weights[f"{module}.weight"] = w
            self.merged[f"{module}.weight"] = (w.astype(mx.float32) + delta).astype(w.dtype)
        _eval(self.merged)

    @contextlib.contextmanager
    def on(self, model: Module) -> Generator[None]:
        model.update(_unflatten(list(self.merged.items())))
        try:
            yield
        finally:
            model.update(_unflatten(list(self.base_weights.items())))


def load_all(directory: Path, base: str, model: Module) -> dict[str, Adapter]:
    """Every adapter in the directory that fits this model, by full name; a bad one is left out, loudly."""
    out: dict[str, Adapter] = {}
    for path in sorted(directory.glob("*.safetensors")):
        try:
            a = Adapter(path, base, model)
        except Exception as e:  # noqa: BLE001 - the server must come up whatever lies in the directory
            log.error("adapter %s not loaded: %s", path, e)
            continue
        out[a.name] = a
        log.info("adapter %s: %d modules", a.name, len(a.merged))
    return out
