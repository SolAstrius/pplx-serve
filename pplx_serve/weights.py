# SPDX-License-Identifier: Apache-2.0
"""Where the weights are: a configured directory, or a pinned Hugging Face snapshot fetched once."""

from __future__ import annotations

import logging
from pathlib import Path

from huggingface_hub import snapshot_download  # pyright: ignore[reportUnknownVariableType]

from .config import CONTEXT_REPO, CONTEXT_REVISION, LATE_REPO, LATE_REVISION, LATE_SUBFOLDER, Settings

log = logging.getLogger("pplx-serve.weights")

CONTEXT_FILES = ["config.json", "tokenizer.json", "model.safetensors.index.json", "*.safetensors"]


def context_dir(settings: Settings) -> Path:
    if settings.context_dir:
        return Path(settings.context_dir).expanduser()
    log.info("context weights: %s@%s", CONTEXT_REPO, CONTEXT_REVISION[:12])
    return Path(snapshot_download(CONTEXT_REPO, revision=CONTEXT_REVISION, allow_patterns=CONTEXT_FILES))


def late_dir(settings: Settings) -> Path:
    if settings.late_dir:
        return Path(settings.late_dir).expanduser()
    log.info("late weights: %s@%s/%s", LATE_REPO, LATE_REVISION[:12], LATE_SUBFOLDER)
    root = snapshot_download(LATE_REPO, revision=LATE_REVISION, allow_patterns=[f"{LATE_SUBFOLDER}/*"])
    return Path(root) / LATE_SUBFOLDER


def adapters_dir(settings: Settings, context: Path) -> Path:
    return Path(settings.adapters_dir).expanduser() if settings.adapters_dir else context.parent / "adapters"
