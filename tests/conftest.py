"""A server over fake models: the request contracts need no weights."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from starlette.testclient import TestClient

from pplx_serve.app import create_app
from pplx_serve.config import Settings
from pplx_serve.runtime import Runtime


class FakeModels:
    """Vectors that show what reached the model: [len(text), 3 for the document path or 4 for the query path]."""

    context_model = Settings().context_model
    adapters: ClassVar[dict[str, Any]] = {}
    dirs: ClassVar[dict[str, str]] = {"context": "c", "late": "l"}

    @property
    def context_models(self) -> list[str]:
        return [self.context_model]

    def adapter_for(self, text: str, task: str = "query") -> str | None:
        return "egy" if text.startswith("EGY") else None

    def text_lengths(self, windows: list[list[str]]) -> list[int]:
        return [sum(map(len, w)) for w in windows]

    def text_vectors(self, texts: list[str], task: str = "query") -> list[list[int]]:
        return [[len(t), 3 if task == "document" else 4, *[0] * 1022] for t in texts]

    def window_vectors(self, windows: list[list[str]], model: str) -> list[np.ndarray]:
        return [np.full((len(w), 1024), len(w[0]), np.float32) for w in windows]

    def image_vectors(self, images: list[Any], chunks: int, max_pixels: int) -> list[np.ndarray]:
        # strip k points along axis k: the mean of n strips is the unit vector over the first n axes
        return [np.eye(chunks, 1024, dtype=np.float32) * 127 for _ in images]

    def warm(self, texts: list[str]) -> int:
        return len(texts)

    def maxsim(self, query: str, passages: list[str], task: str = "query", *, mean: bool = False) -> list[float]:
        return [(len(p) / 10 if mean else float(len(p))) + 100 * (task == "document") for p in passages]

    def highlight(self, query: str, passages: list[str]) -> list[list[list[float]]]:
        return [[[0, 1, 0.9]] for _ in passages]


@pytest.fixture
def make_client():
    def make(**settings: Any) -> TestClient:
        rt = Runtime(Settings(**settings), models=FakeModels())  # type: ignore[arg-type]
        return TestClient(create_app(rt))

    return make


@pytest.fixture
def client(make_client):
    return make_client()
