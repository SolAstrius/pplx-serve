"""The vendored late model's batched path must give the vectors one-by-one encoding gives.
Needs the weights (PPLX_LATE_DIR); skipped without them."""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pplx_serve.models import Models
from pplx_serve.pplx_mlx.model import Encoder
from pplx_serve.pplx_mlx.processor import Processor

LATE = Path(os.environ.get("PPLX_LATE_DIR", "~/repos/lab/embed-mlx/models/pplx-embed-v2-late-0.6b")).expanduser()
pytestmark = pytest.mark.skipif(not LATE.is_dir(), reason="late model weights not present")

TEXTS = [
    "The settler answered gruffly that he had settled it and I could know nothing about it.",
    "Почему римляне усыновляли взрослых мужчин? Усыновление давало наследника имени.",
    "A short one.",
    "He served twenty-five years and never saw the tsar, so he went to look at him. " * 3,
]


def test_batched_equals_one_by_one():
    m = Models.__new__(Models)
    late: Any = Encoder(LATE, "float16", None)
    processor: Any = Processor(LATE)
    m.processor, m.late, m.doc_cache, m.late_batch_tokens = processor, late, {}, 8192
    for t, b in zip(TEXTS, m._encode_docs(TEXTS), strict=True):
        one = m._tokens(t, "document")
        assert one.shape == b.shape
        cos = (one * b).sum(1) / np.linalg.norm(one, axis=1) / np.linalg.norm(b, axis=1)
        assert cos.min() > 0.9999
