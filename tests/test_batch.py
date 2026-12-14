"""The vendored late model's batched path must give the vectors one-by-one encoding gives.
Needs the weights (PPLX_LATE_DIR); skipped without them."""
import os

import numpy as np
import pytest

LATE = os.environ.get("PPLX_LATE_DIR", os.path.expanduser("~/repos/lab/embed-mlx/models/pplx-embed-v2-late-0.6b"))
pytestmark = pytest.mark.skipif(not os.path.isdir(LATE), reason="late model weights not present")

TEXTS = [
    "The settler answered gruffly that he had settled it and I could know nothing about it.",
    "Почему римляне усыновляли взрослых мужчин? Усыновление давало наследника имени.",
    "A short one.",
    "He served twenty-five years and never saw the tsar, so he went to look at him. " * 3,
]


def test_batched_equals_one_by_one():
    from pplx_serve.app import Models
    m = Models.__new__(Models)
    from pplx_serve.pplx_mlx.model import Encoder
    from pplx_serve.pplx_mlx.processor import Processor
    m.processor, m.late, m.doc_cache = Processor(LATE), Encoder(LATE, "float16", None), {}
    batched = m._encode_docs(TEXTS)
    for t, b in zip(TEXTS, batched):
        one = m._tokens(t, "document")
        assert one.shape == b.shape
        cos = (one * b).sum(1) / np.linalg.norm(one, axis=1) / np.linalg.norm(b, axis=1)
        assert cos.min() > 0.9999
