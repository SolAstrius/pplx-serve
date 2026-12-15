"""The Egyptian adapter on the real weights: same vectors as the box that trained it, and the base untouched after."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

LAB = Path.home() / "repos/lab/embed-mlx"
CONTEXT = LAB / "models/pplx-embed-v2-context-0.6b"
BASE = "perplexity-ai/pplx-embed-v2-context-0.6b@91073e9a1fa6"
needs_weights = pytest.mark.skipif(not (LAB / "models/adapters/egy-translit.safetensors").exists(), reason="weights not here")


@needs_weights
def test_adapter_matches_training_and_leaves_the_base_alone():
    from pplx_context_mlx import load_model

    from pplx_serve.adapters import load_all
    enc = load_model(str(CONTEXT), dtype="float16")
    found = load_all(str(LAB / "models/adapters"), BASE, enc.model)
    name = f"{BASE}+lora:egy-translit@a28fc9a40131"
    assert name in found
    rows = [json.loads(line) for line in open(LAB / "egyptian/data/test.jsonl")][:24]
    texts = [[r["egy"]] for r in rows]
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)  # noqa: E731
    embed = lambda: unit(np.stack([np.asarray(v)[0] for v in enc.encode(texts)]).astype(np.float32))  # noqa: E731
    before = embed()
    with found[name].on(enc.model):
        on = embed()
    after = embed()
    trained = np.load(LAB / "egyptian/runs/lora3/test.npz")["egy"][:24]
    assert (on * trained).sum(1).min() > 0.998
    assert np.array_equal(before, after)
    assert (on * before).sum(1).max() < 0.9
    with pytest.raises(RuntimeError), found[name].on(enc.model):
        raise RuntimeError("a batch that fails")
    assert np.array_equal(before, embed())


@needs_weights
def test_an_adapter_of_another_base_is_left_out():
    from pplx_context_mlx import load_model

    from pplx_serve.adapters import load_all
    enc = load_model(str(CONTEXT), dtype="float16")
    assert load_all(str(LAB / "models/adapters"), "someone/else@000000000000", enc.model) == {}
    assert load_all(os.devnull, BASE, enc.model) == {}
