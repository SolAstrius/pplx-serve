"""The Egyptian adapter on the real weights: same vectors as the run that trained it, and the base untouched
after. Needs the weights and the training outputs (PPLX_LAB_DIR); skipped without them."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from pplx_context_mlx import load_model

from pplx_serve.adapters import load_all
from pplx_serve.config import Settings

LAB = Path(os.environ.get("PPLX_LAB_DIR", "~/repos/lab/embed-mlx")).expanduser()
CONTEXT = LAB / "models/pplx-embed-v2-context-0.6b"
ADAPTERS = LAB / "models/adapters"
BASE = Settings().context_model
pytestmark = pytest.mark.skipif(not (ADAPTERS / "egy-translit.safetensors").exists(), reason="weights not here")


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_adapter_matches_training_and_leaves_the_base_alone():
    enc = load_model(str(CONTEXT), dtype="float16")
    found = load_all(ADAPTERS, BASE, enc.model)
    name = f"{BASE}+lora:egy-translit@a28fc9a40131"
    assert name in found
    with (LAB / "egyptian/data/test.jsonl").open() as f:
        texts = [[json.loads(line)["egy"]] for line in f][:24]

    def embed():
        return unit(np.stack([np.asarray(v)[0] for v in enc.encode(texts)]).astype(np.float32))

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


def test_an_adapter_of_another_base_is_left_out():
    enc = load_model(str(CONTEXT), dtype="float16")
    assert load_all(ADAPTERS, "someone/else@000000000000", enc.model) == {}
    assert load_all(Path(os.devnull), BASE, enc.model) == {}
