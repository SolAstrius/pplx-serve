# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 -- mlx-vlm and kraken are the optional `ocr` extra, imported when first used
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportPrivateImportUsage=false, reportAttributeAccessIssue=false
# (mlx-vlm, kraken and huggingface_hub ship no complete types; this module is their boundary)
"""OCR recognizers for the index worker: a page image in, fragments out.

  paddleocr-vl-1.8                                  PP-DocLayoutV3 finds the regions of the page (kind, box,
                                                    reading order); PaddleOCR-VL-1.8 reads each region with
                                                    the prompt for its kind. Both MLX, on the one GPU thread.
  paddleocr-vl-1.8+kraken:cllg-polytonic-26.11      the same, then the regions whose text is mostly Greek are
                                                    read again by Kraken with the CLLG polytonic model: lines
                                                    found on the whole page (the segmenter needs the context),
                                                    each given to the region its baseline centre falls in.
                                                    PaddleOCR-VL's Greek reads well and is wrong in ways that
                                                    look right; Kraken's errors are visible glyph slips, most
                                                    of which `greek_clean` maps back.

A fragment: {"frag", "kind", "text", "box": [x0, y0, x1, y1] (0..1 from the top left), "script", "confidence",
"extra"}. Regions with pictures (image, chart, seal) are kept with no text, so a page of figures shows as one.
Needs the `ocr` extra (mlx-vlm, kraken).
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .gpu import BULK, GpuQueue

log = logging.getLogger("pplx-serve.ocr")

PADDLE_REPO, PADDLE_REVISION = "mlx-community/PaddleOCR-VL-1.8-bf16", "219fa00947a7e8b1af42acf87fe7ad0ab0c29198"
LAYOUT_REPO, LAYOUT_REVISION = "PaddlePaddle/PP-DocLayoutV3_safetensors", "e4f489dc536556fc1be02b973ba06756e0d4a2ac"
PADDLE = "paddleocr-vl-1.8"
KRAKEN_GREEK = "kraken:cllg-polytonic-26.11"

PICTURES = {"image", "seal", "chart"}
PROMPT = {"table": "Table Recognition:", "formula": "Formula Recognition:"}
TEXTY = {"text", "paragraph_title", "doc_title", "footnote", "reference_content", "abstract", "content",
         "figure_title", "aside_text", "header", "vision_footnote", "algorithm", "reference"}


def script_of(text: str) -> str:
    counts: dict[str, int] = {}
    for c in text:
        if not c.isalpha():
            continue
        name = unicodedata.name(c, "")
        s = ("Grek" if "GREEK" in name else "Cyrl" if "CYRILLIC" in name else
             "Hani" if "CJK" in name else "Latn" if "LATIN" in name else "Zyyy")
        counts[s] = counts.get(s, 0) + 1
    return max(counts, key=lambda k: counts[k]) if counts else ""


def greek_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("GREEK" in unicodedata.name(c, "") for c in letters) / len(letters) if letters else 0.0


# --------------------------------------------------------------------------- regions


def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inside(a: list[float], b: list[float]) -> float:
    """Share of a's area inside b; boxes [y0, x0, y1, x1] as the layout model gives them."""
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]) / (_area(a) or 1.0)


def prune(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop a region mostly inside a larger one (inline formulas in text) and the weaker of two boxes that
    cover much the same text, so no line is read twice."""
    keep: list[dict[str, Any]] = []
    for r in sorted(regions, key=lambda r: -r["score"]):
        b = r["bbox"]
        if r["label"] not in ("table", "image") and any(
            _area(k["bbox"]) > _area(b) and _inside(b, k["bbox"]) > 0.8 for k in regions if k is not r
        ):
            continue
        if any(_inside(b, k["bbox"]) > 0.5 and _inside(k["bbox"], b) > 0.5 for k in keep):
            continue
        keep.append(r)
    return sorted(keep, key=lambda r: r["reading_order"])


# --------------------------------------------------------------------------- Greek clean-up

_LATIN_TO_GREEK = str.maketrans({
    "e": "ε", "v": "ν", "n": "η", "o": "ο", "a": "α", "i": "ι", "u": "υ", "p": "ρ", "k": "κ", "x": "χ",
    "t": "τ", "y": "γ", "I": "Ι", "A": "Α", "E": "Ε", "O": "Ο", "P": "Ρ", "K": "Κ", "X": "Χ", "T": "Τ",
    "H": "Η", "M": "Μ", "N": "Ν", "B": "Β", "Z": "Ζ", "é": "έ", "è": "ὲ", "ê": "ῆ", "l": "ι", "ĺ": "ί",
    "ò": "ὸ", "ó": "ό", "í": "ί",
})
_WORD = re.compile(r"(?:[^\W\d_]|[\u0300-\u036f\u0342-\u0345])+")


def _fix_word(w: str) -> str:
    if w.startswith("II") and len(w) > 2:
        w = "Π" + w[2:]
    base = [c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c)]
    g = sum("GREEK" in unicodedata.name(c, "") for c in base)
    lat = sum(c.isascii() and c.isalpha() for c in base)
    return w.translate(_LATIN_TO_GREEK) if g and lat and g >= lat else w


def greek_clean(text: str) -> str:
    """Latin look-alikes inside Greek words, a circumflex where Greek has a perispomeni, stray diaereses."""
    text = unicodedata.normalize("NFD", text).replace("\u0302", "\u0342")
    text = re.sub("(\u0342)\u0308", r"\1", text)
    return _WORD.sub(lambda m: _fix_word(m.group(0)), unicodedata.normalize("NFC", text))


# --------------------------------------------------------------------------- Kraken geometry


def _norm(points: Any, w: int, h: int) -> list[list[float]]:
    return [[round(x / w, 5), round(y / h, 5)] for x, y in (points or [])]


def _words(rec: Any, w: int, h: int) -> list[dict[str, Any]]:
    """Words of one Kraken line. Kraken marks where each character starts (its "cut", a zero-width polygon
    spanning the line's height); a word runs from its first character's cut to the cut of whatever follows
    it, or to the end of the line."""
    pred, cuts, confs = rec.prediction, list(rec.cuts or []), list(rec.confidences or [])
    if not pred or len(cuts) != len(pred):
        return []
    end_x = max((p[0] for p in (rec.boundary or [])), default=None)
    xs = [min(p[0] for p in c) for c in cuts]
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(pred):
        if pred[i].isspace():
            i += 1
            continue
        j = i
        while j < len(pred) and not pred[j].isspace():
            j += 1
        x1 = xs[j] if j < len(pred) else (end_x if end_x is not None else max(p[0] for p in cuts[j - 1]))
        ys = [p[1] for c in cuts[i:j] for p in c]
        out.append({
            "word": len(out), "text": greek_clean(pred[i:j]),
            "box": [round(xs[i] / w, 5), round(min(ys) / h, 5), round(x1 / w, 5), round(max(ys) / h, 5)],
            "confidence": round(min(confs[i:j]), 3) if len(confs) == len(pred) else None,
        })
        i = j
    return out


# --------------------------------------------------------------------------- recognizers


@dataclass
class Page:
    image: Image.Image
    fragments: list[dict[str, Any]]
    seconds: float


class Recognizers:
    """Loads what it is asked for, once; MLX work goes through the GPU queue, Kraken through its own thread."""

    def __init__(self, gpu: GpuQueue, offered: tuple[str, ...], kraken_model: Path | None) -> None:
        self.gpu, self.offered, self.kraken_model = gpu, offered, kraken_model
        self._paddle: Any = None
        self._kraken: Any = None
        self._kraken_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kraken")

    @property
    def names(self) -> list[str]:
        return list(self.offered)

    async def read(self, recognizer: str, png: bytes) -> Page:
        t = time.time()
        im = Image.open(io.BytesIO(png)).convert("RGB")
        frags = await self.gpu.run(self._paddle_page, im, priority=BULK)
        if recognizer.endswith("+" + KRAKEN_GREEK):
            frags = await asyncio.get_running_loop().run_in_executor(self._kraken_pool, self._kraken_greek, im, frags)
        elif recognizer != PADDLE:
            raise ValueError(f"unknown recognizer {recognizer!r}")
        return Page(im, frags, time.time() - t)

    # -- PaddleOCR-VL with layout, on the GPU thread

    def _load_paddle(self) -> Any:
        if self._paddle is None:
            from huggingface_hub import snapshot_download
            from mlx_vlm import load
            from mlx_vlm.utils import load_config, load_model

            layout = load_model(Path(snapshot_download(LAYOUT_REPO, revision=LAYOUT_REVISION)))
            path = snapshot_download(PADDLE_REPO, revision=PADDLE_REVISION)
            model, processor = load(path)
            self._paddle = (layout, model, processor, load_config(path))
            log.info("ocr: loaded %s@%s and %s@%s", LAYOUT_REPO, LAYOUT_REVISION[:12], PADDLE_REPO,
                     PADDLE_REVISION[:12])
        return self._paddle

    def _paddle_page(self, im: Image.Image) -> list[dict[str, Any]]:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        layout, model, processor, config = self._load_paddle()
        w, h = im.size
        tmp = Path(tempfile.mkdtemp(prefix="pplx-ocr-"))
        frags: list[dict[str, Any]] = []
        for i, r in enumerate(prune(layout.detect(im, conf=0.4))):
            y0, x0, y1, x1 = (v / 1000 for v in r["bbox"])
            pad = 0.006
            box = [max(0.0, x0 - pad), max(0.0, y0 - pad), min(1.0, x1 + pad), min(1.0, y1 + pad)]
            f: dict[str, Any] = {"frag": i, "kind": r["label"], "box": [round(v, 4) for v in box], "text": "",
                                 "extra": {"layout_score": r["score"]}}
            if r["label"] not in PICTURES:
                crop = im.crop((round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h)))
                cp = tmp / f"{i}.png"  # mlx-vlm takes image paths
                crop.save(cp)
                prompt = apply_chat_template(processor, config, PROMPT.get(r["label"], "OCR:"), num_images=1)
                res = generate(model, processor, str(prompt), [str(cp)], max_tokens=2048, temperature=0.0,
                               verbose=False)
                f["text"] = str(getattr(res, "text", res)).strip()
                cp.unlink(missing_ok=True)
            f["script"] = script_of(f["text"])
            frags.append(f)
        tmp.rmdir()
        return frags

    # -- Kraken on the Greek regions, on its own thread (PyTorch, MPS)

    def _load_kraken(self) -> Any:
        if self._kraken is None:
            if not self.kraken_model or not self.kraken_model.exists():
                raise RuntimeError(f"Kraken model not found at {self.kraken_model}")
            import torch
            from kraken.configs import RecognitionInferenceConfig, SegmentationInferenceConfig
            from kraken.tasks import RecognitionTaskModel, SegmentationTaskModel

            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            self._kraken = (SegmentationTaskModel.load_model(), RecognitionTaskModel.load_model(self.kraken_model),
                            SegmentationInferenceConfig(accelerator=dev),
                            # lines are cut in this process: kraken's default pool spawns processes that
                            # re-import the server's main module
                            RecognitionInferenceConfig(accelerator=dev, num_line_workers=0))
            log.info("ocr: loaded Kraken %s on %s", self.kraken_model.name, dev)
        return self._kraken

    def _kraken_greek(self, im: Image.Image, frags: list[dict[str, Any]]) -> list[dict[str, Any]]:
        greek = [f for f in frags if f["kind"] in TEXTY and greek_share(f["text"]) >= 0.5]
        if not greek:
            return frags
        import dataclasses

        seg_model, rec_model, seg_cfg, rec_cfg = self._load_kraken()
        w, h = im.size
        seg = seg_model.predict(im, seg_cfg)
        owned: dict[int, list[Any]] = {id(f): [] for f in greek}
        for line in seg.lines:
            xs, ys = [p[0] for p in line.baseline], [p[1] for p in line.baseline]
            cx, cy = sum(xs) / len(xs) / w, sum(ys) / len(ys) / h
            for f in greek:
                x0, y0, x1, y1 = f["box"]
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    owned[id(f)].append(line)
                    break
        for f in greek:
            lines = owned[id(f)]
            if not lines:
                continue
            recs = list(rec_model.predict(im, dataclasses.replace(seg, lines=lines), rec_cfg))
            confs: list[float] = [float(c) for r in recs for c in (getattr(r, "confidences", None) or [])]
            geometry, words = [], []
            for n, r in enumerate(recs):
                geometry.append({"baseline": _norm(r.baseline, w, h), "boundary": _norm(r.boundary, w, h)})
                words += [{"line": n, **wd} for wd in _words(r, w, h)]
            f["extra"] = {**f.get("extra", {}), "paddle_text": f["text"], "recognizer": KRAKEN_GREEK,
                          "lines": geometry, "words": words}
            f["text"] = greek_clean("\n".join(r.prediction for r in recs).strip())
            f["confidence"] = round(sum(confs) / len(confs), 3) if confs else None
            f["script"] = script_of(f["text"])
        return frags


__all__ = ["KRAKEN_GREEK", "PADDLE", "Page", "Recognizers", "greek_clean", "prune", "script_of"]
