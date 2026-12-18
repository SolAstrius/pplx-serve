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

The size of a page image is judged by its text, not by its dpi: a PDF of scans often declares a page size that
is not the paper's, so the same dpi gives one book 30 pixels between lines and another 11, and at 11 the model
reads fluently and wrongly. `line_pitch` measures the distance between lines in the regions of body text; when
it is under MIN_PITCH the page is fetched again at the dpi that brings it to TARGET_PITCH. A page with no such
region (captions, a table) is sized from the book instead: the coordinator says how many lines tall the
book's pages are, from the pages already read.
Needs the `ocr` extra (mlx-vlm, kraken).
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import re
import tempfile
import time
import unicodedata
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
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
# Regions of running text, where the distance between lines says how large the page was rendered.
BODY = {"text", "reference", "reference_content", "footnote", "abstract", "content", "algorithm"}
# Pixels between text lines. Measured on a two-page scan of a Russian handbook: at 11 the reading invents
# names, at 14 it slips in a few, from 21 up it is right.
MIN_PITCH, TARGET_PITCH = 18.0, 26.0
MAX_DPI, DPI_STEP = 600, 50
# A region is cut a little wider than the layout model drew it, by this share of the page at most.
PAD = 0.006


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


def _region_pitch(gray: Any) -> tuple[int, float] | None:
    """Distance between lines in one block of text: the first strong peak of the autocorrelation of its
    row darkness. Returns (pixels, strength 0..1), or None for a single line or a block with no rhythm."""
    n = gray.shape[0]
    if n < 24 or gray.shape[1] < 40:
        return None
    ink = (255.0 - gray).mean(axis=1)
    p = ink - ink.mean()
    ac = np.correlate(p, p, "full")[n - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    top = min(n // 2, 240)
    k = 2
    while k + 1 < top and ac[k + 1] <= ac[k]:
        k += 1
    if k + 2 >= top:
        return None
    best = float(ac[k:top].max())
    if best < 0.2:
        return None
    for j in range(k + 1, top - 1):
        if ac[j] >= ac[j - 1] and ac[j] >= ac[j + 1] and ac[j] >= 0.6 * best:
            return j, float(ac[j])
    return None


def line_pitch(im: Image.Image, regions: list[dict[str, Any]]) -> float | None:
    """Pixels between text lines on this page image: the median over its regions of body text, each weighted
    by its height. None when the page has no block of several lines."""
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = gray.shape
    est: list[tuple[int, int]] = []
    for r in regions:
        if r["label"] not in BODY:
            continue
        y0, x0, y1, x1 = (v / 1000 for v in r["bbox"])
        got = _region_pitch(gray[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)])
        if got:
            est.append((got[0], round((y1 - y0) * h)))
    if not est:
        return None
    est.sort()
    total, acc = sum(e[1] for e in est), 0
    for pitch, weight in est:
        acc += weight
        if acc * 2 >= total:
            return float(pitch)
    return float(est[-1][0])


def dpi_for(pitch: float | None, dpi: int | None) -> int | None:
    """The dpi to fetch the page at again, or None when this image will do."""
    if not pitch or not dpi or pitch >= MIN_PITCH or dpi >= MAX_DPI:
        return None
    want = min(MAX_DPI, math.ceil(dpi * TARGET_PITCH / pitch / DPI_STEP) * DPI_STEP)
    return want if want > dpi else None


def padded(regions: list[dict[str, Any]], i: int, pitch_y: float | None) -> list[float]:
    """Region i's box [x0, y0, x1, y1] (0..1) with a margin that stops halfway to the next region on each
    side. A fixed margin reaches into the neighbouring paragraph when the page is large, and its last line
    is then read twice, the second time from half its height."""
    y0, x0, y1, x1 = (v / 1000 for v in regions[i]["bbox"])
    top = bottom = min(PAD, 0.3 * pitch_y) if pitch_y else PAD
    left = right = PAD
    for j, k in enumerate(regions):
        if j == i:
            continue
        ky0, kx0, ky1, kx1 = (v / 1000 for v in k["bbox"])
        if min(x1, kx1) - max(x0, kx0) > 0:          # shares a column: above or below
            if (ky0 + ky1) / 2 > (y0 + y1) / 2:
                bottom = min(bottom, max(0.0, ky0 - y1) / 2)
            else:
                top = min(top, max(0.0, y0 - ky1) / 2)
        if min(y1, ky1) - max(y0, ky0) > 0:          # shares a row: left or right
            if (kx0 + kx1) / 2 > (x0 + x1) / 2:
                right = min(right, max(0.0, kx0 - x1) / 2)
            else:
                left = min(left, max(0.0, x0 - kx1) / 2)
    return [max(0.0, x0 - left), max(0.0, y0 - top), min(1.0, x1 + right), min(1.0, y1 + bottom)]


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
    dpi: int | None = None       # what the image read was rendered at, when the caller said
    pitch: float | None = None   # pixels between its text lines, where the page has a block of text to measure
    sized_by: str = ""           # "book" when the size came from the book's other pages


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

    async def read(self, recognizer: str, png: bytes, *, dpi: int | None = None,
                   refetch: Callable[[int], Awaitable[bytes]] | None = None,
                   lines_high: float | None = None) -> Page:
        """Read one page image. `dpi` is what `png` was rendered at; with `refetch` (dpi -> image bytes) a page
        whose lines are too close together is fetched once more, larger, before it is read. `lines_high` is
        the height of this book's pages in text lines, for a page that has no block of text to measure."""
        if recognizer != PADDLE and not recognizer.endswith("+" + KRAKEN_GREEK):
            raise ValueError(f"unknown recognizer {recognizer!r}")
        t = time.time()
        im = Image.open(io.BytesIO(png)).convert("RGB")
        regions = await self.gpu.run(self._layout, im, priority=BULK)
        pitch = line_pitch(im, regions)
        sized_by = ""
        if pitch is None and lines_high and lines_high > 0:
            guess, sized_by = im.height / lines_high, "book"   # what the pitch would be if this page had text
        else:
            guess = pitch
        want = dpi_for(guess, dpi) if refetch else None
        if want:
            larger = Image.open(io.BytesIO(await refetch(want))).convert("RGB")
            if larger.width > im.width * 1.05:  # a coordinator that ignores the dpi sends the same image
                log.info("ocr: lines %.0f px apart at %s dpi%s, read at %d dpi", guess, dpi,
                         " (by the book's other pages)" if sized_by else "", want)
                im, dpi = larger, want
                regions = await self.gpu.run(self._layout, im, priority=BULK)
                pitch = line_pitch(im, regions)
        frags = await self.gpu.run(self._read_regions, im, regions, pitch, priority=BULK)
        if recognizer.endswith("+" + KRAKEN_GREEK):
            frags = await asyncio.get_running_loop().run_in_executor(self._kraken_pool, self._kraken_greek, im, frags)
        return Page(im, frags, time.time() - t, dpi=dpi, pitch=pitch, sized_by=sized_by if want else "")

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

    def _layout(self, im: Image.Image) -> list[dict[str, Any]]:
        """The regions of the page in reading order (PP-DocLayoutV3)."""
        return prune(self._load_paddle()[0].detect(im, conf=0.4))

    def _read_regions(self, im: Image.Image, regions: list[dict[str, Any]],
                      pitch: float | None) -> list[dict[str, Any]]:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        _, model, processor, config = self._load_paddle()
        w, h = im.size
        tmp = Path(tempfile.mkdtemp(prefix="pplx-ocr-"))
        frags: list[dict[str, Any]] = []
        for i, r in enumerate(regions):
            box = padded(regions, i, pitch / h if pitch else None)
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


__all__ = ["KRAKEN_GREEK", "PADDLE", "Page", "Recognizers", "dpi_for", "greek_clean", "line_pitch", "padded",
           "prune", "script_of"]
