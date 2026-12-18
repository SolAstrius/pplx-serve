# SPDX-License-Identifier: Apache-2.0
"""The parts of OCR that judge a page before the model reads it: how far apart its lines are, the dpi to
fetch it at again, and the margin a region is cut with."""

from __future__ import annotations

from PIL import Image, ImageDraw

from pplx_serve.ocr import MIN_PITCH, PAD, TARGET_PITCH, dpi_for, line_pitch, padded


def page(pitch: int, size: tuple[int, int] = (800, 1000)) -> Image.Image:
    """A page with one block of 'text': dark bars `pitch` pixels apart, broken into words."""
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    y = 100
    while y < size[1] - 100:
        for x in range(80, size[0] - 80, 60):
            d.rectangle([x, y, x + 45, y + pitch * 0.45], fill="black")
        y += pitch
    return im


BLOCK = [{"label": "text", "bbox": [100, 100, 900, 900], "score": 0.9, "reading_order": 0}]  # y0, x0, y1, x1 per mille


def test_line_pitch_is_the_distance_between_lines() -> None:
    for pitch in (11, 14, 21, 29, 40):
        assert line_pitch(page(pitch), BLOCK) == pitch


def test_no_pitch_without_body_text() -> None:
    picture = [{"label": "image", "bbox": [100, 100, 900, 900], "score": 0.9, "reading_order": 0}]
    assert line_pitch(page(20), picture) is None
    assert line_pitch(Image.new("RGB", (800, 1000), "white"), BLOCK) is None


def test_a_cramped_page_is_fetched_larger() -> None:
    assert dpi_for(11, 200) == 500   # 200 * 26 / 11 = 473, to the next 50
    assert dpi_for(14, 200) == 400
    assert dpi_for(MIN_PITCH, 200) is None
    assert dpi_for(33, 200) is None
    assert dpi_for(None, 200) is None and dpi_for(11, None) is None
    assert dpi_for(5, 200) == 600 and dpi_for(11, 600) is None
    assert 200 * TARGET_PITCH / 11 <= 500


def test_margin_stops_at_the_next_paragraph() -> None:
    # two paragraphs in one column that touch, a third well below, and a block in the other column
    regions = [
        {"label": "text", "bbox": [100, 100, 200, 450]},
        {"label": "text", "bbox": [200, 100, 300, 450]},
        {"label": "text", "bbox": [500, 100, 600, 450]},
        {"label": "text", "bbox": [100, 550, 300, 900]},
    ]
    x0, y0, x1, y1 = padded(regions, 0, None)
    assert y1 == 0.2                      # touches the paragraph below: no margin into it
    assert abs(y0 - (0.1 - PAD)) < 1e-9   # nothing above
    assert abs(x0 - (0.1 - PAD)) < 1e-9 and abs(x1 - (0.45 + PAD)) < 1e-9  # the other column is far
    _, y0b, _, y1b = padded(regions, 1, None)
    assert y0b == 0.2 and abs(y1b - (0.3 + PAD)) < 1e-9


def test_margin_is_a_fraction_of_the_line_on_a_large_page() -> None:
    regions = [{"label": "text", "bbox": [100, 100, 200, 450]}]
    _, y0, _, y1 = padded(regions, 0, 0.01)   # lines 1% of the page apart
    assert abs((0.1 - y0) - 0.003) < 1e-9 and abs((y1 - 0.2) - 0.003) < 1e-9


def test_a_page_without_text_blocks_is_sized_by_the_book() -> None:
    # a book whose pages are 66 lines tall: a caption-only page 724 px tall has lines 11 px apart
    assert dpi_for(724 / 66, 200) == 500
    assert dpi_for(1928 / 66, 400) is None
