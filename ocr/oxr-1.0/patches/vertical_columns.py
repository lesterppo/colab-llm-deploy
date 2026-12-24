"""Vertical-column fallback for CJK vertical text.

Layout analysis collapses a vertical-text page into one block and the
reading order scrambles the columns, although per-column recognition is
exact (measured 2026-12-24: 4/4 poem lines). When layout finds almost
nothing, segment ink columns by vertical projection and synthesize one
Text block per column, ordered right-to-left (Chinese/Japanese convention).
"""

import cv2
import numpy as np

from oxr.pipeline.models import Block, BlockType, ContentFormat

VERTICAL_COLUMN_ROLE = "vertical_column"
_MIN_COLUMNS = 3
_MIN_GAP_PX = 24
_MIN_BAND_W = 30
_MAX_BAND_W = 340


def detect_vertical_columns(image: np.ndarray) -> list[Block] | None:
    """Return synthesized column blocks, or None if not vertical text."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    ink = gray < 180
    if ink.sum() < 500:
        return None
    height, width = ink.shape
    col_ink = ink.sum(axis=0)
    bands: list[tuple[int, int]] = []
    start = None
    gap = 0
    for x in range(width):
        if col_ink[x] > 0:
            if start is None:
                start = x
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= _MIN_GAP_PX:
                bands.append((start, x - gap + 1))
                start = None
                gap = 0
    if start is not None:
        bands.append((start, width))
    bands = [(a, b) for a, b in bands if _MIN_BAND_W <= b - a <= _MAX_BAND_W]
    if len(bands) < _MIN_COLUMNS:
        return None
    blocks: list[Block] = []
    for x1, x2 in bands:
        rows = np.where(ink[:, x1:x2].any(axis=1))[0]
        if len(rows) == 0:
            continue
        y1, y2 = int(rows[0]), int(rows[-1]) + 1
        # Vertical column: much taller than wide, spanning a real text run.
        if (y2 - y1) < 2.0 * (x2 - x1) or (y2 - y1) < 0.18 * height:
            return None
        pad = 12
        blocks.append(Block(
            idx=0, type=BlockType.TEXT,
            bbox=[float(max(0, x1 - pad)), float(max(0, y1 - pad)),
                  float(min(width, x2 + pad)), float(min(height, y2 + pad))],
            content="", format=ContentFormat.TEXT,
            generated_role=VERTICAL_COLUMN_ROLE, layout_score=1.0,
        ))
    if len(blocks) < _MIN_COLUMNS:
        return None
    blocks.sort(key=lambda b: -b.bbox[0])  # right-to-left
    for idx, block in enumerate(blocks):
        block.idx = idx
    return blocks
