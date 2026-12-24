"""Repair placeholder glyphs the model emits for subscript digits.

Measured 2026-12-24: the model systematically replaces small lowered digits
with ⊗ / \\boxtimes / \\bigtimes (superscripts are exact), and no crop scale,
binarisation, padding or prompt variant recovers them. Two conservative
repairs are applied to final block content:

1. Exact known-compound patterns where the placeholder pattern admits only
   one common chemical reading (H⊗O -> H2O, H⊗SO⊗ -> H2SO4, ...). Patterns
   are anchored so e.g. H⊗O⊗ (peroxide-like) is NOT rewritten.
2. Any remaining placeholder becomes \\square, the standard LaTeX
   missing-symbol marker, instead of three inconsistent glyphs.
"""

import re
from dataclasses import replace

from oxr.pipeline.models import Block

_P = r"(?:⊗|⊠|\\boxtimes|\\bigtimes)"
# (pattern, replacement) — subscript digit(s) as LaTeX _{n} inside math/ce,
# plain digit in running text is handled by the same replacement because
# _{2} outside math still reads unambiguously in Markdown source.
_COMPOUNDS = [
    (rf"H{_P}SO{_P}(?![A-Za-z0-9⊗⊠])", r"H_{2}SO_{4}"),
    (rf"Na{_P}SO{_P}(?![A-Za-z0-9⊗⊠])", r"Na_{2}SO_{4}"),
    (rf"H{_P}CO{_P}(?![A-Za-z0-9⊗⊠])", r"H_{2}CO_{3}"),
    (rf"H{_P}O(?![A-Za-z0-9⊗⊠])", r"H_{2}O"),
    (rf"CO{_P}(?![A-Za-z0-9⊗⊠])", r"CO_{2}"),
    (rf"SO{_P}(?![A-Za-z0-9⊗⊠])", r"SO_{2}"),
    (rf"NO{_P}(?![A-Za-z0-9⊗⊠])", r"NO_{2}"),
    (rf"O{_P}(?![A-Za-z0-9⊗⊠])", r"O_{2}"),
    (rf"N{_P}(?![A-Za-z0-9⊗⊠])", r"N_{2}"),
    (rf"H{_P}(?![A-Za-z0-9⊗⊠])", r"H_{2}"),
]
_NOT_AFTER_PLACEHOLDER = r"(?<!⊗)(?<!⊠)(?<!\\boxtimes)(?<!\\bigtimes)"
_COMPILED = [(re.compile(_NOT_AFTER_PLACEHOLDER + p), r) for p, r in _COMPOUNDS]
_PLACEHOLDER = re.compile(_P)


def repair_glyphs(content: str) -> str:
    if not _PLACEHOLDER.search(content):
        return content
    content = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", content)
    for pattern, replacement in _COMPILED:
        content = pattern.sub(replacement, content)
    return _PLACEHOLDER.sub(r"\\square", content)


def repair_block_glyphs(blocks: list[Block]) -> list[Block]:
    return [
        replace(block, content=repair_glyphs(block.content))
        if isinstance(block.content, str) and _PLACEHOLDER.search(block.content)
        else block
        for block in blocks
    ]
