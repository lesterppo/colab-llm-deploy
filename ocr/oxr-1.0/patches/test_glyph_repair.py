from oxr.pipeline.postprocess.glyph_repair import repair_glyphs


def test_known_compounds():
    assert repair_glyphs(r"$\ce{H⊗SO⊗ + 2NaOH -> Na⊗SO⊗ + 2H⊗O}$") == \
        r"$\ce{H_{2}SO_{4} + 2NaOH -> Na_{2}SO_{4} + 2H_{2}O}$"
    assert repair_glyphs(r"$\mathrm{H}\boxtimes\mathrm{O}+\mathrm{CO}\boxtimes$") == \
        r"$H_{2}O+CO_{2}$"


def test_unknown_placeholder_becomes_square():
    assert repair_glyphs(r"\int\boxtimes^{1}x^{2}dx=1/3") == \
        r"\int\square^{1}x^{2}dx=1/3"
    assert repair_glyphs(r"x\boxtimes+x\boxtimes=10") == r"x\square+x\square=10"


def test_ambiguous_pattern_not_rewritten():
    assert repair_glyphs("H⊗O⊗") == r"H\squareO\square"


def test_no_placeholder_unchanged():
    assert repair_glyphs("H2O and \\mathrm{x}") == "H2O and \\mathrm{x}"
