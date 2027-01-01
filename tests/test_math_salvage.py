# Proven in proofs/RebarWriter.lean
import pytest

from organ.graph.math_salvage import expr, latexout


def test_expr_parse_differentiate_lean_latex():
    tree = expr.parse("x ^ 2 + 3 * x + 1")
    deriv = expr.differentiate(tree)
    assert expr.lean(deriv) == "2 * x + 3"
    assert expr.latex(deriv) == r"2 \cdot x + 3"


def test_expr_trig_and_primitive():
    tree = expr.parse("sin ( x )")
    deriv = expr.differentiate(tree)
    assert expr.lean(deriv) == "Real.cos (x)"
    prim = expr.primitive(tree)
    assert expr.lean(prim) == "-Real.cos (x)"


def test_expr_refuses_unknown_word():
    with pytest.raises(expr.Refused):
        expr.parse("unknownfunc ( x )")


def test_latexout_esc_and_literate():
    assert latexout.esc("a_b & c%") == r"a\_b \& c\%"
    lit = latexout.literate_option()
    assert "{∀}{{$\\forall$}}1" in lit
    assert "{ℝ}{{$\\mathbb{R}$}}1" in lit
    code = latexout.listing("theorem foo : ∀ x : ℝ, x = x := rfl", title="t_1")
    assert "\\begin{lstlisting}" in code
    assert "\\paragraph*{t\\_1}" in code
