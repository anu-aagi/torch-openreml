import pytest

from torch_openreml.formula.lme4 import parse_formula


def test_precedence_subtraction_and_duplicates():
    f = parse_formula("y ~ a*b + a + b:a + (a + b)*x - b:x - 1 + (x | g)")
    assert f.fixed.terms == (("a",), ("b",), ("x",), ("a", "b"), ("a", "x"))
    assert not f.fixed.intercept
    assert f.random[0].effects.intercept


def test_nested_expansion():
    f = parse_formula("y ~ 1 + (0 + x|g/h/k) + (1|g:h) + (x + z||id)")
    assert [t.group for t in f.random] == [
        ("g",),
        ("g", "h"),
        ("g", "h", "k"),
        ("g", "h"),
        ("id",),
        ("id",),
        ("id",),
    ]
    assert [t.label for t in f.random[-3:]] == ["(1 | id)", "(0 + x | id)", "(0 + z | id)"]
    assert not f.random[0].effects.intercept


def test_quoted_columns_and_unicode():
    f = parse_formula("`grain yield` ~ β + `a+b` + (1 | `plot id`)")
    assert f.response == "grain yield"
    assert f.fixed.variables == ("β", "a+b")
    assert f.random[0].group == ("plot id",)


@pytest.mark.parametrize(
    "rhs",
    [
        "",
        "~x",
        "x+",
        "(x",
        "x)",
        "x|g",
        "(1|)",
        "(1|g",
        "(1||g + h)",
        "diag(x||g)",
        "(0|g)",
        "I(x^2)",
        "log(x)",
        ".",
        "x ** z",
        "x - (1|g)",
        "y",
    ],
)
def test_reject_unsupported_syntax(rhs):
    with pytest.raises(ValueError):
        parse_formula("y ~ " + rhs)
