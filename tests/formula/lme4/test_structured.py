"""Structured random-effect syntax, covariance matrices and fitted models."""

import math

import pandas as pd
import pytest
import torch

from torch_openreml import LmerModel, lmer
from torch_openreml.formula.lme4 import parse_formula


def test_nested_tag_and_column_names():
    spec = parse_formula("y ~ diag + cs + ar1(0 + f | g/h, hom=False) + us(x | k)")
    assert spec.fixed.variables == ("diag", "cs")
    assert [t.label for t in spec.random] == [
        "ar1(0 + f | g, hom = FALSE)", "ar1(0 + f | g:h, hom = FALSE)", "us(1 + x | k)"
    ]


@pytest.mark.parametrize("term", [
    "cs(x)", "diag(x | g, hom=1)", "us(x | g, hom=TRUE)", "ar1(x | g, lag=2)",
    "cs(x || g)", "ar1(0 | g)", "unknown(x | g)", "cs(x | g, hom=TRUE, hom=FALSE)",
])
def test_invalid_tag(term):
    with pytest.raises(ValueError):
        parse_formula("y ~ " + term)


@pytest.mark.parametrize("tag", ["cs", "ar1"])
def test_correlation_needs_multiple_coefficients(slopes, tag):
    with pytest.raises(ValueError, match="at least two"):
        LmerModel(f"y ~ {tag}(1 | g)").build(slopes)


@pytest.mark.parametrize("tag, option, scales, rho, lag2", [
    ("diag", "", [1, 2, 3], 0, 0),
    ("diag", ", hom=TRUE", [2], 0, 0),
    ("cs", "", [1, 2, 3], 0.25, 0.25),
    ("cs", ", hom=TRUE", [2], 0.25, 0.25),
    ("cs", ", hom=FALSE", [1, 2, 3], 0.25, 0.25),
    ("ar1", "", [2], -0.5, 0.25),
    ("ar1", ", hom=FALSE", [1, 2, 3], -0.5, 0.25),
])
def test_three_level_covariance(slopes, tag, option, scales, rho, lag2):
    slopes["f"] = pd.Categorical(["a", "b", "c", "a", "b"] * 8, categories=["c", "a", "b"])
    d = LmerModel(f"y ~ x + {tag}(0 + f | g{option})").build(slopes)
    assert d.random_info[0].coefficients.column_names == ("fc", "fa", "fb")
    # For p=3 the CS transform maps zero to 1/4. AR(1) maps -log(3) to -1/2.
    theta = list(map(math.log, scales))
    if tag != "diag":
        theta.append(0 if tag == "cs" else -math.log(3))
    block = d.G_terms["re_0"]
    assert block.num_free_params == len(theta)
    sd = torch.tensor(scales, dtype=d.X.dtype).expand(3)
    corr = d.X.new_tensor([[1, rho, lag2], [rho, 1, rho], [lag2, rho, 1]])
    expected = torch.kron(torch.outer(sd, sd) * corr, torch.eye(8))
    torch.testing.assert_close(block(d.X.new_tensor(theta)), expected)


@pytest.mark.parametrize("term, reference, count", [
    ("us(x|g)", "(x|g)", 3),
    ("diag(x|g)", "(x||g)", 2),
    ("diag(x|g, hom=TRUE)", None, 1),
    ("cs(x|g)", "cs(x|g, hom=False)", 3),
    ("cs(x|g, hom=TRUE)", None, 2),
    ("ar1(x|g)", "cs(x|g, hom=TRUE)", 2),
    ("cs(x|g, hom=FALSE)", "(x|g)", 3),
    ("ar1(x|g, hom=FALSE)", "(x|g)", 3),
])
def test_structured_fit(slopes, term, reference, count):
    fit = lmer("y ~ x + " + term, slopes)
    assert fit.is_converged()
    stats = fit.summary().fit_statistics
    assert stats["variance_parameters"] == count + 1
    vc = fit.varcorr()
    if term.startswith("diag"):
        assert vc.vcov.iloc[2] == 0
    if count < 3 and term != "diag(x|g)":
        assert vc.vcov.iloc[0] == vc.vcov.iloc[1]
    pred = fit.predict(slopes, re_form="~" + term, return_type="tensor")
    torch.testing.assert_close(pred, fit.predict(return_type="tensor"))
    if reference:
        other = lmer("y ~ x + " + reference, slopes)
        assert stats["restricted_log_likelihood"] == pytest.approx(
            other.summary().fit_statistics["restricted_log_likelihood"]
        )
        torch.testing.assert_close(pred, other.predict(return_type="tensor"), atol=1e-5, rtol=1e-5)


def test_ar1_prediction_reuses_visit_order():
    # Three visits per subject, each with two independent measurements.
    rng = torch.Generator().manual_seed(21)
    effects = torch.randn(20, 3, generator=rng)
    for j in (1, 2):
        effects[:, j] += 0.5 * effects[:, j - 1]
    y = effects.repeat_interleave(2) + 0.3 * torch.randn(120, generator=rng)
    data = pd.DataFrame({
        "y": y.numpy(),
        "g": [i // 6 for i in range(120)],
        "visit": pd.Categorical(list("ccaabb") * 20, categories=["c", "a", "b"]),
    })
    fit = lmer("y ~ visit + ar1(0 + visit | g)", data)
    assert fit.is_converged()
    new = data.copy()
    new["visit"] = new.visit.cat.reorder_categories(["a", "b", "c"])
    torch.testing.assert_close(fit.predict(new, return_type="tensor"), fit.predict(return_type="tensor"))
