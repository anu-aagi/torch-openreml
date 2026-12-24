"""Prediction uncertainty against direct mixed-model and marginal calculations."""

from statistics import NormalDist

import pandas as pd
import pytest
import torch

from torch_openreml import lmer
from torch_openreml.example_data import john_alpha
from torch_openreml.methods import CForm


def direct_inverse(fit, jitter=0.0):
    """Assemble Henderson's equations independently of the CForm code."""
    x = fit.design.X
    z = torch.cat(list(fit.design.Z_terms.values()), dim=1)
    _, theta = fit.reml.get_free_params()
    g = fit.reml.G(theta[:-1])
    residual = fit.design.R(theta[-1:])[0, 0] + jitter
    w = torch.cat([x, z], dim=1)
    c = w.T @ w / residual
    c[x.size(1):, x.size(1):] += torch.linalg.inv(g)
    return w, torch.linalg.inv(c)


@pytest.mark.parametrize("term", ["(x|g)", "(x||g)", "diag(x|g)", "cs(x|g)", "ar1(x|g)"])
def test_joint_prediction_and_blup_errors(slopes, term):
    fit = lmer("y ~ x + " + term, slopes)
    w, inverse = direct_inverse(fit)
    expected = w @ inverse @ w.T
    table, cov = fit.predict(se_fit=True, return_cov=True, return_type="tensor")
    torch.testing.assert_close(cov, expected)
    torch.testing.assert_close(table[:, 0], fit.predict(return_type="tensor"))
    torch.testing.assert_close(table[:, 1].square(), expected.diag())
    rows = [6, 0, 2, 6]
    new = slopes.iloc[rows]
    pred = fit.predict(new, se_fit=True)
    assert pred.std_error.tolist() == pytest.approx(expected.diag()[rows].sqrt().tolist())
    _, sed = fit.predict(new, return_sed=True, return_type="tensor")
    diff = w[rows][:, None] - w[rows][None, :]
    torch.testing.assert_close(sed.square(), ((diff @ inverse) * diff).sum(-1))
    assert sed[0, 3] == 0
    effects = fit.ranef(se=True)["g"]
    pd.testing.assert_frame_equal(effects[fit.ranef()["g"].columns], fit.ranef()["g"])
    errors = torch.tensor(effects[["(Intercept)_se", "x_se"]].values)
    torch.testing.assert_close(errors.T.flatten().square(), inverse.diag()[2:])


def test_selected_and_population_errors(slopes):
    fit = lmer("y ~ x + (x | g)", slopes)
    w, inverse = direct_inverse(fit)
    w[:, 10:] = 0
    rows = [10, 4, 9]
    new = slopes.iloc[rows]
    _, cov = fit.predict(new, re_form="~(1|g)", return_cov=True)
    torch.testing.assert_close(torch.tensor(cov.values), w[rows] @ inverse @ w[rows].T)
    x = fit.design.X[rows]
    _, fixed = fit.predict(new[["x"]], re_form="~0", return_cov=True, return_type="tensor")
    torch.testing.assert_close(fixed, x @ fit.reml.cov_blue() @ x.T)


def test_unseen_group_covariance(slopes):
    fit = lmer("y ~ x + (x|g)", slopes)
    new = pd.DataFrame({"x": [1., 2., 1.], "g": [21, 21, 22]}, index=[3, 3, 3])
    pred, cov = fit.predict(new, allow_new_levels=True, se_fit=True, return_cov=True)
    x = torch.tensor([[1., 1.], [1., 2.], [1., 1.]], dtype=torch.double)
    _, inverse = direct_inverse(fit)
    a, b, ab, _ = fit.varcorr().vcov
    prior = x @ x.new_tensor([[a, ab], [ab, b]]) @ x.T
    prior[:2, 2] = prior[2, :2] = 0
    expected = x @ inverse[:2, :2] @ x.T + prior
    torch.testing.assert_close(torch.tensor(cov.values), expected)
    assert pred.std_error.tolist() == pytest.approx(expected.diag().sqrt().tolist())
    diagonal = fit.predict(new, allow_new_levels=True, se_fit=True)
    pd.testing.assert_frame_equal(diagonal, pred)


def test_unseen_nested_and_known_parent():
    fit = lmer("yield ~ 1 + (1 | rep/block)", john_alpha)
    new = pd.DataFrame({"rep": ["R1", "R2", "R1"], "block": ["new"] * 3})
    _, cov = fit.predict(new, allow_new_levels=True, return_cov=True)
    _, parent = fit.predict(new, re_form="~(1|rep)", return_cov=True)
    extra = torch.tensor((cov - parent).values)
    torch.testing.assert_close(extra, fit.varcorr().vcov.iloc[1] * extra.new_tensor([[1,0,1],[0,1,0],[1,0,1]]))


@pytest.mark.parametrize("rhs", ["x", "x + (x | g)", "0 + (1 | g)"])
def test_intervals(slopes, rhs):
    fit = lmer("y ~ " + rhs, slopes)
    new = slopes.iloc[:4]
    mean = fit.predict(new, se_fit=True, interval="confidence", level=0.9)
    obs = fit.predict(new, se_fit=True, interval="prediction", level=0.9)
    z = NormalDist().inv_cdf(0.95)
    assert (mean.upper - mean.predicted).tolist() == pytest.approx((z * mean.std_error).tolist())
    assert (mean.predicted - mean.lower).tolist() == pytest.approx((z * mean.std_error).tolist())
    assert (((obs.upper - obs.lower) / (2*z))**2 - mean.std_error**2).tolist() == pytest.approx(
        [fit.varcorr().vcov.iloc[-1]] * len(new)
    )


def test_invalid_intervals(slopes):
    fit = lmer("y ~ x + (x | g)", slopes)
    with pytest.raises(ValueError, match="level"):
        fit.predict(interval="confidence", level=1)
    with pytest.raises(ValueError, match="interval"):
        fit.predict(interval="invalid")
    with pytest.raises(ValueError, match="re_form"):
        fit.predict(interval="prediction", re_form="~0")

def test_marginal_fallback(slopes, monkeypatch):
    fit = lmer("y ~ x + (x|g)", slopes)
    w, inverse = direct_inverse(fit, jitter=1e-6)

    def unavailable(self, model, x, free_params):
        raise torch.linalg.LinAlgError("singular G")

    monkeypatch.setattr(CForm, "c_inverse_blocks", unavailable)
    _, cov = fit.predict(return_cov=True, return_type="tensor")
    torch.testing.assert_close(cov, w @ inverse @ w.T)


@pytest.mark.parametrize("rhs", ["x", "x + (x|g)", "0 + (1|g)"])
def test_fixed_effect_standard_errors(slopes, rhs):
    fit = lmer("y ~ " + rhs, slopes)
    estimates = fit.fixef()
    assert list(estimates) == ["Coefficient", "Estimate"]
    table = fit.fixef(se=True)
    pd.testing.assert_frame_equal(table[estimates.columns], estimates)
    assert table["Std. Error"].tolist() == pytest.approx(fit.reml.cov_blue().diag().sqrt().tolist())
    pd.testing.assert_frame_equal(table, fit.summary().fixed_effects.drop(columns="t value"))


def test_return_sed_matches_tensor_utility(slopes):
    from torch_openreml.post import sed

    fit = lmer("y ~ x + (x|g)", slopes)
    new = slopes.iloc[[2, 6, 2]]
    _, cov = fit.predict(new, re_form="~(1|g)", return_cov=True, return_type="tensor")
    expected = pd.DataFrame(sed(cov).numpy())
    _, actual = fit.predict(new, re_form="~(1|g)", return_sed=True)
    pd.testing.assert_frame_equal(actual, expected)
    output, covariance, pairwise = fit.predict(
        new, re_form="~(1|g)", return_cov=True, return_sed=True
    )
    pd.testing.assert_frame_equal(pairwise, expected)
    pd.testing.assert_frame_equal(covariance, pd.DataFrame(cov.numpy()))
    pd.testing.assert_frame_equal(output, fit.predict(new, re_form="~(1|g)"))
