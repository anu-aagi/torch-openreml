"""Numerical references from R lme4 1.1-37 with REML=TRUE."""

import pytest
import torch

from torch_openreml import LmerModel, MixedModelREML, lmer
from torch_openreml.example_data import john_alpha


def test_john_alpha_lme4():
    m = lmer("yield ~ rep + (1|gen) + (1|rep:block)", john_alpha)
    assert isinstance(m.reml, MixedModelREML)
    assert m.is_converged()
    s = m.summary()
    assert m.fixef()["Coefficient"].tolist() == ["(Intercept)", "repR2", "repR3"]
    assert m.fixef()["Estimate"].tolist() == pytest.approx([4.51824999, 0.29784586, -0.41404581])
    assert s.fixed_effects["Std. Error"].tolist() == pytest.approx(
        [0.14511383, 0.17380317, 0.17380317], abs=2e-6
    )
    assert m.varcorr().vcov.tolist() == pytest.approx([0.14290209, 0.07021834, 0.08161713], abs=2e-6)
    assert s.fit_statistics["restricted_log_likelihood"] == pytest.approx(-46.596908685)
    assert s.groups == {"gen": 24, "rep:block": 18}
    assert m.ranef()["gen"].query("gen == 'G01'")["(Intercept)"].item() == pytest.approx(
        0.5011838, abs=3e-6
    )
    assert m.ranef()["rep:block"].query("rep == 'R1' and block == 'B1'")[
        "(Intercept)"
    ].item() == pytest.approx(0.12313625, abs=3e-6)
    assert m.fitted()["fitted"].iloc[:3].tolist() == pytest.approx([4.44495169, 4.64751195, 5.11633625])
    assert "repR2" in str(s) and "rep:block" in repr(s)


@pytest.mark.parametrize(
    "term, expected, ll, first",
    [
        ("(x|g)", [2.71940355, 0.72566555, -1.07371285, 0.1163351], -45.34163513, 3.55028849),
        ("(x||g)", [2.71937133, 0.72568261, 0.1163357], -48.29653106, 3.52745544),
        ("(0+x|g)", [0.41865621, 3.18659742], -82.91136188, 1.39701549),
    ],
)
def test_slopes_lme4(slopes, term, expected, ll, first):
    m = LmerModel("y ~ x + " + term).fit(slopes)
    assert m.fixef()["Estimate"].tolist() == pytest.approx([3.44505398, 1.32510365])
    assert m.varcorr().vcov.tolist() == pytest.approx(expected, abs=0.0002)
    assert m.summary().fit_statistics["restricted_log_likelihood"] == pytest.approx(ll)
    assert m.fitted()["fitted"].iloc[0] == pytest.approx(first, abs=0.0001)
    if term == "(x|g)":
        assert m.summary().correlations.Correlation.iloc[0] == pytest.approx(-0.76433, abs=0.0001)
    else:
        assert m.summary().correlations.empty
    assert m.ranef()["g"].columns.tolist() == (["g", "x"] if "0+" in term else ["g", "(Intercept)", "x"])


def test_fixed_only_and_zero_fixed(slopes):
    fixed = lmer("y ~ x", slopes)
    assert fixed.ranef() == {}
    assert fixed.summary().convergence["method"] == "marginal"
    assert fixed.predict().equals(fixed.predict(slopes))
    random = lmer("y ~ 0 + (1|g)", slopes)
    assert random.summary().fixed_effects.empty
    assert (random.predict(re_form="~0")["predicted"] == 0).all()


def test_rank_deficient_fit_defaults_to_drop_and_can_error(slopes):
    slopes["twice"] = 2 * slopes["x"]
    formula = "y ~ twice + x + (1|g)"
    with pytest.raises(ValueError, match=r"rank=2, columns=3.*\['x'\].*rank_deficient='drop'"):
        lmer(formula, slopes, rank_deficient="error")
    with pytest.warns(RuntimeWarning, match="Dropping columns"):
        fit = lmer(formula, slopes)
    assert fit.fixed_info.dropped_columns == ("x",)
    assert fit.fixef()["Coefficient"].tolist() == ["(Intercept)", "twice"]
    assert fit.summary().fit_statistics["fixed_coefficients"] == 2


@pytest.mark.parametrize("formula", ["y ~ x + (1|g)", "y ~ 0 + (1|g)"])
def test_invalid_rank_policy_rejected_even_when_no_columns_need_dropping(slopes, formula):
    with pytest.raises(ValueError, match="rank_deficient.*error.*drop"):
        lmer(formula, slopes, rank_deficient="warn")


def test_options(slopes):
    with pytest.warns(RuntimeWarning, match="did not converge"):
        m = lmer(
            "y~x+(1|g)",
            slopes,
            method="marginal",
            dtype=torch.float32,
            max_iter=1,
            init_values=[0.1, 0.2],
        )
    assert m.reml.history["method"] == ["marginal"]
    assert not m.is_converged()
    assert m.predict(slopes, return_type="tensor").dtype == torch.float32


def test_summary_tables_and_mask(slopes):
    slopes.loc[53, "x"] = None
    m = lmer("y ~ x + (x | g)", slopes)
    summary = m.summary()
    assert summary.fit_statistics["omitted"] == 1
    assert 3 not in m.design.row_positions
    assert len(m.fitted()) == len(m.residuals()) == len(m.design.row_positions)
    expected = m.residuals()["residual"].median() / m.varcorr().sdcor.iloc[-1]
    assert summary.scaled_residuals["Median"].item() == pytest.approx(expected)
    assert summary.random_effects["g"].equals(m.ranef()["g"])
    assert "Scaled residuals" in str(summary)


def test_identifiers_survive_csv_export_without_index(slopes):
    from io import StringIO
    import pandas as pd

    m = lmer("y ~ x + (x|g)", slopes)
    s = m.summary()
    names = ["(Intercept)", "x"]
    assert m.fixef().columns.tolist() == ["Coefficient", "Estimate"]
    assert s.fixed_effects["Coefficient"].tolist() == names
    assert s.scaled_residuals.columns.tolist() == ["Min", "1Q", "Median", "3Q", "Max"]
    assert m.vcov()["Coefficient"].tolist() == names
    torch.testing.assert_close(torch.tensor(m.vcov()[names].to_numpy()), m.reml.cov_blue())
    assert s.random_effects["g"]["g"].tolist() == list(range(1, 9))
    for table in (
        m.fixef(),
        m.vcov(),
        m.varcorr(),
        s.fixed_effects,
        s.scaled_residuals,
        s.variance_components,
        s.correlations,
        s.random_effects["g"],
        m.fitted(),
        m.residuals(),
        m.predict(),
    ):
        assert isinstance(table.index, pd.RangeIndex)
        saved = pd.read_csv(StringIO(table.to_csv(index=False)))
        pd.testing.assert_frame_equal(saved, table, check_dtype=False)


def test_group_columns_for_composite_terms():
    fit = lmer("yield ~ rep + (1|gen) + (1|rep:block)", john_alpha)
    blocks = fit.ranef()["rep:block"]
    assert blocks.columns.tolist() == ["rep", "block", "(Intercept)"]
    assert len(blocks.drop_duplicates(["rep", "block"])) == 18
