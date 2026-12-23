import pandas as pd
import pytest
import torch

from torch_openreml import lmer
from torch_openreml.example_data import john_alpha


@pytest.mark.parametrize("term", ["(1+x|g)", "(1+x||g)", "(1|g)+(0+x|g)"])
def test_partial_and_full_prediction(slopes, term):
    m = lmer("y ~ x + " + term, slopes)
    rows = slopes.iloc[[1, 6, 1, 0]].drop(columns="y")
    predicted = m.predict(rows)
    assert predicted.columns.tolist() == ["predicted"]
    assert predicted.index.tolist() == [0, 1, 2, 3]
    assert predicted["predicted"].tolist() == pytest.approx(
        m.fitted()["fitted"].iloc[[1, 6, 1, 0]].tolist()
    )
    assert (m.residuals()["residual"] + m.fitted()["fitted"]).tolist() == pytest.approx(
        slopes.y.tolist()
    )
    base = m.predict(rows[["x"]], re_form="~0")["predicted"]
    intercept = m.predict(rows, re_form="~(1|g)")["predicted"]
    slope = m.predict(rows, re_form="~(0+x|g)")["predicted"]
    assert (intercept + slope - base).tolist() == pytest.approx(m.predict(rows)["predicted"].tolist())
    assert (intercept - base).tolist() == pytest.approx(
        rows.merge(m.ranef()["g"], on="g", how="left")["(Intercept)"].tolist()
    )
    torch.testing.assert_close(m.reml.predict(), m.predict(return_type="tensor"))


def test_unseen_group_is_local_to_selected_block():
    m = lmer("yield~rep+(1|gen)+(1|rep:block)", john_alpha)
    new = pd.DataFrame({"rep": ["R3"], "block": ["B1"], "gen": ["G99"]})
    with pytest.raises(ValueError, match="G99"):
        m.predict(new)
    assert m.predict(new, allow_new_levels=True).equals(m.predict(new, re_form="~(1|rep:block)"))
    assert m.predict(new, re_form="~0")["predicted"].iloc[0] == pytest.approx(4.51825 - 0.41404581)
    new["rep"] = "R9"
    with pytest.raises(ValueError, match="R9"):
        m.predict(new, allow_new_levels=True)


def test_frozen_factor_encoding_and_subsets(slopes):
    slopes["f"] = pd.Categorical(["b", "a"] * 20, categories=["b", "a"])
    m = lmer("y ~ f*x + (1|g)", slopes)
    new = slopes.iloc[[1]].copy()
    new["f"] = new.f.cat.reorder_categories(["a", "b"])
    assert m.predict(new)["predicted"].iloc[0] == pytest.approx(m.fitted()["fitted"].iloc[1])
    with pytest.raises(ValueError, match="Missing columns"):
        m.predict(new.drop(columns="g"))
    with pytest.raises(ValueError, match="absent"):
        m.predict(new, re_form="~(1|h)")
    with pytest.raises(ValueError, match="re_form"):
        m.predict(new, re_form="~x")


def test_nesting_predicts_known_parent_for_unknown_child():
    fit = lmer("yield ~ 1 + (1 | rep/block)", john_alpha)
    new = pd.DataFrame({"rep": ["R3"], "block": ["B99"]})
    parent = fit.predict(new[["rep"]], re_form="~(1|rep)")
    assert fit.predict(new, allow_new_levels=True).equals(parent)
    with pytest.raises(ValueError, match="rep:block"):
        fit.predict(new)
    assert fit.predict(john_alpha)["predicted"].tolist() == pytest.approx(
        fit.fitted()["fitted"].tolist()
    )


def test_rank_deficient_design_reuses_retained_columns(slopes):
    slopes["duplicate"] = slopes.x
    with pytest.warns(RuntimeWarning, match="duplicate"):
        fit = lmer("y ~ x + duplicate + (1|g)", slopes, rank_deficient="drop")
    reduced = lmer("y ~ x + (1|g)", slopes)
    new = slopes[["x", "g"]].take([3, 7, 1])
    torch.testing.assert_close(
        fit.predict(new, return_type="tensor"), reduced.predict(new, return_type="tensor")
    )
    assert fit.predict(slopes.drop(columns="duplicate"))["predicted"].tolist() == pytest.approx(
        fit.fitted()["fitted"].tolist()
    )


def test_input_index_labels_do_not_affect_fit_or_row_positions(slopes):
    slopes.loc[53, "x"] = None
    clean = slopes.reset_index(drop=True)
    slopes.index = pd.Index(["repeated"] * len(slopes), name="g")
    model = lmer("y ~ x + (1|g)", slopes)
    ref = lmer("y ~ x + (1|g)", clean)
    assert model.design.dropped_positions == (3,)
    assert model.design.row_positions == tuple(i for i in range(40) if i != 3)
    for table, value in [
        (model.fitted(), "fitted"),
        (model.residuals(), "residual"),
        (model.predict(), "predicted"),
    ]:
        assert table.columns.tolist() == [value]
        assert table.index.tolist() == list(range(len(model.design.row_positions)))
    new = slopes.iloc[[1, 2, 0]]
    assert model.predict(new).index.tolist() == [0, 1, 2]
    pd.testing.assert_frame_equal(model.predict(new), ref.predict(new.reset_index(drop=True)))
    pd.testing.assert_frame_equal(model.ranef()["g"], ref.ranef()["g"])


def test_hierarchical_row_labels_never_supply_or_align_model_variables():
    data = john_alpha.copy()
    data["rep"] = pd.Categorical(data["rep"], categories=["R3", "R1", "R2"])
    formula = "yield ~ rep + (1|gen) + (1|rep:block)"
    ref = lmer(formula, data)
    # These names collide with both the fixed and random model variables.
    data.index = pd.MultiIndex.from_tuples(
        [("R2", "B6", "G02"), ("R1", "B1", "G01")] * 36,
        names=["rep", "block", "gen"],
    )
    fit = lmer(formula, data)
    torch.testing.assert_close(fit.design.X, ref.design.X)
    torch.testing.assert_close(fit.design.Z_terms, ref.design.Z_terms)
    pd.testing.assert_frame_equal(fit.summary().fixed_effects, ref.summary().fixed_effects)
    pd.testing.assert_frame_equal(fit.summary().scaled_residuals, ref.summary().scaled_residuals)
    pd.testing.assert_frame_equal(fit.ranef()["rep:block"], ref.ranef()["rep:block"])
    rows = [13, 3, 3, 0]
    new = data.take(rows)
    pd.testing.assert_frame_equal(fit.predict(new), ref.predict(john_alpha.take(rows)))
    with pytest.raises(ValueError, match="Missing columns.*gen"):
        fit.predict(new.drop(columns="gen"))
    with pytest.raises(ValueError, match="Missing columns.*rep"):
        lmer(formula, data.drop(columns="rep"))
