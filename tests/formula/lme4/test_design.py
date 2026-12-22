import pandas as pd
import pytest
import torch

from torch_openreml import LmerModel


def test_factor_order_interaction_and_encoding(slopes):
    slopes["f"] = pd.Categorical(["a", "b"] * 20, categories=["b", "a", "unused"])
    d = LmerModel("y ~ x*f + (x | g)").build(slopes)
    assert d.fixed_info.column_names == ("(Intercept)", "x", "fa", "x:fa")
    assert d.fixed_info.term_slices["x:f"] == slice(3, 4)
    assert d.X[:2].tolist() == [[1, -2, 1, -2], [1, -1, 0, 0]]
    assert d.Z_terms["re_0"].shape == (40, 16)
    assert d.Z_terms["re_0"][5, [1, 9]].tolist() == [1, -2]
    g = d.G_terms["re_0"](torch.tensor([2.0, 1.0, 3.0]))
    torch.testing.assert_close(g, torch.kron(torch.tensor([[4.0, 2.0], [2.0, 10.0]]), torch.eye(8)))


def test_factor_interaction_and_no_intercept(slopes):
    slopes["f"] = ["A", "B"] * 20
    slopes["h"] = ["a", "a", "b", "b"] * 10
    d = LmerModel("y ~ 0 + f:h + (1|g)").build(slopes)
    assert d.fixed_info.column_names == ("fA:ha", "fB:ha", "fA:hb", "fB:hb")
    torch.testing.assert_close(d.X[:4], torch.eye(4, dtype=d.X.dtype))
    model = LmerModel("y ~ f:h")
    with pytest.warns(RuntimeWarning, match="Rank-deficient.*fB:hb"):
        other = model.build(slopes)
    assert other.fixed_info.dropped_columns == ("fB:hb",)
    assert other.X.shape == d.X.shape
    with pytest.raises(ValueError, match="rank=4, columns=5.*fB:hb"):
        model.build(slopes, rank_deficient="error")


def test_rank_checked_after_omissions(slopes):
    slopes["f"] = ["A", "B"] * 20
    slopes["h"] = ["a", "a", "b", "b"] * 10
    # All observations of B:b are omitted because the response is missing.
    slopes["y"] = [None if i % 4 == 3 else y for i, y in enumerate(slopes["y"])]
    model = LmerModel("y ~ f*h + (1|g)")
    with pytest.raises(ValueError, match="rank=3, columns=4.*fB:hb"):
        model.build(slopes, rank_deficient="error")
    with pytest.warns(RuntimeWarning, match="fB:hb"):
        design = model.build(slopes)
    assert design.X.shape == (30, 3)
    assert design.fixed_info.column_names == ("(Intercept)", "fB", "hb")
    assert design.fixed_info.term_slices["f:h"] == slice(3, 3)


def test_nested_observed_levels_and_shared_mask(slopes):
    slopes["h"] = ["a", "b"] * 20
    slopes.loc[slopes.g == 1, "h"] = "a"
    slopes.loc[52, "x"] = float("nan")
    slopes.loc[58, "h"] = None
    slopes["unused"] = None
    d = LmerModel("y ~ x + (1|g/h)").build(slopes)
    assert d.dropped_positions == (2, 8)
    assert d.X.shape == (38, 2)
    assert [z.shape for z in d.Z_terms.values()] == [(38, 8), (38, 15)]
    assert d.random_info[1].group_levels.query("g == 1 and h == 'b'").empty


def test_numeric_slopes_only_for_double_bars(slopes):
    slopes["f"] = ["a", "b"] * 20
    with pytest.raises(ValueError, match="numeric slopes"):
        LmerModel("y ~ x + (f||g)").build(slopes)


@pytest.mark.parametrize("formula", ["y ~ x + (1|missing)", "y ~ missing", "missing ~ x"])
def test_missing_column(formula, slopes):
    with pytest.raises(ValueError, match="Missing columns"):
        LmerModel(formula).build(slopes)


def test_no_intercept_treatment_and_slope_design(slopes):
    slopes["f"] = ["b", "a"] * 20
    design = LmerModel("y ~ f - 1 + (x - 1 | g)").build(slopes)
    assert design.fixed_info.column_names == ("fa", "fb")
    assert design.X[:2].tolist() == [[0, 1], [1, 0]]
    assert design.random_info[0].coefficients.column_names == ("x",)
    torch.testing.assert_close(
        design.Z_terms["re_0"].sum(1), torch.tensor(slopes.x.tolist(), dtype=design.y.dtype)
    )
