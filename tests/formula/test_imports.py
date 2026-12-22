import torch_openreml
from torch_openreml import formula
from torch_openreml.formula import lme4


def test_top_level_lme4_exports():
    assert torch_openreml.lmer is lme4.lmer
    assert torch_openreml.LmerModel is lme4.LmerModel


def test_original_formula_exports():
    for name in (
        "DesignInfo",
        "FittedLmerModel",
        "FormulaSpec",
        "LmerModel",
        "LmerSummary",
        "ModelDesign",
        "RandomDesignInfo",
        "lmer",
        "parse_formula",
    ):
        assert getattr(formula, name) is getattr(lme4, name)
