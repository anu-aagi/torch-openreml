"""Fit Gaussian linear mixed models using lme4-style formulas.

Use :func:`~torch_openreml.lmer` to fit a model in one call or
:class:`~torch_openreml.LmerModel` to inspect the design before fitting.
The numerical estimator is :class:`~torch_openreml.MixedModelREML`.

Supply a DataFrame with one row per observation and one column per
variable. The formula uses column names, so the columns can appear in
any order. The model ignores the pandas index.

Fitting skips rows with missing values in the formula variables and
keeps the other rows in their original order. When you predict for
new data, you get one prediction per row, including repeated rows.

Functions:
    lmer:
        Fit a model by restricted maximum likelihood (REML).
    parse_formula:
        Expand a formula without reading data or evaluating expressions.

Classes:
    LmerModel:
        Reusable model specification.
    FittedLmerModel:
        Estimates, diagnostics and predictions from a fitted model.
    LmerSummary:
        Printable fit statistics and tables with identifiers in columns.
    FormulaSpec:
        Response, fixed effects and random terms after parsing.
    ModelDesign:
        Design matrices, covariances and the rows used for fitting.
    DesignInfo:
        Factor levels and coefficient encodings for a design matrix.
    RandomDesignInfo:
        Group levels and coefficient encodings for a random term.
"""

from torch_openreml.formula.lme4.design import DesignInfo, ModelDesign, RandomDesignInfo
from torch_openreml.formula.lme4.fitted_model import FittedLmerModel
from torch_openreml.formula.lme4.model import LmerModel, lmer
from torch_openreml.formula.lme4.model_types import LmerSummary
from torch_openreml.formula.lme4.parser import parse_formula
from torch_openreml.formula.lme4.parser_types import FormulaSpec
