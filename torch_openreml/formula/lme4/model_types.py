"""Presentation types for fitted formula models.

Classes:
    LmerSummary:
        Fit statistics and tables for display or further analysis.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class LmerSummary:
    """Store a printable REML summary and its component tables.

    Use :meth:`~torch_openreml.formula.lme4.FittedLmerModel.summary` to construct
    this object. Use ``print(report)`` to display the summary and
    ``report.fixed_effects`` to access the coefficient table. All identifiers
    are ordinary columns. You can export any table with ``index=False``.

    Attributes:
        formula (str): Original model formula.
        fixed_effects (pandas.DataFrame): ``Coefficient``, ``Estimate``,
            ``Std. Error`` and ``t value`` for each retained coefficient.
        random_effects (dict): One table of predicted random effects per
            grouping expression, as returned by
            :meth:`~torch_openreml.formula.lme4.FittedLmerModel.ranef`. For example,
            ``report.random_effects["gen"]`` gives the individual genotype
            predictions omitted from the printed summary.
        variance_components (pandas.DataFrame): ``Group``, ``Name``,
            ``Variance`` and ``Std. Dev.``, including the residual variance.
        correlations (pandas.DataFrame): ``Group``, ``var1``, ``var2`` and
            ``Correlation`` for pairs of coefficients in the same block.
        scaled_residuals (pandas.DataFrame): Minimum, quartiles and maximum
            of conditional residuals divided by the residual standard deviation.
        groups (dict): Number of distinct groups in the retained training
            rows for each grouping expression.
        fit_statistics (dict): ``observations`` counts retained rows and
            ``omitted`` counts excluded rows. The other keys are
            ``fixed_coefficients``, ``random_coefficients``,
            ``variance_parameters`` and ``restricted_log_likelihood``.
        convergence (dict): Last numerical ``method``, ``converged`` flag
            and number of ``iterations``.
    """

    formula: str
    fixed_effects: pd.DataFrame
    random_effects: dict[str, pd.DataFrame]
    variance_components: pd.DataFrame
    correlations: pd.DataFrame
    scaled_residuals: pd.DataFrame
    groups: dict
    fit_statistics: dict
    convergence: dict

    def __str__(self):
        lines = ["Linear mixed model fitted by AI-REML", self.formula, ""]
        for info in (self.fit_statistics, self.convergence):
            lines.extend(f"{name.replace('_', ' ').capitalize():<28} {v}" for name, v in info.items())
        if self.groups:
            lines.append("Groups  " + ", ".join(f"{g} ({n})" for g, n in self.groups.items()))
        lines.extend(["", "Scaled residuals", self.scaled_residuals.to_string(index=False)])
        lines.extend(["", "Variance components", self.variance_components.fillna("").to_string(index=False)])
        if not self.correlations.empty:
            lines.extend(["", "Correlations", self.correlations.to_string(index=False)])
        if not self.fixed_effects.empty:
            lines.extend(["", "Fixed effects", self.fixed_effects.to_string(index=False)])
        return "\n".join(lines)

    def __repr__(self):
        return str(self)
