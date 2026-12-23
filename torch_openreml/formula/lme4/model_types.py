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
    """

    formula: str
    """Original model formula.

    .. jupyter-execute::

        from torch_openreml import lmer
        from torch_openreml.example_data import john_alpha

        fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
        report = fit.summary()
        report.formula
    """

    fixed_effects: pd.DataFrame
    """``Coefficient``, ``Estimate``, standard error and ``t value`` for
    each retained coefficient.

    The standard-error column is named ``Std. Error``.

    .. jupyter-execute::

        report.fixed_effects
    """

    random_effects: dict[str, pd.DataFrame]
    """One table of predicted random effects per grouping expression, as
    returned by :meth:`~torch_openreml.formula.lme4.FittedLmerModel.ranef`.
    For example, ``report.random_effects["gen"]`` gives the individual
    genotype predictions omitted from the printed summary.

    .. jupyter-execute::

        report.random_effects["gen"].head()
    """

    variance_components: pd.DataFrame
    """``Group``, ``Name``, ``Variance`` and standard deviation, including
    the residual variance.

    The standard-deviation column is named ``Std. Dev.``.

    .. jupyter-execute::

        report.variance_components
    """

    correlations: pd.DataFrame
    """``Group``, ``var1``, ``var2`` and ``Correlation`` for pairs of
    coefficients in the same block.

    .. jupyter-execute::

        report.correlations
    """

    scaled_residuals: pd.DataFrame
    """Minimum, quartiles and maximum of conditional residuals divided by
    the residual standard deviation.

    .. jupyter-execute::

        report.scaled_residuals
    """

    groups: dict
    """Number of distinct groups in the retained training rows for each
    grouping expression.

    .. jupyter-execute::

        report.groups
    """

    fit_statistics: dict
    """``observations`` counts retained rows and ``omitted`` counts excluded
    rows. The other keys are ``fixed_coefficients``,
    ``random_coefficients``, ``variance_parameters`` and
    ``restricted_log_likelihood``.

    .. jupyter-execute::

        report.fit_statistics
    """

    convergence: dict
    """Last numerical ``method``, ``converged`` flag and number of
    ``iterations``.

    .. jupyter-execute::

        report.convergence
    """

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
