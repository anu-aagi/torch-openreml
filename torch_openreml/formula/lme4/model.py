"""Fit Gaussian linear mixed models and report estimates by formula term.

:func:`~torch_openreml.lmer` combines formula parsing, design construction
and AI-REML estimation. The fitted object keeps the design metadata needed
to present names and encode new observations.

Classes:
    LmerModel:
        A parsed formula that can be applied to several datasets.

The fitted class lives in :mod:`torch_openreml.formula.lme4.fitted_model`.
The printable summary lives in :mod:`torch_openreml.formula.lme4.model_types`.
"""

import warnings

import torch

from torch_openreml.mixed_model_reml import MixedModelREML
from torch_openreml.formula.lme4.design import ModelDesign
from torch_openreml.formula.lme4.fitted_model import FittedLmerModel
from torch_openreml.formula.lme4.parser import parse_formula


class LmerModel:
    """Parse a formula once and build or fit models on different datasets.

    Each call to :meth:`build` or :meth:`fit` learns factor levels and
    contrasts from the supplied data. To reuse a fitted model's levels,
    contrasts and estimates for new observations, call
    :meth:`~torch_openreml.formula.lme4.FittedLmerModel.predict`.

    Attributes:
        spec (FormulaSpec): Parsed response, fixed effects and random blocks.
    """

    def __init__(self, formula):
        """Initialise a reusable model specification.

        Args:
            formula (str): Two-sided formula accepted by
                :func:`~torch_openreml.formula.lme4.parse_formula`.

        Raises:
            TypeError: If ``formula`` is not a string.
            ValueError: If the formula is invalid or uses unsupported syntax.

        Example:

        .. jupyter-execute::

            from torch_openreml import LmerModel
            from torch_openreml.example_data import john_alpha

            model = LmerModel("yield ~ rep + (1 | gen) + (1 | rep:block)")
            design = model.build(john_alpha)
            fit = model.fit(john_alpha)
            fit.summary()
        """
        self.spec = parse_formula(formula)

    def build(self, data, *, dtype=torch.float64, device="cpu", rank_deficient="drop"):
        """Build the design matrices and covariances before fitting the model.

        Use ``design.X`` to inspect the fixed-effect design and
        ``design.fixed_info.column_names`` to see what each column
        represents. Each row corresponds to one observation in ``design.y``.

        Args:
            data (pandas.DataFrame): Include one column for each variable
                named in the formula. Columns may appear in any order.
                Rows with missing model values are omitted from every
                design matrix. The remaining rows keep their original
                order. The pandas index is ignored.
            dtype (torch.dtype, optional): ``torch.float64`` (default) or
                ``torch.float32``.
            device (str or torch.device, optional): Tensor device. Defaults
                to ``"cpu"``.
            rank_deficient (str, optional): By default, ``"drop"`` removes
                redundant fixed-effect columns from left to right with a
                warning and records their names in
                ``fixed_info.dropped_columns``. Use ``"error"`` to stop if a
                fixed-effect column is a linear combination of other columns.

        Returns:
            ModelDesign: The response, design matrices, covariances and
            a record of which rows the model used or skipped.

        Raises:
            TypeError: If the frame or response has the wrong type.
            ValueError: If the design or rank policy is invalid, including
                rank deficiency under ``rank_deficient="error"``. See
                :meth:`~torch_openreml.formula.lme4.ModelDesign.build`.

        Warns:
            RuntimeWarning: If redundant fixed-effect columns are dropped.
        """
        return ModelDesign.build(self.spec, data, dtype=dtype, device=device, rank_deficient=rank_deficient)

    def fit(self, data, *, method="auto", dtype=torch.float64, device="cpu", init_values=None, rank_deficient="drop", **options):
        """Build the design matrices and fit the model by REML.

        Args:
            data (pandas.DataFrame): One row per observation. The formula
                selects the response, predictors and grouping columns by
                name. The fit skips rows with missing model values, preserves
                the order of the remaining rows and ignores the pandas index.
            method (str, CForm or Marginal, optional): Numerical backend.
                ``"auto"`` (default) selects a suitable method. Supply
                ``"cform"``, ``"marginal"`` or a configured backend to choose one.
            dtype (torch.dtype, optional): ``torch.float64`` (default) or
                ``torch.float32``.
            device (str or torch.device, optional): Tensor device. Defaults
                to ``"cpu"``.
            init_values (torch.Tensor, sequence or dict, optional): Initial
                values before parameter transforms, in the order given by
                ``reml.V.free_param_names`` on the estimator. A dict
                must map every free parameter name to a one-dimensional
                tensor of the same dtype and device. Defaults to the
                covariance objects' initial values.
            rank_deficient (str, optional): By default, ``"drop"`` removes
                redundant columns with a warning. Use ``"error"`` to stop
                fitting if the model cannot estimate all fixed effects
                separately. See :meth:`build`.
            **options: Additional keyword arguments passed to
                :meth:`~torch_openreml.MixedModelREML.optimize`.

        Returns:
            FittedLmerModel: Fitted estimator and the encodings learned on ``data``.

        Raises:
            TypeError: If the data or response has the wrong type.
            ValueError: If :meth:`build` rejects the design or ``max_iter``
                is less than one.

        Warns:
            RuntimeWarning: If fixed columns are dropped or the optimiser
                fails to converge. If the optimiser reaches its iteration
                limit, the results use the estimates from the last iteration.
        """
        design = self.build(data, dtype=dtype, device=device, rank_deficient=rank_deficient)
        terms = {k: (z, design.G_terms[k]) for k, z in design.Z_terms.items()}
        reml = MixedModelREML(**terms, R=design.R, method=method)
        if options.get("max_iter", 200) < 1:
            raise ValueError("max_iter must be positive")
        if init_values is None or isinstance(init_values, dict):
            init_values = reml.V.build_params(init_values, include_fixed=False, trans=False)
        init_values = torch.as_tensor(init_values, dtype=dtype, device=device)
        reml.optimize(design.y, design.X, init_values=init_values, **options)
        if not reml.is_converged():
            warnings.warn("REML did not converge. Results use the last iterate.", RuntimeWarning, stacklevel=2)
        return FittedLmerModel(design, reml)


def lmer(formula, data, *, method="auto", dtype=torch.float64, device="cpu", rank_deficient="drop", **options):
    r"""Fit a Gaussian linear mixed model by restricted maximum likelihood (REML).

    For example, ``y ~ x + (1 | g)`` fits a common slope for ``x`` and
    allows the intercept to vary by group ``g``. After fitting, use
    ``fit.fixef()`` for the population coefficients, ``fit.ranef()`` for
    the group deviations and ``fit.predict()`` for fitted values.

    The model assumes that the random effects in different terms and
    the residuals are mutually independent.

    .. math::

        \symbf{y} = \symbf{X}\boldsymbol{\beta}
          + \sum_i \symbf{Z}_i\symbf{u}_i + \boldsymbol{\epsilon},
        \qquad
        \symbf{u}_i \sim N(\symbf{0},\symbf{G}_i),\qquad
        \boldsymbol{\epsilon} \sim N(\symbf{0},\sigma_e^2\symbf{I}).

    The model includes an intercept by default. Use ``0 + x`` to omit it, ``a:b`` for an
    interaction and ``a*b`` for both main effects and their interaction.
    Numeric predictors are continuous. Strings, booleans and unordered
    pandas categoricals are factors. To choose a reference level for a
    main effect with an intercept, list it first in ``categories`` and
    leave ``ordered=False``. Only levels present after row omissions
    are used. Ordered categorical predictors are unsupported.

    * ``(1 | g)`` fits a random intercept. Separate terms such as
      ``(1 | g) + (1 | h)`` define independent blocks.
    * ``(x | g)`` fits a correlated intercept and slope. Use ``(0 + x | g)``
      for the slope alone or ``(x || g)`` for independent numeric effects.
      Write ``x + (x | g)`` to include a population slope as well.
    * ``us(x | g)`` is equivalent to ``(x | g)``. The tag ``diag(x | g)``
      sets correlations to zero and allows factor predictors.
    * ``cs(0 + f | g)`` fits a common correlation and ``ar1(0 + f | g)``
      uses lag in coefficient order. Both require at least two columns.
      By default, ``cs`` and ``diag`` estimate separate variances for each
      coefficient. Use ``hom=TRUE`` to share one variance. For ``ar1``, a
      common variance is the default. Use ``hom=FALSE`` for separate variances.
    * ``(1 | g/h)`` expands to ``(1 | g) + (1 | g:h)``. Numeric group
      identifiers are treated as levels.

    See :func:`~torch_openreml.formula.lme4.parse_formula` for the grammar and
    :class:`~torch_openreml.formula.lme4.ModelDesign` for the covariance construction.

    Args:
        formula (str): Two-sided formula with one numeric response.
        data (pandas.DataFrame): One row per observation. Supply every
            formula variable as a named column, in any order. The model
            ignores the pandas index and any extra columns. It omits rows
            with missing values in formula variables and preserves the
            order of the remaining rows.
        method (str, CForm or Marginal, optional): ``"auto"`` (default)
            tries CForm for models with random effects and falls back to
            Marginal if needed. Models without random effects use Marginal. Choose
            ``"cform"``, ``"marginal"`` or a configured backend to override it.
        dtype (torch.dtype, optional): ``torch.float64`` (default) or
            ``torch.float32``.
        device (str or torch.device, optional): Tensor device. Defaults
            to ``"cpu"``.
        rank_deficient (str, optional): If the model cannot estimate all
            fixed effects separately, for example because two predictors
            are identical, ``"drop"`` (default) keeps the first independent
            columns and removes redundant ones with a warning. Their names are
            listed in ``fit.fixed_info.dropped_columns``. Use ``"error"`` to
            raise a ``ValueError`` instead. Predictions for combinations
            absent from the training data can depend on which columns
            were dropped.
        **options: Keyword arguments to :meth:`~torch_openreml.LmerModel.fit`.
            These include ``init_values`` on the free-parameter scale,
            ``max_iter`` (default 200) and ``verbose`` (default 0).

    Returns:
        FittedLmerModel: Named estimates, summary and predictions. Access
        the :class:`~torch_openreml.MixedModelREML` estimator via ``fit.reml``.
        Use ``fit.design.row_positions`` to see which rows the fit used
        and ``fit.design.dropped_positions`` to see which rows it skipped.

    Raises:
        TypeError: If the formula, data or response has the wrong type.
        ValueError: If the formula is invalid, columns are missing or
            duplicated, the rank policy is invalid, the fixed design is
            rank deficient under ``rank_deficient="error"``, data are
            insufficient or ``max_iter`` is less than one.

    Warns:
        RuntimeWarning: If redundant fixed columns are dropped or fitting
            stops without convergence. Check ``fit.is_converged()`` before
            interpreting the estimates from the final iteration.

    Example:

    .. jupyter-execute::

        from torch_openreml import lmer
        from torch_openreml.example_data import john_alpha

        fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
        fit.summary()

    .. jupyter-execute::

        fit.ranef()["gen"].head()

    .. jupyter-execute::

        fit.predict(john_alpha.head(3))
    """
    return LmerModel(formula).fit(data, method=method, dtype=dtype, device=device, rank_deficient=rank_deficient, **options)
