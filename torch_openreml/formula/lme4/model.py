"""Fit Gaussian linear mixed models and report estimates by formula term.

:func:`~torch_openreml.lmer` combines formula parsing, design construction
and AI-REML estimation. The fitted object keeps the design metadata needed
to present names and encode new observations.

Classes:
    LmerModel:
        A parsed formula that can be applied to several datasets.
    FittedLmerModel:
        A fitted estimator with named estimates and predictions.

The printable summary lives in :mod:`torch_openreml.formula.lme4.model_types`.
"""

from functools import cached_property
from math import log, pi
import warnings

import pandas as pd
import torch

from torch_openreml.mixed_model_reml import MixedModelREML
from torch_openreml.formula.lme4.design import ModelDesign
from torch_openreml.formula.lme4.model_types import LmerSummary
from torch_openreml.formula.lme4.parser import parse_formula
from torch_openreml.formula.lme4.prediction import predict_values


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
            print(design.fixed_info.column_names)

        .. jupyter-execute::

            print({k: z.shape for k, z in design.Z_terms.items()})

        .. jupyter-execute::

            fit = model.fit(john_alpha)
            print(fit.is_converged())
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
        print(fit.summary())

    .. jupyter-execute::

        print(fit.ranef()["gen"].head())

    .. jupyter-execute::

        fit.predict(john_alpha.head(3))
    """
    return LmerModel(formula).fit(data, method=method, dtype=dtype, device=device, rank_deficient=rank_deficient, **options)


class FittedLmerModel:
    """Access named estimates and predictions from a fitted formula model.

    Use :func:`~torch_openreml.lmer` or :meth:`~torch_openreml.LmerModel.fit`
    to obtain a fit. Estimates are cached on first use. Create a new fit
    when changing training data or covariance parameters.

    Result tables store identifiers in columns and ignore the pandas index.
    In fitted values, residuals and predictions, ``row`` gives the original
    zero-based position in the relevant input DataFrame. For example, if
    fitting skips the second of three rows, the training results have
    ``row`` values ``[0, 2]``.

    Attributes:
        design (ModelDesign): Training tensors, covariance objects and row positions.
        reml (MixedModelREML): Fitted numerical estimator and iteration history.
        formula (str): Original two-sided formula.
        fixed_info (DesignInfo): Retained fixed-effect encoding.
        random_info (tuple): Group levels and encodings for each random block.
    """

    def __init__(self, design, reml):
        """Associate an optimised estimator with its training design.

        Args:
            design (ModelDesign): The design used for estimation.
            reml (MixedModelREML): Estimator fitted with the same block IDs
                and coefficient order as ``design``.
        """
        self.design = design
        self.reml = reml
        self.formula = design.spec.formula
        self.fixed_info = design.fixed_info
        self.random_info = design.random_info

    @cached_property
    def _beta(self):
        return self.reml.blue()

    @cached_property
    def _blocks(self):
        if not self.random_info:
            return {}
        blups = self.reml.blup_per_term()
        return {i.term_id: blups[i.term_id].reshape(-1, len(i.group_levels)).T for i in self.random_info}

    def fixef(self):
        r"""Return the best linear unbiased estimates (BLUEs) of the fixed effects.

        For example, in ``y ~ x + (1 | site)`` with numeric ``x``, the
        table gives the population intercept and the common slope for
        ``x``. Use :meth:`ranef` to see how each site's intercept differs
        from the population intercept.

        With fitted marginal covariance :math:`\widehat{\symbf{V}}`,
        :meth:`~torch_openreml.MixedModelREML.blue` computes

        .. math::

            \widehat{\boldsymbol{\beta}} =
            (\symbf{X}^{\top}\widehat{\symbf{V}}^{-1}\symbf{X})^{-1}
            \symbf{X}^{\top}\widehat{\symbf{V}}^{-1}\symbf{y}.

        Returns:
            pandas.DataFrame: One row per estimated coefficient. The
            ``Coefficient`` column gives its name and ``Estimate`` gives its
            value. Rows follow ``fixed_info.column_names``. See :meth:`summary`
            for standard errors.

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            fit.fixef()
        """
        return pd.DataFrame({"Coefficient": self.fixed_info.column_names, "Estimate": self._beta.cpu().numpy().copy()})

    def vcov(self):
        r"""Return the covariance matrix of the fitted fixed-effect coefficients.

        The diagonal gives the variance of each estimate. An off-diagonal
        entry gives the covariance between the estimates named by its
        row and column.

        .. math::

            \widehat{\operatorname{Var}}(\widehat{\boldsymbol{\beta}})
            = (\symbf{X}^{\top}\widehat{\symbf{V}}^{-1}\symbf{X})^{-1}.

        Returns:
            pandas.DataFrame: The first column identifies each row by
            coefficient name. It is called ``Coefficient``, with leading
            underscores added if that name is already in use. The remaining
            columns form the square covariance matrix. Both axes follow
            the order in :meth:`fixef`. For the numeric tensor, use
            :meth:`~torch_openreml.MixedModelREML.cov_blue`.
        """
        names = self.fixed_info.column_names
        table = pd.DataFrame(self.reml.cov_blue().cpu().numpy(), columns=names)
        label = "Coefficient"
        while label in names:
            label = "_" + label
        table.insert(0, label, names)
        return table

    def ranef(self):
        r"""Return the best linear unbiased predictors (BLUPs) of the random effects.

        For ``y ~ x + (1 | site)``, ``fit.ranef()["site"]`` gives one
        deviation per site. Add each deviation to the intercept from
        :meth:`fixef` to obtain that site's predicted intercept.

        For block :math:`i`, the fitted covariance and fixed-effect estimates
        give the predictor

        .. math::

            \widehat{\symbf{u}}_i = \widehat{\symbf{G}}_i
            \symbf{Z}_i^{\top}\widehat{\symbf{V}}^{-1}
            (\symbf{y} - \symbf{X}\widehat{\boldsymbol{\beta}}).

        Returns:
            dict: Each grouping expression maps to a pandas DataFrame with
            one row per observed group and one column per random coefficient.
            For example, ``fit.ranef()["rep:block"]`` identifies each group
            by the pair of values in ``rep`` and ``block``.
            Random terms with the same grouping expression share
            a table. A block ID prefix distinguishes duplicate coefficient
            names. A fixed-only model returns an empty dictionary.

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            print(fit.ranef()["gen"].head())

        .. jupyter-execute::

            print(fit.ranef()["rep:block"].head())
        """
        groups = {}
        for info in self.random_info:
            if info.group not in groups:
                groups[info.group] = info.group_levels.copy()
            frame = groups[info.group]
            values = self._blocks[info.term_id].cpu().numpy()
            for j, name in enumerate(info.coefficients.column_names):
                while name in frame:
                    name = f"{info.term_id}.{name}"
                frame[name] = values[:, j]
        return groups

    def _variance_rows(self):
        """Build model-scale components once for either public table layout."""
        _, params = self.reml.get_free_params()
        rows = []
        for info in self.random_info:
            covariance = self.design.G_terms[info.term_id]
            n = covariance.num_free_params
            theta, params = params[:n], params[n:]
            names = info.coefficients.column_names
            if len(names) == 1:
                sigma = covariance.build_params(theta).reshape(1, 1)
            else:
                sigma = covariance.operands["covariance"](theta)
            sd = sigma.diag().sqrt()
            for j, name in enumerate(names):
                rows.append((info.term_id, info.group, name, None, sigma[j, j].item(), sd[j].item()))
                for k in range(j):
                    corr = sigma[j, k] / (sd[j] * sd[k])
                    rows.append((info.term_id, info.group, names[k], name, sigma[j, k].item(), corr.item()))
        residual = self.design.R.build_params(params).item()
        rows.append((None, "Residual", None, None, residual, residual**0.5))
        return rows

    def varcorr(self):
        r"""Return random-effect variances, covariances and correlations.

        For ``(1 + x | site)`` with numeric ``x``, the table shows how much
        the intercepts and slopes vary across sites. It also reports their
        covariance and correlation. The last row gives the residual variance.

        For each block with coefficient covariance :math:`\boldsymbol{\Sigma}`,
        the standard deviations are :math:`s_j=\sqrt{\Sigma_{jj}}` and the
        correlations are :math:`\Sigma_{jk}/(s_j s_k)`. Independent blocks
        have no between-block covariance rows.

        Returns:
            pandas.DataFrame: One row per variance or within-block covariance,
            followed by the residual variance.

            * ``term`` and ``grp`` identify the block and group. The
              residual row has no block ID and uses ``Residual`` as the group.
            * ``var1`` and ``var2`` name the coefficients. A missing
              ``var2`` denotes a variance.
            * ``vcov`` contains the variance or covariance. ``sdcor`` gives
              the corresponding standard deviation or correlation.
        """
        return pd.DataFrame(self._variance_rows(), columns=["term", "grp", "var1", "var2", "vcov", "sdcor"])

    def is_converged(self):
        """Check the stopping criteria of the underlying REML optimiser.

        Returns:
            bool: Whether all enabled checks passed at the last iteration.
            By default these check the change in log-likelihood and the
            largest absolute parameter update. See
            :meth:`~torch_openreml.MixedModelREML.is_converged`.
        """
        return self.reml.is_converged()

    def summary(self):
        r"""Summarise parameter estimates, conditional residuals and convergence.

        For :math:`n` retained observations and :math:`p` retained fixed
        coefficients, the reported restricted log-likelihood restores the
        Gaussian normalisation constant omitted from the optimisation history:

        .. math::

            \ell_R = \ell_{\mathrm{history}} - \frac{n-p}{2}\log(2\pi).

        Each fixed-effect t ratio is the estimate divided by its standard
        error. The standard error is the square root of the corresponding
        diagonal entry of :meth:`vcov`. The summary does not assign
        denominator degrees of freedom or p-values.

        Returns:
            LmerSummary: Printable summary with named tables and fit statistics.
            The tables store coefficient and group names in columns, so
            you can export them with ``index=False``.

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            report = fit.summary()
            print(report.convergence)

        .. jupyter-execute::

            print(report.fit_statistics["restricted_log_likelihood"])

        .. jupyter-execute::

            report.fixed_effects
        """
        fixed = self.fixef()
        se = self.reml.var_blue().sqrt().cpu().numpy()
        fixed["Std. Error"] = se
        fixed["t value"] = fixed["Estimate"].to_numpy() / se
        components = self._variance_rows()
        variances = pd.DataFrame([(g, a, v, sd) for _, g, a, b, v, sd in components if b is None], columns=["Group", "Name", "Variance", "Std. Dev."])
        correlations = pd.DataFrame([(g, a, b, corr) for _, g, a, b, _, corr in components if b is not None], columns=["Group", "var1", "var2", "Correlation"])
        n, p = self.design.X.shape
        history = self.reml.history

        # The backend omits the Gaussian normalisation constant by default.
        ll = history["loglik"][-1].item() - 0.5 * (n - p) * log(2 * pi)
        stats = dict(
            observations=n,
            omitted=len(self.design.dropped_positions),
            fixed_coefficients=p,
            random_coefficients=sum(z.shape[1] for z in self.design.Z_terms.values()),
            variance_parameters=self.reml.V.num_free_params,
            restricted_log_likelihood=ll,
        )
        convergence = dict(
            method=history["method"][-1],
            converged=self.is_converged(),
            iterations=len(history["update"]),
        )
        groups = {info.group: len(info.group_levels) for info in self.random_info}
        residual_sd = components[-1][-1]
        scaled = self._residuals().cpu().double() / residual_sd
        probabilities = scaled.new_tensor([0, 0.25, 0.5, 0.75, 1])
        quantiles = pd.DataFrame([torch.quantile(scaled, probabilities).tolist()], columns=["Min", "1Q", "Median", "3Q", "Max"])
        return LmerSummary(self.formula, fixed, self.ranef(), variances, correlations, quantiles, groups, stats, convergence)

    def fitted(self):
        r"""Return a fitted response for each observation used to fit the model.

        The fitted values include both fixed and random effects. For
        example, in a model with a random intercept for each site, each
        fitted value includes the contribution from that observation's site.

        .. math::

            \widehat{\symbf{y}} = \symbf{X}\widehat{\boldsymbol{\beta}}
            + \sum_i \symbf{Z}_i\widehat{\symbf{u}}_i.

        Returns:
            pandas.DataFrame: ``fitted`` gives the predicted response.
            ``row`` gives the original row number, counting from zero and
            ignoring the pandas index. If fitting skipped the second of
            three observations, the row numbers are ``[0, 2]``.
        """
        return self.predict().rename(columns={"predicted": "fitted"})

    def _residuals(self):
        return self.design.y - self.predict(return_type="tensor")

    def residuals(self):
        r"""Subtract each fitted value from its observed response.

        A positive residual means the observed response was higher than
        the value predicted using both fixed and random effects.

        .. math::

            \widehat{\boldsymbol{\epsilon}} =
            \symbf{y} - \widehat{\symbf{y}}.

        Returns:
            pandas.DataFrame: One ``residual`` per observation used for
            fitting. The ``row`` column gives the same zero-based row
            numbers as :meth:`fitted`. Skipped observations have no entry.
        """
        return pd.DataFrame({"row": self.design.row_positions, "residual": self._residuals().cpu().numpy()})

    def predict(self, newdata=None, *, re_form=None, allow_new_levels=False, return_type="dataframe"):
        r"""Predict responses for the training data or for new observations.

        Call ``fit.predict()`` to include all random effects or
        ``fit.predict(re_form="~0")`` for a population prediction using
        only fixed effects. Both calls use the rows retained during fitting.

        Pass ``newdata`` to predict one value per input row, including repeated
        rows. The model matches columns by name, uses the factor levels and
        contrasts learned during fitting, and ignores the pandas index.

        For ``y ~ x + (1 | g)``, the default prediction needs ``x`` and
        ``g``. With ``re_form="~0"`` only ``x`` is needed. The response
        ``y`` is optional in both cases.

        For each block :math:`i`, let :math:`S_i` select the requested
        coefficients across groups. The prediction is

        .. math::

            \widehat{\symbf{y}}_{\mathrm{new}} =
            \symbf{X}_{\mathrm{new}}\widehat{\boldsymbol{\beta}}
            + \sum_i \symbf{Z}_{i,\mathrm{new},S_i}
              \widehat{\symbf{u}}_{i,S_i}.

        Args:
            newdata (pandas.DataFrame, optional): Supply the predictors for
                retained fixed effects, plus the predictors and grouping
                columns for selected random effects. Missing predictor
                values raise an error. Defaults to ``None``, which reuses
                the training design.
            re_form (str, optional): ``None`` includes all random effects.
                Use ``"~0"`` for fixed effects only. For a fitted ``(x | g)``
                block, ``"~(1 | g)"`` selects the intercept and ``"~(0 + x | g)"``
                selects the slope. Fixed effects are always included.
            allow_new_levels (bool, optional): Unseen groups raise an error
                by default. With ``True``, an unseen group contributes zero
                in that block. Known groups in other blocks still contribute.
                Unseen predictor categories always raise an error.
            return_type (str, optional): ``"dataframe"`` (default) or ``"tensor"``.

        Returns:
            pandas.DataFrame or torch.Tensor: The default table gives
            the predicted response in ``predicted`` and the original row
            number in ``row``. Row numbers start at zero in ``newdata``
            or, if omitted, in the training data. Training predictions
            skip any rows excluded from the fit.

            With ``return_type="tensor"``, the result is a vector of
            shape ``(n,)`` on the fitted device, with one value per
            predicted observation in the same order as the table.

        Raises:
            TypeError: If the input frame, a numeric predictor or the selection
                formula has the wrong type.
            ValueError: If the selection or return type is invalid, a required
                column is absent, a predictor is missing or has a new level,
                or a new group occurs with ``allow_new_levels=False``.

        Note:
            To add predictions to ``newdata``, use
            ``newdata["predicted"] = fit.predict(newdata)["predicted"].to_numpy()``.
            This keeps each prediction with its observation even when the
            DataFrame has custom or repeated index labels. For training
            data with skipped rows, use the returned ``row`` numbers to
            find the corresponding observations with ``iloc``.

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            new = john_alpha.take([2, 0, 2])[["gen", "block", "rep", "plot"]].copy()
            new["conditional"] = fit.predict(new)["predicted"].to_numpy()
            fixed = fit.predict(new[["rep"]], re_form="~0")
            new["population"] = fixed["predicted"].to_numpy()
            new[["plot", "conditional", "population"]]
        """
        if return_type not in ("dataframe", "tensor"):
            raise ValueError("return_type must be 'dataframe' or 'tensor'")
        result = predict_values(self, newdata, re_form, allow_new_levels)
        if return_type == "tensor":
            return result
        positions = self.design.row_positions if newdata is None else range(len(newdata))
        return pd.DataFrame({"row": positions, "predicted": result.cpu().numpy()})
