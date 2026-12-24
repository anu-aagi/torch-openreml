"""Access named estimates and predictions from a fitted formula model.

The :class:`FittedLmerModel` returned by :func:`~torch_openreml.lmer` and
:meth:`~torch_openreml.LmerModel.fit` wraps the training design and the
fitted numerical estimator.

Classes:
    FittedLmerModel:
        A fitted estimator with named estimates and predictions.
"""

from functools import cached_property
from math import log, pi
from statistics import NormalDist

import pandas as pd
import torch

from torch_openreml.formula.lme4.model_types import LmerSummary
from torch_openreml.formula.lme4.prediction import predict_values
from torch_openreml.post import sed


class FittedLmerModel:
    """Access named estimates and predictions from a fitted formula model.

    Use :func:`~torch_openreml.lmer` or :meth:`~torch_openreml.LmerModel.fit`
    to obtain a fit. Estimates are cached on first use. Create a new fit
    when changing training data or covariance parameters.

    Result tables store identifiers in columns and ignore the pandas index.
    By default, fitted values, residuals and predictions return one value column.
    Training results follow ``design.row_positions``: if fitting skips the
    second of three rows, there are two values, for positions ``0`` and
    ``2``.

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

    def fixef(self, *, se=False):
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

        Args:
            se (bool): Include the standard error of each estimate in
                ``Std. Error``, treating fitted covariance parameters as known.

        Returns:
            pandas.DataFrame: One row per estimated coefficient. The
            ``Coefficient`` column gives its name and ``Estimate`` gives its
            value. Rows follow ``fixed_info.column_names``. See :meth:`summary`
            for t statistics.

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            fit.fixef()
        """
        fixed = pd.DataFrame({"Coefficient": self.fixed_info.column_names, "Estimate": self._beta.cpu().numpy().copy()})
        if se:
            fixed["Std. Error"] = self.reml.var_blue().sqrt().cpu().numpy()
        return fixed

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

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            fit.vcov()
        """
        names = self.fixed_info.column_names
        table = pd.DataFrame(self.reml.cov_blue().cpu().numpy(), columns=names)
        label = "Coefficient"
        while label in names:
            label = "_" + label
        table.insert(0, label, names)
        return table

    @cached_property
    def _c_inverse_blocks(self):
        """Joint estimation errors, including at a singular random-effect fit."""
        return self.reml.c_inverse_blocks()

    def ranef(self, *, se=False):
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

        Args:
            se (bool): Append a ``<coefficient>_se`` column for each BLUP.
                These are prediction-error standard deviations, treating
                the estimated covariance parameters as known.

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
            fit.ranef()["gen"].head()

        .. jupyter-execute::

            fit.ranef()["rep:block"].head()
        """
        groups = {}
        offset = 0
        for info in self.random_info:
            if info.group not in groups:
                groups[info.group] = info.group_levels.copy()
            frame = groups[info.group]
            values = self._blocks[info.term_id].cpu().numpy()
            if se:
                stop = offset + values.size
                errors = self._c_inverse_blocks[3].diagonal()[offset:stop].clamp_min(0).sqrt()
                errors = errors.reshape(values.shape[1], values.shape[0]).T.cpu().numpy()
                offset = stop
            for j, name in enumerate(info.coefficients.column_names):
                while name in frame or (se and f"{name}_se" in frame):
                    name = f"{info.term_id}.{name}"
                frame[name] = values[:, j]
                if se:
                    frame[f"{name}_se"] = errors[:, j]
        return groups

    @cached_property
    def _random_effect_covariances(self):
        """Fitted covariance within one group, in coefficient order."""
        _, params = self.reml.get_free_params()
        blocks = {}
        for info in self.random_info:
            covariance = self.design.G_terms[info.term_id]
            n = covariance.num_free_params
            theta, params = params[:n], params[n:]
            names = info.coefficients.column_names
            if len(names) == 1:
                sigma = covariance.build_params(theta).reshape(1, 1)
            else:
                sigma = covariance.operands["covariance"](theta)
            blocks[info.term_id] = sigma
        return blocks

    @cached_property
    def _residual_variance(self):
        _, params = self.reml.get_free_params()
        return self.design.R.build_params(params[-self.design.R.num_free_params:]).squeeze()

    def _variance_rows(self):
        rows = []
        for info in self.random_info:
            names = info.coefficients.column_names
            sigma = self._random_effect_covariances[info.term_id]
            sd = sigma.diag().sqrt()
            for j, name in enumerate(names):
                rows.append((info.term_id, info.group, name, None, sigma[j, j].item(), sd[j].item()))
                for k in range(j):
                    corr = sigma[j, k] / (sd[j] * sd[k])
                    rows.append((info.term_id, info.group, names[k], name, sigma[j, k].item(), corr.item()))
        residual = self._residual_variance.item()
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

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            fit.varcorr()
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
        diagonal entry of :meth:`vcov`. The summary reports the t ratio
        only; it does not compute p-values.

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
            report.convergence

        .. jupyter-execute::

            report.fit_statistics["restricted_log_likelihood"]

        .. jupyter-execute::

            report.fixed_effects
        """
        fixed = self.fixef(se=True)
        fixed["t value"] = fixed["Estimate"] / fixed["Std. Error"]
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
            pandas.DataFrame: One ``fitted`` value per observation used
            for fitting, in the order of :attr:`design.row_positions`.
            If fitting skipped the second of three observations, there
            are two values, for positions ``0`` and ``2``.

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            fit.fitted()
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
            fitting, in the same order as :meth:`fitted`. Skipped
            observations have no entry.

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            fit.residuals()
        """
        return pd.DataFrame({"residual": self._residuals().cpu().numpy()})

    def predict(self, newdata=None, *, re_form=None, allow_new_levels=False, return_type="dataframe", se_fit=False, return_cov=False, interval=None, level=0.95):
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
            se_fit (bool): Include ``std_error`` for the selected mean.
            return_cov (bool): Return ``(output, covariance)``. ``covariance``
                is the full ``n × n`` prediction-error covariance for the
                selected mean, in the same row order. Residual variance is
                not included, it enters only the ``interval="prediction"``
                calculation.
            interval (str, optional): ``"confidence"`` gives pointwise normal
                limits for the selected mean. ``"prediction"`` adds independent
                residual variance for future observations and requires all
                random effects. Standard errors and covariance always refer
                to the selected mean. Covariance parameters are treated as
                known. New groups contribute their prior variance.
            level (float): Coverage probability between zero and one.

        Returns:
            pandas.DataFrame or torch.Tensor or tuple: The default table gives
            the predicted response in ``predicted``, one row per predicted
            observation. Training predictions skip any rows excluded from
            the fit and follow the order of :attr:`design.row_positions`.

            With ``return_type="tensor"``, the result is a vector of
            shape ``(n,)`` on the fitted device, with one value per
            predicted observation in the same order as the table.
            With extra columns the tensor is two-dimensional, in order
            ``predicted``, optional ``std_error``, then ``lower`` and ``upper``
            for intervals. The optional covariance is an n by n DataFrame
            or tensor, matching the return type.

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
            data, ``fit.design.row_positions`` maps each prediction to its
            original observation.

        Example:

        .. jupyter-execute::

            from torch_openreml import lmer
            from torch_openreml.example_data import john_alpha

            fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
            new = john_alpha[["rep", "gen", "block"]].head(3)
            new["conditional"] = fit.predict(new)["predicted"].to_numpy()
            new["population"] = fit.predict(new, re_form="~0")["predicted"].to_numpy()
            new
        """
        if return_type not in ("dataframe", "tensor"):
            raise ValueError("return_type must be 'dataframe' or 'tensor'")
        if interval not in (None, "confidence", "prediction"):
            raise ValueError("interval must be None, 'confidence' or 'prediction'")
        if interval is not None and not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        if interval == "prediction" and re_form is not None and self.random_info:
            raise ValueError("Prediction intervals require all random effects. Use re_form=None.")
        result, error = predict_values(self, newdata, re_form, allow_new_levels, uncertainty=se_fit or return_cov or interval is not None, full=return_cov)
        columns = {"predicted": result}
        if se_fit or interval is not None:
            variance = (error.diagonal() if return_cov else error).clamp_min(0)
            if se_fit:
                columns["std_error"] = variance.sqrt()
            if interval is not None:
                if interval == "prediction":
                    variance = variance + self._residual_variance
                half = -NormalDist().inv_cdf((1 - level) / 2) * variance.sqrt()
                columns.update(lower=result - half, upper=result + half)
        if return_type == "tensor":
            output = result if len(columns) == 1 else torch.stack(list(columns.values()), dim=1)
        else:
            output = pd.DataFrame({name: v.cpu().numpy() for name, v in columns.items()})
            if return_cov:
                error = pd.DataFrame(error.cpu().numpy())
        return (output, error) if return_cov else output

    def predict_sed(self, newdata=None, *, re_form=None, allow_new_levels=False, return_type="dataframe"):
        r"""Pairwise standard errors of differences between predicted means.

        For predictions with prediction-error covariance matrix
        :math:`C`, entry :math:`(i, j)` is

        .. math::

            \sqrt{C_{ii} + C_{jj} - 2 C_{ij}}.

        The diagonal is zero. Rows and columns follow the prediction order,
        including retained training rows when ``newdata=None``.

        Args:
            newdata (pandas.DataFrame, optional): Predictors for new rows, with
                the same requirements as :meth:`predict`. Defaults to ``None``,
                which uses the training design.
            re_form (str, optional): Random-effect selection formula, as in
                :meth:`predict`. ``None`` includes all random effects and
                ``"~0"`` uses fixed effects only.
            allow_new_levels (bool, optional): If ``True``, unseen groups
                contribute zero and their prior variance. Unseen groups raise
                an error by default.
            return_type (str, optional): ``"dataframe"`` (default) or
                ``"tensor"``.

        Returns:
            pandas.DataFrame or torch.Tensor: An ``n × n`` matrix of standard
            errors of pairwise differences. The diagonal is zero.

        Raises:
            ValueError: If ``return_type`` is invalid, or if argument validation
                in :meth:`predict` fails.
            TypeError: If the new data or selection formula has the wrong type.

        Note:
            Results describe the selected mean and treat covariance parameters
            as known. Residual variance is not included, matching
            ``predict(..., return_cov=True)``.
        """
        if return_type not in ("dataframe", "tensor"):
            raise ValueError("return_type must be 'dataframe' or 'tensor'")
        _, cov = self.predict(newdata, re_form=re_form, allow_new_levels=allow_new_levels, return_cov=True, return_type="tensor")
        result = sed(cov)
        return result if return_type == "tensor" else pd.DataFrame(result.cpu().numpy())
