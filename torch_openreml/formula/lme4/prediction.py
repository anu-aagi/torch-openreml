"""Evaluate conditional and population-level predictions for a formula fit.

This module is the tensor-level prediction engine behind
:meth:`~torch_openreml.formula.lme4.FittedLmerModel.predict` and
:meth:`~torch_openreml.formula.lme4.FittedLmerModel.predict_sed`. It selects
the requested random-effect coefficients, evaluates the linear predictor for
training or new data, and optionally computes prediction-error covariances.
Argument validation, intervals and DataFrame formatting remain in
:class:`~torch_openreml.formula.lme4.FittedLmerModel`.

Training predictions reuse the fitted design matrices. For each new row,
the model matches its grouping values to the groups seen during fitting
and retrieves their estimated random effects.

Functions:
    predict_values:
        Evaluate the tensor returned or tabulated by
        :meth:`~torch_openreml.formula.lme4.FittedLmerModel.predict`.
"""

import torch

from torch_openreml.formula.lme4.design import check_data
from torch_openreml.formula.lme4.parser import parse_formula


def _select_re_columns(re_form, infos):
    """Find the coefficients to include in predictions for each random term."""
    if re_form is None:
        return {i.term_id: list(range(len(i.coefficients.columns))) for i in infos}
    spec = parse_formula(re_form, one_sided=True)
    selected = {}
    for term in spec.random:
        wanted = list(term.effects.terms)
        if term.effects.intercept:
            wanted.append(())
        for effect in wanted:
            found = False
            for info in infos:
                if info.term.group != term.group:
                    continue
                for j, column in enumerate(info.coefficients.columns):
                    if {name for name, _ in column} == set(effect):
                        selected.setdefault(info.term_id, set()).add(j)
                        found = True
            if not found:
                raise ValueError(f"Random effect {term.label} is absent from the fitted model")
    return {k: sorted(v) for k, v in selected.items()}


def _project(left, right, full):
    """Return all row cross-products or just their diagonal."""
    return left @ right.T if full else (left * right).sum(dim=1)


def _unseen_error(data, info, groups, w, sigma, full):
    """Unseen groups are independent of training effects and of each other."""
    weights = w.masked_fill((groups >= 0)[:, None], 0)
    error = _project(weights @ sigma, weights, full)
    if full:
        codes = {}
        keys = zip(*(data[name].array for name in info.term.group))
        ids = groups.new_tensor([codes.setdefault(key, len(codes)) for key in keys])
        error.masked_fill_(ids[:, None] != ids[None, :], 0)
    return error


def predict_values(fit, newdata, re_form, allow_new_levels, *, uncertainty=False, full=False):
    r"""Evaluate the linear predictor and its prediction-error cross-products.

    This tensor kernel is shared by
    :meth:`~torch_openreml.formula.lme4.FittedLmerModel.predict` and
    :meth:`~torch_openreml.formula.lme4.FittedLmerModel.predict_sed`. It does
    not add residual variance or format a DataFrame.

    Args:
        fit (FittedLmerModel): Fitted formula model.
        newdata (pandas.DataFrame, optional): Predictors for new rows.
            ``None`` reuses the training design and retained rows.
        re_form (str, optional): Random-effect selection formula. ``None``
            includes every fitted coefficient. ``"~0"`` excludes all random
            effects. For a fitted ``(x | g)`` block, ``"~(1 | g)"`` selects the
            intercept and ``"~(0 + x | g)"`` selects the slope. Fixed effects
            are always included.
        allow_new_levels (bool): If ``True``, a row whose group was absent from
            the fit contributes zero in that block. If ``uncertainty=True``,
            it also contributes that block's prior variance. If ``False``,
            unseen groups raise an error.
        uncertainty (bool): Also return the prediction-error variance or
            covariance of the selected mean.
        full (bool): With ``uncertainty=True``, return the full ``n × n``
            cross-product matrix instead of its diagonal. Ignored otherwise.

    Returns:
        tuple: ``(output, error)``. ``output`` has shape ``(n,)``. ``error``
        is ``None`` when ``uncertainty=False``. Otherwise, ``error`` has shape
        ``(n,)`` when ``full=False`` and shape ``(n, n)`` when ``full=True``.
        It includes fixed and random prediction error and the prior
        covariance of unseen groups, but excludes residual variance.

    Raises:
        TypeError: If the new data or the selection formula has the wrong type.
        ValueError: If the selection formula names an effect absent from the
            fitted model, a required column or predictor value is missing, or
            a new group occurs with ``allow_new_levels=False``.
    """
    selection = _select_re_columns(re_form, fit.random_info)
    if newdata is None:
        x = fit.design.X
    else:
        check_data(newdata, ())
        kwargs = dict(dtype=fit._beta.dtype, device=fit._beta.device)
        x = fit.fixed_info.transform(newdata, **kwargs)
    result = x @ fit._beta
    if uncertainty and selection:
        z = x.new_zeros(len(x), sum(block.shape[1] for block in fit.design.Z_terms.values()))
    offset = 0
    extra = 0
    for info in fit.random_info:
        key = info.term_id
        start = offset
        offset += fit.design.Z_terms[key].shape[1]
        if key not in selection:
            continue
        index = selection[key]
        b = fit._blocks[key].T
        if uncertainty:
            target = z[:, start:offset].view(len(x), *b.shape)
        if newdata is None:
            trained = fit.design.Z_terms[key].view(len(x), *b.shape)
            result += (trained[:, index] * b[index]).sum(dim=(1, 2))
            if uncertainty:
                target[:, index] = trained[:, index]
            continue

        w = info.coefficients.transform(newdata, index=index, **kwargs)
        groups = torch.as_tensor(info.group_index(newdata, allow_new_levels), device=x.device, dtype=torch.long)
        known = groups.clamp_min(0)
        contribution = (w * b[index].T[known]).sum(dim=1)
        result += contribution.masked_fill(groups < 0, 0)
        if uncertainty:
            rows = torch.arange(len(x), device=x.device)[:, None]
            target[rows, index, known[:, None]] = w.masked_fill((groups < 0)[:, None], 0)
            if allow_new_levels and (groups < 0).any():
                sigma = fit._random_effect_covariances[key][index][:, index]
                extra = extra + _unseen_error(newdata, info, groups, w, sigma, full)

    if not uncertainty:
        return result, None
    if not selection:
        return result, _project(x @ fit.reml.cov_blue(), x, full)

    # [X* Z*] C^-1 [X* Z*]' includes both fixed/random cross terms.
    c11, c12, c21, c22 = fit._c_inverse_blocks
    error = _project(x @ c11 + z @ c21, x, full)
    error += _project(x @ c12 + z @ c22, z, full)
    error += extra
    return result, (error + error.T) * 0.5 if full else error
