"""Evaluate conditional and population-level predictions for a formula fit.

Training predictions reuse the fitted design matrices. For each new row,
the model matches its grouping values to the groups seen during fitting
and retrieves their estimated random effects. This avoids building a dense
random-effect design matrix for the new observations.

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


def predict_values(fit, newdata, re_form, allow_new_levels):
    """Predict the response for each observation in the order supplied.

    Args:
        fit (FittedLmerModel): Fitted coefficients, designs and encodings.
        newdata (pandas.DataFrame or None): Columns for the fixed effects
            and selected random effects, matched by name. The pandas index
            is ignored. With ``None``, predict for the retained training rows.
        re_form (str or None): One-sided random-effect selection, ``"~0"``
            for fixed effects only or ``None`` for all random effects.
        allow_new_levels (bool): If ``True``, use zero for the random
            effect of an unseen group. Otherwise raise a ``ValueError``.

    Returns:
        torch.Tensor: Prediction vector of shape ``(n,)`` with the fitted
        coefficient dtype and device.

    Raises:
        TypeError: If an input has an unsupported type.
        ValueError: If a selected term is absent, required predictors
            cannot be encoded or an unseen group is disallowed.
    """
    selection = _select_re_columns(re_form, fit.random_info)
    if newdata is None:
        result = fit.design.X @ fit._beta
        for key, index in selection.items():
            b = fit._blocks[key].T
            z = fit.design.Z_terms[key].reshape(len(result), *b.shape)
            result += (z[:, index] * b[index]).sum(dim=(1, 2))
        return result

    check_data(newdata, ())
    kwargs = dict(dtype=fit._beta.dtype, device=fit._beta.device)
    result = fit.fixed_info.transform(newdata, **kwargs) @ fit._beta
    for info in fit.random_info:
        if info.term_id not in selection:
            continue
        index = selection[info.term_id]
        w = info.coefficients.transform(newdata, index=index, **kwargs)
        # Gather only the BLUPs needed for each row, avoiding a dense new Z.
        group_index = info.group_index(newdata, allow_new_levels)
        group_index = torch.as_tensor(group_index, device=result.device, dtype=torch.long)
        b = fit._blocks[info.term_id][:, index]
        contribution = (w * b[group_index.clamp_min(0)]).sum(dim=1)
        result += contribution.masked_fill(group_index < 0, 0)
    return result
