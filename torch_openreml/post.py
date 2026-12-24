r"""
Estimate effects and predict responses from PyTorch tensors.

Supply the response ``y``, the fixed-effect design ``x`` and the marginal
covariance ``v`` to :func:`blue` to estimate the fixed effects. To predict
random effects with :func:`blup`, also supply their design ``z`` and
covariance ``g``. The functions use the covariance values you supply.

Keep the observations in the same order in ``y``, the rows of ``x`` and
``z``, and both the rows and columns of ``v``. For example, if the first
response comes from plot A, the first row of each design matrix must
describe plot A. The rows and columns of ``g`` follow the order of the
random coefficients in the columns of ``z``.

Marginal fitted values use only fixed effects. Conditional fitted
values include random effects as well. In both cases, residuals are
the observed responses minus the corresponding fitted values.

For numerical stability, functions that factorise the marginal covariance add :math:`10^{-6}\symbf{I}`
to :math:`\symbf{V}` before factorisation. This adjustment also applies
if you have already regularised ``v``.

Functions:
    sed:
        Pairwise standard errors of differences from a covariance matrix.
    blue:
        Best linear unbiased estimator of the fixed effects
        :math:`\boldsymbol{\beta}`.
    cov_blue:
        Covariance matrix of the best linear unbiased estimator.
    var_blue:
        Variances of the best linear unbiased estimator, the diagonal of
        :func:`cov_blue`.
    blup:
        Best linear unbiased predictor of the random effects
        :math:`\symbf{b}`, requiring the random-effect covariance
        :math:`\symbf{G}` and design matrix :math:`\symbf{Z}`.
    cov_blup:
        Covariance matrix of the best linear unbiased predictor.
    var_blup:
        Variances of the best linear unbiased predictor, the diagonal of
        :func:`cov_blup`.
    c_inverse_blocks:
        Blocks of the inverse mixed-model coefficient matrix, computed from
        the marginal covariance.
    loglik:
        Restricted log-likelihood evaluated at given covariance parameters.
    marginal_predict:
        Fitted values from fixed effects only.
    predict:
        Fitted values from fixed and random effects.
    marginal_residual:
        Residuals after removing the fixed effects.
    residual:
        Residuals after removing both fixed and random effects.
"""

import math

import torch
from torch_openreml.utils import get_device, get_dtype


def sed(cov):
    """Compute pairwise standard errors of differences.

    Args:
        cov (torch.Tensor): Square covariance matrix of estimates. For
            predicted random effects, supply their prediction-error
            covariance, e.g. the last block of ``reml.c_inverse_blocks()``.

    Returns:
        torch.Tensor: A matrix in the same order as ``cov``. Entry (i, j)
        is the square root of ``cov[i, i] + cov[j, j] - 2 * cov[i, j]``.
        Negative values from rounding are clipped before taking square roots.
    """
    if not isinstance(cov, torch.Tensor):
        raise TypeError("cov must be a torch.Tensor")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov must be a square matrix")
    var = cov.diagonal()
    return (var[:, None] + var[None, :] - 2 * cov).clamp_min(0).sqrt()


def blue(y, x, v):
    r"""
    Compute the best linear unbiased estimator (BLUE) of the fixed effects.

    The generalised least squares estimate is

    .. math::
        \hat{\boldsymbol{\beta}} = (\symbf{X}^\top \symbf{V}^{-1} \symbf{X})^{-1}
        \symbf{X}^\top \symbf{V}^{-1} \symbf{y}

    Args:
        y (torch.Tensor): Response vector of shape ``(n,)``.
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: Coefficient estimate :math:`\hat{\boldsymbol{\beta}}`
            of shape ``(p,)``.
    """
    device = get_device(y, x, v)
    dtype = get_dtype(y, x, v)

    scalar = {}
    matrix = {}

    scalar["N"] = y.shape[0]

    matrix["V"] = v + 1e-6 * torch.eye(scalar["N"], device=device, dtype=dtype)
    matrix["L"] = torch.linalg.cholesky(matrix["V"])

    matrix["Y"] = y.unsqueeze(-1)
    matrix["X"] = x

    matrix["V^{-1} Y"] = torch.cholesky_solve(matrix["Y"], matrix["L"])
    matrix["V^{-1} X"] = torch.cholesky_solve(matrix["X"], matrix["L"])

    matrix["X^T V^{-1} X"] = matrix["X"].T @ matrix["V^{-1} X"]
    matrix["X^T V^{-1} Y"] = matrix["X"].T @ matrix["V^{-1} Y"]

    matrix["L_{X^T V^{-1} X}"] = torch.linalg.cholesky(matrix["X^T V^{-1} X"])

    matrix[r"\hat{\beta}"] = torch.cholesky_solve(matrix["X^T V^{-1} Y"], matrix["L_{X^T V^{-1} X}"])

    return matrix[r"\hat{\beta}"].squeeze(-1)

def cov_blue(x, v):
    r"""
    Return the covariance matrix of the fixed-effect estimates.

    .. math::

        \operatorname{Var}(\hat{\boldsymbol{\beta}})
        = \left(\symbf{X}^\top\symbf{V}^{-1}\symbf{X}\right)^{-1},

    which is the ``C11`` block of the inverse C-form matrix (see
    :meth:`~torch_openreml.methods.CForm.c_inverse_blocks`). The covariance
    does not depend on the response :math:`\symbf{y}`, only on the design
    and the covariance parameters.

    Args:
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: BLUE covariance matrix of shape ``(p, p)``.
    """
    device = get_device(x, v)
    dtype = get_dtype(x, v)

    matrix = {}

    matrix["V"] = v + 1e-6 * torch.eye(x.shape[0], device=device, dtype=dtype)
    matrix["L"] = torch.linalg.cholesky(matrix["V"])

    matrix["V^{-1} X"] = torch.cholesky_solve(x, matrix["L"])
    matrix["X^T V^{-1} X"] = x.T @ matrix["V^{-1} X"]

    matrix["L_{X^T V^{-1} X}"] = torch.linalg.cholesky(matrix["X^T V^{-1} X"])
    matrix["Var(beta)"] = torch.cholesky_inverse(matrix["L_{X^T V^{-1} X}"])
    matrix["Var(beta)"] = 0.5 * (matrix["Var(beta)"] + matrix["Var(beta)"].T)

    return matrix["Var(beta)"]

def var_blue(x, v):
    r"""
    Return the sampling variance of each fixed-effect estimate.

    The result is the diagonal of :func:`cov_blue`.

    .. math::

        \operatorname{Var}(\hat{\beta}_j)
        = \left[\left(\symbf{X}^\top\symbf{V}^{-1}\symbf{X}\right)^{-1}
          \right]_{jj}.

    Args:
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: BLUE variances of shape ``(p,)``.
    """
    return torch.diagonal(cov_blue(x, v))

def marginal_predict(y, x, v):
    r"""
    Compute marginal fitted values from fixed effects only.

    .. math::
        \hat{\symbf{y}} = \symbf{X}\hat{\boldsymbol{\beta}}

    where :math:`\hat{\boldsymbol{\beta}}` is the BLUE of the fixed
    effects (see :func:`blue`).

    Args:
        y (torch.Tensor): Response vector of shape ``(n,)``.
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: Marginal fitted values of shape ``(n,)``.
    """
    return x @ blue(y, x, v)

def marginal_residual(y, x, v):
    r"""
    Subtract the fixed-effect fitted values from the observed responses.

    .. math::
        \hat{\symbf{e}} = \symbf{y} - \symbf{X}\hat{\boldsymbol{\beta}}

    where :math:`\hat{\boldsymbol{\beta}}` is the BLUE of the fixed
    effects (see :func:`marginal_predict`).

    Args:
        y (torch.Tensor): Response vector of shape ``(n,)``.
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: Marginal residuals of shape ``(n,)``.
    """
    return y - marginal_predict(y, x, v)

def blup(y, x, z, g, v):
    r"""
    Compute the best linear unbiased predictor (BLUP) of the random effects.

    .. math::
        \hat{\symbf{b}} = \symbf{G} \symbf{Z}^\top \symbf{V}^{-1} \hat{\symbf{e}}

    where :math:`\hat{\symbf{e}}` are the marginal residuals.

    Args:
        y (torch.Tensor): Response vector of shape ``(n,)``.
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        z (torch.Tensor): Random-effect design matrix of shape ``(n, q)``.
        g (torch.Tensor): Random-effect covariance matrix of shape ``(q, q)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: Random-effect predictions of shape ``(q,)``.
    """
    device = get_device(y, x, z, g, v)
    dtype = get_dtype(y, x, z, g, v)

    scalar = {}
    matrix = {}

    scalar["N"] = y.shape[0]

    matrix["V"] = v + 1e-6 * torch.eye(scalar["N"], device=device, dtype=dtype)
    matrix["L"] = torch.linalg.cholesky(matrix["V"])

    matrix["Y"] = y.unsqueeze(-1)

    matrix["e"] = marginal_residual(y, x, v).unsqueeze(-1)

    matrix["V^{-1} e"] = torch.cholesky_solve(matrix["e"], matrix["L"])

    matrix["G"] = g

    return (matrix["G"] @ (z.T @ matrix["V^{-1} e"])).squeeze(-1)

def cov_blup(x, z, g, v):
    r"""
    Return the covariance matrix of the random-effect predictions (BLUPs).

    .. math::

        \operatorname{Var}(\hat{\symbf{b}})
        = \symbf{G}\symbf{Z}^\top\symbf{P}\symbf{Z}\symbf{G},
        \qquad
        \symbf{P}
        = \symbf{V}^{-1}
          - \symbf{V}^{-1}\symbf{X}
            (\symbf{X}^\top\symbf{V}^{-1}\symbf{X})^{-1}
            \symbf{X}^\top\symbf{V}^{-1}.

    This formula works even when :math:`\symbf{G}` is singular because
    it only uses products with :math:`\symbf{G}`. When the mixed-model
    equations are invertible, the result equals
    :math:`\symbf{G} - \symbf{C}_{22}`, where :math:`\symbf{C}_{22}` is
    the covariance of the prediction errors.

    Args:
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        z (torch.Tensor): Random-effect design matrix of shape ``(n, q)``.
        g (torch.Tensor): Random-effect covariance matrix of shape ``(q, q)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: BLUP covariance matrix of shape ``(q, q)``.
    """
    device = get_device(x, z, g, v)
    dtype = get_dtype(x, z, g, v)

    scalar = {}
    matrix = {}

    scalar["N"] = v.shape[0]
    matrix["X"] = x.to(device=device, dtype=dtype)
    matrix["Z"] = z.to(device=device, dtype=dtype)
    matrix["G"] = g.to(device=device, dtype=dtype)

    matrix["V"] = v + 1e-6 * torch.eye(scalar["N"], device=device, dtype=dtype)
    matrix["L"] = torch.linalg.cholesky(matrix["V"])

    matrix["V^{-1} X"] = torch.cholesky_solve(matrix["X"], matrix["L"])
    matrix["V^{-1} Z G"] = torch.cholesky_solve(matrix["Z"] @ matrix["G"], matrix["L"])

    matrix["X^T V^{-1} X"] = matrix["X"].T @ matrix["V^{-1} X"]
    matrix["L_x"] = torch.linalg.cholesky(matrix["X^T V^{-1} X"])

    matrix["Z^T V^{-1} X"] = matrix["Z"].T @ matrix["V^{-1} X"]
    matrix["X^T V^{-1} Z G"] = matrix["X"].T @ matrix["V^{-1} Z G"]
    matrix["Z^T V^{-1} Z G"] = matrix["Z"].T @ matrix["V^{-1} Z G"]

    correction = matrix["Z^T V^{-1} X"] @ torch.cholesky_solve(matrix["X^T V^{-1} Z G"], matrix["L_x"])

    matrix["Z^T P Z G"] = matrix["Z^T V^{-1} Z G"] - correction

    matrix["Var(b)"] = matrix["G"] @ matrix["Z^T P Z G"]
    matrix["Var(b)"] = 0.5 * (matrix["Var(b)"] + matrix["Var(b)"].T)
    return matrix["Var(b)"]

def var_blup(x, z, g, v):
    r"""
    Return the sampling variance of each random-effect prediction.

    The result is the diagonal of :func:`cov_blup`.

    .. math::

        \operatorname{Var}(\hat{b}_i)
        = \left(\symbf{G}\symbf{Z}^\top\symbf{P}\symbf{Z}\symbf{G}\right)_{ii}.

    Args:
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        z (torch.Tensor): Random-effect design matrix of shape ``(n, q)``.
        g (torch.Tensor): Random-effect covariance matrix of shape ``(q, q)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: BLUP variances of shape ``(q,)``.
    """
    return torch.diagonal(cov_blup(x, z, g, v))

def c_inverse_blocks(x, z, g, v):
    r"""
    Compute the blocks of the inverse mixed-model coefficient matrix.

    The blocks are

    .. math::

        \symbf{C}_{11} &= (\symbf{X}^\top \symbf{V}^{-1}\symbf{X})^{-1}, \\
        \symbf{C}_{12} &= -\symbf{C}_{11}\symbf{X}^\top\symbf{V}^{-1}
                          \symbf{Z}\symbf{G}, \\
        \symbf{C}_{22} &= \symbf{G}
                          - \symbf{G}\symbf{Z}^\top\symbf{P}\symbf{Z}\symbf{G},

    where

    .. math::

        \symbf{P}
        = \symbf{V}^{-1}
          - \symbf{V}^{-1}\symbf{X}
            (\symbf{X}^\top\symbf{V}^{-1}\symbf{X})^{-1}
            \symbf{X}^\top\symbf{V}^{-1}.

    These are the blocks returned by
    :meth:`~torch_openreml.MixedModelREML.c_inverse_blocks`, but the
    computation only needs the marginal covariance :math:`\symbf{V}`. It
    never inverts :math:`\symbf{G}`, so the blocks remain defined when
    :math:`\symbf{G}` is singular.

    Args:
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        z (torch.Tensor): Random-effect design matrix of shape ``(n, q)``.
        g (torch.Tensor): Random-effect covariance matrix of shape ``(q, q)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        tuple: ``(c11, c12, c21, c22)``, the blocks of
        :math:`\symbf{C}^{-1}`, with shapes ``(p, p)``, ``(p, q)``,
        ``(q, p)`` and ``(q, q)``.
    """
    device = get_device(x, z, g, v)
    dtype = get_dtype(x, z, g, v)

    scalar = {}
    matrix = {}

    scalar["N"] = v.shape[0]
    matrix["X"] = x.to(device=device, dtype=dtype)
    matrix["Z"] = z.to(device=device, dtype=dtype)
    matrix["G"] = g.to(device=device, dtype=dtype)

    matrix["V"] = v + 1e-6 * torch.eye(scalar["N"], device=device, dtype=dtype)
    matrix["L"] = torch.linalg.cholesky(matrix["V"])

    matrix["V^{-1} X"] = torch.cholesky_solve(matrix["X"], matrix["L"])
    matrix["X^T V^{-1} X"] = matrix["X"].T @ matrix["V^{-1} X"]
    matrix["L_x"] = torch.linalg.cholesky(matrix["X^T V^{-1} X"])

    matrix["C11"] = torch.cholesky_inverse(matrix["L_x"])
    matrix["C11"] = 0.5 * (matrix["C11"] + matrix["C11"].T)

    matrix["Z G"] = matrix["Z"] @ matrix["G"]
    matrix["V^{-1} Z G"] = torch.cholesky_solve(matrix["Z G"], matrix["L"])
    matrix["X^T V^{-1} Z G"] = matrix["X"].T @ matrix["V^{-1} Z G"]

    matrix["C12"] = -matrix["C11"] @ matrix["X^T V^{-1} Z G"]
    matrix["P Z G"] = matrix["V^{-1} Z G"] - matrix["V^{-1} X"] @ torch.cholesky_solve(matrix["X^T V^{-1} Z G"], matrix["L_x"])

    matrix["C22"] = matrix["G"] - matrix["Z G"].T @ matrix["P Z G"]
    matrix["C22"] = 0.5 * (matrix["C22"] + matrix["C22"].T)

    return matrix["C11"], matrix["C12"], matrix["C12"].T, matrix["C22"]

def predict(y, x, z, g, v):
    r"""
    Compute conditional fitted values including random effects.

    .. math::
        \hat{\symbf{y}} = \symbf{X}\hat{\boldsymbol{\beta}} +
        \symbf{Z}\hat{\symbf{b}}

    Args:
        y (torch.Tensor): Response vector of shape ``(n,)``.
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        z (torch.Tensor): Random-effect design matrix of shape ``(n, q)``.
        g (torch.Tensor): Random-effect covariance matrix of shape ``(q, q)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: Conditional fitted values of shape ``(n,)``.
    """
    device = get_device(y, x, z, g, v)
    dtype = get_dtype(y, x, z, g, v)

    scalar = {}
    matrix = {}

    scalar["N"] = y.shape[0]
    matrix["V"] = v + 1e-6 * torch.eye(scalar["N"], device=device, dtype=dtype)
    matrix["L"] = torch.linalg.cholesky(matrix["V"])

    matrix["Y"] = y.unsqueeze(-1)
    matrix["X"] = x

    matrix["V^{-1} Y"] = torch.cholesky_solve(matrix["Y"], matrix["L"])
    matrix["V^{-1} X"] = torch.cholesky_solve(matrix["X"], matrix["L"])

    matrix["X^T V^{-1} X"] = matrix["X"].T @ matrix["V^{-1} X"]
    matrix["X^T V^{-1} Y"] = matrix["X"].T @ matrix["V^{-1} Y"]

    matrix["L_{X^T V^{-1} X}"] = torch.linalg.cholesky(matrix["X^T V^{-1} X"])

    matrix[r"\beta"] = torch.cholesky_solve(matrix["X^T V^{-1} Y"], matrix["L_{X^T V^{-1} X}"])

    matrix[r"\hat{Y}"] = matrix["X"] @ matrix[r"\beta"]

    matrix["e"] = matrix["Y"] - matrix[r"\hat{Y}"]

    matrix["V^{-1} e"] = torch.cholesky_solve(matrix["e"], matrix["L"])

    matrix["G"] = g

    return (matrix[r"\hat{Y}"] + z @ (matrix["G"] @ (z.T @ matrix["V^{-1} e"]))).squeeze(-1)

def residual(y, x, z, g, v):
    r"""
    Subtract the conditional fitted values from the observed responses.

    .. math::
        \hat{\symbf{e}} = \symbf{y} - \hat{\symbf{y}}

    where :math:`\hat{\symbf{y}}` is the conditional prediction from
    :func:`predict`.

    Args:
        y (torch.Tensor): Response vector of shape ``(n,)``.
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        z (torch.Tensor): Random-effect design matrix of shape ``(n, q)``.
        g (torch.Tensor): Random-effect covariance matrix of shape ``(q, q)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.

    Returns:
        torch.Tensor: Conditional residuals of shape ``(n,)``.
    """
    return y - predict(y, x, z, g, v)

def loglik(y, x, v, include_constant=False):
    r"""
    Evaluate the restricted log-likelihood up to an additive constant by default.

    .. math::
        \ell_R = -\frac{1}{2} \left(
            \log |\symbf{V}| +
            \log |\symbf{X}^\top \symbf{V}^{-1} \symbf{X}| +
            \symbf{y}^\top \symbf{P} \symbf{y}
        \right)

    where
    :math:`\symbf{P} = \symbf{V}^{-1} - \symbf{V}^{-1}\symbf{X}(\symbf{X}^\top\symbf{V}^{-1}\symbf{X})^{-1}\symbf{X}^\top\symbf{V}^{-1}`
    is the projection matrix. The quadratic
    :math:`\symbf{y}^\top \symbf{P} \symbf{y}` is evaluated as
    :math:`\hat{\symbf{e}}^\top \symbf{V}^{-1} \hat{\symbf{e}}`, with
    :math:`\hat{\symbf{e}}` the marginal residuals.
    The value omits the Gaussian normalisation constant
    :math:`-(n-p)\log(2\pi)/2` unless ``include_constant=True``.

    Args:
        y (torch.Tensor): Response vector of shape ``(n,)``.
        x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
        v (torch.Tensor): Marginal covariance matrix of shape ``(n, n)``.
        include_constant (bool, optional): Whether to include the Gaussian
            normalisation constant. Defaults to ``False``.

    Returns:
        torch.Tensor: Scalar REML log-likelihood value.
    """
    device = get_device(y, x, v)
    dtype = get_dtype(y, x, v)

    scalar = {}
    matrix = {}

    scalar["N"] = y.shape[0]
    matrix["X"] = x

    matrix["V"] = v + 1e-6 * torch.eye(scalar["N"], device=device, dtype=dtype)

    matrix["L"] = torch.linalg.cholesky(matrix["V"])

    matrix["Y"] = y.unsqueeze(-1)

    matrix["V^{-1} Y"] = torch.cholesky_solve(matrix["Y"], matrix["L"])
    matrix["V^{-1} X"] = torch.cholesky_solve(matrix["X"], matrix["L"])

    matrix["X^T V^{-1} X"] = matrix["X"].T @ matrix["V^{-1} X"]
    matrix["X^T V^{-1} Y"] = matrix["X"].T @ matrix["V^{-1} Y"]

    matrix["L_{X^T V^{-1} X}"] = torch.linalg.cholesky(matrix["X^T V^{-1} X"])

    matrix[r"\hat{\beta}"] = torch.cholesky_solve(matrix["X^T V^{-1} Y"], matrix["L_{X^T V^{-1} X}"])

    matrix["e"] = matrix["Y"] - matrix["X"] @ matrix[r"\hat{\beta}"]

    matrix["V^{-1} e"] = torch.cholesky_solve(matrix["e"], matrix["L"])

    scalar["log |V|"] = 2.0 * torch.sum(torch.log(torch.diag(matrix["L"])))
    scalar["log |X^T V^{-1} X|"] = 2.0 * torch.sum(torch.log(torch.diag(matrix["L_{X^T V^{-1} X}"])))
    scalar["Y^T P Y"] = (matrix["e"].T @ matrix["V^{-1} e"]).squeeze()

    value = -0.5 * (scalar["log |V|"] + scalar["log |X^T V^{-1} X|"] + scalar["Y^T P Y"])
    if include_constant:
        value = value - 0.5 * (y.shape[0] - x.shape[1]) * math.log(2.0 * math.pi)
    return value
