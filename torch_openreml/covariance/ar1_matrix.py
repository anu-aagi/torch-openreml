"""
AR(1) covariance matrix.

This module provides a first-order autoregressive covariance matrix with
a variance and a correlation parameter, for use in linear mixed-effects
models.

Classes:
    AR1Matrix:
        An AR(1) covariance matrix :math:`V_{ij} = \\sigma^2 \\rho^{|i-j|}`.
"""

from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformExpPow2, TransformChain, TransformScaleShift, TransformSigmoid
import torch

class AR1Matrix(Matrix):
    r"""
    Model correlations between equally spaced observations with an AR(1) process.

    .. math::
        \symbf{V}_{ij} = \sigma^2 \rho^{|i - j|}

    Each observation has variance :math:`\sigma^2`. Adjacent observations
    have correlation :math:`\rho`, and observations two positions apart
    have correlation :math:`\rho^2`. The magnitude of the correlation
    decreases with distance. Negative values of :math:`\rho` give
    alternating signs.

    By default, :class:`~torch_openreml.covariance.transform.TransformExpPow2`
    maps the first free parameter to a positive variance. A scaled sigmoid
    maps the second to a correlation in :math:`(-1, 1)`.
    """

  
    def __init__(self, n, param_specs=None):
        """
        Initialize an AR(1) covariance matrix of size ``n x n``.

        Args:
            n (int, list, tuple or pandas.Series): Number of rows and columns.
                If you supply group labels, the matrix has one row and column
                per distinct group. For example, ``["A", "B", "A"]`` gives a
                ``2 × 2`` matrix. The index of a pandas Series is ignored.
            param_specs (dict, optional): Custom settings for each parameter.
                Map each name to a dictionary with ``"fixed"`` (bool), ``"default"``
                (a one-dimensional tensor) and ``"trans"`` (a transform).
                Omit this argument to use the built-in settings.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import AR1Matrix

            mat = AR1Matrix(4)
            mat

        .. jupyter-execute::

            free_params = torch.tensor([0.5, 1.0])
            mat(free_params)
        """
        n = self.resolve_dim(n)

        param_specs = param_specs or {
            "sigma^2": {
                "fixed": False,
                "default": torch.tensor([0.0]),
                "trans": TransformExpPow2()},
            "rho" : {
                "fixed": False,
                "default": torch.tensor([0.0]),
                "trans": TransformChain([TransformSigmoid(), TransformScaleShift(2.0, -1.0)])
            }
        }
        super().__init__((n, n), param_specs)

    def _get_or_build_intermediates(self, free_params):
        built_params = self.build_params(free_params)
        cache = self.get_intermediates(built_params)

        if cache is None:
            device = built_params.device
            dtype = built_params.dtype
            sigma2, rho = built_params

            idx = torch.arange(self.shape[0], device=device, dtype=dtype)
            diff = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1))

            rho_power = rho ** diff

            cache = {"sigma2": sigma2, "rho": rho, "diff": diff, "rho_power": rho_power}
            self.set_intermediates(built_params, cache)

        return cache

    def __call__(self, free_params=None):
        cache = self._get_or_build_intermediates(free_params)
        v = cache["sigma2"] * cache["rho_power"]

        return v

    def manual_inverse(self, free_params=None):
        """
        Return the inverse of the matrix from its closed form.

        The inverse of an AR(1) covariance matrix is tridiagonal: the two
        corner entries of the diagonal are :math:`1`, the interior diagonal
        entries are :math:`1 + \\rho^2`, the off-diagonal entries are
        :math:`-\\rho`, and the whole matrix is scaled by
        :math:`1 / (\\sigma^2 (1 - \\rho^2))`.

        Args:
            free_params (torch.Tensor or dict, optional): Free values as a
                vector or a dictionary keyed by parameter name. Omit to use
                the matrix defaults.

        Returns:
            torch.Tensor: The ``n x n`` inverse of the constructed matrix.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import AR1Matrix

            mat = AR1Matrix(4)
            free_params = torch.tensor([0.5, 1.0])
            mat.manual_inverse(free_params)
        """
        cache = self._get_or_build_intermediates(free_params)
        sigma2 = cache["sigma2"]
        rho = cache["rho"]
        n = self.shape[0]
        device = sigma2.device
        dtype = sigma2.dtype

        if n == 1:
            return torch.eye(n, device=device, dtype=dtype) / sigma2

        ones = torch.ones(n, device=device, dtype=dtype)
        idx = torch.arange(n, device=device)
        diag = torch.where((idx > 0) & (idx < n - 1), ones + rho ** 2, ones)
        off_diag = torch.diag(ones[:-1], 1) + torch.diag(ones[:-1], -1)
        v = torch.diag(diag) - rho * off_diag

        return v / (sigma2 * (1 - rho ** 2))

    def manual_cholesky(self, free_params=None):
        """
        Return the Cholesky factor of the matrix from its closed form.

        Writing :math:`\\symbf{V} = \\symbf{L}\\symbf{L}^\\top`, the factor is
        densely filled below the diagonal but has a single closed form. With
        :math:`\\sigma = \\sqrt{\\sigma^2}`, the first column is
        :math:`L_{i0} = \\sigma \\rho^{i}`, the interior of the diagonal is
        :math:`L_{ii} = \\sigma \\sqrt{1 - \\rho^2}` for :math:`i \\ge 1`, and
        the sub-diagonals are
        :math:`L_{ij} = \\sigma \\rho^{i - j} \\sqrt{1 - \\rho^2}` for
        :math:`2 \\le j < i`. Equivalently,

        .. math::

            \\symbf{L} = \\sigma \\, \\mathrm{tril}(\\rho^{|i - j|}) \\, \\symbf{S}

        where :math:`\\symbf{S}` is diagonal with a unit first entry and
        :math:`\\sqrt{1 - \\rho^2}` elsewhere, so the factor is assembled from
        the cached ``rho_power`` with no new intermediate.

        Args:
            free_params (torch.Tensor or dict, optional): Free values as a
                vector or a dictionary keyed by parameter name. Omit to use
                the matrix defaults.

        Returns:
            torch.Tensor: The ``n x n`` lower-triangular Cholesky factor of
            the constructed matrix.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import AR1Matrix

            mat = AR1Matrix(4)
            free_params = torch.tensor([0.5, 1.0])
            mat.manual_cholesky(free_params)
        """
        cache = self._get_or_build_intermediates(free_params)
        sigma2 = cache["sigma2"]
        rho = cache["rho"]
        n = self.shape[0]
        device = sigma2.device
        dtype = sigma2.dtype

        sqrt_one_minus_rho2 = torch.sqrt(1 - rho ** 2)
        col_scale = torch.cat([
            torch.ones(1, device=device, dtype=dtype),
            sqrt_one_minus_rho2.expand(n - 1)
        ])

        return torch.sqrt(sigma2) * torch.tril(cache["rho_power"]) * col_scale

    def manual_grad(self, free_params=None):
        """
        Compute the derivative of the matrix with respect to each free parameter
        using an analytical formula.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary.
                If omitted, default values are used. Default: ``None``.

        Returns:
            tuple: ``(grad, grad_names)``, where ``grad`` is a 3D tensor of
            shape ``(num_free_params, *shape)`` and
            ``grad_names`` is a list of the corresponding parameter names.
            Returns ``(None, [])`` when the matrix has no free parameters,
            after ``free_params`` is validated via
            :meth:`~torch_openreml.covariance.matrix.Matrix.build_params`.
        """

        free_params = self.build_params(free_params, include_fixed=False, trans=False)
        if len(free_params) == 0:
            return None, []

        cache = self._get_or_build_intermediates(free_params)

        grad = []

        free_param_trans_grad = self.trans_grad(free_params)
        free_param_index = self.free_param_index

        i = 0
        if 0 in free_param_index:
            grad.append(free_param_trans_grad[i] * cache["rho_power"])
            i = i + 1

        if 1 in free_param_index:
            lag = cache["diff"]
            d_rho = free_param_trans_grad[i] * cache["sigma2"] * lag * cache["rho"].pow((lag - 1).clamp_min(0))
            grad.append(d_rho)

        grad = torch.stack(grad)

        return grad, self.free_param_names
