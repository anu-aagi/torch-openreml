"""
Diagonal covariance matrix.

This module provides a diagonal covariance matrix with one variance
parameter per diagonal entry, for use in linear mixed-effects models.

Classes:
    DiagonalMatrix:
        A diagonal covariance matrix :math:`V = \\mathrm{diag}(\\sigma^2)`.
"""

from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformExpPow2
import torch

class DiagonalMatrix(Matrix):
    r"""
    Model independent effects with a separate variance for each effect.

    .. math::
        \symbf{V} = \mathrm{diag}(\sigma^2_0, \ldots, \sigma^2_{n-1})

    By default, each free parameter is a log standard deviation.
    :class:`~torch_openreml.covariance.transform.TransformExpPow2` converts
    it to a positive variance. All off-diagonal entries are zero.
    """
  
    def __init__(self, n, param_specs=None):
        """
        Initialize a diagonal covariance matrix of size ``n x n``.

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
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            mat

        .. jupyter-execute::

            free_params = torch.tensor([0.0, 0.5, 1.0])
            mat(free_params)

        .. jupyter-execute::

            mat.grad(free_params)
        """
        n = self.resolve_dim(n)

        param_specs = param_specs or {
            f"sigma^2_{i}": {
                "fixed": False,
                "default": torch.tensor([0.0]),
                "trans": TransformExpPow2()
            } for i in range(n)
        }
        super().__init__((n, n), param_specs)

    def __call__(self, free_params=None):
        sigma2 = self.build_params(free_params)

        return torch.diag(sigma2)

    def manual_inverse(self, free_params=None):
        """
        Return the inverse of the matrix from its closed form.

        The matrix is
        :math:`\\symbf{V} = \\mathrm{diag}(\\sigma^2_0, \\ldots, \\sigma^2_{n-1})`,
        so its inverse is
        :math:`\\symbf{V}^{-1} = \\mathrm{diag}(1 / \\sigma^2_0, \\ldots, 1 / \\sigma^2_{n-1})`.

        Args:
            free_params (torch.Tensor or dict, optional): Free values as a
                vector or a dictionary keyed by parameter name. Omit to use
                the matrix defaults.

        Returns:
            torch.Tensor: The ``n x n`` inverse of the constructed matrix.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            free_params = torch.tensor([0.0, 0.5, 1.0])
            mat.manual_inverse(free_params)
        """
        sigma2 = self.build_params(free_params)

        return torch.diag(1 / sigma2)

    def manual_cholesky(self, free_params=None):
        """
        Return the Cholesky factor of the matrix from its closed form.

        The matrix is
        :math:`\\symbf{V} = \\mathrm{diag}(\\sigma^2_0, \\ldots, \\sigma^2_{n-1})`,
        so its Cholesky factor is
        :math:`\\symbf{L} = \\mathrm{diag}(\\sigma_0, \\ldots, \\sigma_{n-1})`
        with :math:`\\sigma_i = \\sqrt{\\sigma^2_i}`. The parameters are
        variances, so the factor carries their square roots.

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
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            free_params = torch.tensor([0.0, 0.5, 1.0])
            mat.manual_cholesky(free_params)
        """
        sigma2 = self.build_params(free_params)

        return torch.diag(torch.sqrt(sigma2))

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

        device = free_params.device
        dtype = free_params.dtype

        grad = torch.zeros(free_params.shape[0], self.shape[0], self.shape[0], device=device, dtype=dtype)
        idx = torch.arange(self.shape[0], device=device)

        mask = torch.zeros(self.shape[0], dtype=torch.bool, device=device)
        mask[self.free_param_index] = True
        idx = idx[mask]

        grad[torch.arange(free_params.shape[0], device=device), idx, idx] = self.trans_grad(free_params)

        return grad, self.free_param_names

