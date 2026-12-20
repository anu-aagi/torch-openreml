"""
Equicorrelation matrix.

This module provides an equicorrelation matrix with a single shared
correlation parameter, for use in linear mixed-effects models.

Classes:
    EquicorrelationMatrix:
        An equicorrelation matrix :math:`V = (1 - \\rho) I_n + \\rho J_n`.
"""

from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformChain, TransformSigmoid, TransformScaleShift
import torch


class EquicorrelationMatrix(Matrix):
    r"""
    Equicorrelation matrix with a single shared correlation parameter.

    .. math::
        \symbf{V} = (1 - \rho)\symbf{I}_n + \rho\symbf{J}_n

    where :math:`\symbf{I}_n` is the identity matrix and :math:`\symbf{J}_n`
    is the matrix of ones. All diagonal entries equal one and all
    off-diagonal entries equal :math:`\rho`.

    For :math:`\symbf{V}` to be positive definite, the correlation parameter
    must satisfy :math:`\rho > -1/(n-1)`. The default transform enforces this
    by mapping an unconstrained scalar through a sigmoid scaled to
    :math:`(-1/(n-1),\, 1)`.

    Unlike :class:`~torch_openreml.covariance.CompoundSymmetricMatrix`, this
    matrix has no variance parameter.
    """

    def __init__(self, n, param_specs=None):
        """
        Initialize an equicorrelation matrix of size ``n x n``.

        Args:
            n (int, list, tuple or pandas.Series): Matrix dimension, or a
                vector whose distinct values determine the dimension.
                For a pandas Series, the index is ignored.
            param_specs (dict): Parameter specifications. Keys should be strings
                representing parameter names. Values should be dictionaries
                containing the specification for each parameter. Each specification
                dictionary should contain the keys ``"fixed"``, ``"default"``, and ``"trans"``,
                representing whether the parameter is fixed or free (bool), the
                default value (1D torch.Tensor), and the transform (:class:`~torch_openreml.covariance.transform.Transform`),
                respectively.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import EquicorrelationMatrix

            mat = EquicorrelationMatrix(3)
            mat

        .. jupyter-execute::

            free_params = torch.tensor([0.0])
            mat(free_params)

        .. jupyter-execute::

            mat.grad(free_params)
        """
        n = self.resolve_dim(n)

        if n <= 1:
            raise ValueError("'n' must be greater than 1!")
        self.rho_min = -1 / (n - 1)
        param_specs = param_specs or {
            "rho": {
                "fixed": False,
                "default": torch.tensor([0.0]),
                "trans": TransformChain([TransformSigmoid(), TransformScaleShift((1 - self.rho_min), self.rho_min)])}
        }
        super().__init__((n, n), param_specs)

    def _get_or_build_intermediates(self, free_params):
        built_params = self.build_params(free_params)
        cache = self.get_intermediates(built_params)

        if cache is None:
            device = built_params.device
            dtype = built_params.dtype
            rho = built_params

            i_n = torch.eye(self.shape[0], device=device, dtype=dtype)
            j_n = torch.ones((self.shape[0], self.shape[0]), device=device, dtype=dtype)
            v = ((1 - rho) * i_n + rho * j_n)

            cache = {"rho": rho, "i_n": i_n, "j_n": j_n, "v": v}
            self.set_intermediates(built_params, cache)

        return cache

    def __call__(self, free_params=None):
        cache = self._get_or_build_intermediates(free_params)
        v = cache["v"]

        return v

    def manual_inverse(self, free_params=None):
        """
        Return the inverse of the matrix from its closed form.

        The matrix is
        :math:`\\symbf{V} = (1 - \\rho)\\symbf{I}_n + \\rho\\symbf{J}_n`,
        a rank-one update of a scaled identity, so its inverse follows from
        the Sherman-Morrison formula:

        .. math::
            \\symbf{V}^{-1} = \\frac{\\symbf{I}_n}{1 - \\rho}
            - \\frac{\\rho\\,\\symbf{J}_n}{(1 - \\rho)(1 + (n - 1)\\rho)}

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary. If omitted, default values are used.
                Default: ``None``.

        Returns:
            torch.Tensor: The ``n x n`` inverse of the constructed matrix.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import EquicorrelationMatrix

            mat = EquicorrelationMatrix(3)
            free_params = torch.tensor([0.5])
            mat.manual_inverse(free_params)
        """
        cache = self._get_or_build_intermediates(free_params)
        rho = cache["rho"]
        n = self.shape[0]

        return cache["i_n"] / (1 - rho) - rho / ((1 - rho) * (1 + (n - 1) * rho)) * cache["j_n"]

    def manual_cholesky(self, free_params=None):
        """
        Return the Cholesky factor of the matrix from its closed form.

        The matrix is
        :math:`\\symbf{V} = (1 - \\rho)\\symbf{I}_n + \\rho\\symbf{J}_n`, and
        its factor has a closed form for every
        :math:`\\rho > -1 / (n - 1)`. With :math:`j = 1, \\ldots, n`,

        .. math::

            d_j^2 = \\frac{(1 - \\rho)(1 + (j - 1)\\rho)}{1 + (j - 2)\\rho},
            \\qquad c_j = \\frac{\\rho - 1 + d_j^2}{d_j},

        the factor is :math:`L_{jj} = d_j` and :math:`L_{ij} = c_j` for
        :math:`i > j`, with zeros above the diagonal. Every denominator is
        positive on the admissible range, so the factor is real and its
        diagonal is positive.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary. If omitted, default values are used.
                Default: ``None``.

        Returns:
            torch.Tensor: The ``n x n`` lower-triangular Cholesky factor of
            the constructed matrix.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import EquicorrelationMatrix

            mat = EquicorrelationMatrix(3)
            free_params = torch.tensor([0.5])
            mat.manual_cholesky(free_params)
        """
        cache = self._get_or_build_intermediates(free_params)
        rho = cache["rho"]
        n = self.shape[0]
        device = rho.device
        dtype = rho.dtype

        j = torch.arange(1, n + 1, device=device, dtype=dtype)
        d2 = (1 - rho) * (1 + (j - 1) * rho) / (1 + (j - 2) * rho)
        d = torch.sqrt(d2)
        c = (rho - 1 + d2) / d

        lower = c.unsqueeze(0).expand(n, n).tril(diagonal=-1)

        return lower + torch.diag(d)

    def manual_grad(self, free_params=None):
        """
        Compute the Jacobian of :meth:`__call__` with respect to trainable
        parameters using a closed-form analytic expression.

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

        free_param_trans_grad = self.trans_grad(free_params)

        grad = ((cache["j_n"] - cache["i_n"]) * free_param_trans_grad).unsqueeze(0)

        return grad, self.free_param_names



