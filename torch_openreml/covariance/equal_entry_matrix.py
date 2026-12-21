"""
Equal-entry covariance matrix.

This module provides an equal-entry covariance matrix in which every
entry shares a single common value, for use in linear mixed-effects
models.

Classes:
    EqualEntryMatrix:
        An equal-entry matrix :math:`V = \\sigma^2 J_{n \\times m}`.
"""

from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformExpPow2
import torch

class EqualEntryMatrix(Matrix):
    r"""
    Fill every entry of an ``(n, m)`` matrix with the same value.

    .. math::
        \symbf{V} = \sigma^2 \symbf{J}_{n \times m}

    Here :math:`\symbf{J}` is a matrix of ones. By default,
    :class:`~torch_openreml.covariance.transform.TransformExpPow2` converts
    one free parameter to the positive value :math:`\sigma^2`.

    Omit ``m`` to get a square matrix. This represents a single random
    effect shared by all observations, such as a common environment.
    The matrix is singular for ``n > 1``. Use
    :class:`~torch_openreml.covariance.Sum` to combine it with other
    covariance components. A rectangular matrix can also serve as a
    factor in :class:`~torch_openreml.covariance.Gram`.
    """

    def __init__(self, n, m=None, param_specs=None):
        """
        Initialize an equal-entry matrix of size ``n x m``.

        You can specify each dimension as a number or a sequence of labels.
        For example, ``n=["A", "B", "A"]`` and ``m=3`` give two rows and
        three columns. Repeated labels count once. If you supply pandas
        Series, their indexes are ignored.

        Args:
            n (int, list, tuple or pandas.Series): Row count or row labels.
            m (int, list, tuple or pandas.Series, optional): Column count or
                column labels. Defaults to the number of rows.
            param_specs (dict, optional): Custom settings for each parameter.
                Map each name to a dictionary with ``"fixed"`` (bool), ``"default"``
                (a one-dimensional tensor) and ``"trans"`` (a transform).
                Omit this argument to use the built-in settings.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import EqualEntryMatrix

            mat = EqualEntryMatrix(3, 2)
            mat

        .. jupyter-execute::

            mat = EqualEntryMatrix(3)
            mat

        .. jupyter-execute::

            free_params = torch.tensor([0.5])
            mat(free_params)

        .. jupyter-execute::

            mat.grad(free_params)
        """
        n = self.resolve_dim(n)

        m = n if m is None else m
        m = self.resolve_dim(m)

        param_specs = param_specs or {
            "sigma^2": {
                "fixed": False,
                "default": torch.tensor([0.0]),
                "trans": TransformExpPow2()
            }
        }
        super().__init__((n, m), param_specs)

        if len(self.param_specs) != 1:
            raise ValueError(
                "EqualEntryMatrix models a single shared variance and requires "
                f"exactly one parameter spec; got {len(self.param_specs)}."
            )

    def __call__(self, free_params=None):
        sigma2 = self.build_params(free_params)
        device = sigma2.device
        dtype = sigma2.dtype

        j_n_m = torch.ones((self.shape[0], self.shape[1]), device=device, dtype=dtype)
        v = sigma2 * j_n_m

        return v

    def manual_grad(self, free_params=None):
        """
        Compute the derivative of the matrix with respect to each free parameter
        using an analytical formula.

        Args:
            free_params (torch.Tensor or dict, optional): Free values as a
                vector or a dictionary keyed by parameter name. Omit to use
                the matrix defaults.

        Returns:
            tuple: ``(grad, grad_names)``, where ``grad`` is a 3D tensor of
            shape ``(num_free_params, *shape)`` and
            ``grad_names`` is a list of the corresponding parameter names.
            Returns ``(None, [])`` when the matrix has no free parameters,
            after ``free_params`` is validated via
            :meth:`~torch_openreml.covariance.matrix.Matrix.build_params`.
        """

        free_params = self.build_params(free_params, include_fixed=False, trans=False, out_format="tensor")
        if len(free_params) == 0:
            return None, []

        device = free_params.device
        dtype = free_params.dtype

        j_n_m = torch.ones((self.shape[0], self.shape[1]), device=device, dtype=dtype)
        grad = (self.trans_grad(free_params) * j_n_m).unsqueeze(0)

        return grad, self.free_param_names
