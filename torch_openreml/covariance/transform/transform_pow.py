"""
Raise each input to a specified power.

Classes:
    TransformPow:
        Power transform (:math:`f(x) = x^p`)
"""

from torch_openreml.covariance.transform.transform import Transform
import torch


class TransformPow(Transform):
    r"""
    Raise each element to the power :math:`p`.

    .. math::

        f(x) = x^p

    A negative base with a non-integer exponent gives ``torch.nan``.
    This also applies to the inverse, which uses the exponent :math:`1/p`.
    For the default ``p=2``, the inverse returns the non-negative square
    root, so it cannot recover the sign of a negative input.
    """

    domain = "\u211D"
    codomain = "\u211D"

    def __init__(self, factor=2.0):
        r"""
        Initialize the power transform.

        Args:
            factor (float): Exponent :math:`p`. Defaults to ``2.0``.
        """
        self.factor = factor

    def __call__(self, x):
        r"""
        Apply the power transform.

        Args:
            x (torch.Tensor): Input tensor in :math:`\mathbb{R}`.

        Returns:
            torch.Tensor: Element-wise :math:`x^p`.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance.transform import TransformPow

            t = TransformPow(factor=3.0)
            x = torch.tensor([1.0, 2.0, 3.0])
            t(x)
        """
        return torch.pow(x, self.factor)

    def inverse(self, x):
        r"""
        Apply the inverse transform.

        Args:
            x (torch.Tensor): Input tensor in :math:`\mathbb{R}`.

        Returns:
            torch.Tensor: Element-wise :math:`x^{1/p}`.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance.transform import TransformPow

            t = TransformPow(factor=2.0)
            x = torch.tensor([1.0, 4.0, 9.0])
            t.inverse(x)
        """
        return torch.pow(x, 1.0 / self.factor)

    def grad(self, x):
        r"""
        Compute the derivative of :math:`x^p`.

        Note:
            .. math::
                \frac{d}{dx} x^p = p x^{p-1}

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: :math:`p x^{p-1}`.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance.transform import TransformPow

            t = TransformPow(factor=3.0)
            x = torch.tensor([2.0, 3.0])
            t.grad(x)
        """
        return self.factor * torch.pow(x, self.factor - 1.0)

    def __repr__(self):
        return f"{self.__class__.__name__}(factor={self.factor})"