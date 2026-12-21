"""
Join matrices side by side in the order supplied.

See :class:`Augment` for the input shapes and an example.
"""

from torch_openreml.covariance.operator import Operator
import torch


class Augment(Operator):
    r"""
    Join matrices side by side in the order supplied.

    .. math::
        \symbf{V} = [\symbf{A}_0 \mid \symbf{A}_1 \mid \ldots]

    All matrices must have the same number of rows. When combining
    design matrices, list the observations in the same order in each
    matrix. For example, you can combine a column of rainfall measurements
    with columns indicating the soil type of each plot.

    Use :class:`~torch_openreml.covariance.Stack` to join matrices vertically.

    Each input can be a :class:`~torch_openreml.covariance.Matrix` or a
    fixed tensor. At least one input must be a ``Matrix``.
    """

    def __init__(self, *args, **kwargs):
        """
        Initialize an augment operator from two or more operands.

        Args:
            *args: Two or more operands as positional arguments or a single
                dict mapping names to operands.
            **kwargs: Two or more operands as keyword arguments.

        Raises:
            ValueError: If fewer than two operands are provided.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import ScalarMatrix, Augment

            op = Augment(A=ScalarMatrix(3), B=ScalarMatrix(3))
            free_params = torch.tensor([0.5, 1.0])
            op(free_params)
        """

        super().__init__(*args, **kwargs)

        if len(self.operands) < 2:
            raise ValueError("At least two operands are required")

    def _get_or_build_intermediates(self, free_params):
        built_params = self.build_params(free_params)
        cache = self.get_intermediates(built_params)

        if cache is None:
            v_groups = self.build_operands(free_params)
            v = torch.cat(v_groups, dim=1)

            col_offsets = []
            c = 0
            for vg in v_groups:
                cols = vg.shape[1]
                col_offsets.append((c, c + cols))
                c += cols

            cache = {
                "v_groups": v_groups,
                "v": v,
                "col_offsets": col_offsets
            }

            self.set_intermediates(built_params, cache)

        return cache

    def __call__(self, free_params=None):
        cache = self._get_or_build_intermediates(free_params)
        v = cache["v"]
        self._shape = tuple(v.shape)
        return v

    def manual_grad(self, free_params=None):
        """
        Compute the derivative of the matrix with respect to each free parameter
        using an analytical formula.

        Each parameter's gradient is a matrix of the same shape as
        :math:`\\symbf{V}`, with the operand's block placed in its
        corresponding columns and zeros elsewhere.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary.
                If omitted, default values are used. Default: ``None``.

        Returns:
            tuple: ``(grad, grad_names)``, where ``grad`` is a 3D tensor of
            shape ``(num_free_params, *shape)`` and ``grad_names`` is a list
            of the corresponding parameter names. Returns ``(None, [])`` if
            all parameters are fixed.

        Raises:
            TypeError: If ``free_params`` is not a Torch tensor.
            ValueError: If ``free_params`` is not a 1D tensor or has the
                wrong length, or if ``free_params`` is a dict with missing
                or unexpected keys.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import ScalarMatrix, Augment

            op = Augment(A=ScalarMatrix(3), B=ScalarMatrix(3))
            free_params = torch.tensor([0.5, 1.0])
            grad, grad_names = op.manual_grad(free_params)
            grad

        .. jupyter-execute::

            grad_names
        """
        grad_groups, grad_name_groups = self.operands_grad(free_params)

        col_offsets = self._get_or_build_intermediates(free_params)["col_offsets"]
        total_cols = col_offsets[-1][1]

        grad_list = []
        grad_names = []

        for grad, names, (c0, c1) in zip(grad_groups, grad_name_groups, col_offsets):
            if grad is not None:
                tmp = torch.zeros(grad.shape[0], grad.shape[1], total_cols,
                                  dtype=grad.dtype, device=grad.device)
                tmp[:, :, c0:c1] = grad
                grad_list.append(tmp)
                grad_names.extend(names)

        if len(grad_list) > 0:
            return torch.cat(grad_list), grad_names
        else:
            return None, []
