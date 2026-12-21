"""
Join matrices vertically in the order supplied.

See :class:`Stack` for the input shapes and an example.
"""

from torch_openreml.covariance.operator import Operator
import torch


class Stack(Operator):
    r"""
    Join matrices vertically in the order supplied.

    .. math::
        \symbf{V} = \begin{bmatrix} \symbf{A}_0 \\ \symbf{A}_1 \\ \vdots \end{bmatrix}

    All matrices must have the same number of columns. When stacking
    design matrices, use the same predictors in the same column order.
    For example, stacking data from two sites puts the observations
    from the first site above those from the second.

    Use :class:`~torch_openreml.covariance.Augment` to join matrices side by side.

    Each input can be a :class:`~torch_openreml.covariance.Matrix` or a
    fixed tensor. At least one input must be a ``Matrix``.
    """

    def __init__(self, *args, **kwargs):
        """
        Initialize a stack operator from two or more operands.

        Args:
            *args: Two or more operands as positional arguments or a single
                dict mapping names to operands.
            **kwargs: Two or more operands as keyword arguments.

        Raises:
            ValueError: If fewer than two operands are provided.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import ScalarMatrix, Stack

            op = Stack(A=ScalarMatrix(3), B=ScalarMatrix(3))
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
            v = torch.cat(v_groups, dim=0)

            row_offsets = []
            r = 0
            for vg in v_groups:
                rows = vg.shape[0]
                row_offsets.append((r, r + rows))
                r += rows

            cache = {
                "v_groups": v_groups,
                "v": v,
                "row_offsets": row_offsets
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
        corresponding rows and zeros elsewhere.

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
            from torch_openreml.covariance import ScalarMatrix, Stack

            op = Stack(A=ScalarMatrix(3), B=ScalarMatrix(3))
            free_params = torch.tensor([0.5, 1.0])
            grad, grad_names = op.manual_grad(free_params)
            grad

        .. jupyter-execute::

            grad_names
        """
        grad_groups, grad_name_groups = self.operands_grad(free_params)

        row_offsets = self._get_or_build_intermediates(free_params)["row_offsets"]
        total_rows = row_offsets[-1][1]

        grad_list = []
        grad_names = []

        for grad, names, (r0, r1) in zip(grad_groups, grad_name_groups, row_offsets):
            if grad is not None:
                tmp = torch.zeros(grad.shape[0], total_rows, grad.shape[2],
                                  dtype=grad.dtype, device=grad.device)
                tmp[:, r0:r1, :] = grad
                grad_list.append(tmp)
                grad_names.extend(names)

        if len(grad_list) > 0:
            return torch.cat(grad_list), grad_names
        else:
            return None, []
