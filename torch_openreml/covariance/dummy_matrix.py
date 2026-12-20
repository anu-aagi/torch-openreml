"""
Dummy matrix.

This module provides a fixed dummy matrix for use in linear
mixed-effects models. The matrix is constructed
from categorical input at initialisation and has no
trainable parameters, so only the dtype and the device of the input are
followed.

Classes:
    DummyMatrix:
        A fixed dummy matrix constructed from categorical data.
"""
import warnings
from itertools import product
import torch
import pandas as pd
from torch_openreml.covariance.matrix import Matrix


class DummyMatrix(Matrix):
    r"""
    Fixed dummy matrix constructed from categorical input.

    .. math::
        \symbf{V} = \symbf{X}

    where :math:`\symbf{X}` is constructed from ``*args`` at initialisation
    and remains fixed thereafter. This matrix has no trainable parameters,
    so :meth:`grad` always returns ``(None, [])``.

    :meth:`__call__` follows the dtype and the device of its input; when it
    receives none, the PyTorch default dtype and device are used.

    :meth:`transform` encodes new observations onto the same columns, so a
    model fitted with this matrix can be predicted on categorical data it
    did not see.
    """

    def __init__(self, *args, levels=None, lex_order=True, drop_first=False, drop_empty_cols=False):
        """
        Initialize a fixed dummy matrix from categorical input.

        Factor values are paired by position. Pandas Series indexes are
        ignored, so supply all factors in the same observation order.

        Args:
            *args (list, tuple, or pandas.Series): One sequence of strings
                per factor, all of the same length.
            levels (list or tuple, optional): Levels of each list of strings.
                Defaults to a list of sorted unique elements in each list of
                strings.
            lex_order (bool, optional): If ``True``, the result columns are
                lexically ordered.
            drop_first (bool, optional): Whether to drop the first column.
                Defaults to ``False``.
            drop_empty_cols (bool, optional): Whether to drop empty columns.

        Raises:
            TypeError: If any input is not a list, tuple or pandas Series.

        Example:

        .. jupyter-execute::

            from torch_openreml.covariance import DummyMatrix

            rep = ["rep1", "rep2", "rep2"]
            block = ["block1", "block2", "block1"]

            mat = DummyMatrix(rep, block)
            print(mat())
            print(mat.colnames)

        .. jupyter-execute::

            mat = DummyMatrix(rep, block, drop_first=True)
            print(mat())
            print(mat.colnames)

        .. jupyter-execute::

            mat = DummyMatrix(rep, block, levels=[["rep1", "rep2", "rep3"], ["block1", "block2"]])
            print(mat())
            print(mat.colnames)

        .. jupyter-execute::

            mat = DummyMatrix(rep, block, levels=[["rep3", "rep1"], ["block1", "block2"]], lex_order=False)
            print(mat())
            print(mat.colnames)

        .. jupyter-execute::

            mat = DummyMatrix(rep, block, levels=[["rep2", "rep1"], ["block1", "block2"]], lex_order=False, drop_empty_cols=True)
            print(mat())
            print(mat.colnames)
        """
        for i, arg in enumerate(args):
            if not isinstance(arg, (list, tuple, pd.Series)):
                raise TypeError(f"Argument {i} must be a list, a tuple or a pandas.Series!")

        args = [arg.to_list() if isinstance(arg, pd.Series) else arg for arg in args]

        n = len(args[0])

        for i, arg in enumerate(args):
            if len(arg) != n:
                raise ValueError(f"Argument {i} must have the same number of elements as other arguments!")

        levels = levels or [sorted(set(arg)) for arg in args]

        combos = list(product(*levels))
        if lex_order:
            combos = sorted(combos)
        colnames = ["⋈".join(c) for c in combos]

        positions = {}
        for j, name in enumerate(colnames):
            positions.setdefault(name, []).append(j)
        x = torch.zeros((n, len(colnames)), dtype=torch.get_default_dtype(), device="cpu")
        for i, r in enumerate(zip(*args)):
            key = "⋈".join(r)
            if key not in positions:
                warnings.warn(f"Unknown combination {r} dropped!", RuntimeWarning)
            else:
                x[i, positions[key]] = 1

        if drop_first:
            x = x[:, 1:]
            colnames = colnames[1:]

        if drop_empty_cols:
            keep = (x != 0).any(dim=0)
            x = x[:, keep]
            colnames = [name for name, used in zip(colnames, keep.tolist()) if used]

        self._colnames = colnames
        self._matrix = x.to(device=torch.get_default_device()).contiguous()

        super().__init__((self._matrix.shape[0], self._matrix.shape[1]), {})

    def __call__(self, free_params=None):
        """
        Return the dummy matrix, on the dtype and device of the input.

        The dummy matrix has no parameters, so ``free_params`` carries no
        values: only its dtype and device are used. When it is omitted, the
        PyTorch default dtype and device are used.

        Args:
            free_params (torch.Tensor or dict, optional): Empty 1D parameter
                tensor whose dtype and device are followed, or an empty
                parameter dict. If omitted, the PyTorch default dtype and
                device are used. Default: ``None``.

        Returns:
            torch.Tensor: The fixed dummy matrix.

        Raises:
            TypeError: If ``free_params`` is not a Torch tensor or a dict.
            ValueError: If ``free_params`` is not empty, since the matrix has
                no parameters to receive.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DummyMatrix

            rep = ["rep1", "rep2", "rep2"]
            mat = DummyMatrix(rep)
            mat()

        .. jupyter-execute::

            mat(torch.tensor([], dtype=torch.float64))
        """
        params = self.build_params(free_params, include_fixed=False, trans=False)
        return self._matrix.to(device=params.device, dtype=params.dtype).clone()

    def transform(self, *args, dtype=None, device=None):
        """
        Build the design matrix of new observations from the fixed columns.

        The columns are the ones fixed at initialisation, in the same order:
        no new levels are learned. Each row is encoded by joining its factor
        values with ``"⋈"`` and matching that key against :attr:`colnames`,
        so the arguments must follow the same positional order, and the same
        number of factors, as at initialisation. Pandas Series indexes are
        ignored. Row i uses the value at position i in every input.

        A combination that does not match a column is left as an all-zero
        row, and unlike the constructor no warning is emitted. That covers
        unseen levels as well as the reference combination dropped by
        ``drop_first``.

        Args:
            *args (list, tuple, or pandas.Series): Factor values of the new
                observations, one sequence per factor, all of the same length.
            dtype (torch.dtype, optional): Dtype of the result. Defaults to the
                PyTorch default dtype.
            device (torch.device, optional): Device of the result. Defaults to
                the PyTorch default device.

        Returns:
            torch.Tensor: Design matrix of shape ``(n, num_columns)``, where
                ``num_columns`` is the number of columns fixed at
                initialisation.

        Raises:
            ValueError: If no arguments are provided, or if the arguments do
                not have the same number of elements.
            TypeError: If any argument is not a list, a tuple or a
                pandas.Series.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DummyMatrix

            mat = DummyMatrix(["rep1", "rep2", "rep1"])
            mat.colnames

        .. jupyter-execute::

            mat.transform(["rep2", "rep3"])

        .. jupyter-execute::

            mat.transform(["rep2", "rep3"], dtype=torch.float64, device="cpu")
        """
        if not args:
            raise ValueError("At least one list of strings is required.")

        for i, arg in enumerate(args):
            if not isinstance(arg, (list, tuple, pd.Series)):
                raise TypeError(f"Argument {i} must be a list, a tuple or a pandas.Series!")

        args = [arg.to_list() if isinstance(arg, pd.Series) else arg for arg in args]

        n = len(args[0])
        for i, arg in enumerate(args):
            if len(arg) != n:
                raise ValueError(f"Argument {i} must have the same number of elements as other arguments!")

        x = torch.zeros(
            (n, len(self._colnames)),
            dtype=dtype or torch.get_default_dtype(),
            device=device,
        )

        index = {name: j for j, name in enumerate(self._colnames)}
        for i, row in enumerate(zip(*args)):
            j = index.get("⋈".join(row))
            if j is not None:
                x[i, j] = 1

        return x

    @property
    def colnames(self):
        """list: Column names of the matrix."""
        return self._colnames

    @property
    def repr_dict(self):
        return {"shape": self._shape}
