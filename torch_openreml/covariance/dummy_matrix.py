"""
Encode categorical variables as a fixed design matrix for fitting and prediction.
"""
import warnings
from itertools import product
import torch
import pandas as pd
from torch_openreml.covariance.matrix import Matrix


class DummyMatrix(Matrix):
    r"""
    Encode categorical variables as columns of a design matrix.

    With one factor, each column represents a level. With several factors,
    each column represents a combination of levels. A row has a one in the
    matching column and zeros elsewhere. Inspect ``colnames`` to check the
    column order. Use :meth:`transform` to encode new observations with
    the same columns.

    For example, ``DummyMatrix(["A", "B", "A"])`` has three rows, one per
    observation, and two columns, one per group. The first and third
    observations both belong to group A, so their rows are identical.

    The matrix has no free parameters, so :meth:`grad` returns ``(None, [])``.
    Pass an empty tensor to select the output dtype and device or omit it
    to use the PyTorch defaults.
    """

    def __init__(self, *args, levels=None, lex_order=True, drop_first=False, drop_empty_cols=False):
        """
        Supply one sequence of labels per factor.

        For example, in ``DummyMatrix(rep, block)``, the first values of
        ``rep`` and ``block`` must describe the same plot. The same applies
        to the second plot and every plot that follows. If you supply
        pandas Series, their indexes are ignored.

        Args:
            *args (list, tuple or pandas.Series): One sequence of strings
                per factor. All sequences must have the same length and
                list the observations in the same order.
            levels (list or tuple, optional): One sequence of levels per factor.
                Defaults to the sorted unique values of each factor.
            lex_order (bool, optional): Sort level combinations alphabetically
                by factor (default). Set to ``False`` to follow the supplied
                level order.
            drop_first (bool, optional): Drop the first column to use its
                combination as a reference. Defaults to ``False``.
            drop_empty_cols (bool, optional): Remove columns containing only
                zeros. Defaults to ``False``.

        Raises:
            TypeError: If a factor is not a list, tuple or pandas Series.
            ValueError: If the factors have different lengths.

        Warns:
            RuntimeWarning: If a row contains a combination missing from
                ``levels``. The row remains in the matrix with all entries zero.

        Example:

        .. jupyter-execute::

            from torch_openreml.covariance import DummyMatrix

            rep = ["rep1", "rep2", "rep2"]
            block = ["block1", "block2", "block1"]

            mat = DummyMatrix(rep, block)
            print(mat())

        .. jupyter-execute::

            print(mat.colnames)

        .. jupyter-execute::

            mat = DummyMatrix(rep, block, drop_first=True)
            print(mat())

        .. jupyter-execute::

            print(mat.colnames)

        .. jupyter-execute::

            mat = DummyMatrix(rep, block, levels=[["rep1", "rep2", "rep3"], ["block1", "block2"]])
            print(mat())

        .. jupyter-execute::

            print(mat.colnames)

        .. jupyter-execute::

            # The supplied levels exclude rep2, so those rows trigger a warning.
            levels = [["rep3", "rep1"], ["block1", "block2"]]
            mat = DummyMatrix(rep, block, levels=levels, lex_order=False)
            print(mat())

        .. jupyter-execute::

            print(mat.colnames)

        .. jupyter-execute::

            mat = DummyMatrix(rep, block, levels=[["rep2", "rep1"], ["block1", "block2"]], lex_order=False, drop_empty_cols=True)
            print(mat())

        .. jupyter-execute::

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
        Return a copy of the design matrix for the original observations.

        Args:
            free_params (torch.Tensor or dict, optional): Pass an empty
                one-dimensional tensor to set the dtype and device. An empty
                dictionary or ``None`` uses the PyTorch defaults.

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
        Encode new observations using the original columns and their order.

        If you created ``mat`` with ``DummyMatrix(rep, block)``, call
        ``mat.transform(new_rep, new_block)``. List the new observations
        in the same order in both inputs. Each row of the result represents
        one new observation. The columns keep their original order even
        if the groups appear in a different order in the new data.

        The method ignores pandas Series indexes. It joins each observation's
        labels with ``"⋈"`` and looks up the result in ``colnames``.

        A combination with no matching column produces an all-zero row without
        a warning. This includes unseen levels and the reference combination
        removed by ``drop_first``.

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

            # The first row selects rep2. The new group rep3 gets a zero row.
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
