"""
Build design matrices, combine categorical variables and check tensor types.

Use :func:`numeric_to_design_matrix` to turn vectors into columns and
:func:`augment` to join matrices. Use :func:`interaction` to combine
factor labels and :func:`n_distinct` to count levels. :func:`get_device`
and :func:`get_dtype` check that tensors share a device or data type.
"""

import torch
import pandas as pd

def get_device(*args):
    """
    Return the shared device of the input tensors.

    Args:
        *args (torch.Tensor): Zero or more tensors. All must reside on
            the same device.

    Returns:
        torch.device: The shared device of all tensors, or the PyTorch
        default device if no tensors are provided.

    Raises:
        ValueError: If any tensor resides on a different device than the first.

    Example:

    .. jupyter-execute::

        import torch
        from torch_openreml.utils import get_device

        x = torch.tensor([1.0, 2.0])
        y = torch.tensor([3.0, 4.0])
        get_device(x, y)
    """
    if len(args) == 0:
        return torch.get_default_device()
      
    device = args[0].device
    for i, t in enumerate(args):
        if t.device != device:
            raise ValueError(f"Device mismatch at arg {i}: {t.device} != {device}")
    
    return device

def get_dtype(*args):
    """
    Return the shared dtype of the input tensors.

    Args:
        *args (torch.Tensor): Zero or more tensors. All must share the
            same dtype.

    Returns:
        torch.dtype: The shared dtype of all tensors, or the PyTorch
        default dtype if no tensors are provided.

    Raises:
        ValueError: If any tensor has a different dtype than the first.

    Example:

    .. jupyter-execute::

        import torch
        from torch_openreml.utils import get_dtype

        x = torch.tensor([1.0, 2.0])
        y = torch.tensor([3.0, 4.0])
        get_dtype(x, y)
    """
    if len(args) == 0:
        return torch.get_default_dtype()
    
    dtype = args[0].dtype
    for i, t in enumerate(args):
        if t.dtype != dtype:
            raise ValueError(f"Dtype mismatch at arg {i}: {t.dtype} != {dtype}")
    
    return dtype

def numeric_to_design_matrix(*args, dtype=None, device=None):
    """
    Build a design matrix with one column per numeric vector.

    Pass one-dimensional inputs of equal length. Values are paired
    by position. Pandas Series indexes are ignored, so supply
    every vector in the same observation order.

    Args:
        *args (torch.Tensor, list, tuple or pd.Series): One or more numeric vectors
            of equal length. Lists, tuples and pd.Series are converted to tensors.
        dtype (torch.dtype, optional): Desired dtype of the matrix.
            Defaults to the PyTorch default dtype.
        device (torch.device, optional): Desired device of the matrix.
            Defaults to the PyTorch default device.

    Returns:
        torch.Tensor: Design matrix of shape ``(n, num_args)``.

    Raises:
        ValueError: If no inputs are provided, or if inputs have
            inconsistent lengths.
        TypeError: If any input is not a tensor, list, tuple or pandas Series.

    Example:

    .. jupyter-execute::

        import torch
        from torch_openreml.utils import numeric_to_design_matrix

        x1 = torch.tensor([1.0, 2.0, 3.0])
        x2 = torch.tensor([4.0, 5.0, 6.0])
        numeric_to_design_matrix(x1, x2)
    """

    if len(args) == 0:
        raise ValueError("At least one input is required.")

    cols = []
    n = None

    dtype = dtype or torch.get_default_dtype()
    device = device or torch.get_default_device()

    for i, x in enumerate(args):

        if isinstance(x, pd.Series):
            x = x.to_list()

        if torch.is_tensor(x):
            x = x.to(dtype=dtype, device=device)
        elif isinstance(x, (list, tuple)):
            x = torch.tensor(x, dtype=dtype, device=device)
        else:
            raise TypeError("'x' must be either a tensor or a list/tuple of values!")

        if len(x.shape) == 2:
            x.unsqueeze_(0)

        if n is None:
            n = x.shape[0]
        elif x.shape[0] != n:
            raise ValueError(f"Inconsistent lengths at argument {i}: expected {n}, got {x.shape[0]}")

        cols.append(x)

    return torch.stack(cols, dim=1)

def augment(*args):
    """
    Join design matrices side by side in the order supplied.

    For example, combining matrices with two and three columns gives
    a matrix with five columns. Each row must refer to the same observation
    in every input.

    Args:
        *args (torch.Tensor): Two or more design matrices with the same
            number of rows.

    Returns:
        torch.Tensor: Concatenated matrix of shape
        ``(n, sum of columns across all inputs)``.

    Example:

    .. jupyter-execute::

        import torch
        from torch_openreml.utils import augment

        x1 = torch.ones(4, 2)
        x2 = torch.zeros(4, 3)
        augment(x1, x2)
    """
    return torch.cat(args, dim=1)

def interaction(*args, sep="\u22C8"):
    """
    Combine categorical labels into one interaction label per observation.

    For example, ``interaction(["A", "B"], ["1", "2"], sep="-")`` returns
    ``["A-1", "B-2"]``. Supply the factors in the same observation order.
    If their lengths differ, the result stops at the shortest input.

    Args:
        *args (list or tuple of str): One or more sequences of labels.
        sep (str, optional): Separator inserted between joined levels.
            Defaults to ``"⋈"`` (U+22C8, the bowtie symbol).

    Returns:
        list of str: One label for each position shared by all inputs.

    Raises:
        ValueError: If no inputs are provided.
        TypeError: If any input is not a list or tuple of strings.

    Example:

    .. jupyter-execute::

        from torch_openreml.utils import interaction

        a = ["control", "control", "treatment"]
        b = ["male", "female", "male"]
        interaction(a, b)
    """
    if len(args) == 0:
        raise ValueError("At least one input is required.")

    for i, arg in enumerate(args):
        if not isinstance(arg, (list, tuple)):
            raise TypeError(f"Argument {i} is not list/tuple of strings!")

    return [sep.join(parts) for parts in zip(*args)]

def n_distinct(x):
    """
    Count distinct values, ignoring the index of a pandas Series.

    Args:
        x (list, tuple or pandas.Series): Input values.

    Returns:
        int: Number of unique elements.

    Example:

    .. jupyter-execute::

        from torch_openreml.utils import n_distinct

        n_distinct(["a", "b", "a", "c"])
    """
    if isinstance(x, pd.Series):
        x = x.to_list()

    if isinstance(x, (list, tuple)):
        return len(set(x))
    else:
        raise TypeError(f"Argument x is not a list/tuple of strings!")
