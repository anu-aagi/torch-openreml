.. _vig_operator:

The Operator Interface
======================

An :class:`~torch_openreml.covariance.Operator` combines several
matrices into one. For example, ``Sum`` adds the covariance contributions
from different sources of variation. ``BlockDiagonal`` places independent
groups of effects in separate blocks along the diagonal.

Every operator is also a :class:`~torch_openreml.covariance.Matrix`.
You can inspect its shape, build its parameters, calculate derivatives
and request an inverse using the methods introduced in :ref:`vig_matrix`.

Add two covariance matrices
---------------------------

Here ``Sum`` adds two matrices of the same shape. The genetic component
has one shared variance. The environmental component has three separate
variances, one for each diagonal entry.

.. jupyter-execute::

    import torch

    from torch_openreml.covariance import (
        DiagonalMatrix,
        ScalarMatrix,
        Sum,
    )

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=3, sci_mode=False)

    op = Sum(
        genetic=ScalarMatrix(3),
        environment=DiagonalMatrix(3),
    )
    theta = torch.zeros(4)

    print("names:", op.param_names)
    print(op(theta))
    print("shape:", op.shape)

The names show where each parameter comes from. The genetic variance
is ``genetic/sigma^2``. The three environmental variances are
``environment/sigma^2_0``, ``environment/sigma^2_1`` and
``environment/sigma^2_2``. Both matrices default to the identity, so
the sum has twos on the diagonal and zeros elsewhere.

Call ``op(theta)`` before inspecting ``op.shape``. The first call
determines the dimensions of the result.

Use ``out_format="dict"`` to see each value alongside its full name.

.. jupyter-execute::

    op.build_params(theta, out_format="dict")

The parameter vector follows the order of the inputs to ``Sum``.
Here the genetic variance comes first, followed by the three
environmental variances.

Operands and names
------------------

Operands may be supplied as keyword arguments, as a single dictionary,
or positionally. Positional operands receive the names ``op_0``,
``op_1``, and so on:

.. jupyter-execute::

    positional = Sum(ScalarMatrix(2), DiagonalMatrix(2))
    print(positional.param_names)

Naming the inputs makes the parameter names easier to read. You can
pass the names as keywords or use a dictionary.

.. jupyter-execute::

    named = Sum({"left": ScalarMatrix(2), "right": DiagonalMatrix(2)})
    print(named.param_names)

Operand names must be non-empty and must not contain ``/``. Positional
and keyword operands cannot be mixed in one call.

A fixed tensor is also a valid operand. It contributes no parameters and
is cast to the dtype and device of the matrix operands:

.. jupyter-execute::

    fixed = Sum(
        signal=ScalarMatrix(2),
        baseline=torch.eye(2),
    )

    print("names:", fixed.param_names)
    print(fixed(torch.tensor([0.0])))

Only ``signal/sigma^2`` is trainable. ``baseline`` is added unchanged.

One dtype and device
--------------------

All inputs must share one data type and device. If you supply a
parameter tensor, its data type and device determine those of the
result. Otherwise, the operator uses the matrix defaults. It converts
fixed tensors to match.

.. jupyter-execute::

    mixed = Sum(
        signal=ScalarMatrix(2),
        baseline=torch.eye(2, dtype=torch.float32),
    )

    print("default build:", mixed(torch.tensor([0.0])).dtype)
    print(
        "float32 input:",
        mixed(torch.tensor([0.0], dtype=torch.float32)).dtype,
    )

The first build uses the matrix operands' default dtype, while the second follows the explicitly supplied parameter tensor.

The operator tree
-----------------

An operator can contain another operator. The operands then form a tree,
with ``/`` as the root. ``walk`` lists every node without evaluating the
matrices:

.. jupyter-execute::

    from torch_openreml.covariance import BlockDiagonal

    nested = Sum(
        inner=BlockDiagonal(
            DiagonalMatrix(2),
            ScalarMatrix(2),
        ),
        extra=ScalarMatrix(4),
    )
    theta = torch.tensor([0.0, 0.5, 1.0, 0.5])

    for path, node, params in nested.walk(theta):
        print(f"{path:16} {type(node).__name__:22} {params}")

The outer ``Sum`` receives all four parameters. The inner
``BlockDiagonal`` receives the first three, and ``extra`` receives the
last one. Use ``tree`` to evaluate the matrices and look them up by
the paths shown by ``walk``.

.. jupyter-execute::

    results = nested.tree(theta)

    print("paths:", list(results))
    print(results["inner/op_0"])

The tree shows the inputs of each nested operator. It stops at
individual matrices, even if they use other matrices internally.

Gradients
---------

Call ``grad`` to see how the result changes with each free parameter.
The derivative matrices follow the same order as ``free_param_names``.

.. jupyter-execute::

    grad, names = op.grad(theta)

    print("gradient shape:", grad.shape)
    print("gradient names:", names)

The composite has four free parameters and a 3 × 3 matrix, so the
Jacobian has shape ``(4, 3, 3)``.
