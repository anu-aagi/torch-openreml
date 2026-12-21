.. _vig_matrix:

The Matrix Interface
====================

A matrix object describes how to build a tensor from model parameters.
For example, a model with three independent groups and a common variance
needs a square matrix with that variance on the diagonal and zeros
elsewhere. As the optimiser tries different variances, the diagonal
changes and the zeros stay fixed.

This guide shows how to inspect the parameters, set starting values,
fix selected parameters and calculate derivatives.

A matrix is a function of parameters
------------------------------------

Use :class:`~torch_openreml.covariance.ScalarMatrix` for this example.
The matrix is :math:`\sigma^2 \boldsymbol{I}` and its single free
parameter is named ``sigma^2``.

.. jupyter-execute::

    import torch

    from torch_openreml.covariance import ScalarMatrix

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=3, sci_mode=False)

    mat = ScalarMatrix(3)

    print("shape:", mat.shape)
    print("parameters:", mat.param_names)
    print("free parameters:", mat.free_param_names)
    print("number of parameters:", mat.num_params)
    print("number of free parameters:", mat.num_free_params)

Each parameter has three settings. ``fixed`` determines whether the
optimiser can change it, ``default`` gives its starting value and
``trans`` converts that value to the scale used in the matrix.

.. jupyter-execute::

    mat.param_specs["sigma^2"]

Call ``mat()`` to build the matrix using its default values.

.. jupyter-execute::

    mat()

``ScalarMatrix`` uses the transform :math:`\sigma^2 = e^{2\theta}`.
The default free parameter is ``0``, so the default matrix is the
identity. Passing ``0.5`` gives :math:`e^{2(0.5)} = e` on the diagonal:

.. jupyter-execute::

    theta = torch.tensor([0.5])
    mat(theta)

The optimiser works with the log standard deviation. The matrix uses
the variance. Compare the two values with ``build_params``.

.. jupyter-execute::

    print("transformed:", mat.build_params(theta))
    print("untransformed:", mat.build_params(theta, trans=False))
    print("named:", mat.build_params(theta, out_format="dict"))

You can supply parameters by name using a dictionary. This is useful
when a matrix has several parameters and you want to make clear which
value belongs to each one.

.. jupyter-execute::

    named_theta = {"sigma^2": torch.tensor([0.5])}

    print("matrix:")
    print(mat(named_theta))
    print("named values:", mat.build_params(named_theta))

    named_grad, _ = mat.grad(named_theta)

    print("named gradient shape:", named_grad.shape)

Include every free parameter exactly once. The matrix reads the
values in ``free_param_names`` order, regardless of the order of the
dictionary keys.

Fixed parameters
----------------

Parameters can be fixed without removing them from the specification.
Here the variance is fixed at its default value:

.. jupyter-execute::

    fixed = ScalarMatrix(3)
    fixed.set_param_specs("sigma^2", fixed=True)

    print("free parameters:", fixed.free_param_names)
    print("built:", fixed.build_params(out_format="dict"))
    print("without fixed:", fixed.build_params(include_fixed=False))
    print("gradient:", fixed.grad())

The variance still appears in ``build_params()``, but the optimiser
can no longer change it. With no free parameters left, ``grad()``
returns ``(None, [])``.

Changing several specifications
-------------------------------

Use ``set_param_specs`` to change several settings in one call.
Here ``"/"`` selects all three variances. The list ``[True, False, True]``
fixes the first and third variances and leaves the middle one free.

.. jupyter-execute::

    from torch_openreml.covariance import DiagonalMatrix
    from torch_openreml.covariance.transform import TransformExp

    diag = DiagonalMatrix(3)

    diag.set_param_specs(
        "/",
        default=torch.tensor([0.0, 0.0, 0.5]),
        fixed=[True, False, True],
    )
    diag.set_param_specs("sigma^2_1", trans=TransformExp())

    print("free parameters:", diag.free_param_names)
    print("built:", diag.build_params(torch.tensor([0.5])))
    print(
        "named:",
        diag.build_params(torch.tensor([0.5]), out_format="dict"),
    )

The second call changes only the transform for ``sigma^2_1``. The
middle variance now uses :math:`e^\theta`. The last variance keeps
its original transform :math:`e^{2\theta}` and its fixed input of
``0.5``, so its value is :math:`e`. Both fixed variances appear in
the output.

Gradients
---------

``grad`` returns the Jacobian of the matrix with respect to the free
parameters, together with the parameter names:

.. jupyter-execute::

    grad, names = mat.grad(theta)

    print("shape:", grad.shape)
    print("names:", names)
    print("diagonal of the first Jacobian:", torch.diagonal(grad[0]))

For each free parameter, ``grad`` returns a matrix of derivatives with
the same shape as the original matrix. Stacking these matrices gives
a Jacobian of shape ``(num_free_params, rows, columns)``. For
``ScalarMatrix`` there is just one derivative matrix. It has
:math:`2e^{2\theta}` on the diagonal and zeros elsewhere.

The default mode tries a closed-form gradient and falls back to automatic
differentiation. The two should agree:

.. jupyter-execute::

    mat.grad_mode = "auto"
    grad_auto, _ = mat.grad(theta)
    mat.grad_mode = "default"

    torch.allclose(grad, grad_auto)

The modes are ``"default"``, ``"manual"`` and ``"auto"``. A matrix that
does not implement ``manual_grad`` falls back to autodiff under
``"default"``; forcing ``"manual"`` raises instead.

Inverses
--------

Some matrices also provide a closed-form inverse:

.. jupyter-execute::

    inverse = mat.manual_inverse(theta)

    print(inverse)
    print(
        "matches numerical inverse:",
        torch.allclose(inverse, torch.linalg.inv(mat(theta))),
    )

If the matrix has no closed-form inverse, ``manual_inverse`` raises
``NotImplementedError``. You can still invert a nonsingular matrix
numerically with ``torch.linalg.inv(mat(theta))``.

An operator can also invert its inputs separately. If an input's
``manual_inverse`` raises an exception, the operator tries a dense
inverse only when ``allow_operand_inverse_fallback=True``.
``BlockDiagonal``, ``KroneckerProduct``, ``Product`` and ``Transpose``
enable this option. The base ``Operator`` disables it.

Similarly, ``manual_cholesky`` returns a lower-triangular factor.
``BlockDiagonal``, ``KroneckerProduct`` and ``Transpose`` can combine the
factors of their inputs. They enable ``allow_operand_cholesky_fallback``
so that if an input's method raises an exception, they can factor that
input numerically. The base ``Operator`` disables this option.

For either operation, the helper raises ``NotImplementedError`` if the
input's method fails and the numerical fallback is disabled or also fails.

A structured example
--------------------

:class:`~torch_openreml.covariance.AR1Matrix` has two parameters,
``sigma^2`` and ``rho``:

.. jupyter-execute::

    from torch_openreml.covariance import AR1Matrix

    ar = AR1Matrix(4)

    print("parameters:", ar.param_names)
    print("free parameters:", ar.free_param_names)
    print("default matrix:")
    print(ar())

The default correlation is zero and the default variance is one.
In the next example, the first parameter stays at zero, so the
variance stays at one. Changing the second parameter changes the
correlation between neighbouring observations.

.. jupyter-execute::

    ar_params = torch.tensor([0.0, 0.5])

    print(ar.build_params(ar_params, out_format="dict"))
    print(ar(ar_params))

The same interface works for the gradient:

.. jupyter-execute::

    ar_grad, ar_names = ar.grad(ar_params)

    print("shape:", ar_grad.shape)
    print("names:", ar_names)

Fixed matrices and design matrices
----------------------------------

:class:`~torch_openreml.covariance.DummyMatrix` builds a design matrix
from group labels. Here the four observations belong to three groups.
The matrix has four rows and three columns. The first and third rows
are identical because both observations belong to group ``"a"``.

.. jupyter-execute::

    from torch_openreml.covariance import DummyMatrix

    design = DummyMatrix(["a", "b", "a", "c"])

    print("shape:", design.shape)
    print("columns:", design.colnames)
    print("free parameters:", design.free_param_names)
    print(design())

The labels determine the entire matrix, so it has no free parameters.
Use ``transform`` to encode new observations in the original column order.
An unseen group gets a row of zeros.

.. jupyter-execute::

    print(design.grad())
    print(design.transform(["a", "c", "z"]))

:class:`~torch_openreml.covariance.KnownMatrix` wraps a fixed tensor and
can still provide an inverse when the tensor is square and invertible:

.. jupyter-execute::

    from torch_openreml.covariance import KnownMatrix

    known = KnownMatrix(torch.tensor([[1.0, 0.25], [0.25, 1.0]]))

    print(known())
    print(known.manual_inverse())
    print(known.grad())

Custom matrices
---------------

:class:`~torch_openreml.covariance.SimpleMatrix` is the shortest route
to a custom matrix. Supply the number of free parameters and a callable
that returns the matrix:

.. jupyter-execute::

    from torch_openreml.covariance import SimpleMatrix

    def equicorrelation(theta):
        rho = torch.sigmoid(theta[0])
        return (1 - rho) * torch.eye(3) + rho * torch.ones(3, 3)

    custom = SimpleMatrix(1, equicorrelation)

    print("parameters:", custom.param_names)
    print(custom())

``SimpleMatrix`` infers the shape on the first call, uses identity
transforms, and falls back to automatic differentiation:

.. jupyter-execute::

    custom_grad, _ = custom.grad()

    print("gradient shape:", custom_grad.shape)

For a production matrix, subclass
:class:`~torch_openreml.covariance.Matrix` directly when you need fixed
parameters, custom transforms, analytic gradients, or a closed-form
inverse.

Method summary
--------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Member
     - Purpose
   * - ``shape``
     - Output shape after construction.
   * - ``param_names``, ``free_param_names``
     - All parameter names and the trainable subset.
   * - ``num_params``, ``num_free_params``
     - Number of all and trainable parameters.
   * - ``param_specs``
     - Per-parameter ``fixed``, ``default`` and ``trans`` entries.
   * - ``__call__``
     - Build the matrix from free parameters.
   * - ``build_params``
     - Accept a flat tensor or name-keyed dictionary; merge free and
       fixed values, apply transforms, and return a tensor or dictionary.
   * - ``set_param_specs``
     - Change ``fixed``, ``default`` or ``trans`` in place; ``"/"``
       addresses every parameter and lists provide per-parameter values.
   * - ``grad``
     - Jacobian with respect to free parameters, shape
       ``(num_free, rows, cols)``.
   * - ``manual_grad``, ``auto_grad``
     - Force a closed-form or automatic gradient.
   * - ``manual_inverse``
     - Closed-form inverse when the class provides one.

Each matrix defines how its parameters determine its entries. Once
you implement that interface, the same fitting code can use your
custom covariance structure.

For a first model, continue with :ref:`vig_random_intercept`.
