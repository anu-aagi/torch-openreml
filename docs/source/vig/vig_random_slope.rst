.. _vig_random_slope:

Random-Slope Models
===================

A random slope lets the effect of a predictor vary between groups.
In this sleep study, some subjects' responses change more quickly
than others. The fixed slope describes the average daily change.
Each random slope describes a subject's deviation from that average.

To let both the baseline and the daily change vary, give each subject
two columns in the design matrix ``Z``. The first represents the
intercept and the second represents the slope. For subject :math:`i`,
the rows for that subject and the corresponding covariance are

.. math::

    \boldsymbol{Z}_i = \begin{bmatrix} 1 & \text{day}_{i1} \\
                          1 & \text{day}_{i2} \\
                          \vdots & \vdots \\
                          1 & \text{day}_{in_i}
           \end{bmatrix},
    \qquad
    \boldsymbol{G}_{\text{subject}} =
    \begin{bmatrix}
        \tau_{00} & \tau_{01} \\
        \tau_{01} & \tau_{11}
    \end{bmatrix}.

Here :math:`n_i` is the number of measurements for subject :math:`i`.
In these two columns, the rows for other subjects contain zeros.
The diagonal of :math:`\boldsymbol{G}_{\text{subject}}` gives the
intercept and slope variances. The off-diagonal entries give their
covariance.

If all subjects share the same baseline, keep only the slope column
for each subject and use a common slope variance.

For a model with varying baselines and a common slope, see
:ref:`vig_random_intercept`. For more on estimation, see
:ref:`vig_mixed_model_reml`.

Simulate a sleep study
----------------------

We measure each of 72 subjects on eight days, giving 576 observations.
Each row records one subject's response on one day.

.. jupyter-execute::
    :hide-code:

    import pandas as pd
    import torch

    from torch_openreml import MixedModelREML
    from torch_openreml.covariance import (
        Augment,
        DummyMatrix,
        Gram,
        HadamardProduct,
        IdentityMatrix,
        KroneckerProduct,
        LowerTriangularMatrix,
        ScalarMatrix,
    )

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=3, sci_mode=False)
    pd.set_option("display.precision", 3)

    generator = torch.Generator().manual_seed(2026)
    n_subjects, n_days = 72, 8

    subject = torch.arange(n_subjects).repeat_interleave(n_days)
    day = torch.arange(n_days).repeat(n_subjects)

    z_intercept = torch.randn(n_subjects, generator=generator)
    z_slope = torch.randn(n_subjects, generator=generator)
    b_intercept = 30.0 * z_intercept
    b_slope = 10.0 * (-0.5 * z_intercept + 0.75**0.5 * z_slope)

    y = (
        250.0
        + 10.0 * day
        + b_intercept[subject]
        + b_slope[subject] * day
        + 25.0 * torch.randn(len(day), generator=generator)
    )

    data = pd.DataFrame(
        {
            "subject": [f"subject_{i:02d}" for i in subject.tolist()],
            "day": day.numpy(),
            "y": y.numpy(),
        }
    )

    y = torch.tensor(data["y"].values)
    X = torch.stack(
        [
            torch.ones(len(data)),
            torch.tensor(data["day"].values, dtype=torch.float64),
        ],
        dim=1,
    )
    data.head()

The following table summarises each variable.

.. jupyter-execute::
    :hide-code:

    data.describe(include="all").T[
        ["count", "unique", "top", "freq", "mean", "std", "min", "max"]
    ]

.. raw:: html

   <details>
   <summary><strong>Show simulation code</strong></summary>

.. code-block:: python

    # Same code as the hidden cell above.
    import pandas as pd
    import torch

    from torch_openreml import MixedModelREML
    from torch_openreml.covariance import (
        Augment,
        DummyMatrix,
        Gram,
        HadamardProduct,
        IdentityMatrix,
        KroneckerProduct,
        LowerTriangularMatrix,
        ScalarMatrix,
    )

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=3, sci_mode=False)
    pd.set_option("display.precision", 3)

    generator = torch.Generator().manual_seed(2026)
    n_subjects, n_days = 72, 8

    subject = torch.arange(n_subjects).repeat_interleave(n_days)
    day = torch.arange(n_days).repeat(n_subjects)

    z_intercept = torch.randn(n_subjects, generator=generator)
    z_slope = torch.randn(n_subjects, generator=generator)
    b_intercept = 30.0 * z_intercept
    b_slope = 10.0 * (-0.5 * z_intercept + 0.75**0.5 * z_slope)

    y = (
        250.0
        + 10.0 * day
        + b_intercept[subject]
        + b_slope[subject] * day
        + 25.0 * torch.randn(len(day), generator=generator)
    )

    data = pd.DataFrame(
        {
            "subject": [f"subject_{i:02d}" for i in subject.tolist()],
            "day": day.numpy(),
            "y": y.numpy(),
        }
    )

    y = torch.tensor(data["y"].values)
    X = torch.stack(
        [
            torch.ones(len(data)),
            torch.tensor(data["day"].values, dtype=torch.float64),
        ],
        dim=1,
    )

.. raw:: html

   </details>

The columns of ``X`` represent the population intercept and the average
daily change in response.

A random-slope-only model
-------------------------

Multiply each row of the subject indicator matrix by the day of that
observation. This gives a separate slope column for each subject.

.. jupyter-execute::

    D = DummyMatrix(data["subject"])
    day_values = torch.tensor(data["day"].values).to(torch.float64).unsqueeze(-1)
    Z_slope = HadamardProduct(group=D, x=day_values)

    reml_slope = MixedModelREML(subject=(Z_slope, ScalarMatrix(data["subject"])))
    reml_slope.optimize(y, X)

    reml_slope.build_params(out_format="dict")

Each column of ``Z_slope`` corresponds to a subject. Its entries are the
observed ``day`` values for that subject and zero for all other subjects.
``ScalarMatrix`` uses the subject labels to determine the number of
random effects and specifies their common variance.

All subjects have the same expected response on day zero because
the random slope contributes zero on that day. ``G/sigma^2`` is the
variance of the subject slopes. Since we omitted ``R``, the model uses
:math:`\sigma^2 \boldsymbol{I}` for the residual covariance and reports
the residual variance as ``R/sigma^2``.

Random intercept and slope
--------------------------

To let subjects start at different levels, add the intercept columns
back to the design. ``Augment`` places the 72 intercept columns from
``DummyMatrix`` first, followed by the 72 slope columns.

The corresponding covariance matrix is constructed as :math:`G_2 \otimes I`,
where :math:`G_2` is a shared :math:`2 \times 2` covariance matrix for the intercept and
slope:

.. jupyter-execute::

    Z_subject = Augment(
        intercept=D,
        slope=HadamardProduct(group=D, x=day_values),
    )

    G_subject = KroneckerProduct(
        covariance=Gram(
            LowerTriangularMatrix(2, 2),
            gram_type="xxt",
        ),
        subject=IdentityMatrix(n_subjects),
    )

    reml_subject = MixedModelREML(subject=(Z_subject, G_subject))
    reml_subject.optimize(y, X)

    reml_subject.build_params(out_format="dict")

Here, ``Z_subject`` has 144 columns: 72 intercept columns followed by
72 slope columns. ``KroneckerProduct`` takes the :math:`2 \times 2` covariance first
and the subject identity matrix second, producing
:math:`G_2 \otimes I`. The resulting matrix consists of four :math:`72 \times 72`
blocks. The covariance parameters are shared across subjects, while
random effects from different subjects are independent.

The order of the rows and columns in ``G`` must match the columns in
``Z``. If you put each subject's intercept next to their slope, reverse
the Kronecker product to :math:`I \otimes G_2`.

``Gram(..., gram_type="xxt")`` parameterises the :math:`2 \times 2` covariance block
as :math:`G_2 = LL^\top`, ensuring that it is positive semidefinite. The
estimated parameters correspond to the entries of the lower-triangular
factor:

.. code-block:: text

    G/covariance/op_0/L_0_0   L[0, 0]
    G/covariance/op_0/L_1_0   L[1, 0]
    G/covariance/op_0/L_1_1   L[1, 1]

Use the estimated entries of the lower-triangular factor to reconstruct
the covariance of the intercept and slope.

.. jupyter-execute::

    reml_subject.tree()["G/covariance"]

Independent intercept and slope
-------------------------------

To fix the covariance at zero, fit the intercept and slope as separate
random terms. Each term has its own variance.

.. jupyter-execute::

    reml_independent = MixedModelREML(
        subject_intercept=(D, ScalarMatrix(data["subject"])),
        subject_slope=(Z_slope, ScalarMatrix(data["subject"])),
    )
    reml_independent.optimize(y, X)

    reml_independent.build_params(out_format="dict")

With several terms, the names include the term name:
``G/subject_intercept/sigma^2`` and ``G/subject_slope/sigma^2``. This form
forces the intercept-slope covariance to zero.

After fitting
-------------

Return to the model with correlated intercepts and slopes. Check
convergence, then inspect the population estimates and the predicted
deviations for each subject.

.. jupyter-execute::

    print("converged:", reml_subject.is_converged())
    print("loglik:", reml_subject.loglik()[0])
    print("fixed effects:", reml_subject.blue())
    print("fixed-effect SEs:", torch.sqrt(reml_subject.var_blue()))

    blups = reml_subject.blup_per_term()["subject"]
    print("first three subject BLUPs (intercept, slope):")
    print(blups.reshape(2, n_subjects).T[:3])

``blup_per_term()["subject"]`` returns the predictions in the same order
as the columns of ``Z_subject``. The first 72 are intercept deviations
and the next 72 are slope deviations. Reshaping and transposing gives
one row per subject. Add each pair to the fixed intercept and slope
to obtain that subject's fitted line.
