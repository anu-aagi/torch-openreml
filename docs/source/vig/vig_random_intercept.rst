.. _vig_random_intercept:

Random-Intercept Models
=======================

A random intercept lets each group have its own baseline response.
In a sleep study, for example, subjects can start at different levels
even if their responses change at the same rate each day.

Describe each grouping factor ``g`` with a pair of matrices ``(Z, G)``.
The design matrix ``Z`` has one row per observation and one column per
group. Each row contains a one in the column for its group and zeros
elsewhere. For ``m`` independent groups with a common variance, the
covariance matrix is

.. math::

    \boldsymbol{G} = \sigma^2 \boldsymbol{I}_m,

where :math:`\boldsymbol{I}_m` is the identity matrix of size ``m``.
Each diagonal entry of ``G`` is the variance of a group's random intercept.

Pass the same labels to :class:`~torch_openreml.covariance.DummyMatrix`
to build ``Z`` and :class:`~torch_openreml.covariance.ScalarMatrix` to
specify ``G``.

.. code-block:: python

    Z = DummyMatrix(g)
    G = ScalarMatrix(g)

Add one ``(Z, G)`` pair for each grouping factor. See
:ref:`vig_mixed_model_reml` for details of the fitting procedure.

Simulate a small sleep study
----------------------------

We follow six subjects at each of six sites for six days. Each row
records one subject's response on one day, giving 216 observations
for 36 subjects.

.. jupyter-execute::
    :hide-code:

    import pandas as pd
    import torch

    from torch_openreml import MixedModelREML
    from torch_openreml.covariance import DummyMatrix, ScalarMatrix

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=3, sci_mode=False)
    pd.set_option("display.precision", 3)

    generator = torch.Generator().manual_seed(2026)
    n_sites, n_per_site, n_days = 6, 6, 6
    n_subjects = n_sites * n_per_site

    site_of_subject = torch.arange(n_subjects) // n_per_site
    subject = torch.arange(n_subjects).repeat_interleave(n_days)
    site = site_of_subject[subject]
    day = torch.arange(n_days).repeat(n_subjects)

    b_site = 20.0 * torch.randn(n_sites, generator=generator)
    b_subject = 25.0 * torch.randn(n_subjects, generator=generator)
    y = (
        250.0
        + 10.0 * day
        + b_site[site]
        + b_subject[subject]
        + 25.0 * torch.randn(len(day), generator=generator)
    )

    data = pd.DataFrame(
        {
            "site": [f"site_{s:02d}" for s in site.tolist()],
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
    from torch_openreml.covariance import DummyMatrix, ScalarMatrix

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=3, sci_mode=False)
    pd.set_option("display.precision", 3)

    generator = torch.Generator().manual_seed(2026)
    n_sites, n_per_site, n_days = 6, 6, 6
    n_subjects = n_sites * n_per_site

    site_of_subject = torch.arange(n_subjects) // n_per_site
    subject = torch.arange(n_subjects).repeat_interleave(n_days)
    site = site_of_subject[subject]
    day = torch.arange(n_days).repeat(n_subjects)

    b_site = 20.0 * torch.randn(n_sites, generator=generator)
    b_subject = 25.0 * torch.randn(n_subjects, generator=generator)
    y = (
        250.0
        + 10.0 * day
        + b_site[site]
        + b_subject[subject]
        + 25.0 * torch.randn(len(day), generator=generator)
    )

    data = pd.DataFrame(
        {
            "site": [f"site_{s:02d}" for s in site.tolist()],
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

The two columns of ``X`` represent the population intercept and the
average change in response per day.

One random intercept
--------------------

Use the subject labels to build both matrices. ``Z_subject`` has
216 rows and 36 columns. ``G_subject`` has 36 rows and 36 columns,
one for each subject.

.. jupyter-execute::

    Z_subject = DummyMatrix(data["subject"])
    G_subject = ScalarMatrix(data["subject"])

    reml_subject = MixedModelREML(subject=(Z_subject, G_subject))
    reml_subject.optimize(y, X)

    reml_subject.build_params(out_format="dict")

The output gives two variances. ``G/sigma^2`` measures how much
baseline responses vary between subjects. ``R/sigma^2`` measures the
remaining variation within subjects. Omitting ``R`` gives independent
residuals with a common variance, :math:`\sigma^2 \boldsymbol{I}`.

Multiple random intercepts
--------------------------

Subjects at the same site may have similar baseline responses.
Add a site intercept so that each subject's baseline includes both
a site effect and an individual effect.

.. jupyter-execute::

    Z_site = DummyMatrix(data["site"])
    G_site = ScalarMatrix(data["site"])

    reml_site_subject = MixedModelREML(
        site=(Z_site, G_site),
        subject=(Z_subject, G_subject),
    )
    reml_site_subject.optimize(y, X)

    reml_site_subject.build_params(out_format="dict")

The names now tell you which variance belongs to which grouping factor.
``G/site/sigma^2`` describes variation between sites and
``G/subject/sigma^2`` describes variation between subjects within sites.

After fitting
-------------

Check convergence before interpreting the estimates. The model stores
the training data, so you can call these methods without passing it again.

.. jupyter-execute::

    print("converged:", reml_site_subject.is_converged())
    print("loglik:", reml_site_subject.loglik()[0])
    print("fixed effects:", reml_site_subject.blue())
    print("fixed-effect SEs:", torch.sqrt(reml_site_subject.var_blue()))

    blups = reml_site_subject.blup_per_term()
    print("site BLUPs:", blups["site"])
    print("subject BLUPs:", blups["subject"])

``blue()`` returns the estimated population intercept and daily change.
The square roots of ``var_blue()`` are their standard errors.
``blup_per_term()`` returns separate predictions for sites and subjects.

