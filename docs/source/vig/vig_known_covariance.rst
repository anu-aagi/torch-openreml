.. _vig_known_covariance:

Random Effects with a Known Covariance
======================================

Suppose you know how strongly the effects of nearby sites are
correlated, but you do not know how much the effects vary. You can
supply the correlation matrix and estimate a single variance that
scales it. The same approach works with kinship, pedigree or
phylogenetic relationship matrices.

We use the linear mixed model

.. math::

    \boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta}
    + \boldsymbol{Z}\boldsymbol{u} + \boldsymbol{e},
    \qquad
    \boldsymbol{u} \sim N(\boldsymbol{0}, \sigma^2 \boldsymbol{A}),
    \qquad
    \boldsymbol{e} \sim N(\boldsymbol{0}, \sigma_e^2 \boldsymbol{I}),

where :math:`\boldsymbol{A}` gives the known relationships.
The model estimates the scale :math:`\sigma^2`, giving the
random-effect covariance

.. math::

    \boldsymbol{G} = \sigma^2 \boldsymbol{A}.

Use :class:`~torch_openreml.covariance.Product` to multiply the known
matrix by the estimated scale.

.. code-block:: python

    G = Product(
        scale=ScalarMatrix(n_levels),
        known=A,
    )

Here, ``ScalarMatrix(n_levels)`` represents
:math:`\sigma^2 \boldsymbol{I}`. ``Product`` combines it with the
known matrix :math:`\boldsymbol{A}` through ordinary matrix
multiplication to obtain :math:`\sigma^2 \boldsymbol{A}`.

For independent random intercepts, see :ref:`vig_random_intercept`.

Define the known matrix
-----------------------

In this example we have six sites. The correlation between sites
:math:`i` and :math:`j` is :math:`A_{ij} = 0.3^{|i-j|}`. Adjacent sites
have correlation 0.3, and sites two steps apart have correlation 0.09.

.. jupyter-execute::

    import pandas as pd
    import torch

    from torch_openreml import MixedModelREML
    from torch_openreml.covariance import DummyMatrix, Product, ScalarMatrix

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=3, sci_mode=False)
    pd.set_option("display.precision", 3)

    n_sites = 6
    site_index = torch.arange(n_sites)
    A = 0.3 ** (site_index[:, None] - site_index[None, :]).abs()

    A

The matrix ``A`` must be symmetric and positive semidefinite. It has
one row and column per site. List the sites in the same order as the
columns of the random-effect design matrix ``Z``.

Simulate the data
-----------------

Each site is observed on 20 days. Correlated site effects are drawn
as :math:`\boldsymbol{u} = 10 \boldsymbol{L}\boldsymbol{z}`, where
:math:`\boldsymbol{A} = \boldsymbol{L}\boldsymbol{L}^\top` and
:math:`\boldsymbol{z} \sim N(\boldsymbol{0}, \boldsymbol{I})`.

.. jupyter-execute::
    :hide-code:

    generator = torch.Generator().manual_seed(2026)
    n_per_site = 20
    n_obs = n_sites * n_per_site

    site = torch.arange(n_sites).repeat_interleave(n_per_site)
    day = torch.arange(n_per_site).repeat(n_sites)

    L = torch.linalg.cholesky(A)
    z = torch.randn(n_sites, generator=generator)
    u = 10.0 * (L @ z)
    e = 6.0 * torch.randn(n_obs, generator=generator)
    y = 50.0 + 3.0 * day + u[site] + e

    data = pd.DataFrame(
        {
            "site": [f"site_{s:02d}" for s in site.tolist()],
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

    # A is defined in the setup cell above.
    generator = torch.Generator().manual_seed(2026)
    n_per_site = 20
    n_obs = n_sites * n_per_site

    site = torch.arange(n_sites).repeat_interleave(n_per_site)
    day = torch.arange(n_per_site).repeat(n_sites)

    L = torch.linalg.cholesky(A)
    z = torch.randn(n_sites, generator=generator)
    u = 10.0 * (L @ z)
    e = 6.0 * torch.randn(n_obs, generator=generator)
    y = 50.0 + 3.0 * day + u[site] + e

    data = pd.DataFrame(
        {
            "site": [f"site_{s:02d}" for s in site.tolist()],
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

``X`` contains only the fixed effects: an intercept and ``day``.

Fit the model
-------------

Use ``DummyMatrix`` to construct the random-intercept design matrix for
the sites. Specify the known covariance structure in ``G`` using
``Product``. The residual covariance is omitted, so it defaults to
:math:`\sigma_e^2 \boldsymbol{I}`.

.. jupyter-execute::

    Z = DummyMatrix(data["site"])
    G = Product(scale=ScalarMatrix(data["site"]), known=A)

    reml = MixedModelREML(site=(Z, G))
    reml.optimize(y, X)

    reml.build_params(out_format="dict")

With 20 days at each of six sites, ``Z`` has 120 rows and six
columns. ``ScalarMatrix`` counts the distinct site labels and builds
a six-by-six diagonal matrix.

``G/scale/sigma^2`` estimates the site variance :math:`\sigma^2` in
:math:`\boldsymbol{G} = \sigma^2 \boldsymbol{A}`. ``R/sigma^2`` estimates
the residual variance.


What the fitted covariance looks like
-------------------------------------

Use ``tree()`` to inspect the estimated covariance between sites.

.. jupyter-execute::

    reml.tree()["G"]

The diagonal entries give the estimated site variances, while the
off-diagonal entries represent the fitted covariances
:math:`\hat{\sigma}^2 A_{ij}`.


After fitting
-------------

.. jupyter-execute::

    print("converged:", reml.is_converged())
    print("loglik:", reml.loglik()[0])
    print("fixed effects:", reml.blue())
    print("fixed-effect SEs:", torch.sqrt(reml.var_blue()))
    print("first five site BLUPs:")
    print(reml.blup_per_term()["site"][:5])

``blup_per_term()`` gives one predicted effect for each site, in the
same order as the columns of ``Z``.

