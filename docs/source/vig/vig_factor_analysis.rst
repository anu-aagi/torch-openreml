.. _vig_factor_analysis:

Factor Analysis of a Multi-Environment Trial
============================================

A genotype that yields well in one environment may also perform well
in another. In a multi-environment trial (MET), we can use these
relationships to predict how a genotype might perform in an environment
where it has yet to be tested.

An unstructured covariance matrix for :math:`m` environments has
:math:`m(m+1)/2` parameters. For six environments, that is 21 parameters.
A factor-analytic (FA) model describes the shared variation with a few
latent factors. Each environment also has its own component of variance,
called its *uniqueness*.

We fit a two-factor model, FA(2), to a simulated trial and compare the
estimates with the values used to generate the data. We then repeat the
analysis after removing half the genotype and environment combinations
to see how well the model predicts the missing observations.

The model
---------

For genotype :math:`i = 1, \ldots, n`, environment :math:`j = 1, \ldots, m`
and replicate :math:`r = 1, \ldots, R`, write

.. math::

    y_{ijr}
    =
    \mu_j
    +
    g_{ij}
    +
    \varepsilon_{ijr},
    \qquad
    \mathbf{g}_i
    =
    (g_{i1}, \ldots, g_{im})^\top
    \sim
    \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}),
    \qquad
    \varepsilon_{ijr} \sim \mathcal{N}(0, \sigma^2).

The genotype-by-environment effects follow a factor-analytic covariance
structure with :math:`k` latent factors,

.. math::

    \boldsymbol{\Sigma}
    =
    \boldsymbol{\Lambda}\boldsymbol{\Lambda}^\top
    +
    \boldsymbol{\Psi},
    \qquad
    \boldsymbol{\Psi} = \operatorname{diag}(\psi_1, \ldots, \psi_m),

where :math:`\boldsymbol{\Lambda}` is the :math:`m \times k` factor-loading
matrix and :math:`\psi_j` is the uniqueness of environment :math:`j`.
Stacking the observations gives the linear mixed model

.. math::

    \mathbf{y}
    =
    \mathbf{X}\boldsymbol{\beta}
    +
    \mathbf{Z}\mathbf{g}
    +
    \boldsymbol{\varepsilon},
    \qquad
    \mathbf{g} \sim \mathcal{N}(\mathbf{0}, \mathbf{G}),
    \qquad
    \mathbf{G} = \mathbf{I}_n \otimes \boldsymbol{\Sigma},
    \qquad
    \mathbf{R} = \sigma^2 \mathbf{I}_N,

where

- :math:`\mathbf{X}` has one column per environment, with
  :math:`\boldsymbol{\beta}` containing the environment means :math:`\mu_j`,
- :math:`\mathbf{Z}` maps each observation to its genotype-by-environment
  cell,
- :math:`\mathbf{g}` contains the cell effects,
- :math:`\mathbf{I}_n \otimes \boldsymbol{\Sigma}` specifies that the
  :math:`m`-vector of effects for each genotype has covariance
  :math:`\boldsymbol{\Sigma}`, and that genotypes are independent.

See :ref:`vig_mixed_model_reml` for the general formulation of the mixed
model and the REML estimator.

Identification
~~~~~~~~~~~~~~

Different loading matrices can give the same covariance
:math:`\boldsymbol{\Sigma} = \boldsymbol{\Lambda}\boldsymbol{\Lambda}^\top + \boldsymbol{\Psi}`.
For instance, rotating the factors leaves the covariance unchanged.
To fix the orientation, we set the entries above the diagonal of
:math:`\boldsymbol{\Lambda}` to zero, so :math:`\Lambda_{ij} = 0`
whenever :math:`j > i`.

We can still reverse the sign of every loading in a column without
changing the covariance. Keep this in mind when comparing estimated
loadings with the values used in the simulation.

The data
--------

The package includes the trial as ``torch_openreml.example_data.fa_met``.
We have 100 genotypes, six environments and two replicates of every
genotype in each environment.

.. jupyter-execute::

    import torch

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=4, sci_mode=False)

    from torch_openreml import MixedModelREML
    from torch_openreml.covariance import (
        DiagonalMatrix,
        DummyMatrix,
        Gram,
        IdentityMatrix,
        KroneckerProduct,
        LowerTriangularMatrix,
        ScalarMatrix,
        Sum,
    )
    from torch_openreml.example_data import fa_met, fa_met_params

    fa_met.head()

Each of the 1,200 rows describes one plot. The columns ``genotype``,
``environment`` and ``rep`` identify the plot. The ``yield`` column contains
the observed response. The ``genetic`` column contains the simulated
genetic effect shared by the two replicates of each genotype in a
given environment.

The package also provides the simulation parameters in
``torch_openreml.example_data.fa_met_params``, read from ``fa_met_params.json``.

.. jupyter-execute::

    means = torch.tensor(fa_met_params["means"])
    loadings = torch.tensor(fa_met_params["loadings"])
    uniqueness = torch.tensor(fa_met_params["uniqueness"])
    sigma2 = fa_met_params["sigma2"]

    Sigma_g = loadings @ loadings.T + torch.diag(uniqueness)
    print(f"{means=}")
    print(f"{loadings=}")
    print(f"{sigma2=}")
    print(f"{Sigma_g=}")

Use plot yields for the response :math:`\mathbf{y}`. The design matrix
:math:`\mathbf{X}` has one column per environment, so each fixed-effect
coefficient estimates the mean yield in one environment.

.. jupyter-execute::

    genotype = fa_met["genotype"]
    environment = fa_met["environment"]

    y = torch.tensor(fa_met["yield"].values)
    X = DummyMatrix(environment)()

Specifying the covariance
-------------------------

The covariance of the genotype-by-environment cell effects is a sum of a rank-:math:`k` term and a
diagonal term.  :class:`~torch_openreml.covariance.Gram` with
``gram_type="xxt"`` turns the free loading matrix into
:math:`\boldsymbol{\Lambda}\boldsymbol{\Lambda}^\top`, and
:class:`~torch_openreml.covariance.LowerTriangularMatrix` provides the
free entries of :math:`\boldsymbol{\Lambda}` with the upper triangle fixed at
zero:

.. jupyter-execute::

    Z = DummyMatrix(genotype, environment)

    k = 2

    G = KroneckerProduct(
        genotype=IdentityMatrix(genotype),
        environment=Sum(
            factors=Gram(
                loadings=LowerTriangularMatrix(environment, k),
                gram_type="xxt",
            ),
            uniqueness=DiagonalMatrix(environment),
        ),
    )

    reml = MixedModelREML(g_by_e=(Z, G), R=ScalarMatrix(len(y)))

- :class:`~torch_openreml.covariance.DummyMatrix` builds the
  :math:`1200 \times 600` incidence matrix with one column per
  genotype-by-environment cell.
- :class:`~torch_openreml.covariance.LowerTriangularMatrix` builds the :math:`6 \times 2` lower triangular matrix with
  11 free entries :math:`\lambda_{00}, \lambda_{10}, \lambda_{11}, \ldots, \lambda_{50},
  \lambda_{51}`, and a structural zero in the upper
  triangle.
- :class:`~torch_openreml.covariance.DiagonalMatrix` supplies the six
  uniquenesses :math:`\psi_j`.
- :class:`~torch_openreml.covariance.KroneckerProduct` forms
  :math:`\mathbf{I}_{100} \otimes \boldsymbol{\Sigma}`.  The genotype factor
  is an :class:`~torch_openreml.covariance.IdentityMatrix`, so it has no free
  parameters. All of the free parameters live in the environment factor.
- :class:`~torch_openreml.covariance.ScalarMatrix` supplies
  :math:`\mathbf{R} = \sigma^2 \mathbf{I}`.  It could be omitted, since it is
  the default residual covariance, but it is written out here for clarity.

Parameter names and ordering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Free parameters follow the order
:math:`[\boldsymbol{\theta}_Z, \boldsymbol{\theta}_G, \boldsymbol{\theta}_R]`.
The labels fully determine ``Z``, so it contributes no parameters.
The parameters of ``G`` therefore come first, followed by the residual
parameter from ``R``.

.. jupyter-execute::

    names = reml.V.free_param_names
    names

The names follow the paths of the covariance tree:

- ``G/environment/factors/loadings/L_i_j`` is the loading of environment
  :math:`i` on factor :math:`j`.
- ``G/environment/uniqueness/sigma^2_j`` is the uniqueness
  :math:`\psi_j`.
- ``R/sigma^2`` is the residual variance.

The model estimates 18 free parameters. Eleven are unconstrained
loadings. The other seven are log standard deviations for the six
environment-specific components and the residual. The transform
:math:`e^{2\theta}` converts each log standard deviation to a variance,
so a starting value of zero gives a variance of one.

Fitting the model
-----------------

The model is fitted with the default ``"auto"`` method, which selects the
C-form for this covariance structure:

.. jupyter-execute::

    names, theta_hat = reml.optimize(y, X, verbose=1)

The columns of the iteration log are the norm of the score vector
:math:`\lVert\nabla\rVert`, the length of the average-information step
:math:`\lVert\Delta\rVert`, the step length :math:`\eta` after any
backtracking, the length of the clipped step actually taken
:math:`\lVert\Delta^{c}\rVert`, whether the step was accepted, and the
restricted log-likelihood.  The fit converges in 17 iterations, in about a
second and a half.

In ``theta_hat``, the first 11 entries are loadings. The next six
are the log standard deviations for individual environments, and the
last is the log residual standard deviation.

.. jupyter-execute::

    theta_hat

For interpretation, :meth:`~torch_openreml.MixedModelREML.build_params`
applies the transforms and returns the parameters on the model scale.  It can
return them as a name-keyed dictionary, which is convenient for picking out
individual components:

.. jupyter-execute::

    params = reml.build_params(out_format="dict")
    params

The estimated residual variance, ``R/sigma^2``, is approximately 0.30,
close to the value of 0.3 used in the simulation.

Use ``tree()`` to inspect the fitted matrices. Look up
:math:`\boldsymbol{\Sigma}` at ``"G/environment"``, the loadings at
``"G/environment/factors/loadings"`` and the diagonal matrix of
uniquenesses at ``"G/environment/uniqueness"``.

.. jupyter-execute::

    tree = reml.tree()

    Sigma_hat = tree["G/environment"]
    Lambda_hat = tree["G/environment/factors/loadings"]
    Psi_hat = tree["G/environment/uniqueness"]

.. jupyter-execute::

    Psi_hat

The estimated uniquenesses differ somewhat from the values used in
the simulation, :math:`(0.5, 0.4, 0.5, 0.6, 0.4, 0.5)`. With only 100
genotypes, we expect some sampling variation, especially because we
estimate the uniquenesses and loadings together.


To compare the fitted and simulated loadings, change the sign of
each column whose leading entry is negative. This leaves
:math:`\boldsymbol{\Sigma}` unchanged.

.. jupyter-execute::

    sign = torch.sign(torch.diagonal(Lambda_hat))
    Lambda_aligned = Lambda_hat * sign

    Lambda_aligned

.. jupyter-execute::

    loadings

The loadings for the first factor decrease from the first environment
to the last, as they do in the simulation. The second factor has its
largest loadings in the later environments. Some smaller loadings
differ because changes in the loadings can offset changes in the
uniquenesses. To see how well the model captures the relationships
between environments, compare the covariance matrices directly.

.. jupyter-execute::

    (Sigma_hat - Sigma_g).abs().max()

.. jupyter-execute::

    torch.corrcoef(torch.stack([Sigma_hat.flatten(), Sigma_g.flatten()]))[0, 1]

The correlation between corresponding entries of the two covariance
matrices is about 0.95. The largest absolute difference is about 0.23.

Recovery of the genotype-by-environment effects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use :meth:`~torch_openreml.MixedModelREML.blup_per_term` with the term
name ``g_by_e``. We have one prediction for each genotype in each
environment. To compare predictions with the simulated effects in
``genetic``, keep just one copy of each effect across the two replicates.

.. jupyter-execute::

    genetic = torch.tensor(fa_met.drop_duplicates(["genotype", "environment"])["genetic"].values)

    blup = reml.blup_per_term()["g_by_e"]

    torch.corrcoef(torch.stack([genetic, blup]))[0, 1]

.. jupyter-execute::

    (blup - genetic).pow(2).mean().sqrt()

The predictions track the simulated effects closely, but the root mean
squared error (RMSE) is still positive. The BLUPs shrink towards zero,
and the covariance estimates also carry some uncertainty.

Recovery of the fixed effects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fixed effects are the environment means.  Their estimates and standard
errors are:

.. jupyter-execute::

    beta_hat = reml.blue()
    se_beta = torch.sqrt(reml.var_blue())

    beta_hat, se_beta

Compared with the generating means :math:`(5.0, 5.2, 4.8, 5.1, 5.3, 4.9)`,
all estimates are within approximately 2 standard errors.

Choosing the number of factors
------------------------------

How many factors does the trial support? Fit models with
:math:`k = 1, 2, 3`. They use the same observations and fixed effects,
so we can compare their restricted log-likelihoods. We use
:math:`\mathrm{AIC} = -2\ell_R + 2p`, where :math:`p` counts the
covariance parameters. Lower AIC values indicate a better balance
between fit and model complexity.

.. jupyter-execute::

    def fit_fa(k):
        G = KroneckerProduct(
            genotype=IdentityMatrix(genotype),
            environment=Sum(
                factors=Gram(
                    LowerTriangularMatrix(environment, k),
                    gram_type="xxt",
                ),
                uniqueness=DiagonalMatrix(environment),
            ),
        )
        model = MixedModelREML(g_by_e=(Z, G), R=ScalarMatrix(len(y)))
        names_k, _ = model.optimize(y, X, armijo_trials=5, fallback_eta=0.1)
        loglik_k = model.loglik()[0].item()
        p_k = len(names_k)
        return p_k, loglik_k, -2 * loglik_k + 2 * p_k

    for k_k in (1, 2, 3):
        p_k, loglik_k, aic_k = fit_fa(k_k)
        print(f"k = {k_k}: p = {p_k}, loglik = {loglik_k:.3f}, AIC = {aic_k:.3f}")

AIC prefers two factors here, which is consistent with the generating model.

An unbalanced design
--------------------

In the complete trial, every genotype appears in every environment.
In practice, a genotype may enter testing late or be grown at only
a few sites. To mimic this, we randomly select three of the six
environments for each genotype and keep both replicates there.
A fixed random seed makes the selection reproducible.

We fit the same model with the same 18 parameters. The smaller trial
gives us less information about each one.

The unbalanced trial
~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    env_levels = sorted(fa_met["environment"].unique())
    gen_levels = sorted(fa_met["genotype"].unique())

    generator = torch.Generator().manual_seed(20261120)
    missing = {}
    for genotype in gen_levels:
        picks = torch.randperm(len(env_levels), generator=generator)[:3]
        missing[genotype] = {env_levels[i] for i in picks.tolist()}

    keep = [
        environment not in missing[genotype]
        for genotype, environment in zip(fa_met["genotype"], fa_met["environment"])
    ]
    unbalanced = fa_met[keep].reset_index(drop=True)

    unbalanced.head()

The variable ``missing`` lists the environments omitted for each genotype.

The resulting subset contains 600 observations across 300 genotype–environment
cells, with between 42 and 55 genotypes per environment, down from 100:

.. jupyter-execute::

    unbalanced.drop_duplicates(["genotype", "environment"]).groupby("environment").size()

The fixed and random effects are declared exactly as before:

.. jupyter-execute::

    y_u = torch.tensor(unbalanced["yield"].values)
    X_u = DummyMatrix(unbalanced["environment"], levels=[env_levels])()
    Z_u = DummyMatrix(unbalanced["genotype"], unbalanced["environment"])

The covariance is built from the same classes as in the first part:

.. jupyter-execute::

    G_u = KroneckerProduct(
        genotype=IdentityMatrix(gen_levels),
        environment=Sum(
            factors=Gram(LowerTriangularMatrix(env_levels, 2), gram_type="xxt"),
            uniqueness=DiagonalMatrix(env_levels),
        ),
    )

    model_u = MixedModelREML(genotype=(Z_u, G_u), R=ScalarMatrix(len(y_u)))

Fitting the unbalanced trial
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    names_u, theta_u = model_u.optimize(y_u, X_u, verbose=1)

The residual variance, against a generating value of 0.3, is

.. jupyter-execute::

    model_u.build_params(out_format="dict")["R/sigma^2"]

Recovery of the covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    tree_u = model_u.tree()
    Sigma_u = tree_u["G/environment"]
    Psi_u = tree_u["G/environment/uniqueness"]

.. jupyter-execute::

    Psi_u

The estimated uniqueness for environment 5 is small enough to display
as zero. Mathematically, :math:`e^{2\theta}` is positive for every
finite :math:`\theta`. In floating-point arithmetic, a sufficiently
negative value can make the result round to zero. Here the two shared
factors account for almost all the estimated genetic variance in
environment 5.

.. jupyter-execute::

    torch.corrcoef(torch.stack([Sigma_u.flatten(), Sigma_g.flatten()]))[0, 1]

.. jupyter-execute::

    (Sigma_u - Sigma_g).abs().max()


The correlation with the generating covariance drops slightly, and the largest entry-wise error grows.

Recovery of the genotype-by-environment effects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We have data for 300 of the 600 genotype and environment combinations.
Can we predict the genetic effects for the other 300? First retrieve
the predictions for all 600 combinations.

.. jupyter-execute::

    blup_u = model_u.blup_per_term()["genotype"]
    seen = (Z_u() != 0).any(dim=0)

``seen`` marks the 300 cells that have observations.

.. jupyter-execute::

    def corr(x, y):
        return torch.corrcoef(torch.stack([x, y]))[0, 1]

    def rmse(x, y):
        return (x - y).pow(2).mean().sqrt()

Against the generating effects, the cells with observations are predicted as

.. jupyter-execute::

    corr(genetic[seen], blup_u[seen])

.. jupyter-execute::

    rmse(genetic[seen], blup_u[seen])

and the cells without observations as

.. jupyter-execute::

    corr(genetic[~seen], blup_u[~seen])

.. jupyter-execute::

    rmse(genetic[~seen], blup_u[~seen])

.. jupyter-execute::

    blup_u[~seen].std(), genetic[~seen].std()

The predictions for observed combinations are about as accurate as
in the complete trial. To understand how the model predicts missing
combinations, recall the BLUP formula

.. math::

   \text{BLUP} = \mathbf{G}\mathbf{Z}^\top\mathbf{V}^{-1}\mathbf{r},

where :math:`\mathbf{r}` contains the marginal residuals.
The covariance matrix :math:`\boldsymbol{\Sigma}` links the effects
of the same genotype in different environments. Performance in the
three observed environments therefore helps predict performance in
the other three. For the missing combinations, the predictions have
a correlation of 0.50 with the simulated effects and an RMSE of 0.89.

These predictions are less variable than the simulated effects.
Their standard deviation is 0.60, compared with 1.00 in the simulation.
The model relies on estimated relationships between environments and
has no direct observations for the missing combinations. Predictions
therefore tend to be closer to the mean, especially for genotypes at
either extreme.

Choosing the number of factors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Repeat the comparison of one, two and three factors using only the
observations in the reduced trial.

.. jupyter-execute::

    def fit_fa_u(k):
        G = KroneckerProduct(
            genotype=IdentityMatrix(gen_levels),
            environment=Sum(
                factors=Gram(
                    LowerTriangularMatrix(env_levels, k),
                    gram_type="xxt",
                ),
                uniqueness=DiagonalMatrix(env_levels),
            ),
        )
        model = MixedModelREML(genotype=(Z_u, G), R=ScalarMatrix(len(y_u)))
        names_k, _ = model.optimize(y_u, X_u, armijo_trials=5, fallback_eta=0.1)
        loglik_k = model.loglik()[0].item()
        p_k = len(names_k)
        return p_k, loglik_k, -2 * loglik_k + 2 * p_k

    for k_k in (1, 2, 3):
        p_k, loglik_k, aic_k = fit_fa_u(k_k)
        print(f"k = {k_k}: p = {p_k}, loglik = {loglik_k:.3f}, AIC = {aic_k:.3f}")

With half the combinations observed, AIC favours one factor (568.0)
over two (570.6). In the two-factor fit, the estimated uniqueness for
one environment is close to zero.

The AIC difference of 2.6 gives only weak support for the simpler
model. We know the simulation used two factors. With only 300 observed
combinations, it is harder to distinguish the two models.
