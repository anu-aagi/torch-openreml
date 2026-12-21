.. _vig_neural_network_covariance:

Neural-Network Variance Functions
=================================

A standard random-intercept model gives every cluster the same
random-effect variance, :math:`\sigma_G^2`. What if that variance
depends on characteristics of the cluster? In this example, a small
neural network uses two cluster-level predictors to estimate a
separate variance for each cluster.

The example follows the DeepMEGA design (Prevett, 2026). See the
:ref:`references <vig_neural_network_covariance_references>` for details.

The model is a linear mixed model with a random-effect covariance matrix

.. math::

    \mathbf{G} = \operatorname{diag}(G_1, \ldots, G_K),

where :math:`G_i` is the variance the network predicts for cluster
:math:`i`. The network determines the covariance of the random effects.
The mean remains a linear function of the fixed-effect coefficients,
so REML can profile out :math:`\boldsymbol{\beta}` as usual.

The simulation
--------------

We simulate :math:`K = 2000` clusters, each containing :math:`n = 3`
observations, giving a total sample size of :math:`N = 6000`. Each cluster
has two covariates
:math:`\mathbf{c}_i = (c_{1i}, c_{2i})^\top \sim U(0, 1)^2`, while each
observation has three independent covariates
:math:`x_{1ij}, x_{2ij}, x_{3ij} \sim \mathcal{N}(0, 1)`. The conditional
mean is

.. math::

    \mu_{ij} = 2\,(x_{1ij} + x_{2ij} + x_{3ij} + c_{1i} + c_{2i}).

The standard deviation of the cluster-specific random effect varies
quadratically with the cluster-level covariates:

.. math::

    s_{G,i} = 1.00 + 0.45\,c_{1i} + 0.35\,c_{2i}
              + 0.10\,(c_{1i}^2 + c_{2i}^2) + 0.15\,c_{1i}c_{2i}.

The cluster-level variance is :math:`G_i = s_{G,i}^2`. We then generate the
random effects and observation errors independently as

.. math::

    u_i \sim \mathcal{N}(0, G_i), \qquad
    \varepsilon_{ij} \sim \mathcal{N}(0, 0.5),

and obtain the response as

.. math::

    y_{ij} = \mu_{ij} + u_i + \varepsilon_{ij}.

The resulting marginal covariance matrix is

.. math::

    \boldsymbol{\Sigma}
    = \mathbf{Z}\mathbf{G}\mathbf{Z}^\top + 0.5\,\mathbf{I}_N,

where :math:`\mathbf{Z} = \mathbf{I}_K \otimes \mathbf{1}_n` and
:math:`\mathbf{G} = \operatorname{diag}(G_1, \ldots, G_K)`.

.. jupyter-execute::
    :hide-code:

    import torch

    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=4, sci_mode=False)

    from torch_openreml import MixedModelREML
    from torch_openreml.covariance import ScalarMatrix, ModuleMatrix

    def simulate(K=2000, n=3, seed=7):
        gen = torch.Generator().manual_seed(seed)
        N = K * n
        g = torch.arange(K).repeat_interleave(n)
        Cc = torch.rand(K, 2, generator=gen)
        c1, c2 = Cc[:, 0], Cc[:, 1]
        sG = 1.00 + 0.45 * c1 + 0.35 * c2 + 0.10 * (c1**2 + c2**2) + 0.15 * c1 * c2
        G = sG**2
        u = torch.randn(K, generator=gen) * torch.sqrt(G)

        def draw_X():
            x1, x2, x3 = (torch.randn(N, generator=gen) for _ in range(3))
            return torch.stack((x1, x2, x3, Cc[g, 0], Cc[g, 1]), dim=1)

        X = draw_X()
        Xte = draw_X()
        mu, mu_te = 2.0 * X.sum(dim=1), 2.0 * Xte.sum(dim=1)
        eps = torch.randn(N, generator=gen) * 0.5**0.5
        eps_te = torch.randn(N, generator=gen) * 0.5**0.5
        y = mu + u[g] + eps
        yte = mu_te + u[g] + eps_te
        return {"X": X, "y": y, "Xte": Xte, "yte": yte, "Cc": Cc, "Gtrue": G,
                "K": K, "n": n, "N": N}

    d = simulate()
    X, y, Cc, Gtrue = d["X"], d["y"], d["Cc"], d["Gtrue"]
    K, n, N = d["K"], d["n"], d["N"]

    print(f"K = {K}, n = {n}, N = {N}")
    print(f"Gtrue range: [{Gtrue.min():.4f}, {Gtrue.max():.4f}]  mean {Gtrue.mean():.4f}  sd {Gtrue.std():.4f}")

.. raw:: html

   <details>
   <summary><strong>Show simulation code</strong></summary>

.. code-block:: python

    import torch

    torch.set_default_dtype(torch.float64)

    from torch_openreml import MixedModelREML
    from torch_openreml.covariance import ScalarMatrix, ModuleMatrix

    def simulate(K=2000, n=3, seed=7):
        gen = torch.Generator().manual_seed(seed)
        N = K * n
        g = torch.arange(K).repeat_interleave(n)
        Cc = torch.rand(K, 2, generator=gen)
        c1, c2 = Cc[:, 0], Cc[:, 1]
        sG = 1.00 + 0.45 * c1 + 0.35 * c2 + 0.10 * (c1**2 + c2**2) + 0.15 * c1 * c2
        G = sG**2
        u = torch.randn(K, generator=gen) * torch.sqrt(G)

        def draw_X():
            x1, x2, x3 = (torch.randn(N, generator=gen) for _ in range(3))
            return torch.stack((x1, x2, x3, Cc[g, 0], Cc[g, 1]), dim=1)

        X = draw_X()
        Xte = draw_X()
        mu, mu_te = 2.0 * X.sum(dim=1), 2.0 * Xte.sum(dim=1)
        eps = torch.randn(N, generator=gen) * 0.5**0.5
        eps_te = torch.randn(N, generator=gen) * 0.5**0.5
        y = mu + u[g] + eps
        yte = mu_te + u[g] + eps_te
        return {"X": X, "y": y, "Xte": Xte, "yte": yte, "Cc": Cc, "Gtrue": G,
                "K": K, "n": n, "N": N}

.. raw:: html

   </details>

The covariance as a ``ModuleMatrix``
------------------------------------

Wrap a ``torch.nn.Module`` in ``ModuleMatrix`` to use its output as a
covariance matrix. The optimiser estimates the network's weights and
biases as covariance parameters. They appear in ``named_parameters()``
order. The module's ``forward`` method builds the matrix from these
parameters and the cluster-level predictors.

We use a one-hidden-layer network to predict each cluster's variance:

.. math::

    \hat{G}_i = \exp\!\left( w_2^\top \operatorname{relu}(W_1 c_i + b_1) + b_2 \right),

where :math:`W_1 \in \mathbb{R}^{3 \times 2}`, :math:`b_1 \in \mathbb{R}^3`,
:math:`w_2 \in \mathbb{R}^{1 \times 3}` and :math:`b_2 \in \mathbb{R}`.

We draw :math:`W_1` and :math:`w_2` independently from :math:`N(0, 0.5^2)` and set both biases to zero. ``ModuleMatrix`` takes its defaults from the module's current parameter values.

.. jupyter-execute::

    from torch import nn

    class VarianceNet(nn.Module):
        def __init__(self, seed=1, sd=0.5):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(2, 3),
                nn.ReLU(),
                nn.Linear(3, 1),
            )
            gen = torch.Generator().manual_seed(seed)
            for layer in (self.mlp[0], self.mlp[2]):
                nn.init.normal_(layer.weight, mean=0.0, std=sd, generator=gen)
                nn.init.zeros_(layer.bias)

        def forward(self, c):
            v = self.mlp(c).squeeze(-1)
            return torch.diag(torch.exp(v))

The exponential transformation ensures that all predicted variances are strictly positive, without requiring explicit constraints during optimisation.

Fitting the model
-----------------

The design matrix :math:`\mathbf{Z} = \mathbf{I}_K \otimes \mathbf{1}_n`
has one row per observation and one column per cluster. The three
observations in a cluster share a random intercept. ``ModuleMatrix``
passes the cluster predictors ``Cc`` to the network to build ``G``.
The five columns of ``X`` describe the fixed effects.

.. jupyter-execute::

    G = ModuleMatrix(VarianceNet(), Cc)
    Z = torch.kron(torch.eye(K), torch.ones(n, 1))
    model = MixedModelREML((Z, G), R=ScalarMatrix(N))

    names, theta = model.optimize(y, X, verbose=1)

Start with nonzero weights. If all weights and biases start at zero,
the gradients through the hidden ReLU layer vanish. The model can
adjust the overall variance but cannot learn how it varies across
clusters from that starting point.

.. jupyter-execute::

    Ghat = torch.diag(G(theta[:13]))
    corr = torch.corrcoef(torch.stack([Ghat, Gtrue]))[0, 1]
    rmse = torch.sqrt(((Ghat - Gtrue) ** 2).mean())

    print(f"corr(Ghat, Gtrue): {corr:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"sigma_R^2: {torch.exp(2 * theta[13]):.4f}  (true 0.5)")

In this fit, the correlation between the estimated variances
:math:`\hat{G}_i` and the simulated variances :math:`G_i` is about 0.996.
The root mean squared error (RMSE) is 0.12 over a simulated range of
1.01 to 4.44. The fitted residual variance is 0.508, close to the
value of 0.5 used in the simulation.

How well is the surface recovered?
----------------------------------

A high correlation can hide errors at the extremes. Compare quantiles
of the simulated and fitted variances to see where the fit is weakest.

.. jupyter-execute::

    qs = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    print(f"{'quantile':>8} {'Gtrue':>10} {'Ghat':>10}")
    for q in qs:
        print(f"{q.item():>8.2f} "
              f"{torch.quantile(Gtrue, q).item():>10.4f} "
              f"{torch.quantile(Ghat, q).item():>10.4f}")

The network slightly underestimates the largest variances and
overestimates the smallest. A larger network might capture more
of the curvature, but its extra parameters can make it harder to fit.

A single start is not enough
----------------------------

The starting weights can affect the fitted variances. Some settings
give almost the same likelihood across a range of weights. Others
can leave the model near a constant variance. Try several starting
points to see how sensitive the estimates are.

In ten fits to the same data (seeds 0 to 9, ``max_iter=10``), the
correlation ranged from 0.954 to 0.996 and the RMSE from 0.11 to 0.66.

* Seed 6 gave the lowest RMSE (0.109) and a correlation of 0.995.
* Seed 9 gave the highest restricted log-likelihood, but its RMSE
  was 0.659. Its largest predicted variance reached 6.62, compared
  with a simulated maximum of 4.44.

A second experiment with 20 starting points showed a similar pattern.
Most fits recovered the simulated variances reasonably well, but a few
gave much larger errors.

For real data, compare the restricted log-likelihood across several
starting points and check convergence. Inspect the predicted variances
as well, especially the largest and smallest values. The following loop
keeps the parameters from the fit with the highest restricted
log-likelihood.

.. code-block:: python

    best = None
    for seed in range(5):
        G = ModuleMatrix(VarianceNet(seed), Cc)
        model = MixedModelREML((Z, G), R=ScalarMatrix(N))
        _, theta = model.optimize(y, x=X, max_iter=50)
        ll, _ = model.loglik(y, X, theta)
        if best is None or ll > best[0]:
            best = (ll, theta)

Practical notes
---------------

- **Number of clusters.** The cluster means provide much of the
  information about the variance function. Here we have 2,000 clusters
  for a network with 13 parameters. With fewer clusters, different
  parameter values may describe the data equally well.

- **Link function.** The exponential keeps each variance positive.
  Squaring the output, :math:`\hat{G}_i = v_i^2`, also gives a
  non-negative variance, but opposite signs give the same result
  and the derivative vanishes at zero.

- **Multiple random effects.** For :math:`q` random effects, return a
  two-dimensional :math:`q \times q` tensor from ``forward``. Use
  :math:`\operatorname{diag}(\exp(v))` for independent effects. For
  correlated effects, let the network determine a factor :math:`L`
  and return :math:`LL^\top`. You can also use the result in a sum
  or a Kronecker product.

.. _vig_neural_network_covariance_references:

References
----------

- Prevett, M. L., Hui, F. K. C., Tho, Z. Y., Welsh, A. H., & Westveld,
  A. H. (2026). *Gradient Boosted Mixed Models: Flexible Estimation of Mean
  and Variance Components for Clustered Data.* arXiv:2511.00217 [stat.ML].
  https://arxiv.org/abs/2511.00217
- Prevett, M. L. (2026). *Deep Mixed Models with Covariate-Dependent
  Variance.* Talk, Australian National University, 14 September 2026.
  Unpublished draft.
