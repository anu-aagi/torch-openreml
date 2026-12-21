.. _tech:

Technical Documentation
========================================

This page derives the equations used to fit a Gaussian linear mixed
model. We first estimate the fixed effects and predict the random
effects for a given covariance. We then compare maximum likelihood
(ML) and restricted maximum likelihood (REML) and derive the score
and average information matrix used in AI-REML.

The derivation treats the design matrices as fixed. For a model whose
design depends on a parameter, see :ref:`vig_nonlinear_design`.

Gaussian Linear Mixed Model Formulation
---------------------------------------

For each of the :math:`n` observations, the model adds the fixed effects,
the random effects and a residual to give the observed response. We write
the model in matrix form as

.. math::
   :label: eq-main

   \mathbf{Y} = \mathbf{X}\boldsymbol{\beta} + \mathbf{Z}\mathbf{b} + \boldsymbol{\varepsilon},

where row :math:`i` of each design matrix describes the observation in
row :math:`i` of the response vector. The symbols have the following meanings.

- :math:`\mathbf{Y} \in \mathbb{R}^{n \times 1}` is the response vector.
- :math:`\mathbf{X} \in \mathbb{R}^{n \times p}` is the fixed-effects design matrix.
- :math:`\boldsymbol{\beta} \in \mathbb{R}^{p \times 1}` is the vector of fixed-effect coefficients.
- :math:`\mathbf{Z} \in \mathbb{R}^{n \times q}` is the random-effects design matrix.
- :math:`\mathbf{b} \in \mathbb{R}^{q \times 1}` is the vector of random effects.
- :math:`\boldsymbol{\varepsilon} \in \mathbb{R}^{n \times 1}` is the vector of residual errors.

We assume

.. math::

   \mathbf{b} \sim \mathcal{N}(\mathbf{0}, \mathbf{G}), \quad
   \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}), \quad
   \mathbf{b} \perp \boldsymbol{\varepsilon},

where :math:`\mathbf{G} \in \mathbb{R}^{q \times q}` describes the
covariance of the random effects and
:math:`\mathbf{R} \in \mathbb{R}^{n \times n}` describes the
covariance of the residuals.

Collect the parameters of both covariance matrices in the vector
:math:`\boldsymbol{\theta}`. We write this dependence as

.. math::

   \mathbf{G} = \mathbf{G}(\boldsymbol{\theta}), \quad
   \mathbf{R} = \mathbf{R}(\boldsymbol{\theta}).

Under these assumptions, the marginal distribution of :math:`\mathbf{Y}` is given by

.. math::

   \mathbf{Y} \sim \mathcal{N}\left(\mathbf{X}\boldsymbol{\beta},\; \mathbf{V}(\boldsymbol{\theta})\right),

where

.. math::
   :label: eq-sigma

   \mathbf{V}(\boldsymbol{\theta}) = \mathbf{Z}\mathbf{G}(\boldsymbol{\theta})\mathbf{Z}^\top + \mathbf{R}(\boldsymbol{\theta}).

BLUE
~~~~

Suppose the covariance parameters :math:`\boldsymbol{\theta}` are
known. Among linear unbiased estimators of any fixed-effect contrast,
the best linear unbiased estimator (BLUE) has the smallest variance.
For the coefficient vector :math:`\boldsymbol{\beta}`, the estimator is

.. math::

   \widehat{\boldsymbol{\beta}}(\boldsymbol{\theta})
   =
   \left(\mathbf{X}^\top \mathbf{V}(\boldsymbol{\theta})^{-1} \mathbf{X}\right)^{-1}
   \mathbf{X}^\top \mathbf{V}(\boldsymbol{\theta})^{-1} \mathbf{Y}.

This is the generalised least squares (GLS) estimator. The inverse
covariance :math:`\mathbf{V}^{-1}` accounts for differences in variance
and for correlations between observations.

BLUP
~~~~

To predict the random effects, subtract the estimated fixed-effect
contribution from the response. Weight these marginal residuals by
:math:`\mathbf{V}^{-1}` and use :math:`\mathbf{G}\mathbf{Z}^\top` to
obtain the best linear unbiased predictor (BLUP) of :math:`\mathbf{b}`.

.. math::
   :label: eq-blup

   \widehat{\mathbf{b}}(\boldsymbol{\theta}) = \mathbf{G}(\boldsymbol{\theta})\mathbf{Z}^\top \mathbf{V}^{-1}(\boldsymbol{\theta}) (\mathbf{Y} - \mathbf{X}\widehat{\boldsymbol{\beta}}).

ML Estimation
~~~~~~~~~~~~~

Maximum likelihood estimates :math:`\boldsymbol{\beta}` and
:math:`\boldsymbol{\theta}` jointly. Integrating out the random
effects :math:`\mathbf{b}` gives the marginal distribution of the
observations.

.. math::

   \mathbf{Y} \sim \mathcal{N}\!\left(\mathbf{X}\boldsymbol{\beta},\; \mathbf{V}(\boldsymbol{\theta})\right),

where :math:`\mathbf{V}(\boldsymbol{\theta}) = \mathbf{Z}\mathbf{G}(\boldsymbol{\theta})\mathbf{Z}^\top + \mathbf{R}(\boldsymbol{\theta})`. The corresponding log-likelihood is given by

.. math::

   \ell(\boldsymbol{\beta}, \boldsymbol{\theta})
   =
   -\frac{1}{2}\left[
   n\log(2\pi)
   + \log\left|\mathbf{V}(\boldsymbol{\theta})\right|
   + (\mathbf{Y} - \mathbf{X}\boldsymbol{\beta})^\top
   \mathbf{V}(\boldsymbol{\theta})^{-1}
   (\mathbf{Y} - \mathbf{X}\boldsymbol{\beta})
   \right].

For a given :math:`\boldsymbol{\theta}`, the log-likelihood is
quadratic in :math:`\boldsymbol{\beta}`. Setting
:math:`\partial \ell / \partial \boldsymbol{\beta} = \mathbf{0}`
gives the GLS estimate

.. math::

   \widehat{\boldsymbol{\beta}}(\boldsymbol{\theta})
   =
   \left(
   \mathbf{X}^\top \mathbf{V}(\boldsymbol{\theta})^{-1} \mathbf{X}
   \right)^{-1}
   \mathbf{X}^\top \mathbf{V}(\boldsymbol{\theta})^{-1} \mathbf{Y}.

Substituting this estimate into the log-likelihood leaves only
:math:`\boldsymbol{\theta}` to estimate. The resulting profile
log-likelihood is

.. math::

   \ell_p(\boldsymbol{\theta})
   =
   -\frac{1}{2}\left[
   n\log(2\pi)
   + \log\left|\mathbf{V}(\boldsymbol{\theta})\right|
   + \mathbf{Y}^\top \mathbf{P}(\boldsymbol{\theta})\, \mathbf{Y}
   \right],

where

.. math::

   \mathbf{P}(\boldsymbol{\theta})
   =
   \mathbf{V}(\boldsymbol{\theta})^{-1}
   -
   \mathbf{V}(\boldsymbol{\theta})^{-1}\mathbf{X}
   \left(
   \mathbf{X}^\top\mathbf{V}(\boldsymbol{\theta})^{-1}\mathbf{X}
   \right)^{-1}
   \mathbf{X}^\top\mathbf{V}(\boldsymbol{\theta})^{-1}

is the residual projection matrix. The resulting optimisation problem depends only on :math:`\boldsymbol{\theta}`.

In general, we maximise :math:`\ell_p` numerically. The score tells us
how the profile log-likelihood changes with each parameter. Its
:math:`k`-th entry is the derivative with respect to :math:`\theta_k`.

.. math::

   \frac{\partial \ell_p}{\partial \theta_k}
   =
   -\frac{1}{2}\left[
   \operatorname{tr}\!\left(
   \mathbf{V}^{-1}\frac{\partial \mathbf{V}}{\partial \theta_k}
   \right)
   -
   \mathbf{Y}^\top \mathbf{P}
   \frac{\partial \mathbf{V}}{\partial \theta_k}
   \mathbf{P}\,\mathbf{Y}
   \right],

where the identity :math:`\partial \log|\mathbf{V}|/\partial \theta_k = \operatorname{tr}(\mathbf{V}^{-1}\partial \mathbf{V}/\partial \theta_k)` has been used, together with :math:`\partial \mathbf{P}/\partial \theta_k = -\mathbf{P}(\partial \mathbf{V}/\partial \theta_k)\mathbf{P}`.

The Fisher information matrix approximates the curvature of the
negative log-likelihood. Its :math:`(k,j)` entry is

.. math::

   \mathcal{I}_{kj}(\boldsymbol{\theta})
   =
   \frac{1}{2}\operatorname{tr}\!\left(
   \mathbf{V}^{-1}\frac{\partial\mathbf{V}}{\partial\theta_k}
   \mathbf{V}^{-1}\frac{\partial\mathbf{V}}{\partial\theta_j}
   \right).

Starting from an initial value :math:`\boldsymbol{\theta}^{(0)}`, the Fisher scoring iteration updates :math:`\boldsymbol{\theta}` according to

.. math::

   \boldsymbol{\theta}^{(t+1)}
   =
   \boldsymbol{\theta}^{(t)}
   +
   \mathcal{I}\!\left(\boldsymbol{\theta}^{(t)}\right)^{-1}
   \mathbf{s}\!\left(\boldsymbol{\theta}^{(t)}\right),

where :math:`\mathbf{s}(\boldsymbol{\theta})` is the score vector.
Working with log variances keeps the variances positive during fitting.
One possible stopping rule is to stop when the change in the parameter
vector falls below a chosen tolerance :math:`\varepsilon > 0`, so that
:math:`\|\boldsymbol{\theta}^{(t+1)} - \boldsymbol{\theta}^{(t)}\| < \varepsilon`.

Once the algorithm converges, substitute the estimated covariance
parameters :math:`\widehat{\boldsymbol{\theta}}_{ML}` into the GLS
formula to obtain the ML estimates of the fixed effects.

.. math::

   \widehat{\boldsymbol{\beta}}_{ML}
   = \widehat{\boldsymbol{\beta}}\!\left(\widehat{\boldsymbol{\theta}}_{ML}\right)
   =
   \left(
   \mathbf{X}^\top
   \mathbf{V}(\widehat{\boldsymbol{\theta}}_{ML})^{-1}
   \mathbf{X}
   \right)^{-1}
   \mathbf{X}^\top
   \mathbf{V}(\widehat{\boldsymbol{\theta}}_{ML})^{-1}
   \mathbf{Y}.

.. admonition:: Remark

   ML treats :math:`\boldsymbol{\beta}` and :math:`\boldsymbol{\theta}` symmetrically in the likelihood and is therefore consistent as :math:`n \to \infty`. However, in finite samples ML underestimates variance components because it does not account for the degrees of freedom consumed by estimating :math:`\boldsymbol{\beta}`. This bias motivates restricted maximum likelihood (REML), which maximises a likelihood formed from residual contrasts that are orthogonal to the column space of :math:`\mathbf{X}`, thereby adjusting for the estimation of fixed effects when recovering :math:`\boldsymbol{\theta}`.

REML Estimation
---------------

REML estimates the covariance parameters using linear combinations
of the observations that remove the fixed effects. For example, in
a model with only a fixed intercept, subtracting one observation
from another removes the common mean.

More generally, choose an :math:`(n-p)\times n` matrix :math:`\mathbf{A}`
with :math:`\mathbf{A}\mathbf{X}=\mathbf{0}` and
:math:`\operatorname{rank}(\mathbf{A})=n-p`. The resulting contrasts
have mean zero and follow the distribution

.. math::

   \mathbf{A}\mathbf{Y} \sim \mathcal{N}\big(\mathbf{0},\; \mathbf{A}\mathbf{V}(\boldsymbol{\theta})\mathbf{A}^\top\big),

and the corresponding log-likelihood is

.. math::

   \ell_R(\boldsymbol{\theta})
   =
   -\frac{1}{2}\left[
   (n-p)\log(2\pi)
   + \log\big|\mathbf{A}\mathbf{V}(\boldsymbol{\theta})\mathbf{A}^\top\big|
   + (\mathbf{A}\mathbf{Y})^\top \big(\mathbf{A}\mathbf{V}(\boldsymbol{\theta})\mathbf{A}^\top\big)^{-1} (\mathbf{A}\mathbf{Y})
   \right].

Using standard matrix identities, this expression can be rewritten as

.. math::

   \boxed{
   \ell_R(\boldsymbol{\theta})
   =
   -\frac{1}{2}\left[
   \log\big|\mathbf{V}(\boldsymbol{\theta})\big|
   + \log\big|\mathbf{X}^\top \mathbf{V}(\boldsymbol{\theta})^{-1} \mathbf{X}\big|
   + \mathbf{Y}^\top \mathbf{P}(\boldsymbol{\theta}) \mathbf{Y}
   \right]
   + C
   },

where

.. math::

   \boxed{
   \mathbf{P}(\boldsymbol{\theta})
   =
   \mathbf{V}(\boldsymbol{\theta})^{-1}
   -
   \mathbf{V}(\boldsymbol{\theta})^{-1}\mathbf{X}
   \left(
   \mathbf{X}^\top \mathbf{V}(\boldsymbol{\theta})^{-1}\mathbf{X}
   \right)^{-1}
   \mathbf{X}^\top \mathbf{V}(\boldsymbol{\theta})^{-1}
   },

and :math:`C` is independent of :math:`\boldsymbol{\theta}`. We can
omit this constant when fitting the model because it does not change
which parameter values maximise the restricted log-likelihood.

Score Function
~~~~~~~~~~~~~~

Let :math:`\theta_k` denote the :math:`k`-th component of :math:`\boldsymbol{\theta}`, and define

.. math::

   \dot{\mathbf{V}}_k
   =
   \frac{\partial \mathbf{V}(\boldsymbol{\theta})}{\partial \theta_k}.

Starting from

.. math::

   \ell_R(\boldsymbol{\theta})
   =
   -\frac{1}{2}\left[
   \log|\mathbf{V}|
   + \log\big|\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\big|
   + \mathbf{Y}^\top \mathbf{P}\mathbf{Y}
   \right]
   + C,

we differentiate each term with respect to :math:`\theta_k`.

**Derivative of** :math:`\log|\mathbf{V}|`


.. math::

   \frac{\partial}{\partial \theta_k}\log|\mathbf{V}|
   =
   \operatorname{tr}\!\big(\mathbf{V}^{-1}\dot{\mathbf{V}}_k\big).

**Derivative of** :math:`\log|\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}|`

Set :math:`\mathbf{M} = \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}`. Then

.. math::

   \frac{\partial}{\partial \theta_k}\log|\mathbf{M}|
   =
   \operatorname{tr}\!\big(\mathbf{M}^{-1} \dot{\mathbf{M}}_k\big),

where

.. math::

   \dot{\mathbf{M}}_k
   =
   \frac{\partial}{\partial \theta_k}
   \big(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\big)
   =
   -\,\mathbf{X}^\top \mathbf{V}^{-1}
   \dot{\mathbf{V}}_k
   \mathbf{V}^{-1}\mathbf{X}.

Hence,

.. math::

   \frac{\partial}{\partial \theta_k}
   \log\big|\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\big|
   =
   -\,\operatorname{tr}\!\Big(
   \big(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\big)^{-1}
   \mathbf{X}^\top \mathbf{V}^{-1}
   \dot{\mathbf{V}}_k
   \mathbf{V}^{-1}\mathbf{X}
   \Big).

**Derivative of** :math:`\mathbf{Y}^\top \mathbf{P}\mathbf{Y}`

.. math::

   \frac{\partial}{\partial \theta_k}
   \big(\mathbf{Y}^\top \mathbf{P}\mathbf{Y}\big)
   =
   \mathbf{Y}^\top
   \frac{\partial \mathbf{P}}{\partial \theta_k}
   \mathbf{Y}.

Using

.. math::

   \frac{\partial \mathbf{P}}{\partial \theta_k}
   =
   -\,\mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P},

we obtain

.. math::

   \frac{\partial}{\partial \theta_k}
   \big(\mathbf{Y}^\top \mathbf{P}\mathbf{Y}\big)
   =
   -\,\mathbf{Y}^\top \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\mathbf{Y}.

**Compact Form**

Combining the three derivatives gives the score. The constant
:math:`C` drops out because its derivative is zero.

.. math::

   S_k(\boldsymbol{\theta})
   =
   \frac{\partial \ell_R(\boldsymbol{\theta})}{\partial \theta_k}
   =
   -\frac{1}{2}
   \left[
   \operatorname{tr}\!\big(\mathbf{V}^{-1}\dot{\mathbf{V}}_k\big)
   -
   \operatorname{tr}\!\Big(
   \big(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\big)^{-1}
   \mathbf{X}^\top \mathbf{V}^{-1}
   \dot{\mathbf{V}}_k
   \mathbf{V}^{-1}\mathbf{X}
   \Big)
   -
   \mathbf{Y}^\top \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\mathbf{Y}
   \right].

To obtain a more compact form, recall the identity

.. math::

   \mathbf{P}
   =
   \mathbf{V}^{-1}
   -
   \mathbf{V}^{-1}\mathbf{X}
   \left(
   \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}
   \right)^{-1}
   \mathbf{X}^\top \mathbf{V}^{-1}.

Hence,

.. math::

   \operatorname{tr}\!\big(\mathbf{P}\,\dot{\mathbf{V}}_k\big)
   =
   \operatorname{tr}\!\big(\mathbf{V}^{-1}\dot{\mathbf{V}}_k\big)
   -
   \operatorname{tr}\!\Big(
   \mathbf{V}^{-1}\mathbf{X}
   \left(
   \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}
   \right)^{-1}
   \mathbf{X}^\top \mathbf{V}^{-1}
   \dot{\mathbf{V}}_k
   \Big).

Using the cyclic property of the trace, :math:`\operatorname{tr}(\mathbf{D}\mathbf{A}\mathbf{B}\mathbf{C}) = \operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}\mathbf{D})`, the second term becomes

.. math::

   \operatorname{tr}\!\Big(
   \mathbf{V}^{-1}\mathbf{X}
   \left(
   \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}
   \right)^{-1}
   \mathbf{X}^\top \mathbf{V}^{-1}
   \dot{\mathbf{V}}_k
   \Big)
   =
   \operatorname{tr}\!\Big(
   \left(
   \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}
   \right)^{-1}
   \mathbf{X}^\top \mathbf{V}^{-1}
   \dot{\mathbf{V}}_k
   \mathbf{V}^{-1}\mathbf{X}
   \Big).

Therefore,

.. math::

   \operatorname{tr}\!\big(\mathbf{P}\,\dot{\mathbf{V}}_k\big)
   =
   \operatorname{tr}\!\big(\mathbf{V}^{-1}\dot{\mathbf{V}}_k\big)
   -
   \operatorname{tr}\!\Big(
   \big(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\big)^{-1}
   \mathbf{X}^\top \mathbf{V}^{-1}
   \dot{\mathbf{V}}_k
   \mathbf{V}^{-1}\mathbf{X}
   \Big).

Substituting this identity into the previous expression for :math:`S_k(\boldsymbol{\theta})` yields

.. math::
   :label: eq-score

   \boxed{
   S_k(\boldsymbol{\theta})
   =
   \frac{1}{2}
   \left[
   \mathbf{Y}^\top \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\mathbf{Y}
   -
   \operatorname{tr}\!\big(\mathbf{P}\,\dot{\mathbf{V}}_k\big)
   \right]
   }.

Average Information Matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~

The score function for :math:`\theta_k` is

.. math::

   S_k(\boldsymbol{\theta})
   =
   \frac{1}{2}
   \left[
   \mathbf{Y}^\top \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\mathbf{Y}
   -
   \operatorname{tr}\!\big(\mathbf{P}\,\dot{\mathbf{V}}_k\big)
   \right],

where

.. math::

   \dot{\mathbf{V}}_k
   =
   \frac{\partial \mathbf{V}(\boldsymbol{\theta})}{\partial \theta_k}.

Observed Information
~~~~~~~~~~~~~~~~~~~~

Differentiating :math:`S_k` with respect to :math:`\theta_j` gives

.. math::

   -\frac{\partial^2 \ell_R}{\partial \theta_k \partial \theta_j}
   =
   -\frac{1}{2}
   \left[
   \mathbf{Y}^\top
   \frac{\partial}{\partial \theta_j}
   \big(\mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\big)
   \mathbf{Y}
   -
   \frac{\partial}{\partial \theta_j}
   \operatorname{tr}\!\big(\mathbf{P}\,\dot{\mathbf{V}}_k\big)
   \right].

For the quadratic term, using the product rule and :math:`\partial \mathbf{P}/\partial \theta_j = -\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}`, we obtain

.. math::

   \frac{\partial}{\partial \theta_j}
   \big(\mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\big)
   =
   -\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}
   -
   \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}
   +
   \mathbf{P}\,\ddot{\mathbf{V}}_{kj}\,\mathbf{P}.

For the trace term,

.. math::

   \frac{\partial}{\partial \theta_j}
   \operatorname{tr}\!\big(\mathbf{P}\,\dot{\mathbf{V}}_k\big)
   =
   -\,\operatorname{tr}\!\big(
   \mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}\,\dot{\mathbf{V}}_k
   \big)
   +
   \operatorname{tr}\!\big(
   \mathbf{P}\,\ddot{\mathbf{V}}_{kj}
   \big).

Putting everything together yields the observed information:

.. math::

   \mathcal{J}_{kj}(\boldsymbol{\theta}) = -\frac{\partial^2 \ell_R}{\partial \theta_k \partial \theta_j}
   =
   \mathbf{Y}^\top
   \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}
   \mathbf{Y}
   -\frac{1}{2}
   \operatorname{tr}\!\big(
   \mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}\,\dot{\mathbf{V}}_k
   \big)
   +\frac{1}{2}
   \operatorname{tr}\!\big(
   \mathbf{P}\,\ddot{\mathbf{V}}_{kj}
   \big)
   - \frac{1}{2} \mathbf{Y}^\top \mathbf{P}\,\ddot{\mathbf{V}}_{kj}\,\mathbf{P}\mathbf{Y}.

Expected Information
~~~~~~~~~~~~~~~~~~~~

The Fisher information is the expected value of the observed
information. To calculate it, first note that the response has mean
:math:`\mathbf{X}\boldsymbol{\beta}`. Since
:math:`\mathbf{P}\mathbf{X}=\mathbf{0}`, subtracting this mean leaves
the projected response unchanged.

.. math::

   \mathbf{P}\mathbf{Y} =
   \mathbf{P}(\mathbf{Y}-\mathbf{X}\boldsymbol{\beta}).

In the quadratic forms below we can therefore use the centred response,
which has mean zero and covariance :math:`\mathbf{V}`.

The observed information matrix is given by

.. math::

   -\frac{\partial^2 \ell_R}{\partial \theta_k \partial \theta_j}
   =
   \underbrace{\mathbf{Y}^\top \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P} \mathbf{Y}}_{T_1}
   -\frac12 \underbrace{\operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}\,\dot{\mathbf{V}}_k \big)}_{T_2}
   +\frac12 \underbrace{\operatorname{tr}\!\big( \mathbf{P}\,\ddot{\mathbf{V}}_{kj} \big)}_{T_3}
   - \frac12 \underbrace{\mathbf{Y}^\top \mathbf{P}\,\ddot{\mathbf{V}}_{kj}\,\mathbf{P}\mathbf{Y}}_{T_4}.

We evaluate the expectation of each term in turn.

**Expectation of** :math:`T_1`

For a centred response with covariance :math:`\mathbf{V}`,
the expected value of a quadratic form is
:math:`\mathbb{E}[\mathbf{Y}^\top \mathbf{A}\mathbf{Y}] = \operatorname{tr}(\mathbf{A}\mathbf{V})`.
For :math:`T_1`, take
:math:`\mathbf{A}=\mathbf{P}\dot{\mathbf{V}}_k\mathbf{P}\dot{\mathbf{V}}_j\mathbf{P}`.
This gives

.. math::

   \mathbb{E}[T_1] = \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P} \, \mathbf{V} \big).

Substituting the definition of :math:`\mathbf{P}` gives
:math:`\mathbf{P}\mathbf{V}\mathbf{P}=\mathbf{P}`. To bring these
three factors together, move the first factor in the trace to the
end using the cyclic property.

.. math::
   :nowrap:

   \begin{align*}
   \mathbb{E}[T_1] &= \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\, (\mathbf{P}\mathbf{V}) \big) \\
   &= \operatorname{tr}\!\big( \dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}\mathbf{V}\mathbf{P} \big) \quad \text{(cyclic permutation)} \\
   &= \operatorname{tr}\!\big( \dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P} \big) \quad \text{(since $\mathbf{P}\mathbf{V}\mathbf{P} = \mathbf{P}$)} \\
   &= \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big) \quad \text{(cyclic permutation again)}.
   \end{align*}

Thus

.. math::

   \mathbb{E}[T_1] = \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big).

**Expectation of** :math:`T_2`

:math:`T_2` depends only on the parameters and the fixed design.
Taking its expectation leaves it unchanged.

.. math::

   \mathbb{E}[T_2] = \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}\,\dot{\mathbf{V}}_k \big).

**Expectation of** :math:`T_3`

The same reasoning applies to :math:`T_3`.

.. math::

   \mathbb{E}[T_3] = \operatorname{tr}\!\big( \mathbf{P}\,\ddot{\mathbf{V}}_{kj} \big).

**Expectation of** :math:`T_4`

The term :math:`T_4` is again a quadratic form. Applying the same identity as for :math:`T_1`,

.. math::

   \mathbb{E}[T_4] = \operatorname{tr}\!\big( \mathbf{P}\,\ddot{\mathbf{V}}_{kj}\,\mathbf{P} \, \mathbf{V} \big).

Using the cyclic property followed by :math:`\mathbf{P}\mathbf{V}\mathbf{P} = \mathbf{P}`,

.. math::
   :nowrap:

   \begin{align*}
   \mathbb{E}[T_4] &= \operatorname{tr}\!\big( \ddot{\mathbf{V}}_{kj}\,\mathbf{P} \mathbf{V} \mathbf{P} \big) \\
   &= \operatorname{tr}\!\big( \ddot{\mathbf{V}}_{kj}\,\mathbf{P} \big) \\
   &= \operatorname{tr}\!\big( \mathbf{P}\,\ddot{\mathbf{V}}_{kj} \big).
   \end{align*}

**Combining the expectations**

Assembling the four components,

.. math::
   :nowrap:

   \begin{align*}
   \mathbb{E}\!\left[ -\frac{\partial^2 \ell_R}{\partial \theta_k \partial \theta_j} \right]
   &= \mathbb{E}[T_1] - \frac12 \mathbb{E}[T_2] + \frac12 \mathbb{E}[T_3] - \frac12 \mathbb{E}[T_4] \\[4pt]
   &= \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big)
   - \frac12 \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}\,\dot{\mathbf{V}}_k \big) \\
   &\quad + \frac12 \operatorname{tr}\!\big( \mathbf{P}\,\ddot{\mathbf{V}}_{kj} \big)
   - \frac12 \operatorname{tr}\!\big( \mathbf{P}\,\ddot{\mathbf{V}}_{kj} \big).
   \end{align*}

The two terms involving :math:`\ddot{\mathbf{V}}_{kj}` cancel.
By the cyclic property of the trace, the two remaining trace
expressions are equal.

.. math::

   \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P}\,\dot{\mathbf{V}}_k \big)
   = \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big).

Substituting this into the expression above,

.. math::
   :nowrap:

   \begin{align*}
   \mathbb{E}\!\left[ -\frac{\partial^2 \ell_R}{\partial \theta_k \partial \theta_j} \right]
   &= \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big)
   - \frac12 \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big) \\[4pt]
   &= \frac12 \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big).
   \end{align*}

This final expression defines the :math:`(k,j)`-th entry of the REML Fisher information matrix,

.. math::

   \mathcal{I}_{kj}(\boldsymbol{\theta}) = \frac12 \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big).

Definition of the Average Information
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The expected information (Fisher information) is

.. math::

   \mathcal{I}_{kj}(\boldsymbol{\theta}) = \frac12 \operatorname{tr}\!\big( \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j \big).

Let :math:`\mathcal{J}_{kj}(\boldsymbol{\theta})` denote the observed
information. The *average information* is the arithmetic mean of the
observed and expected information.

.. math::

   \mathcal{A}_{kj}(\boldsymbol{\theta}) = \frac12 \Big( \mathcal{I}_{kj}(\boldsymbol{\theta}) + \mathcal{J}_{kj}(\boldsymbol{\theta}) \Big).

When we substitute the two expressions, the trace terms involving
only first derivatives cancel. This leaves

.. math::
   :nowrap:

   \begin{align*}
   \mathcal{A}_{kj} &= \frac12 \mathbf{Y}^\top \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P} \mathbf{Y} \\
   &\quad + \frac14 \operatorname{tr}\!\big( \mathbf{P}\,\ddot{\mathbf{V}}_{kj} \big)
   - \frac14 \mathbf{Y}^\top \mathbf{P}\,\ddot{\mathbf{V}}_{kj}\,\mathbf{P}\mathbf{Y}.
   \end{align*}

Simplification for Linear Variance Component Models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose the covariance is a linear combination of known matrices,
:math:`\mathbf{V}(\boldsymbol{\theta}) = \sum_{t=1}^p \theta_t \mathbf{M}_t`.
Then every second derivative :math:`\ddot{\mathbf{V}}_{kj}` is zero,
so the average information simplifies to

.. math::
   :label: eq-AI

   \boxed{
   \mathcal{A}_{kj} = \frac12 \,\mathbf{Y}^\top \mathbf{P}\,\dot{\mathbf{V}}_k\,\mathbf{P}\,\dot{\mathbf{V}}_j\,\mathbf{P} \mathbf{Y}
   }.

This is the form commonly used in the AI-REML algorithm [Gilmour1995]_, where the average information matrix is computed directly from the data without requiring second derivatives. The algorithm proceeds by iteratively solving

.. math::

   \boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} + \big( \mathcal{A}(\boldsymbol{\theta}^{(t)}) \big)^{-1} \mathbf{S}(\boldsymbol{\theta}^{(t)}).

.. rubric:: References

.. [Gilmour1995] Gilmour, A. R., Thompson, R., & Cullis, B. R. (1995). Average information REML: An efficient algorithm for variance parameter estimation in linear mixed models. *Biometrics*, 51(4), 1440-1450.
