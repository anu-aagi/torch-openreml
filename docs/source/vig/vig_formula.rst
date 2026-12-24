.. _vig_formula:

Fitting Mixed Models with Formulas
==================================

The :doc:`formula interface <../api/formula>` lets you specify a Gaussian
linear mixed model using column names from a pandas DataFrame.
``lmer()`` supports a subset of lme4 syntax and fits the model in PyTorch
by restricted maximum likelihood (REML). You can use it without R.

Fitting and inspecting a model
------------------------------

Each row of ``john_alpha`` describes one plot. Here are the first five
plots and the columns we'll use to model yield.

.. jupyter-execute::

    from torch_openreml import LmerModel, lmer
    from torch_openreml.example_data import john_alpha
    import pandas as pd

    print(john_alpha[["plot", "rep", "block", "gen", "yield"]].head())

The formula puts the response (``yield``) to the left of ``~``. On the
right, ``rep`` gives each replicate a fixed effect. The terms ``(1 | gen)``
and ``(1 | rep:block)`` give each genotype and each block within a
replicate its own random intercept.

.. jupyter-execute::

    formula = "yield ~ rep + (1 | gen) + (1 | rep:block)"
    fit = lmer(formula, data=john_alpha)
    report = fit.summary()
    report

Check that ``Converged`` is ``True`` before interpreting the estimates.
The estimated variance between genotypes is about 0.1429, roughly
twice the variance between blocks within replicates (0.0702). The
remaining variation between plots has an estimated variance of 0.0816.

The summary also gives the number of observations, the restricted
log-likelihood and the number of iterations. Use ``report.convergence``
and ``report.fit_statistics`` to access these values in Python.

Interpreting the estimates
--------------------------

Fixed effects and their uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The intercept estimates the mean yield for R1. The coefficients for
R2 and R3 give the differences in mean yield from R1. To get just
the estimates, use ``fit.fixef()``. Use ``fit.fixef(se=True)`` to include standard
errors. The summary also gives t statistics.

The diagonal of ``fit.vcov()`` contains the variances of the estimates.
Taking their square roots reproduces the standard errors in the summary.

.. jupyter-execute::

    coefficients = fit.fixef(se=True)
    print(coefficients)

.. jupyter-execute::

    covariance = fit.vcov()
    print(covariance)

Random effects
~~~~~~~~~~~~~~

The variance components in ``fit.varcorr()`` describe how much groups
vary. To see the predicted effect of a particular group, use
``fit.ranef()``. It returns one table per grouping expression.

.. jupyter-execute::

    effects = fit.ranef()
    print(effects["rep:block"])

.. jupyter-execute::

    print(effects["gen"])

Fitted values and residuals
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the observations used to fit the model, ``fit.fitted()`` gives
the same values as ``fit.predict()`` with no arguments. Subtracting
each fitted value from the observed yield gives the residual returned
by ``fit.residuals()``.

.. jupyter-execute::

    fitted = fit.fitted()
    print(fitted)

.. jupyter-execute::

    residuals = fit.residuals()
    print(residuals)

Prediction
----------

Use ``re_form`` to choose which random effects to include.

.. jupyter-execute::

    new = john_alpha.take([2, 0, 2])[["gen", "block", "rep", "plot"]].copy()
    all_effects = fit.predict(new)
    print(all_effects)

.. jupyter-execute::

    fixed_only = fit.predict(new, re_form="~0")
    print(fixed_only)

.. jupyter-execute::

    with_genotype = fit.predict(new, re_form="~(1 | gen)", return_type="tensor")
    print(with_genotype)

The model reuses the factor coding learned during fitting. For a PyTorch tensor, use ``return_type="tensor"``.

Predicting for a new genotype
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, prediction raises an error for a group that was absent
during fitting. With ``allow_new_levels=True``, a new genotype contributes
zero. The model still includes the effect of a known block.

.. jupyter-execute::

    new_genotype = new.assign(gen="new")
    print(fit.predict(new_genotype, allow_new_levels=True))

All three rows now have the same prediction because they share a
replicate and block. Missing predictors and unseen levels of fixed
factors still raise errors.

Prediction uncertainty
~~~~~~~~~~~~~~~~~~~~~~

For a genotype comparison, include the genotype effect and leave out
the block effect. The standard error describes uncertainty in the
predicted mean for that combination of replicate and genotype.

.. jupyter-execute::

    selection = "~(1 | gen)"
    means, pec = fit.predict(new, re_form=selection, se_fit=True, return_cov=True)
    print(means)
    print(pec)

The diagonal of the prediction-error covariance matrix (``pec``) gives
the prediction-error variances (PEV). Their square roots are the
``std_error`` column. The calculation includes covariance between the
fixed and random estimation errors. For population means alone, use
``re_form="~0"``. Omit ``return_cov=True`` to avoid building a square
matrix of predictions.

For a difference between rows i and j, the variance is the sum of
their two PEVs minus twice their prediction-error covariance. The first
and third rows below repeat the same prediction, so the standard error
of their difference is zero.

.. jupyter-execute::

    _, sed_matrix = fit.predict(new, re_form=selection, return_sed=True)
    print(sed_matrix)
    print(fit.ranef(se=True)["gen"].head())

If you already have a prediction-error covariance tensor, use
:func:`torch_openreml.post.sed` directly. This gives the same matrix as
the second element of ``fit.predict(..., return_sed=True)`` for the same
rows and random-effect selection.

.. jupyter-execute::

    from torch_openreml.post import sed

    _, pec_tensor = fit.predict(new, re_form=selection, return_cov=True, return_type="tensor")
    print(sed(pec_tensor))

The ``_se`` columns in ``ranef`` measure prediction error for each random
effect alone. For an unseen group allowed by ``allow_new_levels=True``,
the predicted effect is zero but its uncertainty includes the fitted
group variance. Rows sharing a new group share that random effect.

.. jupyter-execute::

    print(fit.predict(new, interval="confidence", level=0.95))
    print(fit.predict(new, interval="prediction", level=0.95))

These pointwise normal intervals treat fitted covariance parameters as
known. A confidence interval targets the selected mean. A prediction
interval targets a future observation and adds independent residual
variance. Use the default ``re_form=None`` for prediction intervals.
The optional ``std_error`` and ``pec`` always refer to the mean.

Random intercepts and slopes
----------------------------

In a repeated-measures experiment, each subject can have a different
baseline and rate of change. The example below uses five measurements
per subject. Centring time at zero gives the intercept a direct
interpretation as the expected response at the middle visit.

.. jupyter-execute::

    from math import cos, sin

    time = list(range(-2, 3)) * 8
    subject = [i // 5 + 1 for i in range(40)]
    response = [
        3 + 2 * sin(s) + (1.5 + cos(s + 1)) * t + sin(7 * i)
        for i, (s, t) in enumerate(zip(subject, time), 1)
    ]
    visits = pd.DataFrame(dict(subject=subject, time=time, response=response))
    print(visits.head())

Choosing which effects vary
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Include ``time`` outside the parentheses to fit a population slope.
Inside the parentheses, ``(1 | subject)`` gives each subject a random
intercept and ``(0 + time | subject)`` gives each subject a random slope
alone. The term ``(time | subject)`` includes both and estimates their
covariance.

.. jupyter-execute::

    slopes = lmer("response ~ time + (time | subject)", visits)
    print(slopes.fixef())

.. jupyter-execute::

    print(slopes.ranef()["subject"].head())

The fixed ``time`` coefficient gives the population slope. Each row
in the subject table gives one subject's deviations from the population
intercept and slope.

For numeric predictors, a double bar fits independent intercepts and
slopes. Compare the variance tables for the two models.

.. jupyter-execute::

    independent = lmer("response ~ time + (time || subject)", visits)
    print(slopes.varcorr())

.. jupyter-execute::

    print(independent.varcorr())

The single-bar model estimates a correlation of about −0.76 between
intercepts and slopes. In these simulated data, subjects with higher
responses at the middle visit tend to have smaller slopes. The
double-bar model fixes the covariance at zero, so its table has no
covariance row.

Structured random-effect covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A tag around a single-bar term controls the covariance of the random
coefficients within each group. For example, these two models give the
same fitted values as the single-bar and double-bar models above.

.. jupyter-execute::

    full = lmer("response ~ time + us(time | subject)", visits)
    diagonal = lmer("response ~ time + diag(time | subject)", visits)
    print(diagonal.varcorr())

The diagonal model keeps both coefficients in one block, so the table
includes their zero covariance. It also accepts factor predictors.

* ``us(x | g)`` estimates all variances and covariances.
* ``diag(x | g)`` estimates separate variances with zero correlations.
  Use ``diag(x | g, hom=TRUE)`` to share one variance.
* ``cs(0 + visit | subject)`` estimates a separate variance for each
  visit and a common correlation for every pair of visits.
  Use ``cs(0 + visit | subject, hom=TRUE)`` to share one variance.
* ``ar1(0 + visit | subject)`` estimates one variance and an adjacent
  correlation. Visits two positions apart have correlation equal to
  the square of the adjacent correlation.

Both ``cs`` and ``ar1`` require at least two coefficient columns.
Use ``ar1(0 + visit | subject, hom=FALSE)`` for separate visit variances.
