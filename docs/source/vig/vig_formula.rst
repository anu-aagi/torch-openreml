.. _vig_formula:

Fitting Mixed Models with Formulas
==================================

How much does oat yield vary between genotypes after accounting for
differences between replicates and blocks? We'll fit a model to the
``john_alpha`` field trial, interpret the estimates and predict yields
for individual plots. A second example shows how to model changes
over time with a random slope for each subject.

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

    john_alpha[["plot", "rep", "block", "gen", "yield"]].head()

The formula puts the response (``yield``) to the left of ``~``. On the
right, ``rep`` gives each replicate a fixed effect. The terms ``(1 | gen)``
and ``(1 | rep:block)`` give each genotype and each block within a
replicate its own random intercept.

.. jupyter-execute::

    formula = "yield ~ rep + (1 | gen) + (1 | rep:block)"
    fit = lmer(formula, data=john_alpha)
    report = fit.summary()
    print(report)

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
the estimates, use ``fit.fixef()``. The summary also gives the standard
errors and t statistics.

The diagonal of ``fit.vcov()`` contains the variances of the estimates.
Taking their square roots reproduces the standard errors in the summary.

.. jupyter-execute::

    coefficients = fit.fixef()
    covariance = fit.vcov().set_index("Coefficient")
    coefficients.assign(std_error=covariance.to_numpy().diagonal() ** 0.5)

For calculations in PyTorch, ``fit.reml.cov_blue()`` returns the same
covariance matrix as a tensor. Use ``fit.fixed_info.term_slices["rep"]``
to select the two coefficients for replicate.

Random effects
~~~~~~~~~~~~~~

The variance components in ``fit.varcorr()`` describe how much groups
vary. To see the predicted effect of a particular group, use
``fit.ranef()``. It returns one table per grouping expression.

The first table shows the predicted effects for five genotypes.
The second shows how the effect of block B1 varies across replicates.

.. jupyter-execute::

    effects = fit.ranef()
    print(effects["gen"].head())
    blocks = effects["rep:block"]
    blocks[blocks["block"] == "B1"]

A positive block effect raises the predicted yield for every plot in
that block. For example, B1 adds about 0.12 to the prediction in R1
and subtracts about 0.53 in R2.

Fitted values and residuals
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the observations used to fit the model, ``fit.fitted()`` gives
the same values as ``fit.predict()`` with no arguments. Subtracting
each fitted value from the observed yield gives the residual returned
by ``fit.residuals()``.

.. jupyter-execute::

    comparison = fit.fitted().merge(fit.residuals(), on="row")
    comparison["observed"] = john_alpha["yield"].to_numpy()[comparison["row"]]
    comparison[["row", "observed", "fitted", "residual"]].head()

The first plot yielded about 4.12, below its fitted value of 4.44,
so its residual is negative. The summary scales each residual by
the estimated residual standard deviation.

Prediction
----------

Use ``re_form`` to choose which random effects to include. Compare
predictions for the same plots as we add the genotype and block
effects. We include plot 3 twice to show how the model handles
repeated rows.

.. jupyter-execute::

    new = john_alpha.take([2, 0, 2])[["gen", "block", "rep", "plot"]].copy()
    all_effects = fit.predict(new)
    fixed_only = fit.predict(new[["rep"]], re_form="~0")
    with_genotype = fit.predict(new[["rep", "gen"]], re_form="~(1 | gen)")
    new.assign(
        fixed_only=fixed_only["predicted"].to_numpy(),
        with_genotype=with_genotype["predicted"].to_numpy(),
        all_effects=all_effects["predicted"].to_numpy(),
    )

The model returns one prediction per row of ``new``, in the order
supplied. The first and third rows describe the same plot, so their
predictions agree. You can leave out ``yield`` in all three cases.

* For the fixed effects alone, supply ``rep``.
* To include the genotype effect, also supply ``gen``.
* To include both random effects, supply ``rep``, ``gen`` and ``block``.

The model reuses the factor coding learned during fitting. Assigning
predictions with ``.to_numpy()`` keeps them in input order even when
index labels repeat. For a PyTorch tensor, use ``return_type="tensor"``.

Predicting for a new genotype
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, prediction raises an error for a group that was absent
during fitting. With ``allow_new_levels=True``, a new genotype contributes
zero. The model still includes the effect of a known block.

.. jupyter-execute::

    new_genotype = new.assign(gen="new")
    fit.predict(new_genotype, allow_new_levels=True)

All three rows now have the same prediction because they share a
replicate and block. Missing predictors and unseen levels of fixed
factors still raise errors.

Writing and inspecting formulas
-------------------------------

Interactions and nested groups
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``parse_formula()`` to see how shorthand
expands before supplying any data. Suppose we want the effect of
field position (``row``) to vary by replicate. The term ``rep * row``
includes both main effects and their interaction, ``rep:row``.

.. jupyter-execute::

    from torch_openreml.formula.lme4 import parse_formula

    spec = parse_formula("yield ~ rep * row + (1 | gen) + (1 | rep:block)")
    print(spec.fixed.terms)
    print([term.label for term in spec.random])

The two random terms give each genotype and each block within a
replicate its own intercept. If we wanted a random intercept for
each replicate as well as each block within it, we could write
``(1 | rep/block)``. This expands to ``(1 | rep) + (1 | rep:block)``.

Use ``+`` and ``-`` to add or remove terms and parentheses to group them.
Enclose column names containing spaces in backticks. Calculate
transformed predictors in the DataFrame before fitting. For the full
list of supported terms, see :func:`~torch_openreml.formula.lme4.parse_formula`.

Inspecting the design matrices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``LmerModel.build()`` to see how the original formula translates
into matrices without running the optimiser. Each matrix has one
row per plot.

.. jupyter-execute::

    model = LmerModel(formula)
    design = model.build(john_alpha)
    print(design.fixed_info.column_names, design.X.shape)
    for term in design.random_info:
        print(term.group, design.Z_terms[term.term_id].shape)

The fixed-effect design has a column for the intercept and one each
for R2 and R3. Removing the intercept with ``0 + rep`` or ``rep - 1``
gives one column per replicate. The random-effect designs have 24
columns for genotypes and 18 for blocks within replicates. The
columns follow the group order in each term's ``levels`` table.

Choosing a reference level
~~~~~~~~~~~~~~~~~~~~~~~~~~

Numeric predictors are continuous. Strings, booleans and unordered
pandas categoricals are factors. To treat numbers as categories or
choose the reference level, use ``pd.Categorical``. For a main effect
in a model with an intercept, the model checks the categories in
the order you specify and uses the first one present in the data.

You can reuse ``model`` with a different DataFrame. Each call to
``model.fit()`` learns the factor levels and reference categories
from the supplied data. Here we put R2 first.

.. jupyter-execute::

    import pandas as pd

    reordered = john_alpha.assign(
        rep=pd.Categorical(john_alpha["rep"], categories=["R2", "R1", "R3"])
    )
    model.fit(reordered).fixef()

The intercept now estimates the mean yield for R2. The coefficient
for R1 is the difference between R1 and R2, so it has the opposite
sign to the original R2 coefficient.

Fitting uses ``torch.float64`` on the CPU by default. For details on
``dtype``, ``device``, ``method`` and starting values, see
:meth:`~torch_openreml.LmerModel.fit`. The formula interface assumes
independent residuals with a common variance. For custom covariances,
see the :doc:`matrix interface <../api/reml>`.

Handling incomplete or redundant data
-------------------------------------

Missing values
~~~~~~~~~~~~~~

Fitting skips an observation if its response, a predictor or a group
label is missing. Here we remove the second yield and add an unused
column with no values. Only the second observation is dropped.

.. jupyter-execute::

    incomplete = john_alpha.assign(notes=None)
    incomplete.loc[incomplete["plot"] == 2, "yield"] = float("nan")
    partial = model.fit(incomplete)
    print("First five positions used", partial.design.row_positions[:5])
    print("Positions skipped", partial.design.dropped_positions)
    partial.fitted().head()

Row positions start at zero, so the fitted values jump from position
0 to position 2. Use the ``row`` column of ``partial.fitted()`` to match
each fitted value to its original observation. This is a position
in the input DataFrame. The trial's own ``row`` column describes the
plot's location in the field.

Rank-deficient fixed effects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If two predictors are identical, the model cannot estimate their
effects separately. By default the model drops redundant columns with
a warning. Here ``rep_copy`` duplicates ``rep``, so it keeps the
columns for ``rep`` because they appear first. Use
``rank_deficient="error"`` to raise a ``ValueError`` instead.

.. jupyter-execute::

    import warnings

    duplicate = john_alpha.assign(rep_copy=john_alpha["rep"].to_numpy())
    redundant = LmerModel("yield ~ rep + rep_copy + (1 | gen)")
    with warnings.catch_warnings(record=True) as caught:
        reduced = redundant.fit(duplicate)
    for warning in caught:
        print(warning.message)
    print("Kept", reduced.fixed_info.column_names)
    print("Dropped", reduced.fixed_info.dropped_columns)

Interactions can also create redundant columns. As a fixed effect,
``rep:block`` gives an indicator for every combination of levels.
These indicators sum to the intercept column. If all combinations
occur in the trial, use ``yield ~ 0 + rep:block`` to estimate one mean
per combination. An absent combination still produces an all-zero
column, and dropping it does not make its mean estimable.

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
    visits.head()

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
    slopes.ranef()["subject"].head()

The fixed ``time`` coefficient gives the population slope. Each row
in the subject table gives one subject's deviations from the population
intercept and slope.

For numeric predictors, a double bar fits independent intercepts and
slopes. Compare the variance tables for the two models.

.. jupyter-execute::

    independent = lmer("response ~ time + (time || subject)", visits)
    print(slopes.varcorr())
    print(independent.varcorr())

The single-bar model estimates a correlation of about −0.76 between
intercepts and slopes. In these simulated data, subjects with higher
responses at the middle visit tend to have smaller slopes. The
double-bar model fixes the covariance at zero, so its table has no
covariance row.

Selecting random effects for prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare the predictions for the first subject across all five visits.
The population prediction uses only fixed effects. The baseline
prediction adds the subject's random intercept. The conditional
prediction includes both the random intercept and the random slope.

.. jupyter-execute::

    rows = visits.head(5)
    population = slopes.predict(rows, re_form="~0")
    baseline = slopes.predict(rows, re_form="~(1 | subject)")
    conditional = slopes.predict(rows)
    rows[["time"]].assign(
        population=population["predicted"].to_numpy(),
        baseline=baseline["predicted"].to_numpy(),
        conditional=conditional["predicted"].to_numpy(),
    )

At time zero, ``baseline`` and ``conditional`` agree because the random
slope contributes zero. At any other visit, subtracting ``baseline``
from ``conditional`` gives the subject's random slope multiplied by
the time of the visit.

To include just the random slope alongside the fixed effects, pass
``re_form="~(0 + time | subject)"``.
