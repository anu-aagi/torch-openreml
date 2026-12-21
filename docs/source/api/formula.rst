Formula interface
=================

Use ``lmer()`` to fit a Gaussian linear mixed model by restricted maximum
likelihood (REML). Supply a pandas DataFrame and a formula that names
the response, predictors and groups. The model runs in PyTorch using
the subset of lme4 syntax described here. You can use it without R.

Fitting and inspecting a model
------------------------------

.. code-block:: python

    from torch_openreml import LmerModel, lmer
    from torch_openreml.example_data import john_alpha

    formula = "yield ~ rep + (1 | gen) + (1 | rep:block)"
    fit = lmer(formula, data=john_alpha)

    print(fit.summary())
    print(fit.fixef())
    print(fit.ranef()["gen"])
    print(fit.varcorr())

    # Inspect the matrices without running the optimiser.
    design = LmerModel(formula).build(john_alpha)
    print(design.X.shape)                  # torch.Size([72, 3])
    print(design.fixed_info.column_names)  # ('(Intercept)', 'repR2', 'repR3')

Each row of ``john_alpha`` describes a plot. We treat replicate (``rep``)
as a fixed effect and fit independent random intercepts for genotypes
(``gen``) and blocks within replicates (``rep:block``). The estimated
variances are about 0.1429 for genotypes, 0.0702 for blocks within
replicates and 0.0816 for residuals.

To fit the same formula to several datasets, create ``model = LmerModel(formula)``
once and call ``model.fit(data)`` for each dataset. Each fit learns its own
factor levels and reference categories.

By default, fitting runs on the CPU with ``torch.float64``. Choose
``dtype=torch.float32`` for devices without double precision. Use
``method`` to select the numerical method. The options ``max_iter``,
``verbose`` and ``init_values`` work as in ``MixedModelREML.optimize``.
Supply starting values before parameter transforms. For example, the
default variance transform maps a starting value of zero to a variance
of one.

Supported syntax
----------------

* **Response.** Use a single numeric column. Enclose names containing
  spaces in backticks. A model with only fixed effects still estimates
  a common residual variance.
* **Fixed effects.** The model includes an intercept by default. Use
  ``0 + x`` or ``x - 1`` to remove it. Use ``+`` and ``-`` to add or remove
  terms and parentheses to group them. Use ``x:f`` for an interaction.
  The shorthand ``x*f`` expands to ``x + f + x:f``.
* **Factors.** Numeric predictors are continuous. Strings and booleans
  are categorical. To treat numbers as categories or choose a reference
  level, use an unordered pandas categorical. With an intercept, the
  first category in the category order that occurs in the data is the
  reference for a main effect. A single factor without an intercept
  gets one indicator column per observed level.
* **Random effects.** Use ``(1 | g)`` for a random intercept in each group
  or ``(0 + x | g)`` for a random slope alone. Use ``(x | g)`` to estimate
  both and their covariance. For numeric ``x``, ``(x || g)`` fits independent
  intercepts and slopes, equivalent to ``(1 | g) + (0 + x | g)``.
  Include ``x`` outside the parentheses for a population slope.
* **Groups.** Use ``(1 | g) + (1 | h)`` for separate effects of ``g`` and
  ``h``, or ``(1 | g:h)`` for each observed pair. To nest ``h`` within
  ``g``, use ``(1 | g/h)``, which expands to ``(1 | g) + (1 | g:h)``.
  Numeric IDs after the bar are group labels. Each term needs at least
  two observed groups and fewer random coefficients than observations.

Supply one observation per row. The formula selects columns by name, so the
columns can appear in any order. There is no need to sort rows by group.
The model ignores the pandas index. Put grouping identifiers in columns.

Fitting skips an observation if its response, a predictor or a group
label is missing. Missing values in unused columns have no effect.
The remaining observations keep their original order.

Use ``fit.design.row_positions`` to see which rows the model used and
``fit.design.dropped_positions`` to see which it skipped. Row numbers
start at zero. If only the second of three observations is incomplete,
the model uses rows ``0`` and ``2`` and skips row ``1``.

The formula interface assumes independent residuals with a common
variance. It supports REML fitting only. Calculate transformed predictors
in the DataFrame before fitting. Formula functions, offsets, weights,
ordered contrasts, categorical slopes with ``||`` and structured covariance
tags are unsupported. For custom designs or covariances, use the
:doc:`matrix interface <reml>`.

Rank-deficient fixed effects
----------------------------

If two predictors are identical, the model cannot estimate their
effects separately. More generally, the fixed-effect design is rank
deficient when a column is a linear combination of other columns.

``lmer()``, ``LmerModel.fit()`` and ``LmerModel.build()`` check the design
after removing incomplete observations and encoding factors. Choose
how to handle redundant columns with ``rank_deficient``.

* ``"error"`` (default) raises a ``ValueError`` before optimisation. The
  message gives the numerical rank, column count and redundant column names.
* ``"drop"`` issues a ``RuntimeWarning`` and continues with the first linearly
  independent columns in design order. A factor can lose individual
  coefficients. Inspect ``fit.fixed_info.dropped_columns`` for their names.

Here ``rep_copy`` duplicates ``rep``. With ``rank_deficient="drop"``,
the model keeps the columns for ``rep`` because they appear first.

.. code-block:: python

    from torch_openreml import LmerModel
    from torch_openreml.example_data import john_alpha

    trial = john_alpha.assign(rep_copy=john_alpha["rep"].to_numpy())
    model = LmerModel("yield ~ rep + rep_copy + (1 | gen)")
    design = model.build(trial, rank_deficient="drop")
    print(design.fixed_info.dropped_columns)  # ('rep_copyR2', 'rep_copyR3')

For two factors, ``y ~ f:h`` includes an intercept and an indicator
for every combination of levels. The indicators sum to the intercept,
so the columns are redundant. If every combination occurs in the data,
use ``y ~ 0 + f:h`` to estimate a mean for each one.

An absent combination produces an all-zero column even without an
intercept. Predictions for such combinations can depend on which
columns you drop. The prediction method does not check whether the
data are sufficient to estimate each prediction.

Interpreting results
--------------------

Start with ``report = fit.summary()`` and check ``report.convergence``
before interpreting the estimates. Use ``print(report)`` for an overview
or inspect the individual tables.

* ``fixed_effects`` gives each estimate, its standard error and their
  ratio (the t statistic). The summary does not report denominator
  degrees of freedom or p-values.
* ``variance_components`` and ``correlations`` describe how the random
  effects vary and how they relate to one another.
* ``scaled_residuals`` summarises the differences between observed and
  fitted responses divided by the residual standard deviation.
* ``fit_statistics`` includes the restricted log-likelihood with the
  Gaussian normalisation constant added back. The optimiser omits this
  constant because it has no effect on the estimates.

Use the following methods to work with the estimates directly.

* ``fit.fixef()`` gives one row per fixed-effect coefficient, with its
  name in ``Coefficient`` and its value in ``Estimate``.
* ``fit.ranef()`` gives one table of predicted random effects per grouping
  expression. For example, each row of ``fit.ranef()["rep:block"]``
  identifies a block by ``rep`` and ``block`` and gives its predicted
  effect in ``(Intercept)``. A block ID distinguishes repeated names.
* ``fit.varcorr()`` gives one row per variance or covariance. The
  ``sdcor`` column gives the corresponding standard deviation or correlation.
* ``fit.vcov()`` gives the covariance matrix of the fixed-effect estimates.
  The first column lists coefficient names. Use ``fit.reml.cov_blue()`` for
  the numeric tensor and ``fit.fixed_info.term_slices`` to find all the
  coefficients for a term.

The tables store identifiers in ordinary columns. You can export them
with ``to_csv(..., index=False)``.

Use ``fit.reml`` to inspect the underlying estimator. Fit a new model
when the training data change because the fitted object stores the
estimates it has already computed.

Prediction
----------

.. code-block:: python

    new = john_alpha.take([2, 0, 2])[["gen", "block", "rep", "plot"]].copy()
    all_effects = fit.predict(new)
    fixed_only = fit.predict(new[["rep"]], re_form="~0")
    with_genotype = fit.predict(new[["rep", "gen"]], re_form="~(1 | gen)")
    unseen = fit.predict(new.assign(gen="new"), allow_new_levels=True)
    # Assign by position even when new has custom or repeated row labels.
    new["estimate"] = all_effects["predicted"].to_numpy()

The model returns one prediction per row of ``new``, in the order
supplied. The first and third rows describe the same plot, so their
predictions agree. You can leave out ``yield`` in all three cases.

* For the fixed effects alone, supply ``rep``.
* To include the genotype effect, also supply ``gen``.
* To include both random effects, supply ``rep``, ``gen`` and ``block``.

Use ``re_form`` to choose which random effects to include. You can even
select just the slope from a model with a correlated intercept and slope
by passing ``re_form="~(0 + x | g)"``. Predictions always use the factor
coding learned during fitting.

Call ``fit.predict()`` without new data for the observations used to
fit the model. The result has columns ``row`` and ``predicted``.
``fit.fitted()`` includes all random effects and labels the predictions
``fitted``. ``fit.residuals()`` subtracts each fitted value from its
observed response and labels the result ``residual``. For just the
predicted values as a tensor on the fitted device, use
``fit.predict(return_type="tensor")``.

The ``row`` column counts from zero in the input DataFrame. For new
data, assigning the predictions with ``.to_numpy()`` keeps each value
with its observation even if several rows have the same index label.

For training data, rows skipped during fitting leave gaps in the row
numbers. Use those numbers to put each fitted value back alongside the
original observation. The code below leaves skipped rows empty. Here
``fitted["row"]`` counts observations, while ``john_alpha["row"]``
describes a plot's location in the field.

.. code-block:: python

    fitted = fit.fitted()
    values = [float("nan")] * len(john_alpha)
    for position, value in zip(fitted["row"], fitted["fitted"]):
        values[position] = value
    trial = john_alpha.assign(fitted=values)

By default, a new group raises an error. With ``allow_new_levels=True``,
an unfamiliar genotype contributes zero, but the model still includes
the effect of a known block. Missing predictors and new categories of
a fixed predictor still raise errors.

Random intercepts and slopes
----------------------------

In a repeated-measures experiment, each subject can have a different
baseline and rate of change. The example below uses five measurements
per subject. Centring time at zero gives the intercept a direct
interpretation as the expected response at the middle visit.

.. code-block:: python

    from math import cos, sin
    import pandas as pd
    from torch_openreml import lmer

    time = list(range(-2, 3)) * 8
    subject = [i // 5 + 1 for i in range(40)]
    response = [
        3 + 2 * sin(s) + (1.5 + cos(s + 1)) * t + sin(7 * i)
        for i, (s, t) in enumerate(zip(subject, time), 1)
    ]
    visits = pd.DataFrame(dict(subject=subject, time=time, response=response))
    slopes = lmer("response ~ time + (time | subject)", visits)
    print(slopes.varcorr())
    print(slopes.ranef()["subject"])

The fixed ``time`` coefficient is the population slope. Each subject's
row in ``ranef()["subject"]`` gives deviations from the population
intercept and slope. Use ``(time || subject)`` to estimate separate
intercept and slope variances with zero covariance.

.. code-block:: python

    rows = visits.head(5)
    population = slopes.predict(rows, re_form="~0")
    baseline = slopes.predict(rows, re_form="~(1 | subject)")
    conditional = slopes.predict(rows)

At time zero, ``baseline`` and ``conditional`` agree because the random
slope contributes zero. At any other visit, their difference is the
subject's random slope multiplied by the time of the visit.

Fitting and results API
-----------------------

.. autosummary::
   :toctree: ../generated

   torch_openreml.lmer
   torch_openreml.LmerModel
   torch_openreml.formula.FittedLmerModel
   torch_openreml.formula.LmerSummary

Parsing and design API
----------------------

Use :func:`~torch_openreml.formula.parse_formula` to inspect terms without
data. Use :meth:`~torch_openreml.LmerModel.build` to see how observed
factor levels determine the columns of each design. For example, the
following model treats blocks within replicates as separate groups.

.. code-block:: python

    from torch_openreml import LmerModel
    from torch_openreml.example_data import john_alpha

    model = LmerModel("yield ~ rep + (1 | gen) + (1 | rep:block)")
    print([term.group for term in model.spec.random])
    design = model.build(john_alpha)
    print(design.fixed_info.term_slices["rep"])
    for block in design.random_info:
        print(block.group, block.coefficients.column_names,
              design.Z_terms[block.term_id].shape)

Both random-effect designs have 72 rows, one per plot. The genotype
design has 24 columns, one per genotype. The block design has 18 columns,
one per block within a replicate. The columns follow the group order in
each term's ``levels`` table. For a random intercept and slope, all
intercept columns come first, followed by slopes in the same group order.

.. autosummary::
   :toctree: ../generated

   torch_openreml.formula.parse_formula
   torch_openreml.formula.FormulaSpec
   torch_openreml.formula.ModelDesign
   torch_openreml.formula.DesignInfo
   torch_openreml.formula.RandomDesignInfo
