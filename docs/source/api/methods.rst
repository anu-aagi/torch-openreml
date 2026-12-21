REML methods
============

These methods compute the REML score and the average information matrix.
``CForm`` uses the mixed-model equations. ``Marginal`` works directly with
the covariance of the observations.

By default, :class:`torch_openreml.MixedModelREML` chooses a method for
you. To configure a method yourself, pass an instance to ``method``,
for example ``method=Marginal(trace_approx="auto")``.

.. autosummary::
   :toctree: ../generated

   torch_openreml.methods.CForm
   torch_openreml.methods.Marginal
