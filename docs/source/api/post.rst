Post-hoc estimation
===================

Use these functions when you have the response, design matrices and
covariance matrices as PyTorch tensors. If you fitted a model with
:class:`~torch_openreml.MixedModelREML`, you can also call the corresponding
methods on the fitted model.

* ``blue`` estimates the fixed effects and ``blup`` predicts the random effects.
* ``marginal_predict`` uses only the fixed effects. ``predict`` includes the
  random effects as well.
* The residuals are the observed responses minus the corresponding predictions.

For numerical stability, the functions add ``1e-6`` to each diagonal entry
of ``V`` before factorisation. This adjustment also applies if you have
already regularised ``V``.

.. autosummary::
   :toctree: ../generated

   torch_openreml.post.blue
   torch_openreml.post.cov_blue
   torch_openreml.post.var_blue
   torch_openreml.post.blup
   torch_openreml.post.cov_blup
   torch_openreml.post.var_blup
   torch_openreml.post.marginal_predict
   torch_openreml.post.marginal_residual
   torch_openreml.post.predict
   torch_openreml.post.residual
   torch_openreml.post.loglik
