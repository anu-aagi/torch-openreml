Covariance
==========

Choose a matrix to describe how observations or random effects vary.
For example, use ``ScalarMatrix`` for independent effects with a shared
variance, or ``AR1Matrix`` when the correlation depends on the distance
between successive observations. See :ref:`vig_matrix` for worked examples.

.. autosummary::
   :toctree: ../generated

   torch_openreml.covariance.Matrix
   torch_openreml.covariance.AR1Matrix
   torch_openreml.covariance.CompoundSymmetricMatrix
   torch_openreml.covariance.DiagonalMatrix
   torch_openreml.covariance.DummyMatrix
   torch_openreml.covariance.EqualEntryMatrix
   torch_openreml.covariance.EquicorrelationMatrix
   torch_openreml.covariance.IdentityMatrix
   torch_openreml.covariance.KnownMatrix
   torch_openreml.covariance.LowerTriangularMatrix
   torch_openreml.covariance.ScalarMatrix
   torch_openreml.covariance.UnconstrainedMatrix
   torch_openreml.covariance.SimpleMatrix
   torch_openreml.covariance.ModuleMatrix
   torch_openreml.covariance.simple_param_specs
   torch_openreml.covariance.MarginalCovariance
