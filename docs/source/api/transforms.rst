Transforms
==========

A transform converts a value used by the optimiser to the value a
matrix needs. For example, ``TransformExpPow2`` converts a log standard
deviation to a variance. Use ``TransformChain`` to apply several
transforms in sequence.

.. autosummary::
   :toctree: ../generated

   torch_openreml.covariance.transform.Transform
   torch_openreml.covariance.transform.TransformChain
   torch_openreml.covariance.transform.TransformExp
   torch_openreml.covariance.transform.TransformExp2
   torch_openreml.covariance.transform.TransformExp10
   torch_openreml.covariance.transform.TransformExpPow2
   torch_openreml.covariance.transform.TransformIdentity
   torch_openreml.covariance.transform.TransformPow
   torch_openreml.covariance.transform.TransformScaleShift
   torch_openreml.covariance.transform.TransformSigmoid