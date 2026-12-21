Operators
=========

Operators combine matrices into a larger design or covariance structure.
For example, ``Augment`` joins designs side by side, while ``BlockDiagonal``
combines the covariance matrices of independent random terms.
See :ref:`vig_operator` for examples.

.. autosummary::
   :toctree: ../generated

   torch_openreml.covariance.Operator
   torch_openreml.covariance.BlockDiagonal
   torch_openreml.covariance.HadamardProduct
   torch_openreml.covariance.KroneckerProduct
   torch_openreml.covariance.Product
   torch_openreml.covariance.Transpose
   torch_openreml.covariance.Inverse
   torch_openreml.covariance.CovariancePropagation
   torch_openreml.covariance.Gram
   torch_openreml.covariance.Sum
   torch_openreml.covariance.Augment
   torch_openreml.covariance.Stack