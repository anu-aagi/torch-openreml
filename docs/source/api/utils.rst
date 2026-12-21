Utilities
=========

Use these functions to build design matrices, combine group labels and
check that tensors share the same data type and device.

For example, ``numeric_to_design_matrix(height, weight)`` puts heights in
the first column and weights in the second. Each row should describe one
person. The function pairs the first height with the first weight, the
second height with the second weight, and so on. It ignores pandas Series
indexes, so make sure both lists cover the same people in the same order.

.. autosummary::
   :toctree: ../generated

   torch_openreml.utils.get_device
   torch_openreml.utils.get_dtype
   torch_openreml.utils.numeric_to_design_matrix
   torch_openreml.utils.augment
   torch_openreml.utils.interaction
   torch_openreml.utils.n_distinct
