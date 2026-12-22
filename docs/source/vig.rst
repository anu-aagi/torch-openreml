.. _vig:

Vignettes
=========

If your data are in a pandas DataFrame, start with :ref:`vig_formula`.
To build the design matrices yourself, start with :ref:`vig_random_intercept`
and continue with :ref:`vig_random_slope` to see how the effect of time
can vary between subjects.

For more control over the covariance structure, read :ref:`vig_matrix`
and :ref:`vig_operator`. The remaining examples show how to use known
relationships, marker data, nonlinear designs and neural networks.

.. toctree::
   :maxdepth: 1

   vig/vig_formula
   vig/vig_mixed_model_reml
   vig/vig_matrix
   vig/vig_operator
   vig/vig_random_intercept
   vig/vig_random_slope
   vig/vig_known_covariance
   vig/vig_kernel_linear_quadratic
   vig/vig_nonlinear_design
   vig/vig_factor_analysis
   vig/vig_neural_network_covariance
