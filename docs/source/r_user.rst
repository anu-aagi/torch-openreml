For R Users
===========

Use the R package ``reticulate`` to call torch-openreml from R. The
example below uses a dedicated conda environment and the ``john.alpha``
dataset from the R package ``agridat``.

Installation
------------

1. Install Conda
~~~~~~~~~~~~~~~~

You can skip this step if conda is already installed on your system.

.. code-block:: R

    if (is.null(reticulate:::find_conda()[[1]])) {
        reticulate::install_miniconda()
    }

2. Create a Conda Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. warning::

   The code below removes any existing environment named ``torch-openreml``
   before creating a new one. To keep an existing environment, skip this
   step or choose a different name throughout the example.

.. code-block:: R

    if (reticulate::condaenv_exists("torch-openreml")) {
        reticulate::conda_remove("torch-openreml")
    }

    reticulate::conda_create("torch-openreml",
                             python_version = "3.12.12")

3. Install torch-openreml
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: R

    reticulate::conda_install("torch-openreml",
                              pip = TRUE,
                              packages = c("git+https://github.com/anu-aagi/torch-openreml.git"))


Usage
-----

This example fits the same oat yield model as the :ref:`Getting Started
guide <home>`. Use R's ``model.matrix()`` to build the design matrices,
then convert them to PyTorch tensors. Keep the plots in the same order
in the response vector and all three design matrices.

The genotype design has one row per plot and one column per genotype.
Passing ``data$gen`` to ``ScalarMatrix`` gives a covariance matrix with
one row and column per distinct genotype.

.. code-block:: R

    library(reticulate)
    use_condaenv("torch-openreml")

    openreml <- import("torch_openreml", convert = FALSE)
    torch <- import("torch", convert = FALSE)

    ScalarMatrix <- openreml$covariance$ScalarMatrix
    IdentityMatrix <- openreml$covariance$IdentityMatrix
    KroneckerProduct <- openreml$covariance$KroneckerProduct
    MixedModelREML <- openreml$MixedModelREML

    data <- agridat::john.alpha
    n <- nrow(data)

    y <- torch$tensor(data$yield, dtype = torch$float32)
    X <- model.matrix(~ rep, data = data) |>
        torch$tensor(dtype = torch$float32)

    Z_gen <- model.matrix(~ 0 + gen, data = data) |>
        torch$tensor(dtype = torch$float32)
    Z_rep_block <- model.matrix(~ 0 + block:rep, data = data) |>
        torch$tensor(dtype = torch$float32)

    reml <- MixedModelREML(
        genotype = list(Z_gen, ScalarMatrix(data$gen)),
        replicate_block = list(
            Z_rep_block,
            KroneckerProduct(
                G_rep = IdentityMatrix(data$rep),
                G_block = ScalarMatrix(data$block)
            )
        ),
        R = ScalarMatrix(n)
    )
    print(reml)

Print the model to inspect its covariance structure. Then call
``optimize()`` to estimate the genotype, block and residual variances.
The three starting values are log standard deviations, so each zero
corresponds to an initial variance of one. Use ``build_params()`` to
convert the fitted values to variances.

.. code-block:: R

    result <- reml$optimize(y, X, torch$zeros(3L), verbose = 1L)
    print(py_to_r(reml$build_params()$numpy()))

Use ``blue()`` to estimate the fixed effects by generalised least squares.
The estimates follow the column order of ``X``.

.. code-block:: R

    print(py_to_r(reml$blue(y, X)$numpy()))

Use ``blup()`` to predict the random effects. The first 24 values are
the genotype effects. The next 18 are the effects of blocks within
replicates.

.. code-block:: R

    print(py_to_r(reml$blup(y, X)$numpy()))

To see just the genotype effects, use
:py:meth:`blup_per_term <torch_openreml.MixedModelREML.blup_per_term>`
with the name ``genotype``. The columns of ``Z_gen`` follow the factor
levels of ``data$gen``, so we can use those levels to label the predictions.

.. code-block:: R

    gen_blup <- reml$blup_per_term(y, X)[["genotype"]]
    print(setNames(py_to_r(gen_blup$numpy()), levels(data$gen)))

.. jupyter-execute::
    :hide-code:

    !Rscript source/r_user/code.R > source/r_user/output.txt 2>/dev/null

    !cat source/r_user/output.txt

