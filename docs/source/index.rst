.. _home:

.. raw:: html

   <div style="display:flex; align-items:center; gap:16px; margin-top: 20px;">
     <svg width="120" height="139" viewBox="0 0 120 139">
       <defs>
         <clipPath id="hex-clip">
           <polygon points="60,4 116,34 116,104 60,134 4,104 4,34"/>
         </clipPath>
       </defs>
       <polygon
         points="60,4 116,34 116,104 60,134 4,104 4,34"
         fill="white"
         stroke="black"
         stroke-width="3"
       />
       <image
         href="_static/hex-icon-cut.png"
         x="15" y="20"
         width="90" height="90"
         clip-path="url(#hex-clip)"
       />
       <polygon
         points="60,4 116,34 116,104 60,134 4,104 4,34"
         fill="none"
         stroke="black"
         stroke-width="3"
       />
     </svg>
     <div style="display:flex; flex-direction:column; gap:4px;">
       <h1 style="margin:0; padding:0;">torch-openreml</h1>
       <p style="margin:0; padding:0;">A PyTorch-based library for AI-REML estimation of linear mixed models.</p>
     </div>
   </div>

.. raw:: html

   <p>
     <img src="https://img.shields.io/badge/version-1.1.1-blue" alt="Version 1.1.1">
     <a href="https://pypi.org/project/torch-openreml/">
       <img src="https://img.shields.io/pypi/v/torch-openreml" alt="PyPI version">
     </a>
     <img src="https://img.shields.io/badge/license-GPLv3-blue" alt="GPL-3.0 License">
     <a href="https://www.python.org/">
       <img src="https://img.shields.io/badge/python-%3E%3D3.10-blue" alt="Python >=3.10">
     </a>
     <a href="https://pytorch.org/">
       <img src="https://img.shields.io/badge/pytorch-%3E%3D2.0-orange" alt="PyTorch">
     </a>
   </p>

.. container:: project-meta

   **Author & Maintainer:** Weihao (Patrick) Li (patrick.li@anu.edu.au)


Overview
--------

**torch-openreml** fits linear mixed-effects models using the Average Information REML
(AI-REML) algorithm on a PyTorch backend. It supports flexible specification of covariance
structures through a modular system of matrices and operators, along with automatic or manual
gradients and optional parameter transformations for constrained estimation.

Choose how to describe your model based on the data you have.

* **Start with a formula (under active development).** Use the :ref:`formula interface <vig_formula>`
  to specify the response, fixed effects, and random effects. The interface
  currently supports only lme4-style formula syntax. For example,
  ``yield ~ rep + (1 | gen)`` specifies a fixed effect for replicate and a
  random intercept for genotype.
* **Start with matrices.** Use :class:`~torch_openreml.MixedModelREML` to
  supply your own design matrices and specify how the random effects and
  residuals vary. The example below uses this approach.

Features
--------

- **Torch-based backend**:

Built on PyTorch, supporting execution on CPU, GPU, and other available accelerators.

- **AI-REML estimation engine**

Variance component estimation using average information restricted maximum likelihood (AI-REML), with a Newton-type scoring method, Armijo backtracking, and a gradient fallback.

- **Extensible covariance structure**

Composable covariance structures and operators from built-in and user-defined components.

- **Hybrid differentiation support**

Support automatic differentiation and manually specified gradients.

- **Composable parameter transformations**
Configurable, chainable transformation pipelines for flexible parameterization.

Installation
------------

.. code-block:: bash

   pip install torch-openreml

The package requires Python 3.10 or later and depends on ``torch``,
``pandas`` and ``tqdm``.

Getting Started
---------------

Dataset
~~~~~~~

How much does oat yield vary between genotypes after accounting for
differences between replicates and blocks? We'll use the
:doc:`john_alpha field trial <api/example_data>` to answer this question.
The trial took place at Craibstone near Aberdeen and used a resolvable
alpha lattice design.

Each of the 72 rows represents one plot. The trial has 24 genotypes,
each grown once in each of three replicates. Each replicate contains
six blocks of four plots. We use four of the seven columns.

* ``yield`` is the dry matter yield of the plot.
* ``rep`` identifies the replicate.
* ``block`` identifies the block within that replicate.
* ``gen`` identifies the genotype grown on the plot.


.. jupyter-execute::
    :hide-code:

    import torch_openreml
    print(torch_openreml.example_data.john_alpha)

Specify the model
~~~~~~~~~~~~~~~~~

We fit a common intercept and a fixed effect for replicate. Each
genotype has its own random intercept, as does each block within a
replicate. For example, block B1 in replicate R1 and block B1 in
replicate R2 are different groups.

In formula notation, the model is ``yield ~ rep + (1 | gen) + (1 | rep:block)``.
In matrix notation, the yield vector is

.. math::

    \mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \mathbf{Z}(\boldsymbol{\theta})\mathbf{b} + \boldsymbol{\varepsilon}

The fixed effects describe differences between replicates. The random
effects account for variation between genotypes and between blocks.
Together with the residuals, they give the marginal covariance

.. math::

    \mathrm{Var}(\mathbf{y}) = \mathbf{V}(\boldsymbol{\theta}) = \mathbf{Z}(\boldsymbol{\theta})\mathbf{G}(\boldsymbol{\theta})\mathbf{Z}(\boldsymbol{\theta})^\top + \mathbf{R}(\boldsymbol{\theta})

We assume the random effects and residuals are independent and normally
distributed with mean zero.

.. math::

    \mathbf{b} \sim \mathcal{N}(\mathbf{0}, \mathbf{G}(\boldsymbol{\theta})), \quad
    \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}(\boldsymbol{\theta}))

In this example the group labels determine the design matrix
:math:`\mathbf{Z}`. In other models, a :py:class:`Matrix <torch_openreml.covariance.Matrix>`
can have free parameters of its own. The optimiser estimates these
parameters along with the covariance parameters in :math:`\boldsymbol{\theta}`.

The two random effects are independent, so their contributions to
the covariance of yield add together.

.. math::

    \mathbf{Z}\mathbf{G}\mathbf{Z}^\top =
    \mathbf{Z}_{gen}\mathbf{G}_{gen}\mathbf{Z}_{gen}^\top +
    \mathbf{Z}_{rep:block}
    \left(\mathbf{G}_{rep} \otimes \mathbf{G}_{block}\right)
    \mathbf{Z}_{rep:block}^\top

We set :math:`\mathbf{G}_{rep} = \mathbf{I}` so that
:math:`\mathbf{G}_{block}` alone determines the variance of the block
effects. Estimating a scale for both matrices would leave the two
scales indistinguishable in their Kronecker product.

Import modules
~~~~~~~~~~~~~~

The example uses the trial data, PyTorch and a few matrix classes from
``torch_openreml.covariance``.

.. jupyter-execute::

    import torch
    import pandas as pd
    from torch_openreml import MixedModelREML
    from torch_openreml.covariance import DummyMatrix, IdentityMatrix, ScalarMatrix, KroneckerProduct, Augment
    from torch_openreml.example_data import john_alpha

Build the design and covariance matrices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each entry of :math:`\mathbf{y}` is the yield of one plot. The corresponding
row of :math:`\mathbf{X}` describes its replicate. The first column of
:math:`\mathbf{X}` contains ones for the intercept.
:py:class:`DummyMatrix <torch_openreml.covariance.DummyMatrix>` creates
one indicator column per replicate from a pandas Series or list of labels.
With ``drop_first=True``, R1 becomes the reference replicate. The two
remaining columns identify plots in R2 and R3.

For the random effects, the same labels serve two purposes.
``DummyMatrix(gen)`` has 72 rows, one per plot, and 24 columns, one per
genotype. :py:class:`ScalarMatrix <torch_openreml.covariance.ScalarMatrix>`
counts the distinct genotypes, so ``ScalarMatrix(gen)`` builds a
:math:`24 \times 24` covariance matrix with one shared variance.
Both ``ScalarMatrix`` and :py:class:`IdentityMatrix <torch_openreml.covariance.IdentityMatrix>`
also accept an integer size.

Each random term is a ``(design, covariance)`` pair. We name the first
pair ``genotype`` and the second ``replicate_block``. The second design
has one column for each of the 18 replicate and block combinations.
:py:class:`KroneckerProduct <torch_openreml.covariance.KroneckerProduct>`
repeats the same block covariance across the three replicates.

:py:class:`MixedModelREML <torch_openreml.MixedModelREML>` joins the
designs side by side and places the two covariance matrices along the
diagonal of :math:`\mathbf{G}`. Adding the residual covariance
:math:`\mathbf{R}` gives

.. math::

    \mathbf{V} = \mathbf{Z}\mathbf{G}\mathbf{Z}^\top + \mathbf{R},
    \qquad
    \mathbf{Z} =
    \begin{bmatrix}
    \mathbf{Z}_{gen} & \mathbf{Z}_{rep:block}
    \end{bmatrix},
    \qquad
    \mathbf{G} =
    \begin{bmatrix}
    \mathbf{G}_{gen} & \mathbf{0} \\
    \mathbf{0} & \mathbf{G}_{rep} \otimes \mathbf{G}_{block}
    \end{bmatrix}

with :math:`\mathbf{G}_{rep} = \mathbf{I}`,
:math:`\mathbf{G}_{gen} = \sigma^2_{gen}\mathbf{I}`,
:math:`\mathbf{G}_{block} = \sigma^2_{block}\mathbf{I}`,
and :math:`\mathbf{R} = \sigma^2_{\varepsilon}\mathbf{I}`.

The optimiser estimates three log standard deviations, one each for
genotypes, blocks within replicates and residuals.

.. math::

    \boldsymbol{\theta} =
    \begin{bmatrix}
    \log(\sigma_{gen}) \\
    \log(\sigma_{block}) \\
    \log(\sigma_{\varepsilon})
    \end{bmatrix}

For each value :math:`\theta`, the model uses :math:`e^{2\theta}` as the
variance. This keeps the variance positive throughout the fit.

.. jupyter-execute::

    rep = john_alpha["rep"]
    block = john_alpha["block"]
    gen = john_alpha["gen"]
    n = len(john_alpha)

    y = torch.tensor(john_alpha["yield"].values)
    X = Augment(torch.ones(n, 1), DummyMatrix(rep, drop_first=True))()

Fit the model
~~~~~~~~~~~~~

Pass the two named pairs to :py:class:`MixedModelREML <torch_openreml.MixedModelREML>`.
Use ``R=ScalarMatrix(n)`` for independent residuals with a common variance
across all 72 plots.

.. jupyter-execute::

    reml = MixedModelREML(
        genotype = (DummyMatrix(gen), ScalarMatrix(gen)),
        replicate_block = (DummyMatrix(rep, block), KroneckerProduct(
            G_rep = IdentityMatrix(rep),
            G_block = ScalarMatrix(block),
        )),
        R = ScalarMatrix(n)
    )

Print the model to see how the terms combine to form the marginal covariance.

.. jupyter-execute::

    print(reml)

Call :py:meth:`optimize <torch_openreml.MixedModelREML.optimize>` with
the yield vector and the fixed-effect design. Starting all three log
standard deviations at zero gives each variance an initial value of one.
Set ``verbose=1`` to print the progress of each iteration.

The returned names and estimates follow the order in
:py:attr:`free_param_names <torch_openreml.covariance.Matrix.free_param_names>`.
Use :py:meth:`build_params <torch_openreml.MixedModelREML.build_params>` to
convert the estimates to variances. The model stores ``y`` and ``X``, so
you can reuse the fit for the calculations below.

.. jupyter-execute::

    free_param_names, free_params = reml.optimize(y, X, torch.zeros(3), verbose=1)
    print(free_param_names)
    print(free_params)
    print(reml.build_params(free_params))

Estimate the fixed effects (BLUE)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Given the fitted covariance, generalised least squares gives the best
linear unbiased estimates (BLUEs) of the fixed effects.

.. math::

    \hat{\boldsymbol{\beta}} = \left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right)^{-1} \mathbf{X}^\top \mathbf{V}^{-1} \mathbf{y}

Call :py:meth:`blue <torch_openreml.MixedModelREML.blue>` to get three
estimates in the same order as the columns of ``X``. The first is the
estimated mean yield for R1. The next two are the differences in mean
yield between R2 and R1, and between R3 and R1.

.. jupyter-execute::

    beta_hat = reml.blue()
    print(beta_hat)

Predict the random effects (BLUP)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To predict the random effects, first subtract the fitted replicate
means from the observed yields. The resulting marginal residuals
:math:`\hat{\mathbf{e}}` enter the best linear unbiased predictor (BLUP).

.. math::

    \hat{\mathbf{b}} = \mathbf{G}\mathbf{Z}^\top\mathbf{V}^{-1}\hat{\mathbf{e}},
    \qquad
    \hat{\mathbf{e}} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}

:py:meth:`blup <torch_openreml.MixedModelREML.blup>` returns one vector.
The first 24 entries are the predicted genotype effects. The next 18
are the predicted effects of blocks within replicates.

.. jupyter-execute::

    b_hat = reml.blup()
    b_hat

Use :py:meth:`blup_per_term <torch_openreml.MixedModelREML.blup_per_term>`
to retrieve predictions by the names you supplied when building the
model. A positive genotype effect means that the genotype's predicted
yield is above the fitted mean for the same replicate and block.

.. jupyter-execute::

    gen_blup = reml.blup_per_term()
    print(gen_blup["genotype"])

Documentation
-------------

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Section
     - Description

   * - :ref:`vig`
     - Worked examples, from random intercepts to custom covariance models.

   * - :ref:`tech`
     - Model formulation, REML and ML theory, score and AI matrix derivations.

   * - :ref:`api`
     - Full documentation for the REML estimators, covariance matrices, operators, transforms, and utilities.

Citing
------

.. code-block:: bibtex

   @software{torch_openreml,
     author = {Weihao Li},
     title  = {torch-openreml},
     year   = {2026},
     url    = {https://github.com/anu-aagi/torch-openreml/}
   }

----

.. toctree::
   :hidden:

   vig
   r_user
   tech
   api
   change_log
