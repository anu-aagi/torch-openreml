Example Datasets
================

The package includes three datasets for exploring different models.

* ``john_alpha`` records plot yields from an oat variety trial.
* ``fa_met`` contains a simulated multi-environment trial. The values
  used to simulate it are available in ``fa_met_params``.
* ``load_wheat_marker_100()`` loads marker scores for 100 wheat genotypes.

The library ignores pandas row indexes. Use ordinary columns such as
``plot`` or ``genotype`` to identify observations or match records across tables.

torch_openreml.example_data.john_alpha
--------------------------------------

.. py:data:: torch_openreml.example_data.john_alpha

Alpha lattice design of spring oats (re-exported from R ``agridat``).

This dataset is a Python re-export of ``john.alpha`` from the R package
``agridat``. It contains field trial data from a resolvable alpha lattice
design conducted at Craibstone near Aberdeen.

Each row represents one plot. Each of the 24 oat varieties occurs
once in each of three replicates. Each replicate contains six blocks
of four plots.

**Shape:** 72 rows × 7 columns

Example
~~~~~~~

.. jupyter-execute::

    from torch_openreml.example_data import john_alpha
    print(john_alpha)

Columns
~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 15 10 50

   * - Column
     - Type
     - Description
   * - ``plot``
     - int
     - Plot number.
   * - ``rep``
     - int
     - Replicate identifier (1–3).
   * - ``block``
     - int
     - Incomplete block within replicate.
   * - ``gen``
     - str
     - Genotype / variety identifier.
   * - ``yield``
     - float
     - Dry matter yield (tonnes/ha).
   * - ``row``
     - int
     - Field row coordinate (note: layout is linear, not grid-based).
   * - ``col``
     - int
     - Field column coordinate.

Design
~~~~~~

Each replicate includes every variety, but each block contains only
four varieties. The block labels repeat across replicates, so use both
``rep`` and ``block`` to identify a block.

.. note::

    The tabular layout in John & Williams (1995, p. 146) does not represent
    the physical field layout (plots were arranged in a single line).

Source
~~~~~~

Re-exported from R package ``agridat`` (``john.alpha`` dataset).

References
~~~~~~~~~~

J. A. John & E. R. Williams (1995). Cyclic and computer generated designs. Chapman and Hall, London. Page 146.

torch_openreml.example_data.fa_met
----------------------------------

.. py:data:: torch_openreml.example_data.fa_met

Simulated multi-environment trial with a factor-analytic genotype-by-environment
covariance.

Each row records the yield of one genotype in one environment for one
replicate. There are 100 genotypes, six environments and two replicates
per combination, giving 1,200 observations.

The simulation uses two latent factors to describe how a genotype's
performance varies across environments. The covariance is
:math:`\boldsymbol{\Sigma} = \boldsymbol{\Lambda}\boldsymbol{\Lambda}^\top + \boldsymbol{\Psi}`
and the residual variance is 0.3. See
:py:data:`~torch_openreml.example_data.fa_met_params` for the values
used in the simulation.

Genotype labels (``001`` to ``100``) and environment labels (``01`` to
``06``) include leading zeros. This keeps the labels in numerical order
when :class:`~torch_openreml.covariance.DummyMatrix` sorts them as strings.

**Shape:** 1200 rows × 5 columns

Example
~~~~~~~

.. jupyter-execute::

    from torch_openreml.example_data import fa_met

    fa_met.head()

Columns
~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 15 10 50

   * - Column
     - Type
     - Description
   * - ``genotype``
     - str
     - Genotype identifier (``001``–``100``).
   * - ``environment``
     - str
     - Environment identifier (``01``–``06``).
   * - ``rep``
     - int
     - Replicate within a genotype-by-environment cell (1 or 2).
   * - ``yield``
     - float
     - Observed yield.
   * - ``genetic``
     - float
     - Latent genotype-by-environment effect. Constant within a cell and
       repeated on both of its rows.

Simulation
~~~~~~~~~~

The six environment means are :math:`(5.0, 5.2, 4.8, 5.1, 5.3, 4.9)`.
A lower-triangular :math:`6 \times 2` matrix gives the factor loadings.
Each environment also has its own variance, called its uniqueness.
See :ref:`vig_factor_analysis` to compare the estimates with the values
used to simulate the trial.

Source
~~~~~~

Simulated for the documentation; no external data are used.

torch_openreml.example_data.fa_met_params
-----------------------------------------

.. py:data:: torch_openreml.example_data.fa_met_params

Generating values of the :py:data:`~torch_openreml.example_data.fa_met` trial,
read from ``fa_met_params.json``.

Use this dictionary to check how closely a fitted model recovers
the environment means, factor loadings, uniquenesses and covariance
used to simulate the trial.

**Type:** ``dict`` with four keys

.. list-table::
   :header-rows: 1
   :widths: 15 10 55

   * - Key
     - Type
     - Description
   * - ``means``
     - list[float]
     - Six environment means.
   * - ``loadings``
     - list[list[float]]
     - :math:`6 \times 2` lower-triangular factor-loading matrix.
   * - ``uniqueness``
     - list[float]
     - Six environment uniquenesses :math:`\psi_j`.
   * - ``sigma2``
     - float
     - Residual variance :math:`\sigma^2`.

Example
~~~~~~~

.. jupyter-execute::

    from torch_openreml.example_data import fa_met_params

    fa_met_params

Source
~~~~~~

Simulated for the documentation; no external data are used.

torch_openreml.example_data.load_wheat_marker_100
-------------------------------------------------

.. py:function:: torch_openreml.example_data.load_wheat_marker_100()

Load the raw marker matrix of 100 wheat genotypes.

Each row represents one wheat genotype. The first column gives the
genotype ID and the remaining columns give the marker scores. The
original scores are 1 for AA, 0 for AB and −1 for BB. The source data
also include continuous values imputed for missing calls, so the
matrix has no missing entries. The loader preserves the original
scores without centring, scaling or recoding them.

**Shape:** 100 rows × 17,115 columns (``genotype`` plus 17,114 markers)

Example
~~~~~~~

.. jupyter-execute::

    from torch_openreml.example_data import load_wheat_marker_100

    markers = load_wheat_marker_100()
    markers.shape

Columns
~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 15 10 50

   * - Column
     - Type
     - Description
   * - ``genotype``
     - str
     - Genotype identifier.
   * - marker columns
     - int or float
     - Raw allele scores in :math:`[-1, 1]`. Integer columns are the original
       calls; float columns contain imputed values.

Use in a model
~~~~~~~~~~~~~~

The matrix is the input to the genomic relationship kernels in
:ref:`vig_kernel_linear_quadratic`: convert the scores to dosages with
:math:`\boldsymbol{D} = \boldsymbol{M} + 1`, centre them, and form the VanRaden
linear kernel :math:`\boldsymbol{K}_1 = \boldsymbol{Z}\boldsymbol{Z}^\top / d`
and the quadratic kernel :math:`\boldsymbol{K}_2 = \boldsymbol{K}_1 \odot
\boldsymbol{K}_1`.

Source and licence
~~~~~~~~~~~~~~~~~~

Derived from Taylor, Fruzangohar, and Walter, *Roseworthy 2014 Field trial
phenotype data and matching 17K+ genotype data*, Adelaide University,
https://doi.org/10.25909/23949333.v1. The source is licensed under the Creative
Commons Attribution 4.0 International licence (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/.

This modified subset is redistributed under CC BY 4.0; the original authors do
not endorse this derived work. Modifications: the first 100 genotype rows were
retained; genotype identifiers were joined from the matching phenotype file;
raw allele scores and imputed values are unchanged; marker names are unchanged.
No phenotype, BLUP or deregressed-BLUP columns are included.
