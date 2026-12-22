Formula interface
=================

Use ``lmer()`` to fit a linear mixed model from a formula and a pandas
DataFrame. Use ``LmerModel`` to inspect the design matrices or fit the
same formula to several datasets. See :ref:`vig_formula` for worked
examples.

.. autosummary::
   :toctree: ../generated

   torch_openreml.lmer
   torch_openreml.LmerModel
   torch_openreml.formula.FittedLmerModel
   torch_openreml.formula.LmerSummary
   torch_openreml.formula.parse_formula
   torch_openreml.formula.FormulaSpec
   torch_openreml.formula.ModelDesign
   torch_openreml.formula.DesignInfo
   torch_openreml.formula.RandomDesignInfo
