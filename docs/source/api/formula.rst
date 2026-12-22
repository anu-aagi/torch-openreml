Formula interfaces
==================

lme4-style formulas
-------------------

Use ``lmer()`` to fit a linear mixed model from a formula and a pandas
DataFrame. Use ``LmerModel`` to inspect the design matrices or fit the
same formula to several datasets. See :ref:`vig_formula` for worked
examples.

.. autosummary::
   :toctree: ../generated

   torch_openreml.lmer
   torch_openreml.LmerModel
   torch_openreml.formula.lme4.FittedLmerModel
   torch_openreml.formula.lme4.LmerSummary
   torch_openreml.formula.lme4.parse_formula
   torch_openreml.formula.lme4.FormulaSpec
   torch_openreml.formula.lme4.ModelDesign
   torch_openreml.formula.lme4.DesignInfo
   torch_openreml.formula.lme4.RandomDesignInfo
