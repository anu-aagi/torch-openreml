"""Data types for parsed formulas.

Classes:
    Effects:
        Intercept and ordered terms for one design.
    RandomTerm:
        Coefficients and grouping columns for one covariance block.
    FormulaSpec:
        Parsed model or one-sided prediction selection.
"""

from dataclasses import dataclass


Term = tuple[str, ...]


@dataclass(frozen=True)
class Effects:
    """Describe the terms of a fixed design or one random block.

    Attributes:
        intercept (bool): Whether the design includes a constant column.
        terms (tuple): Each main effect is a one-element tuple of names.
            Interactions contain several names, e.g. ``("a", "b")`` for
            ``a:b``. Lower-order terms precede higher-order terms.
    """

    intercept: bool
    terms: tuple[Term, ...]

    @property
    def variables(self):
        """tuple: Distinct column names in the order encountered in the terms."""
        return tuple(dict.fromkeys(name for term in self.terms for name in term))


@dataclass(frozen=True)
class RandomTerm:
    """Describe one independent random-effect block after expansion.

    Attributes:
        effects (Effects): Intercept and predictors to the left of the bar.
        group (tuple): Grouping column names. For ``(1 | site:block)``,
            ``group`` is ``("site", "block")``. Each distinct combination
            of site and block values identifies a group.
        split (bool): Whether the block came from ``||``. The design builder
            checks that any slopes in such a block are numeric.
    """

    effects: Effects
    group: Term
    split: bool = False
    covariance: str | None = None
    """Explicit covariance tag, or None for an ordinary bar term."""
    hom: bool | None = None
    """Optional common-variance override for diag, cs and ar1."""

    @property
    def homogeneous(self):
        return self.hom if self.hom is not None else self.covariance == "ar1"

    @property
    def label(self):
        """str: Expanded block with an explicit intercept flag and a single bar."""
        terms = ["1" if self.effects.intercept else "0"]
        terms.extend(":".join(t) for t in self.effects.terms)
        option = "" if self.hom is None else f", hom = {str(self.hom).upper()}"
        return f"{self.covariance or ''}({' + '.join(terms)} | {':'.join(self.group)}{option})"


@dataclass(frozen=True)
class FormulaSpec:
    """Store a parsed formula before learning any factor levels."""

    formula: str
    """Original model formula, including any shorthand.

    .. jupyter-execute::

        from torch_openreml.formula.lme4 import parse_formula

        spec = parse_formula("y ~ a*b + (1 | g/h)")
        spec.formula
    """

    response: str | None
    """Response column, or ``None`` for a one-sided prediction selection.

    .. jupyter-execute::

        spec.response
    """

    fixed: Effects
    """Intercept flag and fixed-effect terms.

    ``fixed.intercept`` indicates whether to include an intercept. Each entry
    in ``fixed.terms`` is a tuple of column names, e.g. ``("a", "b")`` for
    ``a:b``.

    .. jupyter-execute::

        spec.fixed
    """

    random: tuple[RandomTerm, ...]
    """Independent random blocks in expansion order.

    Each block has ``effects``, ``group`` and ``split`` attributes. A
    fixed-only model has an empty tuple.

    .. jupyter-execute::

        spec.random
    """
