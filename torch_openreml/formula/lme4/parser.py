"""Parse lme4-style formulas without evaluating R or Python expressions.

:func:`~torch_openreml.formula.lme4.parse_formula` expands interactions, nested
groups and independent random terms before examining any data. The design
builder determines the number of coefficients from the observed levels.

The parsed data types live in :mod:`torch_openreml.formula.lme4.parser_types`.
"""

import re

from torch_openreml.formula.lme4.parser_types import Effects, FormulaSpec, RandomTerm


_TOKEN = re.compile(r"`[^`]+`|(?:[^\W\d]|\.[^\W\d])[\w.]*|\|\||[01~+*():/,=|\-]")


def _tokenize(formula):
    if not isinstance(formula, str):
        raise TypeError("formula must be a string")
    tokens = []
    pos = 0
    while pos < len(formula):
        if formula[pos].isspace():
            pos += 1
            continue
        match = _TOKEN.match(formula, pos)
        if not match:
            raise ValueError(f"Unsupported formula syntax near {formula[pos:]!r}")
        tokens.append(match.group())
        pos = match.end()
    return tokens


def _column_name(token):
    if token is None or token in ("0", "1") or token[0] in "~+*():/,=|-":
        raise ValueError(f"Expected a column name, got {token!r}")
    return token.strip("`")


def _add_unique_terms(terms, new):
    """Deduplicate interactions independent of variable order."""
    seen = {frozenset(t) for t in terms}
    for term in new:
        key = frozenset(term)
        if key not in seen:
            terms.append(term)
            seen.add(key)


class _Parser:
    """Parse sums, products and interactions in increasing order of precedence."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0
        self.intercept = True
        self.order = {}
        self.random = []

    @property
    def current_token(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume_token(self):
        token = self.current_token
        self.pos += 1
        return token

    def expect_token(self, token):
        if self.current_token != token:
            raise ValueError(f"Expected {token!r}, got {self.current_token!r}")
        self.consume_token()

    def parse_atom(self):
        if self.current_token == "(":
            self.consume_token()
            terms = self.parse_additive()
            self.expect_token(")")
            return terms
        name = _column_name(self.consume_token())
        self.order.setdefault(name, len(self.order))
        return [(name,)]

    def parse_product(self):
        left = self.parse_interaction()
        while self.current_token == "*":
            self.consume_token()
            right = self.parse_interaction()
            interactions = [tuple(dict.fromkeys(a + b)) for a in left for b in right]
            _add_unique_terms(left, right)
            _add_unique_terms(left, interactions)
        return left

    def parse_interaction(self):
        # R gives ':' higher precedence than '*'.
        left = self.parse_atom()
        while self.current_token == ":":
            self.consume_token()
            right = self.parse_atom()
            interactions = [tuple(dict.fromkeys(a + b)) for a in left for b in right]
            left = []
            _add_unique_terms(left, interactions)
        return left

    def parse_additive(self, allow_random=False):
        terms = []
        sign = self.consume_token() if self.current_token in ("+", "-") else "+"
        while True:
            if self.current_token in ("1", "0"):
                self.intercept = (self.consume_token() == "1") == (sign == "+")
            elif allow_random and self._starts_random_term():
                if sign == "-":
                    raise ValueError("Subtracting random terms is unsupported")
                self.parse_random_term()
            else:
                new = self.parse_product()
                if sign == "+":
                    _add_unique_terms(terms, new)
                else:
                    removed = {frozenset(t) for t in new}
                    terms = [t for t in terms if frozenset(t) not in removed]
            if self.current_token not in ("+", "-"):
                break
            sign = self.consume_token()
        return terms

    def _starts_random_term(self):
        if self.current_token in ("us", "diag", "cs", "ar1"):
            return self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1] == "("
        if self.current_token != "(":
            return False
        depth = 0
        for tok in self.tokens[self.pos :]:
            if tok == "(":
                depth += 1
            elif tok == ")":
                depth -= 1
                if not depth:
                    return False
            elif tok in ("|", "||") and depth == 1:
                return True
        return False

    def parse_effects(self, allow_random=False):
        terms = self.parse_additive(allow_random)
        ordered = tuple(tuple(sorted(t, key=self.order.get)) for t in sorted(terms, key=len))
        return Effects(self.intercept, ordered)

    @classmethod
    def _parse_effects_from_tokens(cls, tokens):
        parser = cls(tokens)
        effects = parser.parse_effects()
        parser.expect_token(None)
        return effects

    def parse_random_term(self):
        tag = None if self.current_token == "(" else self.consume_token()
        self.expect_token("(")
        start = self.pos
        while self.current_token not in ("|", "||"):
            if self.current_token is None:
                raise ValueError("Expected a random-effect bar")
            self.consume_token()
        effects = self._parse_effects_from_tokens(self.tokens[start : self.pos])
        split = self.consume_token() == "||"
        if tag and split:
            raise ValueError("Use a single bar inside a covariance tag")
        if not effects.intercept and not effects.terms:
            raise ValueError("A random term must have at least one coefficient")
        if split:
            blocks = [Effects(True, ())] if effects.intercept else []
            blocks.extend(Effects(False, (t,)) for t in effects.terms)
        else:
            blocks = [effects]

        # g/h/k expands to g, g:h, g:h:k. Use tuples to avoid label collisions.
        groups = []
        group = [_column_name(self.consume_token())]
        while self.current_token in (":", "/"):
            if self.consume_token() == "/":
                groups.append(tuple(group))
            group.append(_column_name(self.consume_token()))
        groups.append(tuple(group))
        hom = None
        if tag in ("diag", "cs", "ar1") and self.current_token == ",":
            self.consume_token()
            self.expect_token("hom")
            self.expect_token("=")
            value = self.consume_token()
            if value not in ("TRUE", "FALSE", "True", "False"):
                raise ValueError("hom must be TRUE or FALSE")
            hom = value.upper() == "TRUE"
        self.expect_token(")")
        self.random.extend(RandomTerm(b, g, split, tag, hom) for g in groups for b in blocks)


def parse_formula(formula, *, one_sided=False):
    """Expand a model formula into fixed and random terms without fitting a model.

    A model has the form ``y ~ fixed + (effects | group)``. Each design
    includes an intercept by default. Use ``0`` or ``- 1`` to remove it, ``+``
    and ``-`` to add and remove fixed terms, and parentheses for grouping.
    The interaction ``a:b`` binds more tightly than ``*``. The expression
    ``a*b`` expands to ``a + b + a:b``. Backticks quote column names.

    Main effects precede interactions, then interactions are ordered by
    the number of variables they contain. Terms of the same order retain
    their order after expansion. For example, ``a*b + x`` produces ``a``,
    ``b``, ``x`` and ``a:b``, in that order.

    Each random block is independent of the others. For nested groups,
    ``(1 | g/h)`` expands to ``(1 | g) + (1 | g:h)``. Double bars
    split the intercept and slope into separate blocks, so ``(x || g)``
    expands to ``(1 | g) + (0 + x | g)``. The design builder checks
    that slopes specified with ``||`` are numeric. Single-bar terms accept
    the covariance tags ``us``, ``diag``, ``cs`` and ``ar1``.

    Args:
        formula (str): Model formula, or a one-sided formula when
            ``one_sided=True``. Other calls, powers and the ``.`` shorthand
            are unsupported.
        one_sided (bool, optional): Defaults to ``False`` for a model
            formula with a response. Set to ``True`` to parse a prediction
            selection such as ``~0`` (fixed effects only) or ``~(1 | g)``
            (fixed effects plus the random intercept for ``g``).

    Returns:
        FormulaSpec: Expanded terms without any data-dependent encoding.

    Raises:
        TypeError: If the formula is not a string.
        ValueError: If the syntax is invalid or unsupported, the response
            is a fixed predictor, or the selection contains fixed terms.

    Example:

    .. jupyter-execute::

        from torch_openreml.formula.lme4 import parse_formula

        spec = parse_formula("y ~ a*b + (1 | g/h)")
        print(spec.fixed.terms)

    .. jupyter-execute::

        print([term.group for term in spec.random])

    .. jupyter-execute::

        print([term.label for term in parse_formula("y ~ x + (x || g)").random])
    """
    parser = _Parser(_tokenize(formula))
    response = None if one_sided else _column_name(parser.consume_token())
    parser.expect_token("~")
    fixed = parser.parse_effects(allow_random=True)
    if parser.current_token is not None:
        raise ValueError(f"Unexpected token {parser.current_token!r} in formula {formula!r}")
    if one_sided and (fixed.terms or (fixed.intercept and not parser.random)):
        raise ValueError("re_form must be '~0' or a one-sided random-effects formula")
    if response is not None and response in fixed.variables:
        raise ValueError("The response cannot be a fixed predictor")
    return FormulaSpec(formula, response, fixed, tuple(parser.random))
