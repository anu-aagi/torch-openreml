"""Build design matrices from a formula and a pandas DataFrame.

The formula selects columns by name. If a row has a missing value in
any model variable, the builder omits it from the response and every
design matrix. The remaining rows keep their original order. The pandas
index is ignored. Prediction reuses the encodings learned from these rows.

Classes:
    DesignInfo:
        Treatment contrasts, interactions and coefficient names.
    RandomDesignInfo:
        Grouping columns and coefficient order for one random block.
    ModelDesign:
        Inputs to :class:`~torch_openreml.MixedModelREML`.
"""

from dataclasses import dataclass, replace
import warnings

import pandas as pd
import torch

from torch_openreml.covariance import (
    AR1Matrix, CompoundSymmetricMatrix, CovariancePropagation, DiagonalMatrix,
    EquicorrelationMatrix, Gram, IdentityMatrix, KroneckerProduct, LowerTriangularMatrix, ScalarMatrix,
)
from torch_openreml.covariance.transform import TransformExp
from torch_openreml.formula.lme4.parser_types import Effects, FormulaSpec, RandomTerm


def check_data(data, columns):
    """Validate the columns required by a formula or prediction.

    Args:
        data (pandas.DataFrame): One row per observation, with unique
            column names. The pandas index is ignored.
        columns (iterable): Names that must appear in ``data``. Extra
            columns are allowed.

    Raises:
        TypeError: If ``data`` is not a pandas DataFrame.
        ValueError: If the frame has no rows, duplicate column names or
            missing required columns.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    names = list(data)
    if len(set(names)) != len(names):
        raise ValueError("data must have unique column names")
    if not len(data):
        raise ValueError("data has no observations")
    missing = set(columns).difference(names)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def _is_numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) and not pd.api.types.is_complex_dtype(series)


def _numeric_values(series, dtype, device):
    if not _is_numeric(series):
        raise TypeError(f"Expected a numeric column for {series.name!r}")
    values = torch.tensor(series.array.to_numpy(dtype=float), dtype=dtype, device=device)
    if not torch.isfinite(values).all():
        raise ValueError(f"Non-finite values in {series.name!r}")
    return values


def _group_levels(data, group):
    """Return one row per observed group, sorted by the grouping columns' category codes."""
    columns = {name: data[name].array for name in group}
    codes = [pd.Categorical(col).codes for col in columns.values()]
    # Any representative row of a combination supplies the same group values.
    positions = {key: i for i, key in enumerate(zip(*codes))}
    rows = [positions[key] for key in sorted(positions)]
    return pd.DataFrame({name: col.take(rows) for name, col in columns.items()})


@dataclass(frozen=True)
class DesignInfo:
    """Record how predictors become columns of a design matrix.

    A numeric predictor contributes its observed values. A categorical
    predictor contributes columns of zeros and ones. For example, in
    ``y ~ soil`` with reference level ``"clay"`` and one other level,
    ``"sand"``, the design has an intercept column and a column that
    equals one for sand and zero for clay.

    Strings, booleans and unordered pandas categoricals are treated as
    factors. For a main effect with an intercept, the reference is the
    first category in the factor's level order that occurs in the data
    used for fitting. If the levels are ``["A", "B", "C"]`` and only C
    and B occur, the reference is B even if the first row contains C.

    Without an intercept the first factor uses all its indicators.
    Interaction columns multiply the corresponding values or indicators.

    """

    effects: Effects
    """Parsed intercept flag and terms.

    .. jupyter-execute::

        from torch_openreml import LmerModel
        from torch_openreml.example_data import john_alpha

        design = LmerModel("yield ~ rep + (1 | gen)").build(john_alpha)
        info = design.fixed_info
        info.effects
    """

    levels: dict
    """Predictor names mapped to the category sequences used for fitting.

    Unused categories are excluded.

    .. jupyter-execute::

        info.levels
    """

    column_names: tuple[str, ...]
    """Coefficient names in the same order as the columns of the design matrix.

    .. jupyter-execute::

        info.column_names
    """

    term_slices: dict[str, slice]
    """Each formula term maps to a slice of ``column_names``.

    The slice is empty if rank reduction removed every coefficient for the
    term.

    .. jupyter-execute::

        info.term_slices
    """

    # Each column is a product of (variable, optional indicator level) pairs.
    columns: tuple
    """One tuple of ``(variable, level)`` pairs per design column.

    Multiply the indicated values to form the column. A level of ``None``
    uses the numeric value directly. An empty tuple represents the intercept.

    .. jupyter-execute::

        info.columns
    """

    dropped_columns: tuple[str, ...] = ()
    """Names removed during fixed-effect rank reduction.

    Initially empty.

    .. jupyter-execute::

        info.dropped_columns
    """

    @classmethod
    def learn(cls, effects, data):
        """Learn coefficient names and factor contrasts from complete rows.

        Args:
            effects (Effects): Use ``spec.fixed`` for fixed effects or
                ``term.effects`` for a term in ``spec.random``, where
                ``spec`` comes from :func:`~torch_openreml.formula.lme4.parse_formula`.
            data (pandas.DataFrame): Complete training rows containing the
                columns named in ``effects.variables``. The index is ignored.
                To choose a reference level, set ``categories`` on a pandas
                categorical and leave ``ordered=False``.

        Returns:
            DesignInfo: Encoding to reuse with :meth:`transform`.

        Raises:
            ValueError: If a factor is ordered, has fewer than two observed
                levels, or produces ambiguous coefficient names.
        """
        levels = {}
        for name in effects.variables:
            s = data[name]
            if not _is_numeric(s):
                categories = pd.Categorical(s.array)
                if categories.ordered:
                    raise ValueError(f"Ordered contrasts are unsupported for {name!r}")
                observed = tuple(categories.unique().sort_values())
                if len(observed) < 2:
                    raise ValueError(f"Factor {name!r} needs at least two observed levels")
                levels[name] = observed

        columns, names, slices = [], [], {}
        if effects.intercept:
            columns.append(())
            names.append("(Intercept)")
            slices["(Intercept)"] = slice(0, 1)

        # R uses contrasts when a lower-order term supplies the baseline.
        # Without an intercept the first factor uses all of its indicators.
        prior = []
        needs_baseline = not effects.intercept
        for term in effects.terms:
            start = len(columns)
            products = [()]
            for name in term:
                choices = [None]
                if name in levels:
                    others = set(term) - {name}
                    contrasts = not others or any(others <= t for t in prior)
                    choices = levels[name][int(contrasts and not needs_baseline) :]
                    needs_baseline = False
                products = [p + ((name, level),) for level in choices for p in products]
            for product in products:
                columns.append(product)
                names.append(":".join(n if v is None else f"{n}{v}" for n, v in product))
            slices[":".join(term)] = slice(start, len(columns))
            prior.append(set(term))
        if len(set(names)) != len(names):
            raise ValueError("Ambiguous coefficient names. Rename the variables or levels.")
        return cls(effects, levels, tuple(names), slices, tuple(columns))

    def reduce_to_full_rank(self, x, *, rank_deficient="drop"):
        """Check whether any fixed-effect columns are redundant.

        For example, if two predictors have identical values, the model
        cannot estimate their effects separately. By default, the method
        keeps the first column and drops the duplicate with a warning.
        Use ``rank_deficient="error"`` to report the redundant column and
        raise an error instead.

        Rank is evaluated on the CPU using the design dtype and the default
        tolerance of ``torch.linalg.matrix_rank``. To identify redundant
        columns, the method scans the design matrix from left to right.
        It keeps a column if it increases the rank of the columns kept so
        far. The intercept comes first, followed by main effects and then
        interactions. Rearranging the input DataFrame columns has no effect.

        Args:
            x (torch.Tensor): Fixed design of shape ``(n, p)`` in the order
                of ``column_names``.
            rank_deficient (str, optional): ``"drop"`` (default) drops
                dependent columns and issues a warning. ``"error"`` reports
                dependent columns and stops.

        Returns:
            tuple: Updated ``(info, x)`` with a slice for every original term
            and a design of shape ``(n, rank)``.

        Raises:
            ValueError: If the policy is invalid or the design is rank
                deficient with ``rank_deficient="error"``.

        Warns:
            RuntimeWarning: If dependent columns are removed. Their names
                appear in ``info.dropped_columns``.
        """
        if rank_deficient not in ("error", "drop"):
            raise ValueError("rank_deficient must be 'error' or 'drop'")
        if not x.shape[1]:
            return self, x
        matrix = x.cpu()
        rank = torch.linalg.matrix_rank(matrix).item()
        if rank == x.shape[1]:
            return self, x
        keep, dropped = [], []
        slices = {}
        for term, span in self.term_slices.items():
            start = len(keep)
            for j in range(span.start, span.stop):
                if torch.linalg.matrix_rank(matrix[:, keep + [j]]) > len(keep):
                    keep.append(j)
                else:
                    dropped.append(self.column_names[j])
            slices[term] = slice(start, len(keep))
        message = f"Rank-deficient fixed design (rank={rank}, columns={x.shape[1]})."
        if rank_deficient == "error":
            raise ValueError(f"{message} Redundant columns in design order: {dropped}. Revise the formula or set rank_deficient='drop' to drop these columns.")
        warnings.warn(f"{message} Dropping columns {dropped}", RuntimeWarning, stacklevel=3)
        info = replace(self,
                       column_names=tuple(self.column_names[j] for j in keep),
                       columns=tuple(self.columns[j] for j in keep),
                       term_slices=slices,
                       dropped_columns=tuple(dropped))
        return info, x[:, keep]

    def transform(self, data, *, dtype, device, index=None):
        """Build a design matrix using the factor levels and contrasts learned at fitting.

        Each row represents one observation and each column corresponds
        to a coefficient. The rows follow the order of ``data``, including
        repeated observations. Changing the category order in ``data``
        leaves the reference level and the design columns unchanged.

        Args:
            data (pandas.DataFrame): Include the predictors used by the
                selected coefficients. Columns are selected by name and
                may appear in any order. The pandas index is ignored.
            dtype (torch.dtype): Floating-point dtype of the result.
            device (str or torch.device): Device for the result.
            index (sequence of int, optional): Positions in ``column_names``
                starting at zero. For example, ``[2, 0]`` returns the third
                design column followed by the first. Defaults to all columns.

        Returns:
            torch.Tensor: Matrix of shape ``(n, k)`` for ``n`` input rows
            and ``k`` selected coefficients.

        Raises:
            TypeError: If the frame or a numeric predictor has the wrong type.
            ValueError: If required columns or values are missing, a numeric
                value is non-finite or a predictor has an unseen level.
        """
        columns = self.columns if index is None else [self.columns[i] for i in index]
        variables = {name for column in columns for name, _ in column}
        check_data(data, variables)
        values = {}
        for name in variables:
            s = data[name]
            if s.array.isna().any():
                raise ValueError(f"Missing values in predictor {name!r}")
            if name in self.levels:
                # Check observed values only, regardless of unused or reordered categories.
                unknown_values = s.array[~s.array.isin(self.levels[name])]
                if len(unknown_values):
                    unknown = unknown_values[0]
                    raise ValueError(f"New level {unknown!r} in predictor {name!r}")
                values[name] = s.array.to_numpy()
            else:
                values[name] = _numeric_values(s, dtype, device)
        result = torch.ones(len(data), len(columns), device=device, dtype=dtype)
        for j, column in enumerate(columns):
            for name, level in column:
                if level is None:
                    result[:, j] *= values[name]
                else:
                    indicator = values[name] == level
                    result[:, j] *= torch.tensor(indicator, device=device)
        return result


@dataclass(frozen=True)
class RandomDesignInfo:
    """Record which group and coefficient each random-effect column represents.

    For example, suppose ``(1 + x | site)`` has two sites, A and B.
    The first two columns represent the intercepts for A and B. The
    next two represent the slopes for A and B, in that order.
    Each coefficient uses the group order in ``group_levels``.

    """

    term_id: str
    """Block key such as ``"re_0"`` in ``Z_terms`` and ``G_terms``.

    Several blocks may share one grouping factor.

    .. jupyter-execute::

        from torch_openreml import LmerModel
        from torch_openreml.example_data import john_alpha

        design = LmerModel("yield ~ rep + (1 | gen) + (1 | rep:block)").build(john_alpha)
        info = design.random_info[0]
        info.term_id
    """

    term: RandomTerm
    """Parsed coefficients and grouping columns.

    .. jupyter-execute::

        info.term
    """

    coefficients: DesignInfo
    """Encoding of the predictors to the left of the bar, including any
    random intercept.

    .. jupyter-execute::

        info.coefficients
    """

    group_levels: pd.DataFrame
    """One row per observed group combination in factor order.

    Identifiers occupy separate columns. The pandas index is ignored.

    .. jupyter-execute::

        info.group_levels
    """

    @property
    def group(self):
        """str: Grouping column names joined by ``:``, e.g. ``"rep:block"``."""
        return ":".join(self.term.group)

    def group_index(self, data, allow_new_levels=False):
        """Find the group that each observation belongs to.

        For example, if ``group_levels`` lists sites A and B in that order,
        observations from sites B, A and B get indices ``[1, 0, 1]``.
        For a group such as ``rep:block``, both the replicate and block
        must match.

        Args:
            data (pandas.DataFrame): One row per observation, with a column
                for each grouping variable. The pandas index is ignored.
            allow_new_levels (bool, optional): Encode unseen combinations
                as ``-1`` when ``True``. Defaults to ``False``.

        Returns:
            list of int: One index per input row, in the order supplied.
            Each index is the zero-based position of the matching group in
            ``group_levels``, or ``-1`` for an allowed new group.

        Raises:
            TypeError: If ``data`` is not a pandas DataFrame.
            ValueError: If required columns are missing or a combination
                is unseen and ``allow_new_levels=False``.
        """
        check_data(data, self.term.group)
        group = self.term.group
        training = zip(*(self.group_levels[name].array for name in group))
        lookup = {key: i for i, key in enumerate(training)}
        indices = []
        for key in zip(*(data[name].array for name in group)):
            code = lookup.get(key, -1)
            if code < 0 and not allow_new_levels:
                label = key[0] if len(key) == 1 else key
                raise ValueError(f"New level {label!r} in grouping factor {self.group!r}")
            indices.append(code)
        return indices


def _term_covariance(term, p, m):
    """Build Sigma kron I_m in coefficient-major design order."""
    tag = term.covariance
    if p == 1:
        if tag in ("cs", "ar1"):
            raise ValueError(f"{tag} requires at least two random coefficients per group")
        return ScalarMatrix(m)
    if tag in (None, "us"):
        lower = LowerTriangularMatrix(p, p)
        for row in range(p):
            for col in range(row):
                lower.set_param_specs(f"L_{row}_{col}", default=torch.zeros(1))
        sigma = Gram(lower, gram_type="xxt")
    elif tag == "diag":
        sigma = ScalarMatrix(p) if term.homogeneous else DiagonalMatrix(p)
    elif tag in ("cs", "ar1"):
        if term.homogeneous:
            sigma = CompoundSymmetricMatrix(p) if tag == "cs" else AR1Matrix(p)
        else:
            # D R D with log standard deviations and a unit diagonal in R.
            scales = DiagonalMatrix(p)
            for name in scales.free_param_names:
                scales.set_param_specs(name, trans=TransformExp())
            if tag == "cs":
                correlation = EquicorrelationMatrix(p)
            else:
                correlation = AR1Matrix(p)
                correlation.set_param_specs("sigma^2", fixed=True, default=torch.zeros(1))
            sigma = CovariancePropagation(scales=scales, correlation=correlation)
    else:
        raise ValueError(f"Unknown covariance tag {tag!r}")
    return KroneckerProduct(covariance=sigma, group=IdentityMatrix(m))


@dataclass
class ModelDesign:
    r"""Store the response, design matrices and covariances for a model.

    The response vector ``y``, the fixed-effect design ``X`` and every
    matrix in ``Z_terms`` use the same observations in the same order.
    For example, if only the second observation has a missing response,
    the model skips it in both the response vector and all design matrices.

    Let :math:`n` be the number of retained observations and :math:`p`
    the number of retained fixed-effect coefficients. For a random term
    with :math:`m` groups and :math:`q` coefficients per
    group, let :math:`\symbf{D}` be the :math:`n \times m` group incidence
    matrix. Write :math:`\symbf{w}_j` for column :math:`j` of the coefficient
    design. The term contributes

    .. math::

        \symbf{Z} =
        [\operatorname{diag}(\symbf{w}_1)\symbf{D}
        \quad \cdots \quad
        \operatorname{diag}(\symbf{w}_q)\symbf{D}],
        \qquad
        \symbf{G} = \boldsymbol{\Sigma} \otimes \symbf{I}_m.

    For ``(1 + x | g)``, the two column blocks are :math:`\symbf{D}` and
    :math:`\operatorname{diag}(\symbf{x})\symbf{D}`. The coefficient
    covariance is :math:`\boldsymbol{\Sigma}=\symbf{L}\symbf{L}^{\top}`
    for a lower triangular factor. A single coefficient uses a scalar
    variance. With ``(x || g)`` the intercept and slope occupy independent
    blocks, each with its own variance.

    """

    spec: FormulaSpec
    """Parsed two-sided model formula.

    .. jupyter-execute::

        from torch_openreml import LmerModel
        from torch_openreml.example_data import john_alpha

        model = LmerModel("yield ~ rep + (1 | gen) + (1 | rep:block)")
        design = model.build(john_alpha)
        design.spec
    """

    row_positions: tuple[int, ...]
    """Row numbers used for fitting, starting at zero.

    Use ``data.iloc[list(design.row_positions)]`` to retrieve these
    observations from the original DataFrame.

    .. jupyter-execute::

        design.row_positions[:5]
    """

    dropped_positions: tuple[int, ...]
    """Row numbers skipped because of missing values.

    Both sets of row numbers ignore the pandas index.

    .. jupyter-execute::

        design.dropped_positions
    """

    y: torch.Tensor
    """Response vector of shape ``(n,)`` after omissions.

    .. jupyter-execute::

        design.y[:5]
    """

    X: torch.Tensor
    """Fixed-effect design matrix of shape ``(n, p)``.

    .. jupyter-execute::

        design.X[:3]
    """

    fixed_info: DesignInfo
    """Encoding of the retained fixed columns.

    .. jupyter-execute::

        design.fixed_info.column_names
    """

    random_info: tuple[RandomDesignInfo, ...]
    """One :class:`~torch_openreml.formula.lme4.RandomDesignInfo` per
    independent random block, in formula expansion order.

    .. jupyter-execute::

        design.random_info[0]
    """

    Z_terms: dict
    """One design matrix per random term, keyed by block ID.

    Each matrix has ``n`` rows and ``q * m`` columns, one for each
    combination of coefficient and group.

    .. jupyter-execute::

        {key: z.shape for key, z in design.Z_terms.items()}
    """

    G_terms: dict
    """Covariance of the random coefficients for each block ID.

    Its rows and columns follow the column order of the corresponding
    design matrix. Each block has its own ``q`` and ``m``.

    .. jupyter-execute::

        {key: g.shape for key, g in design.G_terms.items()}
    """

    R: ScalarMatrix
    r"""Residual covariance :math:`\sigma_e^2\symbf{I}_n`.

    .. jupyter-execute::

        design.R.shape
    """

    @classmethod
    def build(cls, spec, data, *, dtype, device, rank_deficient="drop"):
        """Build the response and all design matrices from the same rows.

        Args:
            spec (FormulaSpec): Two-sided specification from
                :func:`~torch_openreml.formula.lme4.parse_formula`.
            data (pandas.DataFrame): Supply the response, predictors and
                group identifiers as named columns in any order. A missing
                value in any of these columns excludes the row. The remaining
                rows keep their original order. The pandas index is ignored.
            dtype (torch.dtype): ``torch.float32`` or ``torch.float64``.
            device (str or torch.device): Device for the design tensors.
            rank_deficient (str, optional): How to handle dependent fixed
                columns. ``"drop"`` (default) drops redundant columns with a
                warning. ``"error"`` stops construction. See
                :meth:`~torch_openreml.formula.lme4.DesignInfo.reduce_to_full_rank`.

        Returns:
            ModelDesign: Designs and encodings before optimisation.

        Raises:
            TypeError: If the data or response has the wrong type.
            ValueError: If the design cannot be encoded, the rank policy is
                invalid or the fixed design is rank deficient under
                ``rank_deficient="error"``. Each random block needs at least
                two groups. The fixed design and each random block must
                individually have fewer coefficients than retained
                observations.

        Warns:
            RuntimeWarning: If redundant fixed-effect columns are dropped.
        """
        required = {spec.response, *spec.fixed.variables}
        for term in spec.random:
            required.update(term.group)
            required.update(term.effects.variables)
        check_data(data, required)
        # Strip Series labels at the boundary. A single positional mask preserves
        # category metadata without any alignment of rows between columns.
        arrays = {name: data[name].array for name in required}
        keep = ~arrays[spec.response].isna()
        for name in required - {spec.response}:
            keep &= ~arrays[name].isna()
        retained = tuple(i for i, valid in enumerate(keep) if valid)
        dropped = tuple(i for i, valid in enumerate(keep) if not valid)
        if not retained:
            raise ValueError("No complete observations for this formula")
        data = pd.DataFrame({name: col[keep] for name, col in arrays.items()})
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use torch.float32 or torch.float64")
        y = _numeric_values(data[spec.response], dtype, device)
        fixed = DesignInfo.learn(spec.fixed, data)
        x = fixed.transform(data, dtype=dtype, device=device)
        fixed, x = fixed.reduce_to_full_rank(x, rank_deficient=rank_deficient)
        if x.shape[1] >= len(y):
            raise ValueError("REML requires more observations than fixed coefficients")

        infos, designs, covariances = [], {}, {}
        for i, term in enumerate(spec.random):
            coefficients = DesignInfo.learn(term.effects, data)
            if term.split and coefficients.levels:
                raise ValueError("Double bars (||) support numeric slopes only")
            group_levels = _group_levels(data, term.group)
            key = f"re_{i}"
            info = RandomDesignInfo(key, term, coefficients, group_levels)
            m, p = len(group_levels), len(coefficients.columns)
            if m < 2 or m >= len(y):
                raise ValueError(f"Grouping factor {info.group!r} needs 2 to n-1 observed levels")
            if m * p >= len(y):
                raise ValueError(f"Too few observations for random term {term.label}")
            w = coefficients.transform(data, dtype=dtype, device=device)
            group_index = torch.as_tensor(info.group_index(data), device=device, dtype=torch.long)
            # Z = [diag(w_1) D | ... | diag(w_p) D], G = Sigma kron I_m.
            z = y.new_zeros(len(y), p, m)
            z.scatter_(2, group_index[:, None, None].expand(-1, p, 1), w.unsqueeze(-1))
            designs[key] = z.reshape(len(y), p * m)
            covariances[key] = _term_covariance(term, p, m)
            infos.append(info)
        return cls(spec, retained, dropped, y, x, fixed, tuple(infos), designs, covariances, ScalarMatrix(len(y)))
