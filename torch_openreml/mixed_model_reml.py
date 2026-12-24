r"""Fit linear mixed models by restricted maximum likelihood (REML).

:class:`MixedModelREML` fits models of the form

.. math::

    \symbf{y}
    = \symbf{X}\symbf{\beta}
      + \sum_i \symbf{Z}_i(\boldsymbol{\theta})\symbf{u}_i
      + \symbf{\epsilon},
    \qquad
    \symbf{u}_i \sim N(\symbf{0}, \symbf{G}_i(\boldsymbol{\theta})),
    \qquad
    \symbf{\epsilon} \sim N(\symbf{0}, \symbf{R}(\boldsymbol{\theta})),

with marginal covariance

.. math::

    \symbf{V}(\boldsymbol{\theta})
    = \symbf{R}(\boldsymbol{\theta})
      + \sum_i \symbf{Z}_i(\boldsymbol{\theta})
        \symbf{G}_i(\boldsymbol{\theta})
        \symbf{Z}_i(\boldsymbol{\theta})^\top.

Each term pairs a design matrix :math:`\symbf{Z}_i` with a covariance
:math:`\symbf{G}_i`. The model combines these terms with the residual
covariance :math:`\symbf{R}`. The numerical methods in
:mod:`torch_openreml.methods` compute the score and average information.

Classes:
    MixedModelREML
"""

import time
import warnings

import torch

from torch_openreml.covariance import (
    Augment,
    BlockDiagonal,
    KnownMatrix,
    MarginalCovariance,
    Matrix,
    Operator,
    ScalarMatrix,
)
from torch_openreml.methods import CForm, Marginal
from torch_openreml.post import (
    blue,
    blup,
    c_inverse_blocks as marginal_c_inverse_blocks,
    cov_blue,
    cov_blup,
    loglik,
    marginal_predict,
    marginal_residual,
    predict as conditional_predict,
    residual as conditional_residual,
    var_blue,
)


class MixedModelREML:
    r"""Fit a linear mixed model from design and covariance matrices.

    Pass one ``(design, covariance)`` pair per random-effect term. For example,
    ``MixedModelREML(group=(z, ScalarMatrix(q)))`` fits a common variance
    for the ``q`` random coefficients represented by the columns of ``z``.
    Call :meth:`optimize` with the response ``y`` and fixed-effect design
    ``x`` to estimate the free parameters.

    Each row of ``x`` and every random-effect design must describe the
    same observation as the corresponding value in ``y``. For example,
    if the first response is the yield of plot A, the first row of each
    design matrix must describe plot A.

    After fitting, use :meth:`blue` to estimate the fixed effects and
    :meth:`blup_per_term` to predict the random effects by name.
    :meth:`marginal_predict` uses only the fixed effects. :meth:`predict`
    also includes the random effects. Both reuse the training data.

    The model joins the design matrices side by side to form
    :math:`\symbf{Z}` and places their covariance matrices along the
    diagonal of :math:`\symbf{G}`. The marginal covariance is

    .. math::

        \symbf{V}(\boldsymbol{\theta})
        = \symbf{R}(\boldsymbol{\theta})
          + \symbf{Z}(\boldsymbol{\theta})
            \symbf{G}(\boldsymbol{\theta})
            \symbf{Z}(\boldsymbol{\theta})^\top.

    The free parameter vector contains the parameters of ``Z``, then ``G``,
    then ``R``. Fixed tensors contribute no parameters. Use
    ``model.V.free_param_names`` to check the order before supplying
    initial values.

    Args:
        *args: Random-effect pairs. For ``n`` observations and ``q`` random
            coefficients in a term, supply an ``(n, q)`` design and a
            ``(q, q)`` covariance. Each can be a fixed tensor or a
            :class:`~torch_openreml.covariance.Matrix` with its own parameters.
        R: Residual covariance of shape ``(n, n)``, as a matrix object or
            a fixed tensor. By default, the model infers ``n`` from the design
            and estimates a common residual variance :math:`\sigma^2` for
            independent observations. Supply ``R`` explicitly if there are
            no random effects.
        method: By default, ``"auto"`` tries :class:`~torch_openreml.methods.CForm`
            for models with random effects. It uses
            :class:`~torch_openreml.methods.Marginal` for other models or if
            CForm raises a ``RuntimeError``. The fallback emits a warning in
            :meth:`ai_step` and runs silently in :meth:`loglik`. Choose
            ``"cform"`` or ``"marginal"`` to force a method, or pass a configured
            instance such as ``Marginal(trace_approx="auto")`` to reuse it
            across iterations. Unrecognised strings behave like ``"auto"``.
        **kwargs: Named random-effect pairs. Positional terms come first
            and receive names such as ``random_term_0``. Names must be unique.
            The keywords ``R`` and ``method`` are reserved.

    Raises:
        TypeError: If a positional term is neither a list nor a tuple, or
            a design or covariance has an unsupported type.
        ValueError: If a term is malformed, a name is repeated, a covariance
            tensor has the wrong number of dimensions, the model has no free
            parameters, or both ``R`` and the random effects are missing.

    Example:

    .. jupyter-execute::

        import torch
        from torch_openreml import MixedModelREML
        from torch_openreml.covariance import ScalarMatrix, DummyMatrix

        torch.manual_seed(0)
        n = 100
        x = torch.ones(n, 1)
        group = [f"g{i % 20}" for i in range(n)]
        z = DummyMatrix(group)
        # Simulate a common intercept, a group effect and independent noise.
        y = 3.0 + z() @ torch.randn(20) + 0.5 * torch.randn(n)

        reml = MixedModelREML(group=(z, ScalarMatrix(20)))
        names, estimates = reml.optimize(y, x)
        print(reml.is_converged())

    .. jupyter-execute::

        reml.blup_per_term()["group"]
    """

    def __init__(self, *args, R=None, method="auto", **kwargs):
        def as_matrix(covariance):
            if isinstance(covariance, torch.Tensor):
                return KnownMatrix(covariance)
            return covariance

        random_terms = []

        for index, arg in enumerate(args):
            if not isinstance(arg, (list, tuple)):
                raise TypeError(f"Positional argument {index} must be a `(design, covariance)` pair.")
            self._validate_term(arg, index)
            random_terms.append((f"random_term_{index}", arg[0], as_matrix(arg[1])))

        for name, term in kwargs.items():
            if not isinstance(term, (list, tuple)):
                raise ValueError(f"Keyword argument `{name}` must be a `(design, covariance)` pair!")
            self._validate_term(term, name)
            if any(name == existing for existing, _, _ in random_terms):
                raise ValueError(f"Term name `{name}` already exists!")
            random_terms.append((name, term[0], as_matrix(term[1])))

        self._z_terms = [(name, design) for name, design, _ in random_terms]
        self._g_terms = [(name, cov) for name, _, cov in random_terms]

        if not random_terms:
            self._z = None
            self._g = None
        else:
            if len(random_terms) == 1:
                self._z = random_terms[0][1]
                self._g = random_terms[0][2]
            else:
                if any(isinstance(design, Matrix) for _, design in self._z_terms):
                    self._z = Augment(**dict(self._z_terms))
                else:
                    self._z = torch.cat([design for _, design in self._z_terms], dim=1)
                self._g = BlockDiagonal(**dict(self._g_terms))

        if R is not None and not isinstance(R, (Matrix, torch.Tensor)):
            raise TypeError("The residual term `R` must be a Matrix or a two-dimensional Tensor!")

        if R is None:
            if self._z is None:
                raise ValueError("A residual term must be provided as `R=` when the model has no random-effect terms!")
            if isinstance(self._z, torch.Tensor):
                n = self._z.shape[0]
            else:
                with torch.no_grad():
                    n = self._z().shape[0]
            residual = ScalarMatrix(n)
        else:
            residual = as_matrix(R)

        self._r = residual
        v = self._r if self._z is None else MarginalCovariance(Z=self._z, G=self._g, R=self._r)

        if v.num_free_params == 0:
            raise ValueError("The marginal covariance must have at least one free parameter!")

        self._v = v
        self.history = None
        self.method = method
        self._y = None
        self._x = None

        if isinstance(method, CForm):
            self._cform = method
            self._marginal = None
        elif isinstance(method, Marginal):
            self._cform = None
            self._marginal = method
        elif method == "cform":
            self._cform = CForm()
            self._marginal = None
        elif method == "marginal":
            self._cform = None
            self._marginal = Marginal()
        else:  # "auto" and unknown strings behave like auto
            self._cform = CForm()
            self._marginal = Marginal()

    @staticmethod
    def _validate_term(term, label):
        if len(term) != 2:
            raise ValueError(f"Random term `{label}` must be a length-2 `(design, covariance)` pair!")
        design, covariance = term
        if not isinstance(design, (torch.Tensor, Matrix)):
            raise TypeError(f"The design of random term `{label}` must be a Tensor or Matrix!")
        if isinstance(covariance, torch.Tensor):
            if covariance.ndim != 2:
                raise ValueError(f"The covariance of random term `{label}` must be two-dimensional!")
        elif not isinstance(covariance, Matrix):
            raise TypeError(f"The covariance of random term `{label}` must be a Matrix or a fixed two-dimensional Tensor!")

    @property
    def V(self):
        r"""Marginal covariance :math:`\symbf{V} = \symbf{R} + \symbf{Z}\symbf{G}\symbf{Z}^\top`, or ``R`` alone for a model without random effects."""
        return self._v

    @property
    def R(self):
        r"""Residual covariance :math:`\symbf{R}`."""
        return self._r

    @property
    def G(self):
        r"""Block-diagonal covariance of all random effects, or ``None`` if there are none."""
        return self._g

    @property
    def Z(self):
        r"""Random-effect designs joined by columns, or ``None`` if there are no random effects."""
        return self._z

    @property
    def G_terms(self):
        """List of ``(name, covariance)`` pairs in model order."""
        return self._g_terms

    @property
    def Z_terms(self):
        """List of ``(name, design)`` pairs in model order."""
        return self._z_terms

    def __repr__(self):
        return repr(self.V)

    def ai_step(self, y=None, x=None, free_params=None, require_loglik=True):
        r"""Compute the score and average information (AI) at the given parameters.

        The score is the gradient of the restricted log-likelihood. The AI
        matrix describes its curvature. Both use the same order as
        ``self.V.free_param_names``, where ``k`` is the number of free parameters.
        This call leaves the parameter values unchanged. Use :meth:`optimize`
        to run the fitting loop.

        In automatic mode, if CForm raises a ``RuntimeError``, this method
        issues a warning and retries with Marginal.

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.
            require_loglik (bool, optional): Whether to evaluate the
                restricted log-likelihood.  Default: ``True``.

        Returns:
            tuple: ``(score, ai, loglik, method)``.  ``score`` has shape
            ``(k,)``, ``ai`` has shape ``(k, k)``, and ``loglik`` is a scalar
            tensor, or ``torch.nan`` when ``require_loglik`` is ``False``.
            ``method`` is the numerical method that produced the step, either
            ``"cform"`` or ``"marginal"``.
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)

        kwargs = {"model": self, "y": y, "x": x, "free_params": free_params, "require_loglik": require_loglik}

        if isinstance(self.method, (CForm, Marginal)):
            score, ai, ll = self.method.ai_step(**kwargs)
            return score, ai, ll, "cform" if isinstance(self.method, CForm) else "marginal"

        if self.method == "marginal":
            if self._marginal is None:
                self._marginal = Marginal()
            score, ai, ll = self._marginal.ai_step(**kwargs)
            return score, ai, ll, "marginal"

        if self.method == "cform":
            if self._cform is None:
                self._cform = CForm()
            score, ai, ll = self._cform.ai_step(**kwargs)
            return score, ai, ll, "cform"

        # "auto" (and unknown strings) dispatch on capability.
        if self._cform is None:
            self._cform = CForm()
        if self._marginal is None:
            self._marginal = Marginal()

        if not self._cform.eligible(self):
            score, ai, ll = self._marginal.ai_step(**kwargs)
            return score, ai, ll, "marginal"

        try:
            score, ai, ll = self._cform.ai_step(**kwargs)
        except RuntimeError as exc:
            warnings.warn(f"CForm failed ({exc}); falling back to Marginal.", RuntimeWarning, stacklevel=2)
            score, ai, ll = self._marginal.ai_step(**kwargs)
            return score, ai, ll, "marginal"
        return score, ai, ll, "cform"

    def _post_free_params(self, free_params):
        if isinstance(free_params, str):
            if free_params not in {"last", "best"}:
                raise ValueError("free_params must be a tensor, 'last', 'best' or None!")
            if self.history is None or not self.history["free_params"]:
                raise ValueError(f"No optimisation history to select '{free_params}' from; call optimize() first.")
            _, selected = self.get_free_params(free_params)
            return selected

        if free_params is not None:
            return free_params

        if self.history is not None and self.history["free_params"]:
            _, last = self.get_free_params("last")
            return last

        raise ValueError("No fitted parameters available; pass free_params or call optimize() first.")

    def _post_xy(self, y, x):
        r"""Resolve the response and fixed-effect design of a post-fit method.

        Either both ``y`` and ``x`` are supplied, or both are omitted and the
        training data stored by :meth:`optimize` is used.

        Args:
            y (torch.Tensor or None): Response vector, or ``None`` to use the
                stored training response.
            x (torch.Tensor or None): Fixed-effect design matrix, or ``None``
                to use the stored training design.

        Returns:
            tuple: ``(y, x)``.

        Raises:
            ValueError: If only one of ``y`` and ``x`` is supplied, or when no
                training data has been stored yet.
        """
        if y is None and x is None:
            if self._y is None or self._x is None:
                raise ValueError("No training data available; pass y and x or call optimize() first.")
            return self._y, self._x
        if y is None or x is None:
            raise ValueError("Pass both `y` and `x`, or neither to use the training data stored by optimize().")
        return y, x

    def _post_x(self, x):
        r"""Resolve the fixed-effect design of a post-fit method.

        Args:
            x (torch.Tensor or None): Fixed-effect design matrix, or ``None``
                to use the stored training design.

        Returns:
            torch.Tensor: The design matrix.

        Raises:
            ValueError: When ``x`` is ``None`` and no training data has been
                stored yet.
        """
        if x is None:
            if self._x is None:
                raise ValueError("No training data available; pass x or call optimize() first.")
            return self._x
        return x

    def blue(self, y=None, x=None, free_params=None):
        r"""Compute the best linear unbiased estimates (BLUEs) of the fixed effects.

        The model uses generalised least squares. The estimates follow the
        column order of ``x``.

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: Estimated fixed effects of shape ``(p,)``.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.blue(y, x, torch.zeros(2))
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)
        return blue(y, x, self.V(free_params))

    def cov_blue(self, x=None, free_params=None):
        r"""Return the covariance matrix of the fixed-effect estimates.

        The BLUE is
        :math:`\hat{\boldsymbol{\beta}} = (\symbf{X}^{\top}\symbf{V}^{-1}\symbf{X})^{-1} \symbf{X}^{\top}\symbf{V}^{-1}\symbf{y}`,
        so its covariance is

        .. math::

            \operatorname{Var}(\hat{\boldsymbol{\beta}})
            = \left(\symbf{X}^{\top}\symbf{V}^{-1}\symbf{X}\right)^{-1},

        the ``C11`` block of the inverse C-form matrix. The covariance does
        not depend on the response :math:`\symbf{y}`, only on the design and
        the covariance parameters.

        Args:
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
                Default: the design stored by :meth:`optimize`.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: BLUE covariance matrix of shape ``(p, p)``.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.cov_blue(x, torch.zeros(2))
        """
        x = self._post_x(x)
        free_params = self._post_free_params(free_params)
        return cov_blue(x, self.V(free_params))

    def var_blue(self, x=None, free_params=None):
        r"""Return the sampling variance of each fixed-effect estimate.

        The result is the diagonal of :meth:`cov_blue`.

        .. math::

            \operatorname{Var}(\hat{\beta}_j)
            = \left[\left(\symbf{X}^{\top}\symbf{V}^{-1}\symbf{X}\right)^{-1}
              \right]_{jj}.

        Args:
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
                Default: the design stored by :meth:`optimize`.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: BLUE variances of shape ``(p,)``.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.var_blue(x, torch.zeros(2))
        """
        x = self._post_x(x)
        free_params = self._post_free_params(free_params)
        return var_blue(x, self.V(free_params))

    def c_inverse_blocks(self, x=None, free_params=None):
        r"""Blocks of the inverse of the mixed-model coefficient matrix.

        With the coefficient matrix

        .. math::

            \symbf{C}
            = \begin{pmatrix}
                  \symbf{X}^\top\symbf{R}^{-1}\symbf{X}
                  & \symbf{X}^\top\symbf{R}^{-1}\symbf{Z} \\
                  \symbf{Z}^\top\symbf{R}^{-1}\symbf{X}
                  & \symbf{Z}^\top\symbf{R}^{-1}\symbf{Z}
                    + \symbf{G}^{-1}
              \end{pmatrix},

        the method returns the blocks of :math:`\symbf{C}^{-1}`.  Block
        :math:`\symbf{C}_{11} = (\symbf{X}^\top\symbf{V}^{-1}\symbf{X})^{-1}`
        is the covariance of the fixed-effect estimates and
        :math:`\symbf{C}_{22}` is the prediction-error covariance of the
        random-effect predictions. If the C-form cannot be inverted because
        :math:`\symbf{G}` is singular, the blocks are evaluated through the
        marginal covariance :math:`\symbf{V}`, without inverting
        :math:`\symbf{G}`.

        Args:
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
                Default: the design stored by :meth:`optimize`.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            tuple: ``(c11, c12, c21, c22)``, the blocks of
            :math:`\symbf{C}^{-1}`, with shapes ``(p, p)``, ``(p, q)``,
            ``(q, p)`` and ``(q, q)``.

        Raises:
            RuntimeError: If the model has no random-effect term or no
                free parameters.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                c11, c12, c21, c22 = reml.c_inverse_blocks(x, torch.zeros(2))
                print(c11.shape, c12.shape, c21.shape, c22.shape)
        """
        x = self._post_x(x)
        free_params = self._post_free_params(free_params)
        if self._cform is None:
            self._cform = CForm()
        try:
            return self._cform.c_inverse_blocks(self, x, free_params)
        except torch.linalg.LinAlgError:
            z_is_matrix = isinstance(self.Z, Matrix)
            kz = self.Z.num_free_params if z_is_matrix else 0
            kg = self.G.num_free_params
            z = self.Z(free_params[:kz]) if z_is_matrix else self.Z
            g = self.G(free_params[kz:kz + kg])
            device, dtype = free_params.device, free_params.dtype
            return marginal_c_inverse_blocks(
                x.to(device=device, dtype=dtype),
                z.to(device=device, dtype=dtype),
                g.to(device=device, dtype=dtype),
                self.V(free_params).to(device=device, dtype=dtype),
            )

    def marginal_predict(self, y=None, x=None, free_params=None):
        r"""Return fitted values using only the fixed effects.

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: Marginal fitted values of shape ``(n,)``.
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)
        return marginal_predict(y, x, self.V(free_params))

    def marginal_residual(self, y=None, x=None, free_params=None):
        r"""Subtract the fixed-effect fitted values from the observed responses.

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: Marginal residuals of shape ``(n,)``.
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)
        return marginal_residual(y, x, self.V(free_params))

    def blup(self, y=None, x=None, free_params=None):
        r"""Compute the best linear unbiased predictions (BLUPs) of the random effects.

        .. math::

            \hat{\symbf{b}}
            = \symbf{G}\symbf{Z}^{\top}\symbf{V}^{-1}
              (\symbf{y} - \symbf{X}\hat{\boldsymbol{\beta}}).

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: Random-effect predictions of shape ``(q,)``.

        Raises:
            ValueError: If the model has no random-effect terms, so there is
                no random-effect vector to predict.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.blup(y, x, torch.zeros(2))
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)
        if self._z is None:
            raise ValueError("Cannot compute BLUP: the model has no random-effect terms.")

        kz = self._z.num_free_params if isinstance(self._z, Matrix) else 0
        kg = self._g.num_free_params if self._g is not None else 0
        theta_z = free_params[:kz]
        theta_g = free_params[kz:kz + kg]

        z = self._z(theta_z) if isinstance(self._z, Matrix) else self._z
        g = self._g(theta_g) if self._g is not None else None
        return blup(y, x, z, g, self.V(free_params))

    def cov_blup(self, x=None, free_params=None):
        r"""Return the covariance of the random-effect predictions (BLUPs).

        The BLUP is
        :math:`\hat{\symbf{b}} = \symbf{G}\symbf{Z}^{\top}\symbf{P}\symbf{y}`,
        so its covariance is

        .. math::

            \operatorname{Var}(\hat{\symbf{b}})
            = \symbf{G}\symbf{Z}^{\top}\symbf{P}\symbf{Z}\symbf{G},

        with
        :math:`\symbf{P} = \symbf{V}^{-1} - \symbf{V}^{-1}\symbf{X}(\symbf{X}^{\top}\symbf{V}^{-1}\symbf{X})^{-1}\symbf{X}^{\top}\symbf{V}^{-1}`.
        This is equal to :math:`\symbf{G} - \symbf{C}_{22}`, but it only
        requires :math:`\symbf{V}` to be invertible, not :math:`\symbf{G}`.
        The covariance does not depend on the response :math:`\symbf{y}`,
        only on the design and the covariance parameters.

        Args:
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
                Default: the design stored by :meth:`optimize`.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: BLUP covariance matrix of shape ``(q, q)``.

        Raises:
            ValueError: If the model has no random-effect terms, so there is
                no random-effect vector to predict.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.cov_blup(x, torch.zeros(2))
        """
        x = self._post_x(x)
        free_params = self._post_free_params(free_params)
        if self._z is None:
            raise ValueError("Cannot compute the BLUP covariance: the model has no random-effect terms.")

        kz = self._z.num_free_params if isinstance(self._z, Matrix) else 0
        kg = self._g.num_free_params if self._g is not None else 0
        theta_z = free_params[:kz]
        theta_g = free_params[kz:kz + kg]

        z = self._z(theta_z) if isinstance(self._z, Matrix) else self._z
        g = self._g(theta_g)
        return cov_blup(x, z, g, self.V(free_params))

    def var_blup(self, x=None, free_params=None):
        r"""Return the sampling variance of each random-effect prediction.

        The result is the diagonal of :meth:`cov_blup`. For the variance of
        the prediction errors, use the diagonal of the ``C22`` block from
        :meth:`c_inverse_blocks`.

        Args:
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
                Default: the design stored by :meth:`optimize`.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: BLUP variances of shape ``(q,)``.

        Raises:
            ValueError: If the model has no random-effect terms, so there is
                no random-effect vector to predict.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.var_blup(x, torch.zeros(2))
        """
        x = self._post_x(x)
        return torch.diagonal(self.cov_blup(x, free_params))

    def blup_per_term(self, y=None, x=None, free_params=None):
        r"""Return random-effect predictions grouped by term name.

        The model predicts all random effects together, then splits the
        result in the order you supplied the terms. For example, a term
        named ``group`` has predictions at ``model.blup_per_term()["group"]``.

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            dict: Mapping from random-effect term name to its BLUP vector of
            shape ``(q_i,)``.

        Raises:
            ValueError: If the model has no random-effect terms, or if no
                fitted parameters are available.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z1 = DummyMatrix([f"a{i % 5}" for i in range(n)])
                z2 = DummyMatrix([f"b{i % 3}" for i in range(n)])
                reml = MixedModelREML(
                    (z1, ScalarMatrix(5)),
                    (z2, ScalarMatrix(3)),
                    R=ScalarMatrix(n),
                )
                reml.blup_per_term(y, x, torch.zeros(3))
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)

        if self._z is None:
            raise ValueError("Cannot compute BLUP: the model has no random-effect terms.")

        combined = self.blup(y, x, free_params)

        result = {}
        offset = 0
        kz_offset = 0

        for name, design in self._z_terms:
            kz = design.num_free_params if isinstance(design, Matrix) else 0
            theta_z = free_params[kz_offset:kz_offset + kz]
            z = design(theta_z) if isinstance(design, Matrix) else design
            q = z.shape[1]
            result[name] = combined[offset:offset + q]
            offset += q
            kz_offset += kz

        return result

    def cov_blup_per_term(self, x=None, free_params=None):
        r"""Return the covariance of the predictions within each random-effect term.

        The combined BLUP covariance is computed once, then sliced into the
        random-effect term order used by the constructor. Each entry is the
        covariance of that term's BLUPs,

        .. math::

            \operatorname{Var}(\hat{\symbf{b}}_i)
            = \symbf{G}_i\symbf{Z}_i^\top\symbf{P}\symbf{Z}_i\symbf{G}_i,

        the corresponding diagonal block of :meth:`cov_blup`. The fit is
        shared across terms, so only one factorization is performed.
        Cross-covariances between terms can be sliced from the full
        :meth:`cov_blup` matrix.

        Args:
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
                Default: the design stored by :meth:`optimize`.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            dict: Mapping from random-effect term name to its covariance
            matrix of shape ``(q_i, q_i)``.

        Raises:
            ValueError: If the model has no random-effect terms, or if no
                fitted parameters are available.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                x = torch.randn(n, 2)
                z1 = DummyMatrix([f"a{i % 5}" for i in range(n)])
                z2 = DummyMatrix([f"b{i % 3}" for i in range(n)])
                reml = MixedModelREML(
                    (z1, ScalarMatrix(5)),
                    (z2, ScalarMatrix(3)),
                    R=ScalarMatrix(n),
                )
                reml.cov_blup_per_term(x, torch.zeros(3))
        """
        x = self._post_x(x)
        free_params = self._post_free_params(free_params)

        if self._z is None:
            raise ValueError("Cannot compute the BLUP covariance: the model has no random-effect terms.")

        combined = self.cov_blup(x, free_params)

        result = {}
        offset = 0
        kz_offset = 0

        for name, design in self._z_terms:
            kz = design.num_free_params if isinstance(design, Matrix) else 0
            theta_z = free_params[kz_offset:kz_offset + kz]
            z = design(theta_z) if isinstance(design, Matrix) else design
            q = z.shape[1]
            result[name] = combined[offset:offset + q, offset:offset + q]
            offset += q
            kz_offset += kz

        return result

    def var_blup_per_term(self, x=None, free_params=None):
        r"""Return the sampling variances of the predictions for each random-effect term.

        This is the diagonal of :meth:`cov_blup_per_term`,

        .. math::

            \operatorname{Var}(\hat{b}_{ij})
            = \left(\symbf{G}_i\symbf{Z}_i^\top\symbf{P}
              \symbf{Z}_i\symbf{G}_i\right)_{jj},

        the sampling variance of each random-effect prediction, grouped by
        the term that produced it. The combined covariance is computed once
        and shared across terms.

        Args:
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
                Default: the design stored by :meth:`optimize`.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            dict: Mapping from random-effect term name to its variance vector
            of shape ``(q_i,)``.

        Raises:
            ValueError: If the model has no random-effect terms, or if no
                fitted parameters are available.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                x = torch.randn(n, 2)
                z1 = DummyMatrix([f"a{i % 5}" for i in range(n)])
                z2 = DummyMatrix([f"b{i % 3}" for i in range(n)])
                reml = MixedModelREML(
                    (z1, ScalarMatrix(5)),
                    (z2, ScalarMatrix(3)),
                    R=ScalarMatrix(n),
                )
                reml.var_blup_per_term(x, torch.zeros(3))
        """
        x = self._post_x(x)
        return {
            name: torch.diagonal(block)
            for name, block in self.cov_blup_per_term(x, free_params).items()
        }

    def predict(self, y=None, x=None, free_params=None):
        r"""Return fitted values using both fixed and random effects.

        For a model with no random-effect terms this reduces to
        :meth:`marginal_predict`.

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: Conditional fitted values of shape ``(n,)``.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.predict(y, x, torch.zeros(2))
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)
        if self._z is None:
            return self.marginal_predict(y, x, free_params)

        kz = self._z.num_free_params if isinstance(self._z, Matrix) else 0
        kg = self._g.num_free_params if self._g is not None else 0
        theta_z = free_params[:kz]
        theta_g = free_params[kz:kz + kg]

        z = self._z(theta_z) if isinstance(self._z, Matrix) else self._z
        g = self._g(theta_g) if self._g is not None else None
        return conditional_predict(y, x, z, g, self.V(free_params))

    def predict_new(self, x, z=None, free_params=None):
        r"""Predict responses for new observations using a fitted model.

        Pass ``x`` alone for predictions based on the fixed effects. To
        include random effects, also pass ``z``. Each row of ``x`` and ``z``
        must describe the same new observation. Keep the columns of each
        matrix in the order used for fitting.

        If you used a :class:`~torch_openreml.covariance.DummyMatrix` for
        groups, call its ``transform`` method with the new group labels.
        A known group contributes its predicted effect from :meth:`blup`.
        An unseen group gets a row of zeros and contributes no group effect.

        Args:
            x (torch.Tensor): Fixed-effect design matrix of shape
                ``(n_new, p)`` with at least one row. It must have the same
                columns as the training design, in the same order.
            z (torch.Tensor, list, dict or None, optional): Random-effect
                design for the new observations. Supply a single matrix of
                shape ``(n_new, q)`` or a list of ``(n_new, q_i)`` matrices
                in model order. To include only some terms, pass a dictionary
                mapping their names to matrices. Omitted terms contribute
                zero. The default, ``None``, excludes all random effects.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Call
                :meth:`optimize` first to store the training data.

        Returns:
            torch.Tensor: Predictions of shape ``(n_new,)``.

        Raises:
            ValueError: If ``x`` is empty, the shapes disagree, a term name
                is unknown, or the model has no random-effect terms but
                ``z`` is given.
            TypeError: If ``x`` or ``z`` has an unsupported type.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.optimize(y, x, torch.zeros(2))

                # Two observations with the same predictors, in different groups.
                x_new = torch.tensor([[1.0, 0.5], [1.0, 0.5]])
                z_new = z.transform(["g0", "new_group"])
                reml.predict_new(x_new, z_new)
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError("`x` must be a torch.Tensor.")
        if x.dim() != 2:
            raise ValueError(f"`x` must be a two-dimensional tensor of shape (n_new, p); got {tuple(x.shape)}.")
        if x.shape[0] == 0:
            raise ValueError("`x` must contain at least one row.")

        free_params = self._post_free_params(free_params)
        beta = self.blue(free_params=free_params)
        if x.shape[1] != beta.shape[0]:
            raise ValueError(f"`x` must have {beta.shape[0]} columns; got {x.shape[1]}.")

        device, dtype = beta.device, beta.dtype
        predicted = x.to(device=device, dtype=dtype) @ beta

        if z is None:
            return predicted
        if not self._z_terms:
            raise ValueError("The model has no random-effect terms; pass `z=None`.")

        layout = []
        offset = 0
        num_params_offset = 0
        for name, design in self._z_terms:
            num_params = design.num_free_params if isinstance(design, Matrix) else 0
            if isinstance(design, Matrix):
                theta = free_params[num_params_offset:num_params_offset + num_params]
                block = design(theta)
            else:
                block = design
            q = block.shape[1]
            layout.append((name, q, num_params, offset))
            offset += q
            num_params_offset += num_params

        n_new = x.shape[0]
        total = layout[-1][3] + layout[-1][1]
        names = {name for name, _, _, _ in layout}
        blocks = {}
        if isinstance(z, torch.Tensor):
            if z.dim() != 2 or z.shape != (n_new, total):
                raise ValueError(f"`z` must have shape ({n_new}, {total}); got {tuple(z.shape)}.")
            for name, q, _, offset in layout:
                blocks[name] = z[:, offset:offset + q]
        elif isinstance(z, (list, tuple)):
            if len(z) != len(layout):
                raise ValueError(f"`z` must contain one block per random-effect term: expected {len(layout)}, got {len(z)}.")
            for (name, q, _, _), block in zip(layout, z):
                if not isinstance(block, torch.Tensor) or block.dim() != 2 or block.shape != (n_new, q):
                    raise ValueError(f"Term `{name}` expects a block of shape ({n_new}, {q}).")
                blocks[name] = block
        elif isinstance(z, dict):
            unknown = sorted(set(z) - names)
            if unknown:
                raise ValueError(f"Unknown random-effect term(s) in `z`: {unknown}; expected a subset of {sorted(names)}.")
            for name, q, _, _ in layout:
                if name in z:
                    block = z[name]
                    if not isinstance(block, torch.Tensor) or block.dim() != 2 or block.shape != (n_new, q):
                        raise ValueError(f"Term `{name}` expects a block of shape ({n_new}, {q}).")
                    blocks[name] = block
        else:
            raise TypeError("`z` must be a tensor, a list of tensors or a dict of tensors.")

        z_full = torch.zeros(n_new, total, device=device, dtype=dtype)
        for name, q, _, offset in layout:
            if name in blocks:
                z_full[:, offset:offset + q] = blocks[name].to(device=device, dtype=dtype)
        b_full = self.blup(free_params=free_params).to(device=device, dtype=dtype)
        return predicted + z_full @ b_full

    def residual(self, y=None, x=None, free_params=None):
        r"""Return observed responses minus the fitted values from :meth:`predict`.

        For a model with no random-effect terms this reduces to
        :meth:`marginal_residual`.

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.

        Returns:
            torch.Tensor: Conditional residuals of shape ``(n,)``.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.predict(y, x, torch.zeros(2))
                reml.residual(y, x, torch.zeros(2))
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)
        if self._z is None:
            return self.marginal_residual(y, x, free_params)

        kz = self._z.num_free_params if isinstance(self._z, Matrix) else 0
        kg = self._g.num_free_params if self._g is not None else 0
        theta_z = free_params[:kz]
        theta_g = free_params[kz:kz + kg]

        z = self._z(theta_z) if isinstance(self._z, Matrix) else self._z
        g = self._g(theta_g) if self._g is not None else None
        return conditional_residual(y, x, z, g, self.V(free_params))

    def get_free_params(self, select="last"):
        r"""Return the names and values of the free parameters from a recorded iteration.

        Args:
            select (str, optional): Use ``"last"`` (the default) for the final
                iteration or ``"best"`` for the iteration with the highest
                recorded log-likelihood.

        Returns:
            tuple: ``(free_param_names, free_params)``, where
            ``free_param_names`` is the list of namespaced covariance
            parameter names and ``free_params`` is the selected
            covariance-parameter tensor.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                reml.optimize(y, x, torch.zeros(2), max_iter=20)
                names, values = reml.get_free_params("best")
                names, values
        """
        if select == "last":
            index = -1
        elif torch.is_tensor(self.history["loglik"][-1]):
            index = torch.argmax(torch.stack(self.history["loglik"])).item()
        else:
            index = -1
        return self.V.free_param_names, self.history["free_params"][index]

    def build_params(self, free_params=None, include_fixed=True, trans=True, out_format="tensor"):
        r"""Convert free parameters to the values used to build the model matrices.

        By default, this returns all parameters after applying their transforms.
        Use ``include_fixed=False, trans=False`` for the values on the scale
        used by :meth:`optimize`.

        Args:
            free_params (torch.Tensor, dict or str, optional): Supply a vector
                or a dictionary keyed by parameter name. After fitting, use
                ``"last"`` (the default) for the final iteration or ``"best"`` for
                the highest recorded log-likelihood.
            include_fixed (bool, optional): Whether to include fixed
                parameters in the output.  Default: ``True``.
            trans (bool, optional): Whether to apply parameter transforms.
                Default: ``True``.
            out_format (str, optional): ``"tensor"`` for a flat tensor or
                ``"dict"`` for a name-keyed mapping.  Default: ``"tensor"``.

        Returns:
            torch.Tensor or dict: The requested covariance parameters.

        Raises:
            ValueError: If no fitted parameters are available, or if
                ``out_format`` is invalid.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 30
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 5}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(5)), R=ScalarMatrix(n))
                raw = reml.build_params(torch.zeros(2), trans=False)
                model_scale = reml.build_params(torch.zeros(2), trans=True)
                raw, model_scale
        """
        free_params = self._post_free_params(free_params)
        return self.V.build_params(
            free_params,
            include_fixed=include_fixed,
            trans=trans,
            out_format=out_format,
        )

    def tree(self, free_params=None):
        r"""Evaluate the covariance matrices and index the results by path.

        Args:
            free_params (torch.Tensor, dict or str, optional): Supply a vector
                or a dictionary keyed by parameter name. After fitting, use
                ``"last"`` (the default) for the final iteration or ``"best"`` for
                the highest recorded log-likelihood.

        Returns:
            dict: Matrix values by path. The root ``"/"`` holds the marginal
            covariance of the observations.

        Raises:
            ValueError: If no fitted parameters are available.

        Example:
            .. jupyter-execute::

                import torch
                from torch_openreml import MixedModelREML
                from torch_openreml.covariance import DummyMatrix, ScalarMatrix

                torch.manual_seed(0)
                n = 8
                y = torch.randn(n)
                x = torch.randn(n, 2)
                z = DummyMatrix([f"g{i % 3}" for i in range(n)])
                reml = MixedModelREML((z, ScalarMatrix(3)), R=ScalarMatrix(n))
                reml.optimize(y, x, torch.zeros(2), max_iter=20)
                reml.tree()
        """
        free_params = self._post_free_params(free_params)

        if isinstance(self.V, Operator):
            return self.V.tree(free_params)
        return {"/": self.V(free_params)}

    def is_converged(self):
        """Check whether the latest iteration meets every enabled stopping criterion.

        Returns:
            bool: ``False`` until the model has recorded two iterations.
            After that, the absolute change in log-likelihood must be below
            ``tol_loglik`` and the largest absolute parameter change must be
            below ``tol_update``. Only enabled checks count.

        Raises:
            ValueError: If no fit has been run yet, i.e. ``history`` is
                ``None``.  Call :meth:`optimize` before checking convergence.
        """
        if self.history is None:
            raise ValueError(
                "is_converged() requires a fitted model; call optimize() first."
            )

        if len(self.history["loglik"]) < 2:
            return False

        if self.check_loglik:
            last = self.history["loglik"][-1]
            prev = self.history["loglik"][-2]
            if torch.is_tensor(last) and torch.is_tensor(prev):
                if torch.abs(last - prev).item() >= self.tol_loglik:
                    return False

        if self.check_update:
            step = self.history["update"][-1]
            if step.numel() > 0:
                if torch.max(torch.abs(step)).item() >= self.tol_update:
                    return False

        return True

    def update(self, free_params, delta, eta, lb=-torch.inf, ub=torch.inf):
        r"""Apply a damped AI step and clip to bounds.

        Args:
            free_params (torch.Tensor): Current parameters.
            delta (torch.Tensor): AI direction.
            eta (float): Step-length multiplier.
            lb (float, optional): Lower bound.  Default: ``-torch.inf``.
            ub (float, optional): Upper bound.  Default: ``torch.inf``.

        Returns:
            tuple: ``(updated, step)``, where ``updated = clip(free_params +
            eta * delta)`` and ``step = updated - free_params``.
        """
        updated = torch.clamp(free_params + delta * eta, min=lb, max=ub)
        return updated, updated - free_params

    def loglik(self, y=None, x=None, free_params=None, include_constant=False):
        r"""Evaluate the restricted log-likelihood and report which method ran.

        The value omits the constant :math:`-(n-p)\log(2\pi)/2` by default.
        Set ``include_constant=True`` to include it.
        In automatic mode, the model tries CForm when it has random effects.
        If CForm raises a ``RuntimeError`` at a trial point, this method
        retries with Marginal without issuing a warning.

        Args:
            y (torch.Tensor, optional): Response vector of shape ``(n,)``.
                Omit both ``y`` and ``x`` to reuse the data from :meth:`optimize`.
            x (torch.Tensor, optional): Fixed-effect design matrix of shape ``(n, p)``.
            free_params (torch.Tensor or str, optional): Free parameters in
                model order. Use ``"last"`` (the default) for the final iteration
                or ``"best"`` for the highest recorded log-likelihood. Before
                fitting, supply a tensor.
            include_constant (bool, optional): Whether to include the Gaussian
                normalisation constant. Defaults to ``False``.

        Returns:
            tuple: ``(loglik, method)``.  ``loglik`` is a scalar tensor with
            the restricted log-likelihood, and ``method`` is the numerical
            method that evaluated it, either ``"cform"`` or ``"marginal"``.

        Raises:
            RuntimeError: If ``method="cform"`` and CForm cannot handle the
                model.
        """
        y, x = self._post_xy(y, x)
        free_params = self._post_free_params(free_params)
        if isinstance(self.method, CForm):
            return self.method.loglik(self, y, x, free_params, include_constant=include_constant), "cform"

        if isinstance(self.method, Marginal):
            return self.method.loglik(self, y, x, free_params, include_constant=include_constant), "marginal"

        if self.method == "cform":
            if self._cform is None:
                self._cform = CForm()
            return self._cform.loglik(self, y, x, free_params, include_constant=include_constant), "cform"

        if self.method == "marginal":
            if self._marginal is None:
                self._marginal = Marginal()
            return self._marginal.loglik(self, y, x, free_params, include_constant=include_constant), "marginal"

        if self._cform is None:
            self._cform = CForm()
        if self._marginal is None:
            self._marginal = Marginal()

        if not self._cform.eligible(self):
            return self._marginal.loglik(self, y, x, free_params, include_constant=include_constant), "marginal"

        try:
            loglik = self._cform.loglik(self, y, x, free_params, include_constant=include_constant)
        except RuntimeError:
            return self._marginal.loglik(self, y, x, free_params, include_constant=include_constant), "marginal"
        return loglik, "cform"

    def optimize(
        self,
        y,
        x,
        init_values=None,
        max_iter=200,
        lb=-torch.inf,
        ub=torch.inf,
        verbose=0,
        check_update=True,
        check_loglik=True,
        tol_update=1e-4,
        tol_loglik=1e-4,
        armijo_trials=30,
        armijo_c=1e-4,
        eta_shrink=0.5,
        eta_max=1.0,
        eta_min=1e-10,
        fallback_eta=1e-3,
        armijo_slack=1e-7,
    ):
        r"""Estimate the free parameters by average-information REML (AI-REML).

        The model saves ``y``, ``x`` and the optimisation history so you can
        call methods such as :meth:`predict` without passing the data again.
        Check :meth:`is_converged` before interpreting the estimates. If the
        iteration limit is reached, the method returns the last estimates.

        Each iteration solves ``AI @ delta = score`` by least squares. The
        line search starts at ``eta_max`` and multiplies the step length by
        ``eta_shrink`` after each rejection. If no trial passes the test, the
        optimiser takes a small step in the direction of the score.

        A finite trial log-likelihood must satisfy the Armijo condition

        .. math::

            \ell_{\mathrm{new}}
            \geq \ell
            + c \, \eta \, \symbf{s}^\top\boldsymbol{\delta}
            - \epsilon \max(1, |\ell|).

        Here :math:`\symbf{s}` is the score, ``c = armijo_c`` and
        ``epsilon = armijo_slack``. Set ``armijo_slack=0`` for a strict test.
        With ``trace_approx="auto"``, the marginal method clears its score
        history before each fit.

        Args:
            y (torch.Tensor): Response vector of shape ``(n,)``.
            x (torch.Tensor): Fixed-effect design matrix of shape ``(n, p)``.
            init_values (torch.Tensor, optional): Starting values in the order
                of ``self.V.free_param_names``, before parameter transforms.
                Defaults to the initial values of the model matrices.
            max_iter (int, optional): Maximum number of AI iterations.
                Default: ``200``.
            lb (float, optional): Lower bound for parameters.
                Default: ``-torch.inf``.
            ub (float, optional): Upper bound for parameters.
                Default: ``torch.inf``.
            verbose (int, optional): If positive, print one line per iteration.
                Default: ``0``.
            check_update (bool, optional): Check the largest absolute change in
                any parameter against ``tol_update``. Defaults to ``True``.
            check_loglik (bool, optional): Check the absolute change in
                log-likelihood against ``tol_loglik``. Defaults to ``True``.
            tol_update (float, optional): Convergence tolerance for the
                maximum absolute parameter update.  Default: ``1e-4``.
            tol_loglik (float, optional): Convergence tolerance for the
                log-likelihood change.  Default: ``1e-4``.
            armijo_trials (int, optional): Maximum number of backtracking
                candidates.  Default: ``30``.
            armijo_c (float, optional): Armijo sufficient-increase constant.
                Default: ``1e-4``.
            eta_shrink (float, optional): Multiplier applied after each
                rejected candidate.  Default: ``0.5``.
            eta_max (float, optional): Starting step length for each iteration.
                Default: ``1.0``.
            eta_min (float, optional): Smallest step length tried.
                Default: ``1e-10``.
            fallback_eta (float, optional): Step length for the fallback direction,
                which scales the score to a norm of at most one.  Default: ``1e-3``.
            armijo_slack (float, optional): Relative numerical slack in the
                Armijo test.  Default: ``1e-7``.

        Returns:
            tuple: ``(free_param_names, free_params)``, where
            ``free_param_names`` is the list of namespaced covariance
            parameter names and ``free_params`` is the final
            covariance-parameter tensor in that order.

        Notes:
            The optimisation trace is stored in :attr:`history` with keys
            ``"free_params"``, ``"loglik"``, ``"score"``, ``"ai"``,
            ``"delta"``, ``"update"``, ``"eta"``, ``"accepted"`` and
            ``"method"``.  ``"accepted"`` is ``True`` only for a
            step that passes the line search. A gradient step records ``False``.  ``"method"`` records, for each
            iteration, the method that produced the AI step, either
            ``"cform"`` or ``"marginal"``.
            The response ``y`` and design ``x`` are stored on the instance and
            are reused by the post-estimation methods (:meth:`blue`,
            :meth:`blup`, :meth:`predict`, :meth:`residual`, :meth:`loglik`,
            and the covariance methods) when called without them.
        """
        eta = eta_max
        free_params = self.V.build_params(init_values, include_fixed=False, trans=False).detach()
        y = y.to(device=free_params.device, dtype=free_params.dtype)
        x = x.to(device=free_params.device, dtype=free_params.dtype)
        self._y = y.detach()
        self._x = x.detach()

        if isinstance(self.method, Marginal):
            self.method.reset()
        elif self._marginal is not None:
            self._marginal.reset()

        self.history = {"free_params": [], "loglik": [], "score": [], "ai": [], "delta": [], "update": [], "eta": [], "accepted": [], "method": []}
        self.check_update = check_update
        self.check_loglik = check_loglik
        self.tol_update = tol_update
        self.tol_loglik = tol_loglik

        start_time = time.perf_counter()

        with torch.no_grad():
            for i in range(max_iter):
                score, ai, ll, ai_method = self.ai_step(y, x, free_params, require_loglik=True)

                delta = torch.linalg.lstsq(ai, score.unsqueeze(-1)).solution.squeeze(-1)

                theta_old = free_params
                eta_i = eta
                accepted = False

                for _ in range(armijo_trials):
                    if eta_i < eta_min:
                        break

                    theta_new, _ = self.update(theta_old, delta, eta_i, lb, ub)

                    if not torch.isfinite(theta_new).all():
                        eta_i *= eta_shrink
                        continue

                    try:
                        ll_new, _ = self.loglik(y, x, theta_new)
                    except RuntimeError:
                        eta_i *= eta_shrink
                        continue

                    threshold = ll + armijo_c * eta_i * torch.dot(score, delta) - armijo_slack * torch.clamp(torch.abs(ll), min=1.0)
                    if torch.isfinite(ll_new) and ll_new >= threshold:
                        accepted = True
                        break

                    eta_i *= eta_shrink

                if not accepted:
                    grad = score / torch.clamp(torch.linalg.vector_norm(score), min=1.0)
                    theta_new, step = self.update(theta_old, grad, fallback_eta, lb, ub)
                    free_params = theta_new
                    ll_new, _ = self.loglik(y, x, free_params)
                    eta_used = float(fallback_eta)
                    eta = eta_max
                else:
                    step = theta_new - theta_old
                    free_params = theta_new
                    eta_used = float(eta_i)
                    eta = eta_max

                self.history["free_params"].append(free_params)
                self.history["loglik"].append(ll_new)
                self.history["score"].append(score)
                self.history["ai"].append(ai)
                self.history["delta"].append(delta)
                self.history["update"].append(step)
                self.history["eta"].append(eta_used)
                self.history["accepted"].append(accepted)
                self.history["method"].append(ai_method)

                if verbose > 0:
                    print(
                        f"[{i + 1:3d}] \u2225\u2207\u2225: "
                        f"{torch.norm(score):12.4f}, \u2225\u0394\u2225: "
                        f"{torch.norm(delta):6.4f}, \u03B7: {eta_used:.2f}, "
                        f"\u2225\u0394\u1D9C\u2225: {torch.norm(step):6.4f}, "
                        f"accepted: {str(accepted):<5}, log \U0001D4DB: {ll_new:8.4f}"
                    )

                if self.is_converged():
                    if verbose > 0:
                        print(
                            "\n[\u2207: score, \u0394: \U0001D409\u207B\u00B9\u2207, "
                            "\u03B7: step length, \u0394\u1D9C: "
                            "clip(\U0001D6C9 + \u03B7\u0394, lb, ub) - \U0001D6C9, "
                            "\U0001D4DB: restricted likelihood]"
                        )
                        print(
                            f"\n\u2713 Converged at iteration {i + 1}, total time: "
                            f"{time.perf_counter() - start_time:.2f}s\n"
                        )
                    break
            else:
                if verbose > 0:
                    print(
                        f"Reached maximum iterations ({max_iter}), total time: "
                        f"{time.perf_counter() - start_time:.2f}s"
                    )

        return self.V.free_param_names, free_params
