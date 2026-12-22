"""Fit Gaussian linear mixed models by restricted maximum likelihood (REML).

Use :func:`lmer` with a formula and a pandas DataFrame. For example,
``lmer("y ~ x + (1 | group)", data)`` fits a common slope for ``x`` and
a separate random intercept for each group. Use :class:`LmerModel`
to inspect the design matrices before fitting.

If you already have PyTorch design matrices or need a custom covariance
structure, use :class:`MixedModelREML` with :mod:`torch_openreml.covariance`.
The functions in :mod:`torch_openreml.post` also work directly with
tensors when the covariance matrices are known."""

from torch_openreml.mixed_model_reml import MixedModelREML
from torch_openreml.post import blue, blup, marginal_predict, marginal_residual, predict, residual, loglik
import torch_openreml.utils
import torch_openreml.covariance
import torch_openreml.example_data

from torch_openreml.formula.lme4 import LmerModel, lmer

__version__ = "1.1.1"
