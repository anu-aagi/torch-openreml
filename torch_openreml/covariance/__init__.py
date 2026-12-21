"""Build design and covariance matrices for linear mixed models.

Use :class:`DummyMatrix` to encode groups. For independent effects, use
:class:`ScalarMatrix` for a shared variance or :class:`DiagonalMatrix` for
a separate variance per effect. Use :class:`KnownMatrix` for fixed values.

Combine matrices with operators such as :class:`Sum` or :class:`BlockDiagonal`.
Call a matrix object to evaluate it as a PyTorch tensor. Its
``free_param_names`` attribute gives the order of the values to pass in."""

from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.identity_matrix import IdentityMatrix
from torch_openreml.covariance.known_matrix import KnownMatrix
from torch_openreml.covariance.scalar_matrix import ScalarMatrix
from torch_openreml.covariance.equal_entry_matrix import EqualEntryMatrix
from torch_openreml.covariance.diagonal_matrix import DiagonalMatrix
from torch_openreml.covariance.equicorrelation_matrix import EquicorrelationMatrix
from torch_openreml.covariance.compound_symmetric_matrix import CompoundSymmetricMatrix
from torch_openreml.covariance.ar1_matrix import AR1Matrix
from torch_openreml.covariance.unconstrained_matrix import UnconstrainedMatrix
from torch_openreml.covariance.lower_triangular_matrix import LowerTriangularMatrix

from torch_openreml.covariance.operator import Operator
from torch_openreml.covariance.operator_sum import Sum
from torch_openreml.covariance.operator_block_diagonal import BlockDiagonal
from torch_openreml.covariance.operator_covariance_propagation import CovariancePropagation
from torch_openreml.covariance.operator_marginal_covariance import MarginalCovariance
from torch_openreml.covariance.operator_kronecker_product import KroneckerProduct
from torch_openreml.covariance.operator_hadamard_product import HadamardProduct
from torch_openreml.covariance.operator_product import Product
from torch_openreml.covariance.operator_transpose import Transpose
from torch_openreml.covariance.operator_gram import Gram
from torch_openreml.covariance.operator_augment import Augment
from torch_openreml.covariance.operator_stack import Stack
from torch_openreml.covariance.operator_inverse import Inverse

from torch_openreml.covariance.dummy_matrix import DummyMatrix

import torch_openreml.covariance.transform

from torch_openreml.covariance.adapter import Adapter
from torch_openreml.covariance.simple_matrix import SimpleMatrix
from torch_openreml.covariance.module_matrix import ModuleMatrix
from torch_openreml.covariance.param import simple_param_specs
