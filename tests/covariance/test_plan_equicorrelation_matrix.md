# Module Test Plan

## 1. Overview

**Module Name:** `torch_openreml.covariance.equicorrelation_matrix`
**Purpose of Module:**
Provides an equicorrelation matrix `V = (1-ρ)I_n + ρ J_n` with a single correlation parameter. The diagonal entries are fixed at 1, and all off-diagonal entries equal ρ. This is the correlation-matrix counterpart of `CompoundSymmetricMatrix` (which additionally has a variance parameter σ²).

**Classes Covered:**

- `EquicorrelationMatrix` — equicorrelation matrix `V = (1-ρ)I_n + ρ J_n`

**Testing Goal:**
Ensure correct construction (unit diagonal, uniform off-diagonal), correlation range enforcement, and single-parameter gradient correctness. This is the simplest Matrix with a single constrained parameter and explicit positive-definiteness bounds.

---

## 2. Testing Scope

### 2.1 What Needs to Be Tested

#### A. Class-Level Behavior

- Constructor requires `n`, optional `param_specs`
- `rho_min = -1/(n-1)` for different n
- Default param_specs: one free param `rho` with transform Chain(Sigmoid, ScaleShift(1-rho_min, rho_min))
- Instance is a subclass of `Matrix`
- Shape is `(n, n)`
- `num_params` = 1, `num_free_params` = 1 (default)
- `n` also accepts a list, a tuple or a `pandas.Series` of levels: the dimension is the number of distinct elements (`n_distinct`), so `EquicorrelationMatrix(["a", "b", "a"])` is `EquicorrelationMatrix(2)`. `rho_min` follows the resolved dimension, and the result matches the integer form in shape, parameter names and `__call__` values. An empty sequence resolves to `0` and is rejected by the `n <= 1` check

#### B. `__call__(free_params)` Behavior

- Returns (1-ρ)I + ρ J
- All diagonal entries equal 1
- All off-diagonal entries equal ρ
- Matrix is symmetric
- For ρ = 0: returns I_n
- For ρ close to 1: all entries ≈ 1
- Default transform enforces ρ ∈ (rho_min, 1)
- Works for different n values (2, 3, 4)
- n=1: trivially [1]

#### C. Correlation Bounds

- ρ ∈ (-1/(n-1), 1) enforced by transform chain
- At free_param → -inf: ρ → rho_min
- At free_param → +inf: ρ → 1 (from below)

#### D. `manual_grad(free_params)` Behavior

- Single gradient slice: `dV/d(rho_free) = (J - I) * trans_grad_rho`
- Shape: `(1, n, n)`
- Diagonal of grad = 0
- Off-diagonal entries all equal (= trans_grad_rho)
- Agrees with `auto_grad`
- Returns `(None, [])` when rho is fixed

#### E. Fixed Parameter

- `rho` fixed: `num_free_params` = 0
- `grad` returns `(None, [])`
- `__call__` uses fixed default value (transformed)

#### F. Intermediate Caching

- Caches I_n, J_n, and the full matrix V
- Cache hit second time for same params
- Cache invalidated by `reset_intermediates`

#### G. Difference from CompoundSymmetricMatrix

- No sigma^2 parameter — diagonal is always 1
- V is cached directly (not assembled from sigma^2 * rho_mat)

#### H. Removed REML interface

The old `map_theta_to_v` / `map_theta_to_dv` methods no longer exist; `__call__` and `grad()` are the interface.

#### I. `manual_inverse(free_params)`

`EquicorrelationMatrix` overrides the raising base with the Sherman-Morrison closed form `I / (1 - ρ) - ρ J / ((1 - ρ)(1 + (n - 1)ρ))`. The matrix is a rank-one update of a scaled identity, so the inverse is one too, and inverting the built `V` numerically would be pure overhead. The override must be indistinguishable from a numeric inversion of the matrix it inverts, and it takes the only branch-free path through the cache.

- Agrees with `torch.linalg.inv(mat(free_params))` at a mid-range ρ, and its diagonal and off-diagonal entries each match the closed form (uniform within the block, as in `V`)
- `mat(free_params) @ mat.manual_inverse(free_params)` is the identity
- ρ = 0 gives the identity, matching the `__call__` test that uses the same `logit` value
- `n = 2`, where `1 + (n - 1)ρ` reduces to `1 + ρ` and the diagonal collapses to `1 / (1 - ρ²)`: both entries match that limit rather than the general formula
- Near `rho_min` (ρ → -1/(n-1), where `V` is singular and the denominator tends to 0), the closed form still matches `torch.linalg.inv` — the cancellation this risks is what the boundary test is for
- The argument contract is the one `__call__` already promises, and it is not bypassed by the override: `None` means the defaults, a dict of free parameters means the same as the flat tensor, and a non-tensor, a wrong-length vector and a bad dict each raise from `build_params`
- A fixed ρ inverts from its transformed default, with an empty `free_params`
- dtype follows the input, and interleaving dtypes across calls does not let a stale cache entry leak through — the cache is keyed on dtype, so a cached float64 `i_n`/`j_n` must not reach a float32 inverse
- The cache path is exercised in both directions: `manual_inverse` after `__call__` reuses the entry without replacing it, and `manual_inverse` alone populates it
- The output stays attached to `free_params`, and its gradient equals the gradient of `torch.linalg.inv(mat(free_params))` — the closed form must be the derivative of the same function, not merely equal to it in value

#### J. `manual_cholesky(free_params)`

`EquicorrelationMatrix` overrides the raising base with the closed form `L_{jj} = d_j`, `L_{ij} = c_j` for `i > j`, where `d_j² = (1 - ρ)(1 + (j - 1)ρ) / (1 + (j - 2)ρ)` and `c_j = (ρ - 1 + d_j²) / d_j`. Each column below the diagonal is constant, so the factor is a full lower triangle whose diagonal runs from 1 toward `√(1 - ρ)`. The override must agree with `torch.linalg.cholesky` of the matrix it factors, and it takes the cache path.

- Agrees with `torch.linalg.cholesky(mat(free_params))`, and `L @ L.T` reconstructs `mat(free_params)`
- The result is lower triangular with a positive diagonal, and every entry below the diagonal in a given column `j` equals `c_j` (constant down the column, unlike the AR(1) factor's lag-dependent entries)
- The diagonal starts at `d_1 = 1` and tends to `√(1 - ρ)` as `j` grows; the last diagonal entry is the one that approaches zero as `ρ → rho_min`
- `ρ = 0` gives the identity, matching the `__call__` test that uses the same `logit` value
- `n = 2` reduces to `[[1, 0], [ρ, √(1 - ρ²)]]`, where `c_1 = ρ`
- Near `rho_min` (`ρ → -1/(n-1)`), the closed form still matches `torch.linalg.cholesky` at a loosened tolerance — the denominator `1 + (j - 2)ρ` and the numerator `1 + (j - 1)ρ` are both small there, so the boundary test is what pins the cancellation
- The factor is never produced by `torch.linalg.cholesky` at call time: the monkeypatched test pins that the closed form, not a dense factorisation, is what runs
- dtype follows the input, and interleaving dtypes across calls does not let a stale cache entry leak through — `manual_cholesky` after a float64 `__call__` with float32 parameters returns float32
- The argument contract is the one `__call__` already promises, and it is not bypassed by the override: `None` means the defaults, a dict of free parameters means the same as the flat tensor, and a non-tensor, a wrong-length vector and a bad dict each raise from `build_params`
- The cache path is exercised in both directions: `manual_cholesky` after `__call__` reuses the entry without replacing it, and `manual_cholesky` alone populates it with `rho`, `i_n`, `j_n` and `v`
- The output stays attached to `free_params`, and its gradient equals the gradient of `torch.linalg.cholesky(mat(free_params))` — the closed form must be the derivative of the same function, not merely equal to it in value

---

## 3. How to Test

### 3.1 Unit Testing Strategy

- Test with small n (2, 3) for easy manual verification
- Use known free_param values for deterministic ρ values
- Compare `manual_grad` vs `auto_grad`
- Verify structure: unit diagonal, uniform off-diagonal

### 3.2 Test Structure

Each test should follow **Arrange → Act → Assert**.

Example structure:

```python
import torch
from math import log
from torch_openreml.covariance import EquicorrelationMatrix
from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import (
    TransformChain,
    TransformScaleShift,
    TransformSigmoid,
)


class TestEquicorrelationMatrix:
    """Tests for the equicorrelation matrix."""

    def test_constructor(self):
        mat = EquicorrelationMatrix(3)
        assert isinstance(mat, Matrix)

    def test_shape(self):
        mat = EquicorrelationMatrix(3)
        assert mat.shape == (3, 3)

    def test_rho_min(self):
        mat = EquicorrelationMatrix(3)
        assert mat.rho_min == -0.5

    def test_rho_min_n2(self):
        mat = EquicorrelationMatrix(2)
        assert mat.rho_min == -1.0

    def test_default_params(self):
        mat = EquicorrelationMatrix(3)
        assert mat.num_params == 1
        assert mat.num_free_params == 1
        assert mat.num_fixed_params == 0

    def test_param_names(self):
        mat = EquicorrelationMatrix(3)
        assert mat.param_names == ["rho"]
        assert mat.free_param_names == ["rho"]

    def test_call_diagonal_is_one(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([1.0])
        result = mat(free_params)
        assert torch.allclose(result.diag(), torch.tensor(1.0))

    def test_call_off_diagonal_uniform(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([1.0])
        result = mat(free_params)
        n = 3
        off_diag = result[~torch.eye(n, dtype=torch.bool)]
        assert (off_diag == off_diag[0]).all()

    def test_call_rho_zero_is_identity(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([0.0])
        result = mat(free_params)
        # sigmoid(0) = 0.5, scale: 0.5*(1-rho_min)+rho_min = 0.5*1.5-0.5 = 0.25
        # Actually rho = 0.25 at free_param=0, not 0.
        # To get rho=0: sigmoid(x) * (1-rho_min) + rho_min = 0 → sigmoid(x) = -rho_min/(1-rho_min)
        # For n=3: sigmoid(x) = 0.5/1.5 = 1/3 → x = logit(1/3) = log(0.5) ≈ -0.693
        x = log(1/3 / (2/3))
        free_params_zero = torch.tensor([x])
        result = mat(free_params_zero)
        assert torch.allclose(result, torch.eye(3))

    def test_call_rho_in_bounds_negative(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([-10.0])
        result = mat(free_params)
        n = 3
        off_diag = result[0, 1]
        assert off_diag > mat.rho_min

    def test_call_rho_in_bounds_positive(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([10.0])
        result = mat(free_params)
        off_diag = result[0, 1]
        assert off_diag < 1.0

    def test_call_symmetric(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([0.5])
        assert torch.equal(mat(free_params), mat(free_params).T)

    def test_call_n1(self):
        mat = EquicorrelationMatrix(1)
        free_params = torch.tensor([0.0])
        result = mat(free_params)
        assert result.shape == (1, 1)
        assert result[0, 0] == 1.0

    def test_manual_grad_shape(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([1.0])
        grad, grad_names = mat.manual_grad(free_params)
        assert grad.shape == (1, 3, 3)
        assert grad_names == ["rho"]

    def test_manual_grad_diagonal_zero(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([1.0])
        grad, _ = mat.manual_grad(free_params)
        assert (grad[0].diag() == 0.0).all()

    def test_manual_grad_off_diagonal_uniform(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([1.0])
        grad, _ = mat.manual_grad(free_params)
        n = 3
        off_diag = grad[0][~torch.eye(n, dtype=torch.bool)]
        assert (off_diag == off_diag[0]).all()

    def test_manual_grad_vs_auto_grad(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([0.2])
        manual, names_m = mat.manual_grad(free_params)
        auto, names_a = mat.auto_grad(free_params)
        assert torch.allclose(manual, auto)
        assert names_m == names_a

    def test_grad_dispatches_to_manual(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([0.2])
        grad_default, _ = mat.grad(free_params)
        grad_manual, _ = mat.manual_grad(free_params)
        assert torch.allclose(grad_default, grad_manual)

    def test_fixed_rho(self):
        mat = EquicorrelationMatrix(3, param_specs={
            "rho": {
                "fixed": True,
                "default": torch.tensor([0.0]),
                "trans": TransformChain([TransformSigmoid(), TransformScaleShift(1.5, -0.5)]),
            }
        })
        assert mat.num_free_params == 0
        assert mat.num_fixed_params == 1
        assert mat.free_param_names == []

    def test_fixed_rho_grad(self):
        mat = EquicorrelationMatrix(3, param_specs={
            "rho": {
                "fixed": True,
                "default": torch.tensor([0.0]),
                "trans": TransformChain([TransformSigmoid(), TransformScaleShift(1.5, -0.5)]),
            }
        })
        grad, grad_names = mat.grad(torch.tensor([]))
        assert grad is None
        assert grad_names == []

    def test_fixed_rho_call(self):
        mat = EquicorrelationMatrix(3, param_specs={
            "rho": {
                "fixed": True,
                "default": torch.tensor([0.0]),
                "trans": TransformChain([TransformSigmoid(), TransformScaleShift(1.5, -0.5)]),
            }
        })
        result = mat(torch.tensor([]))
        assert torch.allclose(result.diag(), torch.tensor(1.0))
        # rho = 0.25 (sigmoid(0)*1.5 - 0.5 = 0.75 - 0.5)
        n = 3
        off_diag = result[~torch.eye(n, dtype=torch.bool)]
        expected_off = 0.25
        assert torch.allclose(off_diag, torch.tensor(expected_off))

    def test_intermediate_cache_hit(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([1.0])
        built = mat.build_params(free_params)
        assert mat.get_intermediates(built) is None
        mat(free_params)
        cache = mat.get_intermediates(built)
        assert cache is not None
        assert "v" in cache
        assert "i_n" in cache

    def test_intermediate_cache_reset(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([1.0])
        built = mat.build_params(free_params)
        mat(free_params)
        assert mat.get_intermediates(built) is not None
        mat.reset_intermediates()
        assert mat.get_intermediates(built) is None

    def test_dtype_float64(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([1.0], dtype=torch.float64)
        assert mat(free_params).dtype == torch.float64

    def test_manual_inverse_matches_inverse_of_call(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([0.6931])
        assert torch.allclose(mat.manual_inverse(free_params), torch.linalg.inv(mat(free_params)))

    def test_manual_inverse_closed_form_structure(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([0.6931])
        rho = mat.build_params(free_params)
        expected_diag = 1 / (1 - rho) - rho / ((1 - rho) * (1 + 2 * rho))
        expected_off = -rho / ((1 - rho) * (1 + 2 * rho))
        result = mat.manual_inverse(free_params)
        n = 3
        off_diag = result[~torch.eye(n, dtype=torch.bool)]
        assert torch.allclose(result.diag(), expected_diag.expand(n))
        assert torch.allclose(off_diag, expected_off.expand_as(off_diag))

    def test_manual_inverse_near_rho_min(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([-6.0])
        rho = mat.build_params(free_params)
        assert rho > mat.rho_min
        assert torch.allclose(mat.manual_inverse(free_params), torch.linalg.inv(mat(free_params)), atol=1e-3)

    def test_manual_inverse_follows_dtype_across_interleaved_calls(self):
        mat = EquicorrelationMatrix(3)
        mat(torch.tensor([0.5], dtype=torch.float64))
        assert mat.manual_inverse(torch.tensor([0.5], dtype=torch.float32)).dtype == torch.float32

    def test_manual_inverse_gradient_matches_autograd_of_inverse_of_call(self):
        mat = EquicorrelationMatrix(3)
        free_params = torch.tensor([0.5], requires_grad=True)
        mat.manual_inverse(free_params).sum().backward()
        closed_form_grad = free_params.grad.clone()
        free_params.grad = None
        mat.reset_intermediates()
        torch.linalg.inv(mat(free_params)).sum().backward()
        assert torch.allclose(closed_form_grad, free_params.grad, atol=1e-6)

    def test_repr(self):
        mat = EquicorrelationMatrix(3)
        r = repr(mat)
        assert "EquicorrelationMatrix" in r
```

The class added for the closed-form factor is excerpted below, with the remaining test methods listed after it:

```python
class TestEquicorrelationMatrixManualCholesky:
    """Tests for the closed-form Cholesky factor of the equicorrelation matrix."""

    n = 5

    def test_manual_cholesky_matches_linalg(self):
        mat = EquicorrelationMatrix(self.n)
        free_params = torch.tensor([0.5])
        factor = mat.manual_cholesky(free_params)
        assert factor.shape == (self.n, self.n)
        assert torch.allclose(factor, torch.linalg.cholesky(mat(free_params)), atol=1e-6)

    def test_manual_cholesky_has_constant_columns_below_the_diagonal(self):
        mat = EquicorrelationMatrix(4)
        factor = mat.manual_cholesky(torch.tensor([0.5]))
        for j in range(3):
            column = factor[j + 1:, j]
            assert torch.allclose(column, column[0].expand_as(column), atol=1e-6)

    def test_manual_cholesky_zero_rho_is_the_identity(self):
        mat = EquicorrelationMatrix(4)
        # rho is a scaled sigmoid; sigmoid(-log(n - 1)) maps to rho = 0.
        free_params = -(torch.tensor(3.0)).log().reshape(1)
        assert mat.build_params(free_params).abs().max() < 1e-6
        assert torch.allclose(mat.manual_cholesky(free_params), torch.eye(4), atol=1e-6)

    def test_manual_cholesky_n2_reduction(self):
        mat = EquicorrelationMatrix(2)
        free_params = torch.tensor([1.0])
        rho = mat.build_params(free_params)
        factor = mat.manual_cholesky(free_params)
        scale = torch.sqrt(1 - rho ** 2)
        assert torch.allclose(factor, torch.tensor([[1.0, 0.0], [rho[0], scale[0]]]), atol=1e-6)
```

The remaining tests in the class are:

- `test_manual_cholesky_is_lower_triangular`
- `test_manual_cholesky_has_positive_diagonal`
- `test_manual_cholesky_reconstructs_the_covariance`
- `test_manual_cholesky_near_rho_min`
- `test_manual_cholesky_does_not_factorise_densely`
- `test_manual_cholesky_dtype_float64`
- `test_manual_cholesky_follows_dtype_across_interleaved_calls`
- `test_manual_cholesky_uses_default_free_params`
- `test_manual_cholesky_accepts_dict_of_free_params`
- `test_manual_cholesky_reads_the_cache_without_repopulating_it`
- `test_manual_cholesky_populates_the_cache_alone`
- `test_manual_cholesky_gradients_flow_to_free_params`
- `test_manual_cholesky_gradient_matches_autograd_of_factor_of_call`
- `test_manual_cholesky_validation_is_not_bypassed`

### 3.3 Test Execution

Do not need to execute.

---

## 4. Key Risks / Notes

- **No variance parameter**: Unlike `CompoundSymmetricMatrix`, this matrix has unit diagonal. It represents a pure correlation structure. The only parameter is ρ.
- **Rho bounds**: Same transform chain as `CompoundSymmetricMatrix.rho` — Sigmoid → ScaleShift(1-rho_min, rho_min). The ρ=0 (identity) test requires computing the correct `logit` value.
- **Gradient simplicity**: `dV/dρ = (J - I) * trans_grad`, which is constant-1 on off-diagonal and 0 on diagonal (before trans_grad scaling). This is the simplest possible gradient structure for a correlation parameter.
- **V in cache**: Unlike `CompoundSymmetricMatrix` which caches intermediate building blocks and assembles V in `__call__`, `EquicorrelationMatrix` caches the full V directly. This means `__call__` is just a cache lookup if the params haven't changed.
- **`manual_inverse` reads `i_n` and `j_n` from the cache**: the closed form is assembled from cached tensors, so it inherits the cache's dtype and device guards. A cache keyed on values alone would return a float64 `i_n` inside a float32 inverse; `test_manual_inverse_follows_dtype_across_interleaved_calls` is the test that would catch that, and it is the reason the interleave is pinned rather than only the single-dtype path.
- **The closed form loses precision as `ρ → rho_min`**: `1 + (n - 1)ρ` is a difference of nearly equal terms there, and `V` becomes singular exactly at `rho_min`. The transform maps an unconstrained θ into the open interval, so `rho_min` is approached but never reached; the boundary test pins a tolerance (`atol=1e-3` at θ = -6) rather than exactness, since the float32 error there is genuinely larger than elsewhere.
- **The diagonal shrinks geometrically and is not `√(1 - ρ)` everywhere**: `d_j²` is 1 at `j = 1` and tends to `(1 - ρ)` at the far end, and the per-column constant `c_j = (ρ - 1 + d_j²) / d_j` is not `ρ`. A factor assembled as `√(1 - ρ) I + c J` — the `n → ∞` limit — would pass a loose tolerance at small `n` but drift as `n` grows. Near `rho_min` the last `d_j` tends to zero, so the division by `d_j` is exactly where the closed form loses positivity; the entry-form and boundary tests are what pin it.

---

## 5. Expected Test Count Summary

| Category | Tests |
|---|---|
| Constructor & class attributes | 8 |
| Param names | 1 |
| `__call__` correctness & structure | 7 |
| `manual_grad` & `grad` | 5 |
| Fixed rho config | 3 |
| Intermediate caching | 2 |
| dtype | 1 |
| repr | 1 |
| `manual_inverse` | 16 |
| `manual_cholesky` | 18 |
| **Total** | **62** |
