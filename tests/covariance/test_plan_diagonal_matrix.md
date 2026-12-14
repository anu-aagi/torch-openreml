# Module Test Plan

## 1. Overview

**Module Name:** `torch_openreml.covariance.diagonal_matrix`
**Purpose of Module:**
Provides a diagonal covariance matrix `V = diag(σ²₀, ..., σ²_{n-1})` with one variance parameter per diagonal entry. Each parameter is independently transformable, allowing heterogeneous variances across observations.

**Classes Covered:**

- `DiagonalMatrix` — diagonal covariance `V = diag(σ²)`

**Testing Goal:**
Ensure correct diagonal construction, independent parameter handling (including mixed free/fixed), and correct gradient structure (non-zero only at `grad[i, i, i]`). This is the first Matrix subclass with multiple independently-named parameters and mixed free/fixed configurations.

---

## 2. Testing Scope

### 2.1 What Needs to Be Tested

#### A. Class-Level Behavior

- Constructor requires `n`, optional `param_specs`
- Default param_specs: `n` free params `"sigma^2_0"` ... `"sigma^2_{n-1}"`, each with `TransformExpPow2()`, default `[0.0]`
- Instance is a subclass of `Matrix`
- Shape is `(n, n)`
- `num_params` = `n`, `num_free_params` = `n` (default)
- `n` also accepts a list, a tuple or a `pandas.Series` of levels: the dimension is the number of distinct elements (`n_distinct`), so `DiagonalMatrix(["a", "b", "a"])` is `DiagonalMatrix(2)`. An empty sequence resolves to `0` and is rejected by the shape check. The resolved matrix matches the integer form in shape, parameter names and `__call__` values
- `num_params` = 0 for `n=0` (edge case, if allowed)
- Custom param_specs accepted

#### B. `__call__(free_params)` Behavior

- Returns `diag(σ²)` — all off-diagonal entries are zero
- Each diagonal entry reflects its corresponding transformed parameter
- Default transform `TransformExpPow2` ensures all σ² > 0
- Works with `n=1` (single element matrix)
- Works with different `n` values (2, 3, 5)
- Matrix is symmetric (diagonal, so trivially)
- Preserves dtype/device from free_params

#### C. `manual_grad(free_params)` Behavior

- Returns gradient of shape `(num_free_params, n, n)` and matching param names
- Non-zero only at `grad[i, i, i]` where `i` indexes free params
- Value at `grad[i, i, i]` = `trans_grad(free_params)[i]`
- Handles all-free case correctly
- Handles mixed free/fixed case — only free param slices have non-zero entries
- Handles all-fixed case: returns `(None, [])`
- Agrees with `auto_grad`

#### D. Mixed Free/Fixed Parameters

- Some params fixed, some free
- `num_free_params < n`, `num_fixed_params > 0`
- `free_param_index` correctly identifies which are free
- `__call__` uses fixed defaults for fixed params, transformed free params for free ones
- `grad` correctly only returns slices for free params

#### E. Fixed Parameter Values

- Fixed params use their `default` value (transformed)
- `build_params` with `include_fixed=True` includes fixed defaults

#### F. Custom param_specs

- Custom transforms per diagonal entry
- Custom default values
- Custom parameter names
- Non-uniform transforms across entries (e.g., entry 0 uses `TransformExp`, entry 1 uses `TransformExpPow2`)

#### G. `build_params` Integration

- Merges free + fixed params correctly
- Transforms applied correctly
- Tensor and dict output formats

#### H. Removed REML interface

The old `map_theta_to_v` / `map_theta_to_dv` methods no longer exist; `__call__` and `grad()` are the interface.

#### I. `manual_inverse(free_params)`

`DiagonalMatrix` overrides the raising base with the closed form `V⁻¹ = diag(1 / σ²)`. Inverting a diagonal matrix is a reciprocal, so the generic build-then-invert path is pure overhead. The override must be indistinguishable from a numeric inversion of the matrix it inverts.

- Agrees with `torch.linalg.inv(mat(free_params))`, and with the explicit closed form `diag(exp(-2θ))` for the default transform
- Off-diagonal entries are exactly zero, as in `__call__`
- `mat(free_params) @ mat.manual_inverse(free_params)` is the identity
- Works with `n=1`
- The argument contract is the one `__call__` already promises, and it is not bypassed by the override: `None` means the defaults, a dict of free parameters means the same as the flat tensor, and a non-tensor, a wrong-length vector and a bad dict each raise from `build_params`
- Mixed free/fixed configuration: the fixed entry inverts from its own transformed default and lands on its own diagonal position, so the reciprocal is not applied positionally to the free parameters alone
- dtype follows the input
- The output stays attached to `free_params`, and its gradient equals the gradient of `torch.linalg.inv(mat(free_params))` — the closed form must be the derivative of the same function, not merely equal to it in value

#### J. `manual_cholesky(free_params)`

`DiagonalMatrix` overrides the raising base with the closed form `L = diag(σ_0, ..., σ_{n-1})`, where `σ_i = √(σ²_i)`. The parameters are variances, so the factor carries their square roots entry by entry, and factoring a diagonal matrix numerically is pure overhead. The override must be indistinguishable from a numeric factorisation of the matrix it factors.

- Agrees with `torch.linalg.cholesky(mat(free_params))` and with the explicit closed form `diag(sqrt(build_params(free_params)))`
- The result is diagonal with a positive diagonal made of the per-entry square roots; every off-diagonal entry is exactly zero, as in `__call__`
- `L @ L.T` reconstructs `mat(free_params)`
- `n = 1`, where the result is the `1 x 1` square root of the single variance
- Mixed free/fixed configuration: the fixed entry contributes `√(its own transformed default)` at its own diagonal position, so the square root is not applied positionally to the free parameters alone
- The factor is never produced by `torch.linalg.cholesky` at call time: the monkeypatched test pins that the closed form, not a dense factorisation, is what runs
- dtype follows the input
- The argument contract is the one `__call__` already promises, and it is not bypassed by the override: `None` means the defaults, a dict of free parameters means the same as the flat tensor, and a non-tensor, a wrong-length vector and a bad dict each raise from `build_params`
- The output stays attached to `free_params`, and its gradient equals the gradient of `torch.linalg.cholesky(mat(free_params))` — the closed form must be the derivative of the same function, not merely equal to it in value

---

## 3. How to Test

### 3.1 Unit Testing Strategy

- Start with all-free (default) configuration — simplest case
- Then test mixed free/fixed — critical for the `manual_grad` mask logic
- Compare `manual_grad` vs `auto_grad` numerically
- Test small `n` (2, 3) for easy verification of specific entries
- Custom param_specs with non-uniform transforms

### 3.2 Test Structure

Each test should follow **Arrange → Act → Assert**.

Example structure:

```python
import torch
import pytest
from torch_openreml.covariance import DiagonalMatrix
from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformExpPow2, TransformExp


class TestDiagonalMatrix:
    """Tests for the diagonal covariance matrix."""

    def test_constructor(self):
        mat = DiagonalMatrix(3)
        assert isinstance(mat, Matrix)

    def test_shape(self):
        mat = DiagonalMatrix(3)
        assert mat.shape == (3, 3)

    def test_default_params(self):
        mat = DiagonalMatrix(3)
        assert mat.num_params == 3
        assert mat.num_free_params == 3
        assert mat.num_fixed_params == 0
        assert mat.param_names == ["sigma^2_0", "sigma^2_1", "sigma^2_2"]
        assert mat.free_param_names == ["sigma^2_0", "sigma^2_1", "sigma^2_2"]

    def test_all_fixed_param_config(self):
        mat = DiagonalMatrix(3, param_specs={
            f"sigma^2_{i}": {
                "fixed": True,
                "default": torch.tensor([float(i)]),
                "trans": TransformExpPow2(),
            } for i in range(3)
        })
        assert mat.num_free_params == 0
        assert mat.num_fixed_params == 3
        assert mat.free_param_names == []

    def test_call_diagonal(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        result = mat(free_params)
        # TransformExpPow2 applied: e^(2*x_i)
        expected_diag = torch.exp(2.0 * free_params)
        assert torch.allclose(result.diag(), expected_diag)

    def test_call_off_diagonal_zero(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        result = mat(free_params)
        n = 3
        off_diag = result[~torch.eye(n, dtype=torch.bool)]
        assert (off_diag == 0.0).all()

    def test_call_symmetric(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert torch.equal(mat(free_params), mat(free_params).T)

    def test_call_positive_variances(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([-5.0, -10.0, 0.0])
        result = mat(free_params)
        assert (result.diag() > 0).all()

    def test_call_n1(self):
        mat = DiagonalMatrix(1)
        free_params = torch.tensor([0.0])
        result = mat(free_params)
        assert result.shape == (1, 1)

    @pytest.mark.parametrize("n", [2, 3, 5])
    def test_call_shape_correct(self, n):
        mat = DiagonalMatrix(n)
        free_params = torch.zeros(n)
        assert mat(free_params).shape == (n, n)

    def test_manual_grad_shape(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        grad, grad_names = mat.manual_grad(free_params)
        assert grad.shape == (3, 3, 3)
        assert grad_names == ["sigma^2_0", "sigma^2_1", "sigma^2_2"]

    def test_manual_grad_nonzero_only_at_iii(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        grad, _ = mat.manual_grad(free_params)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    if i == j == k:
                        assert grad[i, j, k] != 0.0
                    else:
                        assert grad[i, j, k] == 0.0

    def test_manual_grad_vs_auto_grad(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.1, 0.2, 0.3])
        manual, names_m = mat.manual_grad(free_params)
        auto, names_a = mat.auto_grad(free_params)
        assert torch.allclose(manual, auto)
        assert names_m == names_a

    def test_grad_dispatches_to_manual(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.1, 0.2, 0.3])
        grad_default, _ = mat.grad(free_params)
        grad_manual, _ = mat.manual_grad(free_params)
        assert torch.allclose(grad_default, grad_manual)

    def test_manual_grad_all_fixed(self):
        mat = DiagonalMatrix(3, param_specs={
            f"sigma^2_{i}": {
                "fixed": True,
                "default": torch.tensor([0.0]),
                "trans": TransformExpPow2(),
            } for i in range(3)
        })
        grad, grad_names = mat.manual_grad(torch.tensor([]))
        assert grad is None
        assert grad_names == []

    def test_mixed_free_fixed_call(self):
        mat = DiagonalMatrix(3, param_specs={
            "sigma^2_0": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
            "sigma^2_1": {"fixed": True, "default": torch.tensor([1.0]), "trans": TransformExpPow2()},
            "sigma^2_2": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
        })
        free_params = torch.tensor([0.0, 0.0])
        result = mat(free_params)
        assert torch.allclose(result.diag()[0], torch.tensor(1.0))       # e^(2*0)
        assert torch.allclose(result.diag()[1], torch.exp(torch.tensor(2.0)))  # fixed, default=1.0
        assert torch.allclose(result.diag()[2], torch.tensor(1.0))       # e^(2*0)

    def test_mixed_free_fixed_param_properties(self):
        mat = DiagonalMatrix(3, param_specs={
            "sigma^2_0": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
            "sigma^2_1": {"fixed": True, "default": torch.tensor([1.0]), "trans": TransformExpPow2()},
            "sigma^2_2": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
        })
        assert mat.num_params == 3
        assert mat.num_free_params == 2
        assert mat.num_fixed_params == 1
        assert mat.free_param_names == ["sigma^2_0", "sigma^2_2"]
        assert mat.fixed_param_names == ["sigma^2_1"]
        assert mat.free_param_index == [0, 2]

    def test_custom_transforms(self):
        mat = DiagonalMatrix(2, param_specs={
            "sigma^2_0": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExp()},
            "sigma^2_1": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
        })
        free_params = torch.tensor([1.0, 1.0])
        result = mat(free_params)
        assert torch.allclose(result.diag()[0], torch.exp(torch.tensor(1.0)))
        assert torch.allclose(result.diag()[1], torch.exp(torch.tensor(2.0)))

    def test_build_params_tensor(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        built = mat.build_params(free_params)
        assert built.numel() == 3
        assert (built > 0).all()

    def test_build_params_dict(self):
        mat = DiagonalMatrix(2)
        free_params = torch.tensor([0.0, 0.5])
        result = mat.build_params(free_params, out_format="dict")
        assert "sigma^2_0" in result
        assert "sigma^2_1" in result

    def test_dtype_float32(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
        assert mat(free_params).dtype == torch.float32

    def test_dtype_float64(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        assert mat(free_params).dtype == torch.float64

    def test_manual_inverse_matches_inverse_of_call(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert torch.allclose(mat.manual_inverse(free_params), torch.linalg.inv(mat(free_params)))

    def test_manual_inverse_is_reciprocal_diagonal(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert torch.allclose(mat.manual_inverse(free_params).diag(), torch.exp(-2.0 * free_params))

    def test_manual_inverse_product_with_matrix_is_identity(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert torch.allclose(mat(free_params) @ mat.manual_inverse(free_params), torch.eye(3), atol=1e-6)

    def test_manual_inverse_mixed_free_fixed(self):
        mat = DiagonalMatrix(3, param_specs={
            "sigma^2_0": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
            "sigma^2_1": {"fixed": True, "default": torch.tensor([1.0]), "trans": TransformExpPow2()},
            "sigma^2_2": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
        })
        free_params = torch.tensor([0.0, 0.0])
        assert torch.allclose(mat.manual_inverse(free_params).diag(), torch.tensor([1.0, torch.exp(torch.tensor(-2.0)), 1.0]))
        assert torch.allclose(mat.manual_inverse(free_params), torch.linalg.inv(mat(free_params)))

    def test_manual_inverse_gradient_matches_autograd_of_inverse_of_call(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
        mat.manual_inverse(free_params).sum().backward()
        closed_form_grad = free_params.grad.clone()
        free_params.grad = None
        torch.linalg.inv(mat(free_params)).sum().backward()
        assert torch.allclose(closed_form_grad, free_params.grad, atol=1e-6)

    def test_repr(self):
        mat = DiagonalMatrix(3)
        r = repr(mat)
        assert "DiagonalMatrix" in r
```

The class added for the closed-form factor is excerpted below, with the remaining test methods listed after it:

```python
class TestDiagonalMatrixManualCholesky:
    """Tests for the closed-form Cholesky factor of the diagonal matrix."""

    def test_manual_cholesky_matches_linalg(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        factor = mat.manual_cholesky(free_params)
        assert factor.shape == (3, 3)
        assert torch.allclose(factor, torch.linalg.cholesky(mat(free_params)), atol=1e-6)

    def test_manual_cholesky_is_diag_of_square_roots(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        sigma2 = mat.build_params(free_params)
        factor = mat.manual_cholesky(free_params)
        assert torch.allclose(factor, torch.diag(torch.sqrt(sigma2)), atol=1e-6)

    def test_manual_cholesky_n1(self):
        mat = DiagonalMatrix(1)
        free_params = torch.tensor([0.5])
        sigma2 = mat.build_params(free_params)
        factor = mat.manual_cholesky(free_params)
        assert factor.shape == (1, 1)
        assert torch.allclose(factor, torch.sqrt(sigma2).reshape(1, 1), atol=1e-6)

    def test_manual_cholesky_mixed_free_and_fixed(self):
        specs = {k: dict(v) for k, v in DiagonalMatrix(3).param_specs.items()}
        specs["sigma^2_1"]["fixed"] = True
        specs["sigma^2_1"]["default"] = torch.tensor([0.5])
        mat = DiagonalMatrix(3, param_specs=specs)
        free_params = torch.tensor([0.0, 0.0])
        factor = mat.manual_cholesky(free_params)
        assert torch.allclose(factor.diagonal(), torch.tensor([0.0, 0.5, 0.0]).exp(), atol=1e-6)
```

The remaining tests in the class are:

- `test_manual_cholesky_has_positive_diagonal`
- `test_manual_cholesky_reconstructs_the_covariance`
- `test_manual_cholesky_does_not_factorise_densely`
- `test_manual_cholesky_dtype_float64`
- `test_manual_cholesky_uses_default_free_params`
- `test_manual_cholesky_accepts_dict_of_free_params`
- `test_manual_cholesky_gradients_flow_to_free_params`
- `test_manual_cholesky_gradient_matches_autograd_of_factor_of_call`
- `test_manual_cholesky_validation_is_not_bypassed`

### 3.3 Test Execution

Do not need to execute.

---

## 4. Key Risks / Notes

- **`manual_grad` mask logic**: The current implementation uses `mask = torch.ones(...)` then redundantly sets `mask[self.free_param_index] = True`. This means `idx` always includes ALL indices (even fixed ones). When `num_free_params < n`, the assignment `grad[idx, idx, idx] = self.trans_grad(free_params)` will have a shape mismatch (LHS uses `n` positions, RHS has `num_free_params` values). The mixed free/fixed grad test is expected to catch this likely bug. The intent was likely `mask = torch.zeros(...)` (not `ones`).
- **grad shape convention**: The gradient is returned as `(num_free_params, n, n)`. Because the default has all params free, `num_free_params == n`, and the shape is `(n, n, n)`. With mixed free/fixed, the first dimension shrinks.
- **Independent parameters**: Unlike `ScalarMatrix` where one param affects all diagonal entries, each `DiagonalMatrix` param affects exactly one entry. This makes the gradient tensor "sparse" — only `grad[k, k, k]` is non-zero for the k-th free parameter.
- **`manual_inverse` is an override, and it does not use the intermediate cache**: `DiagonalMatrix.manual_inverse` reads `build_params` directly, so unlike `EquicorrelationMatrix` and `CompoundSymmetricMatrix` its correctness does not depend on the cache path. The mixed free/fixed test is the load-bearing one for the override: a closed form that reciprocated the free parameters into the first `num_free_params` diagonal slots would pass every all-free test and fail that one.
- **The square root is per entry, and the fixed entry has its own slot**: `manual_cholesky` reads `build_params`, which interleaves free and fixed values in parameter order, so the fixed default must land on diagonal position 1 rather than after the free entries. A closed form that took `sqrt(free_params)` and wrote it into the leading `num_free_params` diagonal slots would pass every all-free test and fail `test_manual_cholesky_mixed_free_and_fixed`.

---

## 5. Expected Test Count Summary

| Category | Tests |
|---|---|
| Constructor & class attributes | 6 |
| `__call__` correctness & properties | 8 |
| `manual_grad` & `grad` | 5 |
| Mixed free/fixed config | 3 |
| Custom transforms | 1 |
| `build_params` | 2 |
| dtype | 2 |
| `manual_inverse` | 12 |
| `manual_cholesky` | 13 |
| repr | 1 |
| **Total** | **53** |
