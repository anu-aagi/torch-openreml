# Test Plan: `torch_openreml.covariance.known_matrix`

## 1. Overview

`torch_openreml/covariance/known_matrix.py` defines `KnownMatrix`, a
`Matrix` subclass wrapping a user-supplied tensor as a fixed covariance
matrix. It has no parameters, returns a cast copy of the tensor from
`__call__`, and caches `torch.linalg.inv` at construction for square,
non-singular inputs so that `manual_inverse` is cheap.

It is the fixed-covariance escape hatch used by `MixedModelREML` (via
`KnownMatrix` inside the marginal covariance) and by examples that hold the
residual or random-effect covariance fixed.

Covered by `tests/covariance/test_known_matrix.py`.

## 2. Behaviour inventory

### Construction

- Accepts any 2-D `torch.Tensor`; keeps a reference (`matrix` property).
- `shape` is the tensor's shape as a tuple.
- Empty parameter surface: `param_specs == {}`, all name/index lists empty,
  `num_params == 0`.
- Rejects non-tensors with `TypeError`, non-2-D tensors with `ValueError`,
  and a missing argument with `TypeError`.

### `__call__(free_params=None)`

- Returns `self._matrix.to(device, dtype).clone()`: equal values, a distinct
  tensor, rectangular shapes supported, source untouched by mutation.
- Accepts `None`, an empty 1-D tensor, `{}`, and the `free_params` keyword.
- Rejects non-empty tensors (`ValueError`, "length 0"), non-empty dicts
  (`ValueError`, "Unexpected free parameters"), non-tensors (`TypeError`),
  non-1-D tensors (`ValueError`), and unknown keywords (`TypeError`).
- dtype follows the input tensor (including integer dtypes); device follows
  the input when present, otherwise the Torch default. Defaults are resolved
  at call time, not construction time.

### `build_params`

- Returns an empty tensor / empty dict; `include_fixed` and `trans` do not
  change that; `out_format` is validated.

### Gradients

- `grad`/`auto_grad` return `(None, [])`; `manual_grad` raises
  `NotImplementedError`; `grad_mode="manual"` raises; an unknown mode raises
  `RuntimeError`; `trans_grad` is empty.

### Intermediates

- `get_intermediates` is always `None`; `set_intermediates` is a no-op;
  both validate their parameter argument.

### `manual_inverse(free_params=None)`

- Matches `torch.linalg.inv` for square non-singular matrices (including
  1×1 and the identity), satisfies `V @ V⁻¹ = I`, and keeps symmetry.
- Raises `NotImplementedError` for rectangular, singular and all-zero
  matrices.
- Casts to the input dtype/device and returns a fresh copy per call.

### `manual_cholesky(free_params=None)`

The factor is computed once at construction, when the matrix is square and
positive definite, and the accessor only casts and clones it.

- Agrees with `torch.linalg.cholesky` applied to `__call__`, for the 2×2
  fixture and for a larger 3×3 square input.
- Lower triangular with a positive diagonal, of the matrix's shape, and
  `L @ L^T` reconstructs the stored matrix.
- The factor is a construction-time product: re-factorising at call time is
  a regression, pinned by monkeypatching `torch.linalg.cholesky` to fail
  while the stored factor is still returned.
- Returns a fresh copy per call, so mutating the result leaves later calls
  untouched.
- Raises `NotImplementedError` for non-positive-definite, singular and
  non-square matrices; an indefinite matrix that is still invertible has a
  `manual_inverse` but no factor.
- dtype follows the empty parameter tensor — the Torch default dtype when it
  is omitted, an explicit `float64`, and a `float32` request against a
  `float64` matrix — and device follows the same channel.
- Accepts the empty parameter surface in every form (`None`, an empty
  tensor, `{}`), and rejects a non-empty tensor with the shared
  `"length 0"` `ValueError`.

## 3. How to test

- Arrange → Act → Assert, grouped by concern: construction, call values,
  dtype/device, validation, `build_params`, gradients, cache, inverse, repr.
- Compare values with `torch.equal` for exact casts and `torch.allclose` for
  inverses; assert copy semantics with `is not` plus mutation of the result.
- Device tests use MPS when available and otherwise call
  `pytest.skip("no accelerator available")`.
- Dtype tests pass an empty tensor of the target dtype; default-dtype tests
  temporarily change `torch.set_default_dtype` and restore it in `finally`.

The class added for the precomputed factor is excerpted below, with the
remaining test methods listed after it:

```python
def _known():
    return torch.tensor([[2.0, 0.5], [0.5, 1.0]])


class TestKnownMatrixManualCholesky:
    """Tests for the Cholesky factor precomputed at construction."""

    def test_manual_cholesky_matches_linalg(self):
        matrix = _known()
        mat = KnownMatrix(matrix)
        factor = mat.manual_cholesky()
        assert factor.shape == (2, 2)
        assert torch.allclose(factor, torch.linalg.cholesky(matrix), atol=1e-6)

    def test_manual_cholesky_is_lower_triangular_with_positive_diagonal(self):
        mat = KnownMatrix(_known())
        factor = mat.manual_cholesky()
        assert torch.allclose(factor, torch.tril(factor))
        assert torch.all(factor.diagonal() > 0)

    def test_manual_cholesky_is_computed_once_at_construction(self, monkeypatch):
        matrix = _known()
        mat = KnownMatrix(matrix)
        expected = torch.linalg.cholesky(matrix)

        def _fail(*args, **kwargs):
            raise AssertionError("manual_cholesky factorised the known matrix again")

        monkeypatch.setattr(torch.linalg, "cholesky", _fail)
        assert torch.allclose(mat.manual_cholesky(), expected, atol=1e-6)

    def test_manual_cholesky_raises_for_non_positive_definite(self):
        mat = KnownMatrix(torch.tensor([[1.0, 2.0], [2.0, 1.0]]))
        with pytest.raises(NotImplementedError, match="positive definite"):
            mat.manual_cholesky()
```

The remaining tests in the class are:

- `test_manual_cholesky_reconstructs_the_matrix`
- `test_manual_cholesky_square_matrix_other_than_two_by_two`
- `test_manual_cholesky_returns_a_copy`
- `test_manual_cholesky_raises_for_singular`
- `test_manual_cholesky_raises_for_non_square`
- `test_indefinite_but_invertible_still_has_an_inverse_but_no_factor`
- `test_manual_cholesky_follows_the_default_dtype_without_params`
- `test_manual_cholesky_follows_an_explicit_float64_tensor`
- `test_manual_cholesky_follows_the_input_dtype`
- `test_manual_cholesky_accepts_empty_free_params_of_every_form`
- `test_manual_cholesky_rejects_non_empty_free_params`

## 4. Key risks

- **Aliasing**: `__call__` must clone, or a caller mutating the returned
  covariance would corrupt the known matrix (and the cached inverse).
- **Stale cache**: the inverse is computed once at construction. This is
  intentional, but it means the tensor must be treated as immutable; the tests
  pin the precomputation and the supported shapes.
- **Inverse availability**: rectangular and singular inputs must raise the
  documented `NotImplementedError` rather than a raw `RuntimeError` from
  `torch.linalg.inv`.
- **dtype/device resolution**: a known matrix has no parameters, so the empty
  parameter tensor is the only dtype/device channel; it must be followed, not
  ignored, and defaults must be resolved lazily.
- **Validation messages**: `build_params` is shared with every `Matrix`, so
  the empty-surface error paths must stay consistent with `IdentityMatrix`.
- **Only the lower triangle is read**: the factor is
  `torch.linalg.cholesky(matrix)`, computed once at construction, and that
  routine reads only the lower triangle. A non-symmetric input therefore
  produces the factor of `tril(K) + tril(K, -1)^T`, not of `K`, so `L L^T`
  silently disagrees with the stored matrix instead of raising. The tests pin
  the square, positive-definite path against `torch.linalg.cholesky` on
  symmetric inputs; a maintainer adding an asymmetric fixture must either
  symmetrise it first or expect the mismatch.

## 5. Expected Test Count Summary

| Category | Tests |
|---|---|
| Construction and parameter surface | 16 |
| `__call__` values and copy semantics | 11 |
| dtype and device | 13 |
| Free-parameter validation | 14 |
| `build_params` | 9 |
| Gradients | 14 |
| Intermediates | 7 |
| `manual_inverse` | 14 |
| `manual_cholesky` | 15 |
| Repr | 2 |
| **Total** | **115** |
