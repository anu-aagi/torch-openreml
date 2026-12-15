# Test Plan: `torch_openreml.covariance.module_matrix`

## 1. Overview

`torch_openreml/covariance/module_matrix.py` defines `ModuleMatrix`, a
`Matrix` whose parameters are the flattened parameters of a wrapped
`torch.nn.Module`. It evaluates the module functionally with
`torch.func.functional_call`, so automatic differentiation through `grad()`
works, and exposes the module's current weights as parameter defaults. The
module's forward output is used directly as the matrix. Parameter
specifications can be overridden at construction through the conventional
`param_specs` argument, and fitted values can be written back to the module
through `load_state_dict()`.

Covered by `tests/covariance/test_module_matrix.py`.

## 2. Behaviour inventory

### Construction and parameter flattening

- `module` must be a `torch.nn.Module`; other values raise `TypeError`.
- The module's forward output is used directly as the matrix; a non-tensor
  output raises `TypeError` when the matrix is called.
- Flattened parameter names follow `named_parameters()` order, row-major per
  parameter (`name.i`), and each parameter's entries occupy a contiguous slice
  in that order.
- Free-parameter values captured at construction live in the parameter-spec
  defaults; `build_params(include_fixed=False, trans=False)` reconstructs them
  on demand and is unaffected by later module mutation or caller mutation of a
  returned tensor.
- `param_specs` accepts overrides keyed by flattened parameter name (one
  scalar entry per key, e.g. `"bias.0"`), with any of `fixed`, `default`, and
  `trans`; omitted fields keep the module-derived specifications. Unknown
  names raise `ValueError`.

### Evaluation and outputs

- With no free parameters, `__call__` evaluates using module defaults.
- `__call__` returns the module forward result directly as the matrix, cast to
  the resolved dtype/device; a non-tensor module output raises `TypeError`.

### Gradients

- With identity transforms, `grad(theta)` returns the full Jacobian and
  parameter names; it matches central finite differences for a smooth network.
- Shared/tied parameters count once in `theta` (`named_parameters()`
  deduplicates) but all aliased paths receive the same tensor view during
  `functional_call`, so gradients flow through every use.
- Fixed entries stay at their defaults while free entries remain trainable.

### State conversion and write-back

- `load_state_dict(theta)` writes free values plus fixed defaults back into the
  module; `load_state_dict()` restores defaults.
- `load_state_dict` also accepts a module state-dict-shaped mapping.
- Integrated with `MixedModelREML.optimize`, callers select this matrix's
  parameter slice from the full parameter vector and pass it to
  `load_state_dict`.

### dtype/device and empty parameters

- Dtype and device resolve from `free_params` when supplied, otherwise from the
  module parameter defaults (or PyTorch defaults when there are no parameters).
- Registered buffers and tensor leaves in inputs/forward kwargs are cast to
  follow the resolved dtype/device; the returned matrix is cast to it too.
  Unregistered tensor attributes and tensors explicitly created inside the
  forward are not adapted.
- A module with no parameters has zero free parameters, evaluates from
  buffers/inputs, and `grad()` returns `(None, [])`.

## 3. How to test

- Arrange → Act → Assert, grouped by concern: construction/flattening, outputs,
  `__call__`, gradients, `param_specs` overrides, state conversion, dtype, integration.
- Use tiny deterministic modules that forward matrix outputs (e.g. a
  `LinearCov` subclass of `nn.Linear` returning `diag(exp(...))`, small
  parameter-only matrices, and a smooth two-layer tanh network returning a
  covariance matrix) so expected outputs and finite differences are
  straightforward.
- Compare gradients against central finite differences with `eps=1e-6` in
  float64.
- Use `torch.tensor` values with explicit dtype and compare with `torch.equal`
  or `torch.allclose` as appropriate.
- For write-back, load a value tensor and assert the module's actual parameter
  tensors match.

## 4. Key Risks

- **Functional purity**: `functional_call` must substitute tensor views of
  theta for every parameter path; otherwise gradients silently detach.
- **Tied weights**: parameter deduplication must keep one theta entry while
  substituting all aliases, or shared usage is missed in the forward.
- **Fixed entries**: fixed values must be injected into the full vector while
  only free entries enter theta; an off-by-one parameter slice corrupts modules.
- **Override merge**: `param_specs` must map flattened entries to the right
  derived specs without discarding defaults, transforms, or fixed flags the
  caller did not override.
- **Output semantics**: the module forward must return a tensor used directly
  as the matrix; non-tensor output must raise a clear `TypeError`.
- **Write-back and names**: multi-operand `optimize` tensors contain other
  operands' parameters; suffix matching must reject missing or duplicate
  local parameters rather than selecting the wrong values.
- **Zero/fixed-only parameter surfaces**: empty vectors must still build a
  matrix and report `(None, [])` from `grad()`.

## 5. Expected Test Count Summary

| Category | Tests |
|---|---|
| Construction, flattening, and validation | 3 |
| Module output and validation | 2 |
| `__call__` defaults, inputs, and validation | 3 |
| Gradients (finite difference and tied weights) | 2 |
| Parameter-spec overrides and validation | 4 |
| Load overloads and round-trip | 4 |
| dtype/device adaptation | 4 |
| Zero-parameter module | 1 |
| `MixedModelREML` integration | 1 |
| **Total** | **24** |
