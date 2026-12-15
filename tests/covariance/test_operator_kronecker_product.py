import torch
import math
import pytest
from torch_openreml.covariance import KroneckerProduct, ScalarMatrix, DiagonalMatrix, IdentityMatrix, Sum
from torch_openreml.covariance.matrix import Matrix


class TestKroneckerProduct:
    """Tests for the KroneckerProduct operator."""

    def test_constructor(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(3))
        assert isinstance(op, Matrix)

    def test_constructor_requires_exactly_two(self):
        with pytest.raises(ValueError, match="Two operands"):
            KroneckerProduct(ScalarMatrix(3))

    def test_shape(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(3))
        free_params = torch.tensor([0.0, 0.0])
        result = op(free_params)
        assert result.shape == (6, 6)

    def test_call_identity(self):
        op = KroneckerProduct(a=IdentityMatrix(2), b=IdentityMatrix(3))
        free_params = torch.tensor([])
        result = op(free_params)
        assert torch.equal(result, torch.eye(6))

    def test_call_values(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(3))
        free_params = torch.tensor([0.0, 0.5])
        result = op(free_params)
        expected_a = torch.eye(2)
        expected_b = math.exp(1) * torch.eye(3)
        expected = torch.kron(expected_a, expected_b)
        assert torch.allclose(result, expected)

    def test_param_namespacing(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(3))
        assert op.num_free_params == 2
        assert sorted(op.free_param_names) == ["a/sigma^2", "b/sigma^2"]

    def test_manual_grad_shape(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(3))
        free_params = torch.tensor([0.0, 0.5])
        grad, grad_names = op.manual_grad(free_params)
        assert grad.shape == (2, 6, 6)
        assert grad_names == ["a/sigma^2", "b/sigma^2"]

    def test_manual_grad_a_only(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=IdentityMatrix(3))
        free_params = torch.tensor([0.5])
        grad, grad_names = op.manual_grad(free_params)
        assert grad.shape == (1, 6, 6)
        assert grad_names == ["a/sigma^2"]

    def test_manual_grad_b_only(self):
        op = KroneckerProduct(a=IdentityMatrix(2), b=ScalarMatrix(3))
        free_params = torch.tensor([0.5])
        grad, grad_names = op.manual_grad(free_params)
        assert grad.shape == (1, 6, 6)
        assert grad_names == ["b/sigma^2"]

    def test_manual_grad_a_equals_kron(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=IdentityMatrix(3))
        free_params = torch.tensor([0.5])
        grad_op, _ = op.manual_grad(free_params)
        a = ScalarMatrix(2)
        grad_a, _ = a.manual_grad(torch.tensor([0.5]))
        b = torch.eye(3)
        expected = torch.kron(grad_a, b)
        assert torch.allclose(grad_op, expected)

    def test_manual_grad_b_equals_kron(self):
        op = KroneckerProduct(a=IdentityMatrix(2), b=ScalarMatrix(3))
        free_params = torch.tensor([0.5])
        grad_op, _ = op.manual_grad(free_params)
        a = torch.eye(2)
        b = ScalarMatrix(3)
        grad_b, _ = b.manual_grad(torch.tensor([0.5]))
        expected = torch.kron(a, grad_b)
        assert torch.allclose(grad_op, expected)

    def test_manual_grad_vs_auto_grad(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(3))
        free_params = torch.tensor([0.1, 0.2])
        manual, names_m = op.manual_grad(free_params)
        auto, names_a = op.auto_grad(free_params)
        assert torch.allclose(manual, auto)
        assert names_m == names_a

    def test_all_fixed(self):
        op = KroneckerProduct(a=IdentityMatrix(2), b=IdentityMatrix(3))
        grad, grad_names = op.manual_grad(torch.tensor([]))
        assert grad is None
        assert grad_names == []

    def test_intermediate_cache_hit(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(3))
        free_params = torch.tensor([0.0, 0.0])
        built = op.build_params(free_params)
        assert op.get_intermediates(built) is None
        op(free_params)
        cache = op.get_intermediates(built)
        assert cache is not None
        assert "a" in cache
        assert "b" in cache

    def test_manual_inverse_matches_inverse_of_call(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        assert torch.allclose(op.manual_inverse(free_params), torch.linalg.inv(op(free_params)), atol=1e-6)

    def test_manual_inverse_is_kron_of_operand_inverses(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        expected = torch.kron(ScalarMatrix(2).manual_inverse(free_params[:1]), DiagonalMatrix(2).manual_inverse(free_params[1:]))
        assert torch.allclose(op.manual_inverse(free_params), expected)

    def test_manual_inverse_product_with_call_is_identity(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        assert torch.allclose(op.manual_inverse(free_params) @ op(free_params), torch.eye(4), atol=1e-6)

    def test_manual_inverse_does_not_invert_densely(self, monkeypatch):
        calls = []
        real_inv = torch.linalg.inv

        def counting_inv(a):
            calls.append(a)
            return real_inv(a)

        monkeypatch.setattr(torch.linalg, "inv", counting_inv)
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        op.manual_inverse(torch.tensor([0.5, 0.0, 1.0]))
        assert calls == []

    def test_allow_operand_inverse_fallback_enabled(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(2))
        assert op.allow_operand_inverse_fallback is True

    def test_allow_operand_cholesky_fallback_enabled(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(2))
        assert op.allow_operand_cholesky_fallback is True

    def test_manual_inverse_falls_back_for_unstructured_operand(self, monkeypatch):
        calls = []
        real_inv = torch.linalg.inv

        def counting_inv(a):
            calls.append(a)
            return real_inv(a)

        monkeypatch.setattr(torch.linalg, "inv", counting_inv)
        op = KroneckerProduct(a=ScalarMatrix(2), b=Sum(ScalarMatrix(2), ScalarMatrix(2)))
        free_params = torch.tensor([0.0, 0.0, 0.5])
        inverse = op.manual_inverse(free_params)
        expected = real_inv(op(free_params))
        assert torch.allclose(inverse, expected, atol=1e-6)
        assert len(calls) == 1
        assert calls[0].shape == (2, 2)

    def test_manual_inverse_rectangular_operand_raises(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=torch.ones(2, 3))
        with pytest.raises(NotImplementedError):
            op.manual_inverse(torch.tensor([0.5]))

    def test_manual_inverse_uses_default_free_params(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        assert torch.allclose(op.manual_inverse(), op.manual_inverse(op.free_param_defaults))

    def test_manual_inverse_accepts_dict_of_free_params(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        assert torch.allclose(op.manual_inverse(op._to_free_param_dict(free_params)), op.manual_inverse(free_params))

    def test_manual_inverse_dtype_follows_input(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        assert op.manual_inverse(free_params).dtype == torch.float32
        assert op.manual_inverse(free_params.double()).dtype == torch.float64

    def test_manual_inverse_gradients_flow_to_free_params(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0], requires_grad=True)
        op.manual_inverse(free_params).sum().backward()
        assert free_params.grad is not None
        assert torch.all(free_params.grad != 0.0)

    def test_manual_inverse_gradient_matches_autograd_of_inverse_of_call(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0], requires_grad=True)
        op.manual_inverse(free_params).sum().backward()
        closed_form_grad = free_params.grad.clone()
        free_params.grad = None
        torch.linalg.inv(op(free_params)).sum().backward()
        assert torch.allclose(closed_form_grad, free_params.grad, atol=1e-6)

    def test_manual_inverse_validation_is_not_bypassed(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        with pytest.raises(TypeError, match="Torch tensor"):
            op.manual_inverse([0.5, 0.0, 1.0])
        with pytest.raises(ValueError, match="length 3"):
            op.manual_inverse(torch.tensor([0.5]))
        with pytest.raises(ValueError, match="Missing free parameters"):
            op.manual_inverse({})

    def test_manual_cholesky_matches_linalg(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        assert torch.allclose(op.manual_cholesky(free_params), torch.linalg.cholesky(op(free_params)), atol=1e-6)

    def test_manual_cholesky_is_kron_of_operand_factors(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        expected = torch.kron(ScalarMatrix(2).manual_cholesky(free_params[:1]), DiagonalMatrix(2).manual_cholesky(free_params[1:]))
        assert torch.allclose(op.manual_cholesky(free_params), expected)

    def test_manual_cholesky_reconstruction_with_call(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        factor = op.manual_cholesky(free_params)
        assert torch.allclose(factor @ factor.T, op(free_params), atol=1e-6)

    def test_manual_cholesky_with_tensor_operand(self):
        op = KroneckerProduct(a=torch.tensor([[2.0, 0.5], [0.5, 3.0]]), b=ScalarMatrix(2))
        free_params = torch.tensor([0.5])
        assert torch.allclose(op.manual_cholesky(free_params), torch.linalg.cholesky(op(free_params)), atol=1e-6)

    def test_manual_cholesky_does_not_factorise_densely(self, monkeypatch):
        calls = []
        real_cholesky = torch.linalg.cholesky

        def counting_cholesky(a):
            calls.append(a)
            return real_cholesky(a)

        monkeypatch.setattr(torch.linalg, "cholesky", counting_cholesky)
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        op.manual_cholesky(torch.tensor([0.5, 0.0, 1.0]))
        assert calls == []

    def test_manual_cholesky_rectangular_operand_raises(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=torch.ones(2, 3))
        with pytest.raises(RuntimeError):
            op.manual_cholesky(torch.tensor([0.5]))

    def test_manual_cholesky_falls_back_for_unstructured_operand(self, monkeypatch):
        calls = []
        real_cholesky = torch.linalg.cholesky

        def counting_cholesky(a):
            calls.append(a)
            return real_cholesky(a)

        monkeypatch.setattr(torch.linalg, "cholesky", counting_cholesky)
        op = KroneckerProduct(a=Sum(ScalarMatrix(2), ScalarMatrix(2)), b=ScalarMatrix(2))
        free_params = torch.tensor([0.0, 0.0, 0.5])
        factor = op.manual_cholesky(free_params)
        expected = real_cholesky(op(free_params))
        assert torch.allclose(factor, expected, atol=1e-6)
        assert len(calls) == 1
        assert calls[0].shape == (2, 2)

    def test_manual_cholesky_uses_default_free_params(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        assert torch.allclose(op.manual_cholesky(), op.manual_cholesky(op.free_param_defaults))

    def test_manual_cholesky_accepts_dict_of_free_params(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        assert torch.allclose(op.manual_cholesky(op._to_free_param_dict(free_params)), op.manual_cholesky(free_params))

    def test_manual_cholesky_dtype_follows_input(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0])
        assert op.manual_cholesky(free_params).dtype == torch.float32
        assert op.manual_cholesky(free_params.double()).dtype == torch.float64

    def test_manual_cholesky_gradients_flow_to_free_params(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0], requires_grad=True)
        op.manual_cholesky(free_params).sum().backward()
        assert free_params.grad is not None
        assert torch.all(free_params.grad != 0.0)

    def test_manual_cholesky_gradient_matches_autograd_of_factor_of_call(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        free_params = torch.tensor([0.5, 0.0, 1.0], requires_grad=True)
        op.manual_cholesky(free_params).sum().backward()
        closed_form_grad = free_params.grad.clone()
        free_params.grad = None
        torch.linalg.cholesky(op(free_params)).sum().backward()
        assert torch.allclose(closed_form_grad, free_params.grad, atol=1e-6)

    def test_manual_cholesky_validation_is_not_bypassed(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=DiagonalMatrix(2))
        with pytest.raises(TypeError, match="Torch tensor"):
            op.manual_cholesky([0.5, 0.0, 1.0])
        with pytest.raises(ValueError, match="length 3"):
            op.manual_cholesky(torch.tensor([0.5]))
        with pytest.raises(ValueError, match="Missing free parameters"):
            op.manual_cholesky({})

    def test_repr(self):
        op = KroneckerProduct(a=ScalarMatrix(2), b=ScalarMatrix(3))
        r = repr(op)
        assert "KroneckerProduct" in r
