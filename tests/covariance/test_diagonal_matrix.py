import torch
import pytest
import pandas as pd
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

    def test_shape_from_levels(self):
        assert DiagonalMatrix(["a", "b", "a", "c"]).shape == (3, 3)
        assert DiagonalMatrix(("a", "b", "a", "c")).shape == (3, 3)
        assert DiagonalMatrix(pd.Series(["a", "b", "a", "c"])).shape == (3, 3)

    def test_levels_equivalent_to_distinct_count(self):
        from_levels = DiagonalMatrix(["a", "b", "a", "c"])
        from_int = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert from_levels.shape == from_int.shape
        assert from_levels.param_names == from_int.param_names
        assert torch.equal(from_levels(free_params), from_int(free_params))

    def test_rejects_empty_levels(self):
        with pytest.raises(ValueError, match="positive int"):
            DiagonalMatrix([])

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
        assert torch.allclose(result.diag()[0], torch.tensor(1.0))
        assert torch.allclose(result.diag()[1], torch.exp(torch.tensor(2.0)))
        assert torch.allclose(result.diag()[2], torch.tensor(1.0))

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

    def test_manual_inverse_off_diagonal_zero(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        result = mat.manual_inverse(free_params)
        n = 3
        off_diag = result[~torch.eye(n, dtype=torch.bool)]
        assert (off_diag == 0.0).all()

    def test_manual_inverse_product_with_matrix_is_identity(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert torch.allclose(mat(free_params) @ mat.manual_inverse(free_params), torch.eye(3), atol=1e-6)

    def test_manual_inverse_n1(self):
        mat = DiagonalMatrix(1)
        free_params = torch.tensor([0.5])
        assert torch.allclose(mat.manual_inverse(free_params), torch.linalg.inv(mat(free_params)))

    def test_manual_inverse_uses_default_free_params(self):
        mat = DiagonalMatrix(3)
        assert torch.allclose(mat.manual_inverse(), mat.manual_inverse(mat.free_param_defaults))

    def test_manual_inverse_accepts_dict_of_free_params(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert torch.allclose(mat.manual_inverse(mat._to_free_param_dict(free_params)), mat.manual_inverse(free_params))

    def test_manual_inverse_mixed_free_fixed(self):
        mat = DiagonalMatrix(3, param_specs={
            "sigma^2_0": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
            "sigma^2_1": {"fixed": True, "default": torch.tensor([1.0]), "trans": TransformExpPow2()},
            "sigma^2_2": {"fixed": False, "default": torch.tensor([0.0]), "trans": TransformExpPow2()},
        })
        free_params = torch.tensor([0.0, 0.0])
        assert torch.allclose(mat.manual_inverse(free_params).diag(), torch.tensor([1.0, torch.exp(torch.tensor(-2.0)), 1.0]))
        assert torch.allclose(mat.manual_inverse(free_params), torch.linalg.inv(mat(free_params)))

    def test_manual_inverse_dtype_follows_input(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert mat.manual_inverse(free_params).dtype == torch.float32
        assert mat.manual_inverse(free_params.double()).dtype == torch.float64

    def test_manual_inverse_gradients_flow_to_free_params(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
        mat.manual_inverse(free_params).sum().backward()
        assert free_params.grad is not None
        assert torch.all(free_params.grad != 0.0)

    def test_manual_inverse_gradient_matches_autograd_of_inverse_of_call(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
        mat.manual_inverse(free_params).sum().backward()
        closed_form_grad = free_params.grad.clone()
        free_params.grad = None
        torch.linalg.inv(mat(free_params)).sum().backward()
        assert torch.allclose(closed_form_grad, free_params.grad, atol=1e-6)

    def test_manual_inverse_validation_is_not_bypassed(self):
        mat = DiagonalMatrix(3)
        with pytest.raises(TypeError, match="Torch tensor"):
            mat.manual_inverse([0.0, 0.5, 1.0])
        with pytest.raises(ValueError, match="length 3"):
            mat.manual_inverse(torch.tensor([0.0, 0.5]))
        with pytest.raises(ValueError, match="Missing free parameters"):
            mat.manual_inverse({})

    def test_repr(self):
        mat = DiagonalMatrix(3)
        r = repr(mat)
        assert "DiagonalMatrix" in r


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

    def test_manual_cholesky_has_positive_diagonal(self):
        mat = DiagonalMatrix(3)
        factor = mat.manual_cholesky(torch.tensor([0.0, 0.5, 1.0]))
        assert torch.all(factor.diagonal() > 0)

    def test_manual_cholesky_reconstructs_the_covariance(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        factor = mat.manual_cholesky(free_params)
        assert torch.allclose(factor @ factor.T, mat(free_params), atol=1e-6)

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

    def test_manual_cholesky_does_not_factorise_densely(self, monkeypatch):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        expected = torch.linalg.cholesky(mat(free_params))

        def _fail(*args, **kwargs):
            raise AssertionError("manual_cholesky factorised the covariance densely")

        monkeypatch.setattr(torch.linalg, "cholesky", _fail)
        assert torch.allclose(mat.manual_cholesky(free_params), expected, atol=1e-6)

    def test_manual_cholesky_dtype_float64(self):
        mat = DiagonalMatrix(3)
        factor = mat.manual_cholesky(torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64))
        assert factor.dtype == torch.float64

    def test_manual_cholesky_uses_default_free_params(self):
        mat = DiagonalMatrix(3)
        assert torch.allclose(mat.manual_cholesky(), torch.linalg.cholesky(mat()), atol=1e-6)

    def test_manual_cholesky_accepts_dict_of_free_params(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0])
        assert torch.allclose(
            mat.manual_cholesky(mat._to_free_param_dict(free_params)),
            mat.manual_cholesky(free_params),
        )

    def test_manual_cholesky_gradients_flow_to_free_params(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
        mat.manual_cholesky(free_params).sum().backward()
        assert free_params.grad is not None
        assert torch.all(free_params.grad != 0.0)

    def test_manual_cholesky_gradient_matches_autograd_of_factor_of_call(self):
        mat = DiagonalMatrix(3)
        free_params = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
        mat.manual_cholesky(free_params).sum().backward()
        closed_form_grad = free_params.grad.clone()
        free_params.grad = None
        torch.linalg.cholesky(mat(free_params)).sum().backward()
        assert torch.allclose(closed_form_grad, free_params.grad, atol=1e-5)

    def test_manual_cholesky_validation_is_not_bypassed(self):
        mat = DiagonalMatrix(3)
        with pytest.raises(TypeError, match="Torch tensor"):
            mat.manual_cholesky([0.0, 0.5, 1.0])
        with pytest.raises(ValueError, match="length 3"):
            mat.manual_cholesky(torch.tensor([0.0, 0.5]))
        with pytest.raises(ValueError, match="Missing free parameters"):
            mat.manual_cholesky({})
