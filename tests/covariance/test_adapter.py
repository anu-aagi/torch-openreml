import torch
import pytest
from torch_openreml.covariance import AR1Matrix, Adapter, DiagonalMatrix, UnconstrainedMatrix
from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformExp, TransformIdentity


def make_param_specs(fixed=False, trans=None):
    """A single free parameter 'logit', optionally fixed or with another transform."""
    return {
        "logit": {
            "fixed": fixed,
            "default": torch.tensor([0.0]),
            "trans": TransformIdentity() if trans is None else trans,
        }
    }


def make_adapter(param_specs=None, seen=None):
    """
    An Adapter wrapping DiagonalMatrix(2) so that both variances share one
    parameter: v1 = sigmoid(theta) and v2 = 1 - v1.
    """
    def param_map(params):
        if seen is not None:
            seen.append(params)
        p = torch.sigmoid(params[0])
        return torch.stack([p, 1 - p])

    if param_specs is None:
        param_specs = make_param_specs()
    return Adapter(DiagonalMatrix(2), param_specs, param_map)


def make_caching_adapter():
    """An Adapter over AR1Matrix(3), which caches its intermediates."""
    def param_map(params):
        return torch.stack([params[0], 0.5 * params[0]])

    return Adapter(AR1Matrix(3), make_param_specs(), param_map)


class TestAdapter:
    """Tests for the reparameterising adapter matrix."""

    def test_constructor(self):
        assert isinstance(make_adapter(), Matrix)

    def test_shape(self):
        assert make_adapter().shape == (2, 2)

    def test_num_free_params(self):
        assert make_adapter().num_free_params == 1

    @pytest.mark.parametrize("theta", [0.0, 1.0, -1.0])
    def test_call_returns_reparameterised_matrix(self, theta):
        """The mapped parameters are handed to the adaptee, which builds the matrix."""
        mat = make_adapter()
        p = torch.sigmoid(torch.tensor(theta))
        expected = DiagonalMatrix(2)(torch.stack([p, 1 - p]))
        assert torch.allclose(mat(torch.tensor([theta])), expected)

    def test_call_depends_on_free_param(self):
        """The single free parameter drives the adaptee's two parameters."""
        mat = make_adapter()
        assert not torch.allclose(mat(torch.tensor([0.0])), mat(torch.tensor([1.0])))

    def test_call_default_params(self):
        mat = make_adapter()
        assert torch.allclose(mat(), mat(torch.tensor([0.0])))

    def test_call_dict_input(self):
        mat = make_adapter()
        assert torch.allclose(mat({"logit": torch.tensor([0.0])}), mat(torch.tensor([0.0])))

    def test_manual_inverse_matches_numeric_inverse(self):
        """The forwarded closed form agrees with inverting the built matrix."""
        mat = make_adapter()
        theta = torch.tensor([0.3])
        assert torch.allclose(mat.manual_inverse(theta), torch.linalg.inv(mat(theta)), atol=1e-6)

    def test_manual_inverse_forwards_mapped_params(self):
        """param_map receives the adapter's untransformed parameters, as in __call__."""
        seen = []
        mat = make_adapter(seen=seen)
        mat.manual_inverse(torch.tensor([0.4]))
        assert len(seen) == 1
        assert torch.allclose(seen[0], torch.tensor([0.4]))

    def test_manual_inverse_default_and_dict_inputs(self):
        mat = make_adapter()
        expected = mat.manual_inverse(torch.tensor([0.0]))
        assert torch.allclose(mat.manual_inverse(), expected)
        assert torch.allclose(mat.manual_inverse({"logit": torch.tensor([0.0])}), expected)

    def test_manual_inverse_uses_adaptee_closed_form(self, monkeypatch):
        """The adaptee's closed form is used, so no dense inversion happens."""
        mat = make_adapter()
        calls = []

        def counting_inv(x):
            calls.append(x)
            raise AssertionError("torch.linalg.inv must not be called")

        monkeypatch.setattr(torch.linalg, "inv", counting_inv)
        mat.manual_inverse(torch.tensor([0.2]))
        assert calls == []

    def test_manual_inverse_raises_when_adaptee_has_no_closed_form(self):
        """A missing adaptee closed form propagates as NotImplementedError."""
        mat = Adapter(
            UnconstrainedMatrix(2),
            make_param_specs(),
            lambda params: torch.cat([params, params, params]),
        )
        with pytest.raises(NotImplementedError, match="closed-form inverse"):
            mat.manual_inverse(torch.tensor([0.0]))

    def test_manual_cholesky_matches_numeric_cholesky(self):
        """The forwarded closed form agrees with factorising the built matrix."""
        mat = make_adapter()
        theta = torch.tensor([0.3])
        assert torch.allclose(
            mat.manual_cholesky(theta),
            torch.linalg.cholesky(mat(theta)),
            atol=1e-6,
        )

    def test_manual_cholesky_forwards_mapped_params(self):
        """param_map receives the adapter's untransformed parameters, as in __call__."""
        seen = []
        mat = make_adapter(seen=seen)
        mat.manual_cholesky(torch.tensor([0.4]))
        assert len(seen) == 1
        assert torch.allclose(seen[0], torch.tensor([0.4]))

    def test_manual_cholesky_default_and_dict_inputs(self):
        mat = make_adapter()
        expected = mat.manual_cholesky(torch.tensor([0.0]))
        assert torch.allclose(mat.manual_cholesky(), expected)
        assert torch.allclose(mat.manual_cholesky({"logit": torch.tensor([0.0])}), expected)

    def test_manual_cholesky_uses_adaptee_closed_form(self, monkeypatch):
        """The adaptee's closed form is used, so no dense factorisation happens."""
        mat = make_adapter()
        calls = []

        def counting_cholesky(x):
            calls.append(x)
            raise AssertionError("torch.linalg.cholesky must not be called")

        monkeypatch.setattr(torch.linalg, "cholesky", counting_cholesky)
        mat.manual_cholesky(torch.tensor([0.2]))
        assert calls == []

    def test_manual_cholesky_raises_when_adaptee_has_no_closed_form(self):
        """A missing adaptee closed form propagates as NotImplementedError."""
        mat = Adapter(
            UnconstrainedMatrix(2),
            make_param_specs(),
            lambda params: torch.cat([params, params, params]),
        )
        with pytest.raises(NotImplementedError, match="closed-form Cholesky"):
            mat.manual_cholesky(torch.tensor([0.0]))

    def test_param_specs_returns_stored_specs(self):
        """param_specs is the stored dict, not a rebuild: mutations take effect."""
        mat = make_adapter()
        before = mat.param_specs["logit"]["trans"]
        assert isinstance(before, TransformIdentity)
        mat.param_specs["logit"]["fixed"] = True
        assert mat.num_free_params == 0
        assert mat.free_param_names == []

    def test_param_map_receives_free_params_only(self):
        """Fixed parameters are not passed to param_map."""
        seen = []
        param_specs = make_param_specs()
        param_specs["offset"] = {
            "fixed": True,
            "default": torch.tensor([0.5]),
            "trans": TransformIdentity(),
        }
        mat = make_adapter(param_specs, seen=seen)
        assert mat.num_free_params == 1
        mat(torch.tensor([0.0]))
        assert len(seen) == 1
        assert torch.equal(seen[0], torch.tensor([0.0]))

    def test_param_map_receives_untransformed_params(self):
        """The adapter never applies transforms: param_map sees the raw free params."""
        seen = []
        make_adapter(seen=seen)(torch.tensor([0.7]))
        assert torch.equal(seen[0], torch.tensor([0.7]))

    def test_constructor_rejects_non_identity_transform(self):
        with pytest.raises(ValueError, match="TransformIdentity"):
            make_adapter(make_param_specs(trans=TransformExp()))

    def test_manual_grad_shape_matches_names(self):
        """grad rows and grad_names both follow num_free_params."""
        mat = make_adapter()
        grad, grad_names = mat.manual_grad(torch.tensor([0.0]))
        assert grad.shape == (mat.num_free_params, *mat.shape)
        assert grad_names == mat.free_param_names
        assert grad.shape[0] == len(grad_names)

    def test_manual_grad_shape_matches_names_with_fixed_param(self):
        param_specs = make_param_specs()
        param_specs["offset"] = {
            "fixed": True,
            "default": torch.tensor([0.5]),
            "trans": TransformIdentity(),
        }
        mat = make_adapter(param_specs)
        grad, grad_names = mat.manual_grad(torch.tensor([0.0]))
        assert grad.shape == (1, 2, 2)
        assert grad_names == ["logit"]

    def test_manual_grad_matches_auto_grad(self):
        mat = make_adapter()
        free_params = torch.tensor([0.3])
        manual, manual_names = mat.manual_grad(free_params)
        auto, auto_names = mat.auto_grad(free_params)
        assert manual_names == auto_names
        assert torch.allclose(manual, auto, atol=1e-6)

    def test_manual_grad_matches_auto_grad_with_fixed_param(self):
        param_specs = make_param_specs()
        param_specs["offset"] = {
            "fixed": True,
            "default": torch.tensor([0.5]),
            "trans": TransformIdentity(),
        }
        mat = make_adapter(param_specs)
        free_params = torch.tensor([0.3])
        manual, manual_names = mat.manual_grad(free_params)
        auto, auto_names = mat.auto_grad(free_params)
        assert manual.shape == auto.shape
        assert manual_names == auto_names
        assert torch.allclose(manual, auto, atol=1e-6)

    def test_grad_uses_manual(self):
        mat = make_adapter()
        free_params = torch.tensor([0.3])
        grad, grad_names = mat.grad(free_params)
        manual, manual_names = mat.manual_grad(free_params)
        assert grad_names == manual_names
        assert torch.allclose(grad, manual)

    def test_all_fixed_returns_none(self):
        mat = make_adapter(make_param_specs(fixed=True))
        grad, grad_names = mat.manual_grad()
        assert grad is None
        assert grad_names == []

    def test_repr(self):
        assert "Adapter" in repr(make_adapter())

    def test_disable_cache_propagates_to_adaptee(self):
        mat = make_caching_adapter()

        mat.disable_cache()

        assert mat.cache is False
        assert mat.adaptee.cache is False

    def test_disable_cache_clears_adaptee_cache(self):
        mat = make_caching_adapter()
        adaptee_params = torch.tensor([0.5, 1.0])
        mat.adaptee(adaptee_params)
        built = mat.adaptee.build_params(adaptee_params)
        assert mat.adaptee.get_intermediates(built) is not None

        mat.disable_cache()

        assert mat.adaptee.get_intermediates(built) is None

    def test_enable_cache_propagates_to_adaptee(self):
        mat = make_caching_adapter()
        mat.disable_cache()

        mat.enable_cache()

        assert mat.cache is True
        assert mat.adaptee.cache is True

    def test_enable_cache_restores_adaptee_caching(self):
        mat = make_caching_adapter()
        mat.disable_cache()
        mat.enable_cache()
        adaptee_params = torch.tensor([0.5, 1.0])

        mat.adaptee(adaptee_params)

        assert mat.adaptee.get_intermediates(mat.adaptee.build_params(adaptee_params)) is not None

    def test_cache_control_reaches_nested_adaptee(self):
        inner = make_caching_adapter()

        def param_map(params):
            return params[0:1]

        outer = Adapter(inner, make_param_specs(), param_map)

        outer.disable_cache()

        assert inner.cache is False
        assert inner.adaptee.cache is False
