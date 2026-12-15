import torch
import pytest
from torch import nn

from torch_openreml import MixedModelREML
from torch_openreml.covariance import ModuleMatrix
from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformExp


class LinearCov(nn.Linear):
    """Linear layer whose forward returns a diagonal covariance matrix."""

    def forward(self, x):
        return torch.diag(torch.exp(super().forward(x).squeeze(-1)))


class MatrixModule(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.p = nn.Parameter(torch.as_tensor(values, dtype=torch.float64))

    def forward(self):
        return torch.diag(self.p)


class BufferedModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))
        self.register_buffer("b", torch.eye(2))

    def forward(self, x):
        return torch.exp(x @ self.b) * self.w


class SmoothNet(nn.Module):
    def __init__(self, in_features=2, hidden=3, out_features=1):
        super().__init__()
        self.l1 = nn.Linear(in_features, hidden)
        self.l2 = nn.Linear(hidden, out_features)

    def forward(self, x):
        z = self.l2(torch.tanh(self.l1(x))).squeeze(-1)
        return torch.diag(torch.exp(z))


class SharedWeightNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 2, bias=False)
        self.b = nn.Linear(2, 2, bias=False)
        self.b.weight = self.a.weight

    def forward(self, x):
        y = self.a(x) + self.b(x)
        return y @ y.T


class BadOutputModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(1.0))

    def forward(self):
        return 1.0


class BadShapeModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(1.0))

    def forward(self):
        return torch.ones(2)


class TestModuleMatrix:
    """Tests for the nn.Module-backed covariance matrix."""

    def test_constructor_and_flat_names(self):
        net = LinearCov(2, 1)
        mat = ModuleMatrix(net, torch.ones(3, 2))
        assert isinstance(mat, Matrix)
        assert mat.module is net
        assert mat.num_free_params == 3
        assert mat.free_param_names == ["weight.0", "weight.1", "bias.0"]
        expected = torch.cat(
            [p.detach().reshape(-1) for p in net.parameters()]
        )
        assert torch.equal(mat.build_params(include_fixed=False, trans=False), expected)

    def test_constructor_requires_module(self):
        with pytest.raises(TypeError, match="torch.nn.Module"):
            ModuleMatrix(lambda x: x)

    def test_initial_values_snapshot(self):
        net = LinearCov(2, 1)
        mat = ModuleMatrix(net, torch.ones(1, 2))
        snapshot = mat.build_params(include_fixed=False, trans=False)
        values = mat.build_params(include_fixed=False, trans=False)
        values.zero_()
        assert torch.equal(mat.build_params(include_fixed=False, trans=False), snapshot)
        with torch.no_grad():
            next(net.parameters()).add_(10.0)
        assert torch.equal(mat.build_params(include_fixed=False, trans=False), snapshot)

    def test_call_uses_module_matrix_output(self):
        mat = ModuleMatrix(MatrixModule([1.0, 2.0]))
        result = mat()
        assert result.shape == (2, 2)
        assert torch.equal(
            result,
            torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64)),
        )

    def test_non_tensor_module_output_rejected(self):
        mat = ModuleMatrix(BadOutputModule())
        with pytest.raises(TypeError, match="Module output must be a torch.Tensor"):
            mat()

    def test_non_2d_module_output_rejected(self):
        mat = ModuleMatrix(BadShapeModule())
        with pytest.raises(ValueError, match="Module output must be a 2-D tensor"):
            mat()

    def test_call_uses_module_defaults(self):
        net = LinearCov(2, 1).double()
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        mat = ModuleMatrix(net, x)
        expected = net(x).detach()
        assert torch.allclose(mat(), expected)

    def test_call_with_tensor_and_dict(self):
        net = LinearCov(2, 1).double()
        x = torch.ones(3, 2, dtype=torch.float64)
        mat = ModuleMatrix(net, x)
        theta = mat.build_params(include_fixed=False, trans=False) + 0.25
        result = mat(theta)
        params_dict = {
            name: theta[i:i + 1].clone()
            for i, name in enumerate(mat.free_param_names)
        }
        assert torch.equal(result, mat(params_dict))

    def test_call_rejects_wrong_length(self):
        net = LinearCov(2, 1)
        mat = ModuleMatrix(net, torch.ones(1, 2))
        with pytest.raises(ValueError, match="length 3"):
            mat(torch.zeros(2))

    def test_grad_matches_finite_difference(self):
        torch.manual_seed(0)
        net = SmoothNet().double()
        x = torch.tensor([[0.2, -0.4], [0.5, 0.1]], dtype=torch.float64)
        mat = ModuleMatrix(net, x)
        theta = mat.build_params(include_fixed=False, trans=False)
        grad, names = mat.grad(theta)
        assert names == mat.free_param_names
        assert grad.shape == (mat.num_free_params, 2, 2)
        eps = 1e-6
        for j in range(len(theta)):
            step = torch.zeros_like(theta)
            step[j] = eps
            fd = (mat(theta + step) - mat(theta - step)) / (2 * eps)
            assert torch.allclose(grad[j], fd, atol=1e-6, rtol=1e-5)

    def test_grad_with_shared_weights(self):
        net = SharedWeightNet().double()
        x = torch.tensor([[1.0, 0.5], [0.2, -0.3]], dtype=torch.float64)
        mat = ModuleMatrix(net, x)
        assert mat.num_free_params == 4
        grad, _ = mat.grad()
        assert grad.shape == (4, 2, 2)
        assert grad.abs().sum() > 0
        zero = torch.zeros_like(mat.build_params(include_fixed=False, trans=False))
        assert torch.allclose(mat(zero), torch.zeros(2, 2, dtype=torch.float64))

    def test_param_specs_freezes_flat_parameter(self):
        net = LinearCov(2, 1).double()
        x = torch.ones(1, 2, dtype=torch.float64)
        mat = ModuleMatrix(
            net, x, param_specs={"bias.0": {"fixed": True}}
        )
        assert mat.num_free_params == 2
        assert mat.fixed_param_names == ["bias.0"]
        theta = mat.build_params(include_fixed=False, trans=False)
        params = mat.build_params(theta)
        assert torch.allclose(params[:2], theta)
        assert torch.equal(params[2:3], net.bias.detach())

    def test_param_specs_accepts_flat_name_and_transform(self):
        net = LinearCov(2, 1).double()
        x = torch.ones(1, 2, dtype=torch.float64)
        mat = ModuleMatrix(
            net,
            x,
            param_specs={
                "weight.0": {"fixed": True},
                "bias.0": {"trans": TransformExp()},
            },
        )
        assert mat.num_free_params == 2
        assert mat.fixed_param_names == ["weight.0"]
        theta = mat.build_params(include_fixed=False, trans=False)
        params = mat.build_params(theta)
        assert torch.allclose(params[2], torch.exp(theta[1]))

    def test_param_specs_overrides_default(self):
        net = LinearCov(2, 1).double()
        x = torch.ones(1, 2, dtype=torch.float64)
        default = torch.tensor([0.5], dtype=torch.float64)
        mat = ModuleMatrix(
            net,
            x,
            param_specs={"bias.0": {"default": default}},
        )
        assert mat.build_params(include_fixed=False, trans=False)[2].item() == 0.5

    def test_set_param_specs_on_flat_name(self):
        net = LinearCov(2, 1).double()
        x = torch.ones(1, 2, dtype=torch.float64)
        mat = ModuleMatrix(net, x)
        mat.set_param_specs("bias.0", fixed=True)
        mat.set_param_specs("weight.0", trans=TransformExp())
        assert mat.fixed_param_names == ["bias.0"]
        assert mat.free_param_names == ["weight.0", "weight.1"]
        theta = mat.build_params(include_fixed=False, trans=False)
        params = mat.build_params(theta)
        assert torch.allclose(params[0], torch.exp(theta[0]))
        assert torch.equal(params[2:3], net.bias.detach())

    def test_param_specs_rejects_module_parameter_name(self):
        with pytest.raises(
            ValueError, match=r"Unknown parameter name\(s\) in param_specs"
        ):
            ModuleMatrix(
                LinearCov(2, 1),
                torch.ones(1, 2),
                param_specs={"bias": {"fixed": True}},
            )

    def test_unknown_param_specs_name(self):
        with pytest.raises(
            ValueError, match=r"Unknown parameter name\(s\) in param_specs"
        ):
            ModuleMatrix(
                LinearCov(2, 1),
                torch.ones(1, 2),
                param_specs={"missing": {"fixed": True}},
            )

    def test_load_state_dict_roundtrip_and_defaults(self):
        net = LinearCov(2, 1).double()
        x = torch.ones(3, 2, dtype=torch.float64)
        mat = ModuleMatrix(net, x)
        initial_weight = net.weight.detach().clone()
        initial_bias = net.bias.detach().clone()
        theta = mat.build_params(include_fixed=False, trans=False) + 0.25
        expected = mat.build_params(theta)
        mat.load_state_dict(theta)
        assert torch.allclose(
            net.weight.detach(), expected[:2].reshape(net.weight.shape)
        )
        assert torch.allclose(
            net.bias.detach(), expected[2:3].reshape(net.bias.shape)
        )
        assert torch.allclose(mat(theta), net(x).detach())
        mat.load_state_dict()
        assert torch.allclose(net.weight.detach(), initial_weight)
        assert torch.allclose(net.bias.detach(), initial_bias)

    def test_load_state_dict_accepts_module_state_dict(self):
        net = LinearCov(2, 1).double()
        mat = ModuleMatrix(net, torch.ones(1, 2, dtype=torch.float64))
        target = {"weight": torch.tensor([[3.0, 4.0]], dtype=torch.float64),
                  "bias": torch.tensor([5.0], dtype=torch.float64)}
        mat.load_state_dict(target)
        assert torch.equal(net.weight.detach(), target["weight"])
        assert torch.equal(net.bias.detach(), target["bias"])

    def test_free_params_dtype_adapts_inputs(self):
        net = LinearCov(2, 1)
        x = torch.ones(1, 2)
        mat = ModuleMatrix(net, x)
        theta = mat.build_params(include_fixed=False, trans=False).to(torch.float64)
        assert mat(theta).dtype == torch.float64

    def test_free_params_dtype_adapts_buffers(self):
        mat = ModuleMatrix(BufferedModule(), torch.ones(2, 2))
        theta = mat.build_params(include_fixed=False, trans=False).to(torch.float64)
        assert mat(theta).dtype == torch.float64

    def test_free_params_device_adapts_inputs_and_buffers(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            pytest.skip("no accelerator available")
        mat = ModuleMatrix(BufferedModule(), torch.ones(2, 2))
        theta = mat.build_params(include_fixed=False, trans=False).to(device)
        assert mat(theta).device.type == device.type

    def test_output_follows_matrix_dtype(self):
        class DtypeModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(1))

            def forward(self):
                return torch.eye(2, dtype=torch.float64)

        mat = ModuleMatrix(DtypeModule())
        assert mat().dtype == torch.float32

    def test_zero_parameter_module(self):
        class BufferModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("cov", torch.eye(2))

            def forward(self):
                return self.cov

        mat = ModuleMatrix(BufferModule())
        assert mat.num_free_params == 0
        assert mat.build_params(include_fixed=False, trans=False).numel() == 0
        assert torch.equal(mat(), torch.eye(2))
        assert mat.grad() == (None, [])

    def test_integration_with_mixed_model_optimize(self):
        torch.manual_seed(0)
        net = LinearCov(2, 1)
        xu = torch.tensor([[0.2, -0.4], [0.5, 0.1], [-0.3, 0.7]])
        y = torch.tensor([1.0, -0.5, 0.3])
        X = torch.ones(3, 2)
        Z = torch.eye(3)
        G = ModuleMatrix(net, xu)
        R = torch.eye(3) * 0.5
        model = MixedModelREML((Z, G), R=R)
        names, theta = model.optimize(y, X, max_iter=2, verbose=0)
        local = {
            local_name: value
            for name, value in zip(names, theta)
            for local_name in G.free_param_names
            if name == local_name or name.endswith("/" + local_name)
        }
        expected = torch.stack([local[name] for name in G.free_param_names])
        G.load_state_dict(expected)
        actual = torch.cat([p.detach().reshape(-1) for p in net.parameters()])
        assert torch.allclose(actual, expected)
