"""
Covariance matrix backed by a PyTorch module.

This module provides an adapter that turns a :class:`torch.nn.Module` into a
:class:`~torch_openreml.covariance.matrix.Matrix`. The module's parameters
become the matrix's parameters, so a neural network can define a
covariance structure with parameters fitted by the AI-REML estimator.

Classes:
    ModuleMatrix:
        A covariance matrix whose entries are produced by a PyTorch module.
"""

import torch
from torch import nn

from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformIdentity


class ModuleMatrix(Matrix):
    r"""
    A covariance matrix parameterised by a PyTorch module.

    The wrapped module's parameters (flattened in ``named_parameters()`` order,
    row-major within each parameter) become this matrix's parameters. The
    module's current parameter values are taken as the parameter defaults, so
    :meth:`~torch_openreml.covariance.matrix.Matrix.build_params` with no free
    parameters — and therefore ``optimize()`` without ``init_values`` — starts
    from the module's current weights.

    Calls to the matrix invoke the module through
    :func:`torch.func.functional_call`, substituting tensor views of the flat
    parameter vector for the module parameters. This keeps the computation
    functional, so :func:`torch.func.jacfwd` can differentiate the matrix with
    respect to the parameters in :meth:`grad`.

    The module's forward must therefore be functionally pure for automatic
    differentiation: avoid ``.item()``, data-dependent Python branching,
    ``detach()``, and in-place mutation of module state, and prefer
    ``torch.nn.functional`` operations (standard ``Linear``, ``ReLU``, and
    similar modules are fine).

    Dtype and device follow the usual matrix rules: ``free_params`` when
    supplied, otherwise the module parameter defaults (or PyTorch defaults
    when the module has no parameters). Registered buffers and tensor leaves
    in the forward inputs/keywords are cast to follow, and the returned matrix
    is cast to that dtype and device. Tensors created inside the forward with
    an explicit dtype/device, or unregistered tensor attributes, are not
    adapted.
    """

    @staticmethod
    def _to_device_dtype(value, device, dtype):
        if isinstance(value, torch.Tensor):
            target_dtype = dtype if torch.is_floating_point(value) or torch.is_complex(value) else value.dtype
            return value.to(device=device, dtype=target_dtype)
        if isinstance(value, tuple):
            converted = [ModuleMatrix._to_device_dtype(item, device, dtype) for item in value]
            if hasattr(value, "_fields"):
                return type(value)(*converted)
            return tuple(converted)
        if isinstance(value, list):
            return [ModuleMatrix._to_device_dtype(item, device, dtype) for item in value]
        if isinstance(value, dict):
            return {key: ModuleMatrix._to_device_dtype(item, device, dtype) for key, item in value.items()}
        return value

    def __init__(self, module, *inputs, param_specs=None, **forward_kwargs):
        """
        Initialize a module-backed covariance matrix.

        Args:
            module (torch.nn.Module): The module defining the parameterisation.
            *inputs: Positional arguments passed to the module's forward on
                every evaluation.
            param_specs (dict, optional): Parameter-specification overrides,
                keyed by flattened parameter name (one scalar entry per key,
                e.g. ``"bias.0"``). Each value is a dict with any of the
                conventional ``"fixed"``, ``"default"``, and ``"trans"``
                fields; omitted fields keep the values derived from the
                module. Defaults are taken from the module's current parameter
                values at construction.
            **forward_kwargs: Keyword arguments passed to the module's forward
                on every evaluation.

        Example:

        .. jupyter-execute::

            import torch
            from torch import nn
            from torch_openreml.covariance import ModuleMatrix

            class Covariance(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.l1 = nn.Linear(2, 3)
                    self.l2 = nn.Linear(3, 1)

                def forward(self, x):
                    z = torch.tanh(self.l1(x))
                    return torch.diag(torch.exp(self.l2(z).squeeze(-1)))

            net = Covariance()
            covariates = torch.ones(3, 2)
            G = ModuleMatrix(net, covariates)

        .. jupyter-execute::

            G()

        .. jupyter-execute::

            G.grad()
        """
        if not isinstance(module, nn.Module):
            raise TypeError("module must be a torch.nn.Module.")

        self._module = module
        self._inputs = inputs
        self._forward_kwargs = forward_kwargs

        named_params = list(module.named_parameters())
        # All names pointing at each parameter, including tied aliases. The
        # deduplicated names from named_parameters() define the theta layout;
        # aliases are only used to substitute the same tensor views during
        # functional_call.
        aliases_by_id = {}
        for alias, param in module.named_parameters(remove_duplicate=False):
            aliases_by_id.setdefault(id(param), []).append(alias)

        specs = {}
        layout = {}
        shapes = {}
        aliases = {}
        offset = 0
        for name, param in named_params:
            permuted = param.detach().reshape(-1)
            numel = permuted.numel()
            for i, value in enumerate(permuted):
                flat_name = f"{name}.{i}"
                specs[flat_name] = {"fixed": False, "default": value.clone().reshape(1), "trans": TransformIdentity()}
            layout[name] = slice(offset, offset + numel)
            shapes[name] = tuple(param.shape)
            aliases[name] = list(aliases_by_id.get(id(param), [name]))
            offset += numel

        if param_specs is not None:
            if not isinstance(param_specs, dict):
                raise TypeError("param_specs must be a dict.")
            for key, override in param_specs.items():
                if key not in specs:
                    raise ValueError(f"Unknown parameter name(s) in param_specs: {key!r}")
                if not isinstance(override, dict):
                    raise TypeError(f"param_specs[{key!r}] must be a dict.")
                unknown_fields = set(override) - {"fixed", "default", "trans"}
                if unknown_fields:
                    raise ValueError(f"Unknown field(s) in param_specs[{key!r}]: {sorted(unknown_fields)}.")
                specs[key].update(override)

        super().__init__(None, specs)
        self._param_names = [name for name, _ in named_params]
        self._layout = layout
        self._shapes = shapes
        self._aliases = aliases

    @property
    def module(self):
        """torch.nn.Module: The wrapped module."""
        return self._module

    def _params_to_weights(self, params, detach=False):
        weights = {}
        for name in self._param_names:
            weight = params[self._layout[name]].reshape(self._shapes[name])
            if detach:
                weight = weight.detach()
            for alias in self._aliases[name]:
                weights[alias] = weight
        return weights

    def __call__(self, free_params=None):
        """
        Evaluate the wrapped module and return its output as the matrix.

        ``free_params`` is converted with
        :meth:`~torch_openreml.covariance.matrix.Matrix.build_params` to
        include fixed parameters and apply transforms. The resulting values
        replace the module parameters through
        :func:`torch.func.functional_call`; registered buffers, tensor leaves
        in the stored inputs/keywords, and the returned tensor are cast to the
        resolved dtype/device. The wrapped module is not modified in place.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary. If omitted, parameter defaults (the
                module's values at construction or ``param_specs`` overrides)
                are used. Default: ``None``.

        Returns:
            torch.Tensor: The module's forward output, used directly as the
            matrix. Its shape becomes the matrix's :attr:`shape`.

        Raises:
            TypeError: If the module's forward returns a non-tensor value.
        """
        params = self.build_params(free_params, include_fixed=True, trans=True)
        device, dtype = params.device, params.dtype
        weights = self._params_to_weights(params)
        buffers = {name: self._to_device_dtype(buffer, device, dtype) for name, buffer in self._module.named_buffers()}
        weights.update(buffers)
        inputs = self._to_device_dtype(self._inputs, device, dtype)
        forward_kwargs = self._to_device_dtype(self._forward_kwargs, device, dtype)
        result = torch.func.functional_call(self._module, weights, inputs, forward_kwargs, tie_weights=False)
        if not isinstance(result, torch.Tensor):
            raise TypeError(f"Module output must be a torch.Tensor, got {type(result).__name__}.")
        result = result.to(device=device, dtype=dtype)
        if result.ndim != 2:
            raise ValueError(f"Module output must be a 2-D tensor, got shape {tuple(result.shape)}.")
        self._shape = tuple(result.shape)
        return result

    def load_state_dict(self, free_params=None):
        """
        Write parameter values back into the wrapped module.

        Args:
            free_params (torch.Tensor or dict, optional): Free parameter values
                to load. If omitted, the parameter-spec defaults are written
                instead, resetting the module to its default parameters.

        A dict matching the module's parameter state-dict keys is also
        accepted and loaded into the module directly.
        """
        if isinstance(free_params, dict):
            module_state_keys = set(self._module.state_dict().keys())
            if free_params and set(free_params.keys()) <= module_state_keys:
                self._module.load_state_dict(free_params, strict=False)
                return
        params = self.build_params(free_params, include_fixed=True, trans=True)
        weights = self._params_to_weights(params, detach=True)
        self._module.load_state_dict(weights, strict=False)
