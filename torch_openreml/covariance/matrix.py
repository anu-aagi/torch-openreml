"""
Covariance matrix abstraction system.

This module defines a flexible base class for constructing covariance matrices
used in linear mixed-effects models. Implementations support both manual (:meth:`manual_grad`) and
automatic differentiation (:meth:`auto_grad`).

Classes:
  Matrix:
      Base class providing parameter validation, transform application,
      and Jacobian computation utilities for all covariance matrix
      implementations.
"""

import torch
import pandas as pd
from abc import ABC, abstractmethod
from torch_openreml.covariance.transform import Transform
from torch_openreml.utils import n_distinct

class Matrix(ABC):
    r"""
    Abstract base class for covariance matrices with parameterized structure.

    .. math::
        \symbf{V} = \symbf{V}(\symbf{\theta})

    where :math:`\symbf{\theta}` denotes the collection of variance component
    parameters that define the matrix entries.

    This class provides utilities for parameter validation, transform application,
    and Jacobian computation (both manual and automatic).
    Subclasses must implement :meth:`__call__` to construct their specific matrix
    structure from the provided parameters.
    """
  
    _repr_single_line = True

    def __init__(self, shape, param_specs):
        r"""
        Initialize a covariance matrix with parameter specifications.

        Args:
            shape (tuple or None): Expected output dimensions of the constructed matrix.
                Used for validation; the actual shape may be set by subclasses.
            param_specs (dict): Parameter specifications. Keys should be non-empty
                strings representing parameter names, which must not contain ``"/"``.
                Values should be dictionaries
                containing the specification for each parameter. Each specification
                dictionary should contain the keys ``"fixed"``, ``"default"``, and ``"trans"``,
                representing whether the parameter is fixed or free (bool), the
                default value (1D torch.Tensor), and the transform (:class:`~torch_openreml.covariance.transform.Transform`),
                respectively.

        Raises:
            TypeError: If ``param_specs`` does not follow any of the requirements
                listed in the argument description, or if ``shape`` is not a tuple or torch.Size.
            ValueError: If ``shape`` values are non-negative, or if a parameter
                name is empty or contains ``"/"``.
        """

        self._check_shape(shape)
        self._shape = tuple(shape or ())

        self._check_param_specs(param_specs)
        self._param_specs = param_specs

        #: str: Gradient computation mode. ``"manual"`` uses a class-defined manual gradient,
        #: ``"auto"`` uses automatic differentiation, and ``"default"`` uses the manual
        #: gradient if :meth:`manual_grad` is defined, otherwise automatic differentiation.
        self.grad_mode = "default"

        #: str: Jacobian method used by :meth:`auto_grad`, one of ``"jacrev"``,
        #: ``"jacfwd"``, or ``"jacobian"``.
        self.jacobian_method = "jacfwd"

        #: int or None: Number of outputs held per batch when :meth:`auto_grad` differentiates
        #: with ``"jacrev"``, or ``None`` to compute the Jacobian in a single
        #: batch. Ignored by ``"jacfwd"``, which takes no chunk size argument,
        #: and by ``"jacobian"``, which already loops over the outputs one at a
        #: time.
        self.jacobian_chunk_size = None

        #: bool: Whether intermediate computation results are cached, toggled by
        #: :meth:`enable_cache` and :meth:`disable_cache`. When ``False``,
        #: :meth:`set_intermediates` does nothing and :meth:`get_intermediates` always
        #: returns ``None``, both before validating their arguments.
        self.cache = True

        self.reset_intermediates()

    def set_intermediates(self, params, intermediates):
        """
        Cache intermediate computation results keyed by the parameter values.

        Stores arbitrary intermediate values alongside the current parameter
        tensor, its dtype, and its device. Cached values can be retrieved
        via :meth:`get_intermediates` to avoid redundant computation across
        multiple calls with identical parameters.

        When :attr:`cache` is ``False`` the request is ignored: nothing is
        stored and ``params`` is not validated, so a malformed argument is
        silently accepted.

        Args:
            params (torch.Tensor): Current parameter tensor.
            intermediates: Arbitrary object to cache (e.g. Cholesky factors,
                eigendecompositions, or any reusable computation).

        Raises:
            TypeError: If ``params`` is not a Torch tensor and :attr:`cache`
                is ``True``.
            ValueError: If ``params`` is not a 1D tensor and :attr:`cache`
                is ``True``.

        Note:
            If ``params`` has length 0 (no free parameters), this is a no-op.
            A copy of ``params`` is stored, so a later in-place edit of the
            caller's tensor cannot change the key of an entry already cached.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            free_params = torch.tensor([0.0, 0.5, 1.0])
            params = mat.build_params(free_params)
            mat.set_intermediates(params, {"log(sigma^2)/2": torch.log(params) / 2})
            mat.get_intermediates(params)
        """
        if not self.cache:
            return None

        device, dtype = self._check_param_tensor(params)

        if params.shape[0] == 0:
            return None

        self._intermediates["params"] = params.detach().clone()
        self._intermediates["dtype"] = dtype
        self._intermediates["device"] = device
        self._intermediates["intermediates"] = intermediates

    def get_intermediates(self, params):
        """
        Retrieve cached intermediate computation results if still valid.

        Compares the values, dtype, and device of ``params`` against the stored
        cache from the last :meth:`set_intermediates` call. Returns the cached
        value only if all three match, ensuring stale results are never returned
        after a parameter update, device transfer, or dtype cast.

        Values are compared elementwise, so an entry is reused only when the
        parameters agree in every position: the same values in a different
        order, or the same values paired differently, are different models and
        each gets its own entry. Parameter vectors are a handful of floats, so
        the comparison is cheap.

        When :attr:`cache` is ``False``, ``None`` is returned without
        validating ``params``, so a malformed argument is silently ignored.

        Args:
            params (torch.Tensor): Current parameter tensor.

        Raises:
            TypeError: If ``params`` is not a Torch tensor and :attr:`cache`
                is ``True``.
            ValueError: If ``params`` is not a 1D tensor and :attr:`cache`
                is ``True``.

        Returns:
            The cached intermediate object if the cache is valid, or ``None`` if
            the cache is missing, stale, disabled, or ``params`` has length 0.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            free_params = torch.tensor([0.0, 0.5, 1.0])
            params = mat.build_params(free_params)
            mat.set_intermediates(params, {"log(sigma^2)/2": torch.log(params) / 2})
            mat.get_intermediates(params)
        """
        if not self.cache:
            return None

        device, dtype = self._check_param_tensor(params)

        if params.shape[0] == 0:
            return None

        cached_params = self._intermediates["params"]
        if cached_params is None:
            return None

        # Both guards are checked before the value comparison: torch.equal
        # raises rather than returning False on a device mismatch.
        if self._intermediates["dtype"] != dtype:
            return None
        if self._intermediates["device"] != device:
            return None
        if not torch.equal(cached_params, params):
            return None

        return self._intermediates["intermediates"]

    def reset_intermediates(self):
        """
        Clear the intermediate computation cache.

        Resets all cached values set by :meth:`set_intermediates` to ``None``,
        forcing subsequent calls to :meth:`get_intermediates` to return ``None``
        until the cache is repopulated. Called automatically in :meth:`__init__`
        and within :meth:`auto_grad` before triggering a fresh Jacobian computation.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            free_params = torch.tensor([0.0, 0.5, 1.0])
            params = mat.build_params(free_params)
            mat.set_intermediates(params, {"log(sigma^2)/2": torch.log(params) / 2})
            print(mat.get_intermediates(params))

        .. jupyter-execute::

            mat.reset_intermediates()
            print(mat.get_intermediates(free_params))
        """
        self._intermediates = {"params": None, "dtype": None, "device": None, "intermediates": None}

    def enable_cache(self):
        """
        Enable caching of intermediate computation results.

        Sets :attr:`cache` to ``True``, so :meth:`set_intermediates` stores
        entries again and :meth:`get_intermediates` can return them. Nothing
        is cached until the next :meth:`set_intermediates` call, so entries
        cleared by an earlier :meth:`disable_cache` do not come back.

        Example:

        .. jupyter-execute::

            from torch_openreml.covariance import ScalarMatrix

            mat = ScalarMatrix(3)
            mat.disable_cache()
            mat.enable_cache()
            mat.cache
        """
        self.cache = True

    def disable_cache(self):
        """
        Disable caching of intermediate computation results.

        Sets :attr:`cache` to ``False`` and clears the cache via
        :meth:`reset_intermediates`, so an entry stored while caching was
        enabled cannot be returned if caching is turned back on. While
        disabled, :meth:`set_intermediates` does nothing and
        :meth:`get_intermediates` always returns ``None``.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import ScalarMatrix

            mat = ScalarMatrix(3)
            params = mat.build_params(torch.tensor([0.5]))
            mat.set_intermediates(params, "value")
            mat.disable_cache()
            print(mat.get_intermediates(params))
        """
        self.cache = False
        self.reset_intermediates()

    def get_default_dtype_device(self):
        """
        Get the dtype and the device of the parameter defaults.

        All parameter defaults are expected to share the same dtype and device,
        so that they can be concatenated into a single tensor. When the matrix
        has no parameters at all, the default dtype and device of Torch are
        returned instead.

        Returns:
            tuple: ``(device, dtype)`` shared by the parameter defaults, or the
            default device and dtype of Torch when the matrix has no parameters.

        Raises:
            ValueError: If the parameter defaults do not all share the same
                dtype and device.

        Example:

        .. jupyter-execute::

            from torch_openreml.covariance import ScalarMatrix

            mat = ScalarMatrix(3)
            mat.get_default_dtype_device()
        """
        if self.num_params == 0:
            return torch.get_default_device(), torch.get_default_dtype()

        defaults = list(self.param_defaults.values())
        device, dtype = defaults[0].device, defaults[0].dtype
        if not all(other.device == device and other.dtype == dtype for other in defaults):
            raise ValueError("All parameter defaults must share the same dtype and device!")

        return device, dtype

    def build_params(self, free_params=None, include_fixed=True, trans=True, out_format="tensor"):
        """
        Construct the full parameter tensor from free parameters.

        Merges free (trainable) parameters with fixed parameter defaults and
        applies parameter transforms. Optionally returns a dictionary mapping
        parameter names to their transformed values.

        Args:
            free_params (torch.Tensor or dict): Flat 1D tensor of free parameters
              or a dictionary mapping parameter names to tensors.
              If omitted, default values are used. Default: ``None``.
            include_fixed (bool, optional): Whether to include fixed parameters in
              the output. Default: ``True``.
            trans (bool, optional): Whether to apply parameter transforms to the
              output. Default: ``True``.
            out_format (str, optional): Output format. One of ``"tensor"`` or
              ``"dict"``. Default: ``"tensor"``.

        Returns:
            torch.Tensor or dict: Full parameter tensor of length :attr:`num_params`
            (or :attr:`num_free_params` when ``include_fixed=False``), or a
            dictionary mapping parameter names to value tensors.

        Raises:
            ValueError: If ``out_format`` is not ``"tensor"`` or ``"dict"``.
            TypeError: If ``free_params`` is not a Torch tensor.
            ValueError: If ``free_params`` is not a 1D tensor or has the wrong length,
                or if ``free_params`` is a dict with missing or unexpected keys.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            free_params = torch.tensor([0.0, 0.5, 1.0])
            mat.build_params(free_params)

        .. jupyter-execute::

            mat.build_params()

        .. jupyter-execute::

            mat.param_specs["sigma^2_2"]["fixed"] = True
            mat.build_params(free_params[0:2])

        .. jupyter-execute::

            mat.build_params(free_params[0:2], include_fixed=False)

        .. jupyter-execute::

            mat.build_params(free_params[0:2], include_fixed=False, trans=False)
        """
        if free_params is None:
            free_params = self.free_param_defaults

        free_params = self._from_free_param_dict(free_params)
        device, dtype = self._check_param_tensor(free_params, length=self.num_free_params)

        if include_fixed and self.num_fixed_params > 0:
            params = free_params.new_empty(self.num_params)

            free_mask = torch.tensor([not spec["fixed"] for spec in self.param_specs.values()], dtype=torch.bool, device=device)
            params[free_mask] = free_params
            params[~free_mask] = torch.cat([spec["default"] for spec in self.param_specs.values() if spec["fixed"]]).to(device=device, dtype=dtype)
        else:
            params = free_params

        if len(params) == 0:
            if out_format == "tensor":
                return torch.tensor([], device=device, dtype=dtype)
            elif out_format == "dict":
                return {}
            else:
                raise ValueError(f"Unexpected 'out_format': {out_format}!")

        if trans:
            if include_fixed:
                param_trans = list(self.param_trans.values())
            else:
                param_trans = list(self.free_param_trans.values())
            ref_dict = param_trans[0].__dict__
            ref_type = type(param_trans[0])
            if all(type(trans) is ref_type and trans.__dict__ == ref_dict for trans in param_trans):
                params = param_trans[0](params)
            else:
                params = torch.cat([trans(param) for trans, param in zip(param_trans, params.unsqueeze(-1))])

        if out_format == "tensor":
            return params
        elif out_format == "dict":
            if include_fixed:
                param_names = self.param_names
            else:
                param_names = self.free_param_names
            return dict(zip(param_names, params.unsqueeze(-1)))
        else:
            raise ValueError(f"Unexpected 'out_format': {out_format}!")

    def _from_free_param_dict(self, free_param_dict):
        if not isinstance(free_param_dict, dict):
            return free_param_dict
        
        missing = set(self.free_param_names) - set(free_param_dict.keys())
        if missing:
            raise ValueError(f"Missing free parameters: {missing}!")
        
        extra = set(free_param_dict.keys()) - set(self.free_param_names)
        if extra:
            raise ValueError(f"Unexpected free parameters: {extra}!")
        
        if self.num_free_params == 0:
            device, dtype = self.get_default_dtype_device()
            return torch.tensor([], device=device, dtype=dtype)

        free_params = [free_param_dict[name] for name in self.free_param_names]
        device, dtype = free_params[0].device, free_params[0].dtype
        if not all(other.device == device and other.dtype == dtype for other in free_params):
            raise ValueError("All free parameters must share the same dtype and device!")

        return torch.cat(free_params)

    def _to_free_param_dict(self, free_params):
        if isinstance(free_params, dict):
            return free_params
        
        if len(free_params) != len(self.free_param_names):
            raise ValueError(f"Expected {len(self.free_param_names)} parameters, got {len(free_params)}!")
        
        return {name: tensor for name, tensor in zip(self.free_param_names, free_params.unsqueeze(-1))}

    def set_param_specs(self, key, *, fixed=None, default=None, trans=None):
        """
        Update the fields of one or more parameter specifications in place.

        ``key`` is resolved against :attr:`param_specs`, and each field passed
        as something other than ``None`` replaces that field of every resolved
        specification. Fields left as ``None`` are kept unchanged, so a call
        without fields changes nothing. Values are assigned without copying and
        take effect on the next call.

        Every field is distributed the same way: a single value — a ``bool``
        for ``fixed``, a ``Transform`` for ``trans``, a length-1 tensor for
        ``default`` — is broadcast to every resolved specification, while a
        value with as many entries as there are resolved specifications is
        split element-wise, one entry per specification. The multi-value form
        is a ``list`` or a ``tuple`` for ``fixed`` and ``trans``, and a tensor
        for ``default``. Any other length raises ``ValueError`` before anything
        is written, so a rejected call leaves every specification untouched.

        A ``key`` that does not end with ``"/"`` addresses one specification
        exactly. A ``key`` that ends with ``"/"`` addresses a subtree instead:
        every parameter whose key has ``key`` as a leading path, including the
        node itself. ``"A/"`` therefore addresses every parameter of the
        operand ``"A"``, nested operands below it included, and ``"/"``
        addresses every parameter of the matrix.

        Args:
            key (str): Key of the parameter specification, as :attr:`param_specs`
                exposes it, or a subtree path ending with ``"/"``. Composites
                namespace their operands' parameters, so ``"A/sigma^2"``
                addresses the parameter ``"sigma^2"`` of the operand ``"A"``,
                and ``"A/"`` addresses every parameter under it.
            fixed (bool or list or tuple of bools, optional): New value for the
                ``"fixed"`` field, given either as one bool to broadcast to
                every resolved specification or as one bool per resolved
                specification. Default: ``None``.
            default (torch.Tensor, optional): New value for the ``"default"``
                field, given as a 1D tensor of shape ``(1,)`` to broadcast to
                every resolved specification, or of shape
                ``(len(specs),)`` to give one value per resolved
                specification. Default: ``None``.
            trans (Transform or list or tuple of Transforms, optional): New
                value for the ``"trans"`` field, given either as one transform
                to broadcast to every resolved specification or as one
                transform per resolved specification. Default: ``None``.

        Raises:
            TypeError: If ``key`` is not a str; or ``fixed`` is not a bool, a
                list or a tuple of bools; or ``default`` is not a
                ``torch.Tensor``; or ``trans`` is not a ``Transform``, a list
                or a tuple of transforms.
            ValueError: If ``key`` is not a parameter of this matrix, and not a
                subtree path that resolves to at least one; or ``default`` is
                not 1D; or ``fixed``, ``default`` or ``trans`` has a length
                other than 1 and the number of resolved specifications.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            mat.set_param_specs("sigma^2_1", fixed=True, default=torch.tensor([7.5]))
            mat.free_param_names

        .. jupyter-execute::

            mat.build_params(torch.tensor([1.0, 3.0]), trans=False)

        .. jupyter-execute::

            from torch_openreml.covariance import BlockDiagonal, ScalarMatrix

            op = BlockDiagonal(subject=DiagonalMatrix(2), noise=ScalarMatrix(2))
            op.set_param_specs("subject/", fixed=True)
            op.free_param_names

        .. jupyter-execute::

            op.set_param_specs("/", fixed=True)
            op.free_param_names

        .. jupyter-execute::

            mat = DiagonalMatrix(3)
            mat.set_param_specs("/", default=torch.tensor([1.0, 2.0, 3.0]))
            mat.param_defaults

        .. jupyter-execute::

            mat.set_param_specs("/", fixed=[True, False, True])
            mat.free_param_names

        .. jupyter-execute::

            mat.build_params(trans=False)
        """
        if not isinstance(key, str):
            raise TypeError(f"'key' must be a str, got {type(key).__name__}!")

        param_specs = self.param_specs

        if key.endswith("/"):
            prefix = key[:-1]
            segments = prefix.split("/") if prefix else []
            specs = [
                spec for name, spec in param_specs.items()
                if name.split("/")[:len(segments)] == segments
            ]
        else:
            specs = [param_specs[key]] if key in param_specs else []

        if not specs:
            raise ValueError(f"Cannot resolve key '{key}'!")

        noun = "parameter" if len(specs) == 1 else "parameters"

        if default is not None:
            if not isinstance(default, torch.Tensor):
                raise TypeError(f"'default' must be a torch.Tensor, got {type(default).__name__}!")

            if default.ndim != 1:
                raise ValueError(f"'default' must be a 1D tensor, got shape {tuple(default.shape)}!")

            if default.shape[0] not in (1, len(specs)):
                raise ValueError(f"'default' has {default.shape[0]} values, but '{key}' resolves to {len(specs)} {noun}!")

        if fixed is not None and not isinstance(fixed, bool):
            if not isinstance(fixed, (list, tuple)):
                raise TypeError(f"'fixed' must be a bool or a list or a tuple of bools, got {type(fixed).__name__}!")

            if len(fixed) not in (1, len(specs)):
                raise ValueError(f"'fixed' has {len(fixed)} values, but '{key}' resolves to {len(specs)} {noun}!")

            for i, value in enumerate(fixed):
                if not isinstance(value, bool):
                    raise TypeError(f"'fixed' must contain only bools, got {type(value).__name__} at index {i}!")

        if trans is not None and not isinstance(trans, Transform):
            if not isinstance(trans, (list, tuple)):
                raise TypeError(f"'trans' must be a Transform or a list or a tuple of Transforms, got {type(trans).__name__}!")

            if len(trans) not in (1, len(specs)):
                raise ValueError(f"'trans' has {len(trans)} values, but '{key}' resolves to {len(specs)} {noun}!")

            for i, value in enumerate(trans):
                if not isinstance(value, Transform):
                    raise TypeError(f"'trans' must contain only Transforms, got {type(value).__name__} at index {i}!")

        for i, spec in enumerate(specs):
            if fixed is not None:
                spec["fixed"] = fixed if isinstance(fixed, bool) else (fixed[0] if len(fixed) == 1 else fixed[i])

            if default is not None:
                spec["default"] = default if default.shape[0] == 1 else default[i:i + 1]

            if trans is not None:
                spec["trans"] = trans if isinstance(trans, Transform) else (trans[0] if len(trans) == 1 else trans[i])

    def trans_grad(self, free_params=None):
        """
        Compute the element-wise derivative of the free parameter transforms.

        Evaluates the derivative of each free parameter's transform function at
        the current parameter values. Used in the chain rule when computing
        manual gradients of the matrix with respect to the original
        (untransformed) parameterisation.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
              dictionary of free parameters.
              If omitted, default values are used. Default: ``None``.

        Raises:
            TypeError: If ``free_params`` is not a Torch tensor.
            ValueError: If ``free_params`` is not a 1D tensor or has the wrong length,
                or if ``free_params`` is a dict with missing or unexpected keys.

        Returns:
            torch.Tensor: 1D tensor of element-wise transform derivatives,
            of the same length as ``free_params``. An empty 1D tensor is
            returned when the matrix has no free parameters.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(3)
            free_params = torch.tensor([0.0, 0.5, 1.0])
            mat.trans_grad(free_params)

        .. jupyter-execute::

            mat.trans_grad()
        """
        if free_params is None:
            free_params = self.free_param_defaults

        free_params = self._from_free_param_dict(free_params)
        device, dtype = self._check_param_tensor(free_params, length=self.num_free_params)

        if len(free_params) == 0:
            return torch.tensor([], device=device, dtype=dtype)

        free_param_trans = list(self.free_param_trans.values())
        ref_dict = free_param_trans[0].__dict__
        ref_type = type(free_param_trans[0])
        if all(type(trans) is ref_type and trans.__dict__ == ref_dict for trans in free_param_trans):
            return free_param_trans[0].grad(free_params)
        else:
            return torch.cat([trans.grad(free_param) for trans, free_param in zip(free_param_trans, free_params.unsqueeze(-1))])

    def auto_grad(self, free_params=None):
        """
        Compute the Jacobian of :meth:`build` with respect to
        free parameters using automatic differentiation.

        Uses :attr:`jacobian_method` and :attr:`jacobian_chunk_size` to compute
        the full Jacobian.

        If the matrix has no free parameters, returns ``(None, [])``.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or dict.
                If omitted, default values are used. Default: ``None``.

        Raises:
            TypeError: If ``free_params`` is not a Torch tensor.
            ValueError: If ``free_params`` is not a 1D tensor or has the wrong length,
                or if ``free_params`` is a dict with missing or unexpected keys.

        Returns:
            tuple: ``(grad, grad_names)``, where ``grad`` is a 3D tensor of
            shape ``(num_free_params, *shape)``, and
            ``grad_names`` has the same length as ``grad``.
            ``(None, [])`` is returned when the matrix has no free parameters.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(2)
            free_params = torch.tensor([0.0, 0.5])
            grad, grad_names = mat.auto_grad(free_params)
            grad, grad_names
        """
        if free_params is None:
            free_params = self.free_param_defaults

        free_params = self._from_free_param_dict(free_params)
        device, dtype = self._check_param_tensor(free_params, length=self.num_free_params)

        if len(free_params) == 0:
            return None, []

        self.reset_intermediates()

        chunk_size = self.jacobian_chunk_size

        if self.jacobian_method == "jacrev":
            jacobian = torch.func.jacrev(self.__call__, chunk_size=chunk_size)(free_params)
        elif self.jacobian_method == "jacfwd":
            jacobian = torch.func.jacfwd(self.__call__)(free_params)
        elif self.jacobian_method == "jacobian":
            jacobian = torch.autograd.functional.jacobian(self.__call__, free_params)
        else:
            raise ValueError(f"Unknown Jacobian method {self.jacobian_method!r}! Expected one of 'jacrev', 'jacfwd', 'jacobian'.")
        grad = jacobian.permute(2, 0, 1)
        grad_names = self.free_param_names

        return grad, grad_names

    def manual_grad(self, free_params=None):
        """
        Compute the Jacobian of :meth:`__call__` with respect to free
        parameters using a closed-form analytic expression.

        This method is optional. When implemented by a subclass, :meth:`grad`
        will invoke it in preference to :meth:`auto_grad` under the default
        grad mode. If not implemented, calling this method raises
        :class:`NotImplementedError` and :meth:`grad` falls back to automatic
        differentiation.

        Implementations must satisfy the following contract:

        - Validate ``free_params`` via :meth:`build_params` first, so bad
          input raises even when the matrix has no free parameters.
        - Return ``(None, [])`` when the matrix has no free parameters.
        - Return a 3D gradient tensor of shape
          ``(num_free_params, *shape)`` and a matching list
          of parameter names.
        - Apply transform derivatives from :meth:`trans_grad` via the chain
          rule so that gradients are with respect to the raw (untransformed)
          parameters.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary.
                If omitted, default values are used. Default: ``None``.

        Returns:
            tuple: ``(grad, grad_names)``, where ``grad`` is a 3D tensor of
            shape ``(num_free_params, *shape)`` and
            ``grad_names`` is a list of the corresponding parameter names.
            Returns ``(None, [])`` when the matrix has no free parameters.

        Raises:
            NotImplementedError: If the subclass does not provide an analytic
                gradient. :meth:`grad` catches this and falls back to
                :meth:`auto_grad`.
        """
        raise NotImplementedError

    @abstractmethod
    def __call__(self, free_params=None):
        """
        Construct the matrix from a flat parameter tensor.

        Must be implemented by subclasses. Implementations should convert
        ``free_params`` via :meth:`build_params` to validate,
        include fixed parameters, and apply transforms before any computation.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary. If omitted, default values are used.
                Default: ``None``.

        Returns:
            torch.Tensor: Constructed matrix of shape :attr:`shape`.
        """
        raise NotImplementedError

    def grad(self, free_params=None):
        """
        Compute the Jacobian of :meth:`__call__` with respect to trainable
        parameters.

        Dispatches to :meth:`manual_grad` or :meth:`auto_grad` according to
        :attr:`grad_mode`:

        - ``"default"``: attempts :meth:`manual_grad`, falling back to
          :meth:`auto_grad` if not implemented.
        - ``"auto"``: always uses :meth:`auto_grad`.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary. If omitted, default values are used.
                Default: ``None``.

        Returns:
            tuple: ``(grad, grad_names)`` as described in :meth:`manual_grad`
            and :meth:`auto_grad`.

        Raises:
            RuntimeError: If :attr:`grad_mode` is not a recognised value.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix

            mat = DiagonalMatrix(2)
            free_params = torch.tensor([0.0, 0.5])
            grad, grad_names = mat.grad(free_params)
            grad, grad_names
        """
        if self.grad_mode == "default":
            try:
                return self.manual_grad(free_params)
            except NotImplementedError:
                return self.auto_grad(free_params)
        elif self.grad_mode == "manual":
            return self.manual_grad(free_params)
        elif self.grad_mode == "auto":
            return self.auto_grad(free_params)
        else:
            raise RuntimeError(f"Unknown grad mode '{self.grad_mode}'")

    def manual_inverse(self, free_params=None):
        """
        Return the inverse of the matrix from a closed-form expression.

        This is an opt-in extension point: the base class has no closed form
        to fall back on, so it raises :exc:`NotImplementedError` rather than
        inverting :meth:`__call__` numerically. Subclasses that can invert
        their own structure analytically override this method. For a generic
        numerical inverse, build the matrix and invert it directly:

        .. code-block:: python

            torch.linalg.inv(mat(free_params))

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary. If omitted, default values are used.
                Default: ``None``.

        Raises:
            NotImplementedError: Always, in the base class.

        Returns:
            torch.Tensor: Inverse of the constructed matrix, of shape
            :attr:`shape`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide a closed-form inverse; "
            "use torch.linalg.inv(self(free_params)) instead."
        )

    def manual_cholesky(self, free_params=None):
        r"""
        Return the lower-triangular Cholesky factor from a closed form.

        This is an opt-in extension point, like :meth:`manual_inverse`: the
        base class has no closed form to fall back on, so it raises
        :exc:`NotImplementedError` rather than factorising :meth:`__call__`
        numerically. Subclasses whose structure admits an analytic factor
        override this method. For a generic numerical factor, build the
        matrix and factorise it directly:

        .. code-block:: python

            torch.linalg.cholesky(mat(free_params))

        The factor is the lower-triangular :math:`\symbf{L}` with a positive
        diagonal satisfying :math:`\symbf{L}\symbf{L}^\top =
        \symbf{V}`, matching the convention of
        :func:`torch.linalg.cholesky`. Unlike :meth:`manual_inverse`, a factor
        requires :math:`\symbf{V}` to be positive definite, which the
        subclasses that override this method guarantee through their
        parameter transforms.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary. If omitted, default values are used.
                Default: ``None``.

        Raises:
            NotImplementedError: Always, in the base class.

        Returns:
            torch.Tensor: Lower-triangular Cholesky factor of the constructed
            matrix, of shape :attr:`shape`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide a closed-form Cholesky "
            "factor; use torch.linalg.cholesky(self(free_params)) instead."
        )

    def cholesky(self, free_params=None):
        r"""
        Return the lower-triangular Cholesky factor of the matrix.

        This is the general entry point for callers that need a factor. It
        uses :meth:`manual_cholesky` when the subclass provides a closed form
        and otherwise falls back to the dense numerical factor
        ``torch.linalg.cholesky(self(free_params))``. Only
        :exc:`NotImplementedError` triggers the fallback; other exceptions
        from the manual path are propagated unchanged.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary. If omitted, default values are used.
                Default: ``None``.

        Returns:
            torch.Tensor: Lower-triangular Cholesky factor of the constructed
            matrix, of shape :attr:`shape`.
        """
        try:
            return self.manual_cholesky(free_params)
        except NotImplementedError:
            return torch.linalg.cholesky(self(free_params))

    def resolve_dim(self, n):
        """
        Resolve a matrix dimension from an integer or a vector of levels.

        The resolved dimension is the number of distinct elements of ``n``
        (see :func:`~torch_openreml.utils.n_distinct`) when ``n`` is a
        ``list``, a ``tuple`` or a ``pandas.Series``, and ``n`` itself
        otherwise.

        Args:
            n (int, list, tuple or pandas.Series): Matrix dimension, or a
                vector of levels whose distinct elements define it.

        Returns:
            int: The resolved matrix dimension.

        Example:

        .. jupyter-execute::

            from torch_openreml.covariance import ScalarMatrix

            mat = ScalarMatrix(3)
            mat.resolve_dim(["a", "b", "a", "c"])
        """
        if isinstance(n, (list, tuple, pd.Series)):
            return n_distinct(n)

        return n

    def _check_shape(self, shape):
        if shape is None:
            return
        
        if not isinstance(shape, (list, tuple, torch.Size)):
            raise TypeError("'shape' must be a list, a tuple or a torch.Size!")
        
        shape = tuple(shape)
        
        if not all([isinstance(p, int) and p > 0 for p in shape]):
            raise ValueError("All elements of 'shape' must be positive int!")

    def _check_param_specs(self, param_specs):
        if not isinstance(param_specs, dict):
            raise TypeError("'param_sepc' must be a dict!")

        for param_name, spec in param_specs.items():
            if not isinstance(param_name, str):
                raise TypeError(f"Parameter name must be a str, got {type(param_name).__name__}!")

            if param_name == "":
                raise ValueError("Parameter name must not be empty!")

            if "/" in param_name:
                raise ValueError(f"Invalid parameter name '{param_name}': '/' is not allowed!")

            if not isinstance(spec, dict):
                raise TypeError(f"Individual parameter specification must be a dict, got {type(spec).__name__}!")

            if sorted(list(spec.keys())) != ["default", "fixed", "trans"]:
                raise TypeError(f"Parameter specification fields must be 'fixed', 'default', and 'trans', got {sorted(list(spec.keys()))}!")

            if not isinstance(spec["fixed"], bool):
                raise TypeError(f"Parameter specification field 'fixed' must be a bool, got {type(spec["fixed"]).__name__}!")

            if not torch.is_tensor(spec["default"]):
                raise TypeError(f"Parameter specification field 'default' must be a torch.Tensor, got {type(spec["default"]).__name__}!")

            if spec["default"].ndim != 1:
                raise TypeError(f"Parameter specification field 'default' must be a 1D torch.Tensor, got {spec["default"].shape}!")

            if not isinstance(spec["trans"], Transform):
                raise TypeError(f"Parameter specification field 'trans' must be a Transform, got {type(spec["trans"]).__name__}!")

    def _check_param_tensor(self, params, length=None):
        if not torch.is_tensor(params):
            raise TypeError("Parameters must be a Torch tensor!")

        if params.dim() != 1:
            raise ValueError("Parameters must be a 1D tensor!")

        if length is not None:
            if params.shape[0] != length:
                raise ValueError(f"Parameters must have length {length}, got {params.shape[0]}!")

        return params.device, params.dtype

    def __repr__(self):
        return self._repr_indented(0)
    
    def _repr_indented(self, level):
        indent = " " * 2
        
        if self._repr_single_line:
            args = []
            for key, value in self.repr_dict.items():
                if value:
                    if key == "param_specs" and len(value) >= 3:
                            items = list(value.items())
                            first = items[0]
                            last = items[-1]
                            args.append(f"{key}={{{first[0]!r}: {first[1]!r}, ..., {last[0]!r}: {last[1]!r}}}")
                    else:
                        args.append(f"{key}={repr(value)}")
            args = ", ".join(args)
            return f"{self.__class__.__name__}({args})"
          
        inner = level + 1
        pad = indent * inner
        closing_pad = indent * level
        parts = []
        
        for key, value in self.repr_dict.items():
            key_str = f"{key}="
            value_pad = pad + " " * len(key_str)
            value_str = self._repr_value(value, inner, value_pad)
            parts.append(f"{pad}{key_str}{value_str}")
            
        args = ",\n".join(parts)
        return f"{self.__class__.__name__}(\n{args}\n{closing_pad})"
      
    def _repr_value(self, value, level, continuation_pad=""):
        indent = " " * 2
        
        if hasattr(value, "_repr_indented"):
            return value._repr_indented(level)
        elif isinstance(value, dict):
            return self._repr_dict(value, level)
        elif isinstance(value, torch.Tensor):
            return value.shape
        else:
            if not continuation_pad:
                continuation_pad = indent * level
            return repr(value).replace("\n", "\n" + continuation_pad)
      
    def _repr_dict(self, d, level):
        indent = " " * 2
        inner = level + 1
        pad = indent * inner
        closing_pad = indent * level
        parts = []
        
        for key, value in d.items():
            key_str = f"{key!r}: "
            value_pad = pad + " " * len(key_str)
            value_str = self._repr_value(value, inner, value_pad)
            parts.append(f"{pad}{key_str}{value_str}")
            
        args = ",\n".join(parts)
        return "{\n" + args + "\n" + closing_pad + "}"
        
    @property
    def shape(self):
        """tuple: Output matrix shape."""
        return self._shape
    
    @property
    def param_specs(self):
        """dict: Parameter specifications, returned as stored rather than copied.

        A specification edited in place (for example setting ``"fixed"`` to
        ``True``) therefore takes effect on the next call.
        """
        return self._param_specs
      
    @property  
    def param_names(self):
        """list of str: Parameter names."""
        return list(self.param_specs.keys())

    @property
    def free_param_names(self):
        """list of str: Free parameter names."""
        return [param_name for param_name, spec in self.param_specs.items() if not spec["fixed"]]

    @property
    def fixed_param_names(self):
        """list of str: Fixed parameter names."""
        return [param_name for param_name, spec in self.param_specs.items() if spec["fixed"]]

    @property
    def free_param_index(self):
        """tuple: Index of free parameters."""
        return [i for i, spec in enumerate(self.param_specs.values()) if not spec["fixed"]]

    @property
    def fixed_param_index(self):
        """tuple: Index of fixed parameters."""
        return [i for i, spec in enumerate(self.param_specs.values()) if spec["fixed"]]
    
    @property
    def num_params(self):
        """int: Total number of parameters."""
        return len(self.param_specs)
    
    @property
    def num_free_params(self):
        """int: Total number of free parameters."""
        return len(self.free_param_names)
    
    @property
    def num_fixed_params(self):
        """int: Total number of fixed parameters."""
        return len(self.fixed_param_names)

    @property
    def param_defaults(self):
        """Dict of torch.Tensor: Parameter defaults."""
        return {param_name: spec["default"] for param_name, spec in self.param_specs.items()}

    @property
    def free_param_defaults(self):
        """Dict of torch.Tensor: Free parameter defaults."""
        return {param_name: spec["default"] for param_name, spec in self.param_specs.items() if not spec["fixed"]}

    @property
    def fixed_param_defaults(self):
        """Dict of torch.Tensor: Fixed parameter defaults."""
        return {param_name: spec["default"] for param_name, spec in self.param_specs.items() if spec["fixed"]}

    @property
    def param_trans(self):
        """Dict of Transform: Parameter transforms."""
        return {param_name: spec["trans"] for param_name, spec in self.param_specs.items()}
    
    @property
    def free_param_trans(self):
        """Dict of Transform: Transforms for free parameters."""
        return {param_name: spec["trans"] for param_name, spec in self.param_specs.items() if not spec["fixed"]}

    @property
    def fixed_param_trans(self):
        """Dict of Transform: Transforms for fixed parameters."""
        return {param_name: spec["trans"] for param_name, spec in self.param_specs.items() if spec["fixed"]}

    @property
    def repr_dict(self):
        """dict: Key-value pairs used to build the string representation."""
        return {"shape": self._shape, "param_specs": self.param_specs}

