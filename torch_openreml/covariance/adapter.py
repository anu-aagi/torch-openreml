"""
Use a differentiable function to change how a matrix is parameterised.
"""

import torch
from torch_openreml.covariance.matrix import Matrix
from torch_openreml.covariance.transform import TransformIdentity


class Adapter(Matrix):
    r"""
    Express an existing matrix in terms of a new set of free parameters.

    The function ``param_map`` converts the adapter's free parameters into
    the free parameters of the wrapped matrix (``adaptee``). For example,
    you can make two variances depend on a single parameter.

    .. math::
        \symbf{V}(\boldsymbol{\theta}) =
        \symbf{V}_{\text{adaptee}}\!\big(f(\boldsymbol{\theta})\big)

    Here :math:`f` is ``param_map``. The wrapped matrix still applies its
    own transforms to the mapped values. The adapter uses the chain rule
    to combine the derivatives of the matrix and the mapping.
    """

    _repr_single_line = False

    def __init__(self, adaptee, param_specs, param_map):
        """
        Initialise an adapter wrapping an existing matrix.

        Args:
            adaptee (:class:`~torch_openreml.covariance.matrix.Matrix`):
                The matrix to reparameterise.
            param_specs (dict): Parameter specifications for the adapter's
                own parameters. Keys are parameter names; values are
                dictionaries with keys ``"fixed"``, ``"default"``, and
                ``"trans"``. All parameters should be free and use
                :class:`~torch_openreml.covariance.transform.TransformIdentity`.
            param_map (callable): A function ``f(params) -> adaptee_params``
                that maps the adapter's parameter tensor to the parameter
                tensor expected by ``adaptee``.  Must be differentiable
                (compatible with :attr:`~torch_openreml.covariance.matrix.Matrix.jacobian_method`).

        Raises:
            ValueError: If any parameter specification uses a non-identity
                transform.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix, Adapter
            from torch_openreml.covariance.transform import TransformIdentity

            # Wrap a 2x2 diagonal matrix so that both variances share a
            # single parameter (sum-to-one constraint).
            adaptee = DiagonalMatrix(2)

            def param_map(params):
                # DiagonalMatrix expects log standard deviations.
                p = torch.sigmoid(params[0])
                return 0.5 * torch.log(torch.stack([p, 1 - p]))

            param_specs = {
                "logit": {
                    "fixed": False,
                    "default": torch.tensor([0.0]),
                    "trans": TransformIdentity(),
                }
            }

            adapter = Adapter(adaptee, param_specs, param_map)
            adapter(torch.tensor([0.0]))
        """

        self._adaptee = adaptee
        self._param_map = param_map

        super().__init__(adaptee.shape, param_specs)

        if not all([isinstance(trans, TransformIdentity) for trans in self.param_trans.values()]):
            raise ValueError("Adapter preprocessing does not support parameter transformations other than TransformIdentity!")

    def __call__(self, free_params=None):
        """
        Build the covariance matrix from the adapter's parameters.

        ``free_params`` is checked by
        :meth:`~torch_openreml.covariance.matrix.Matrix.build_params`, called
        with ``include_fixed=False`` and ``trans=False``: only the free
        parameters are kept, and no transform is applied. Those free
        parameters are passed to ``param_map``, and its output builds the
        adaptee's matrix.

        Args:
            free_params (torch.Tensor or dict, optional): Flat 1D tensor of the
                adapter's free parameters, or a parameter dictionary. If
                omitted, default values are used. Default: ``None``.

        Returns:
            torch.Tensor: The covariance matrix built by the adaptee.

        Raises:
            TypeError: If ``free_params`` is not a Torch tensor or a dict.
            ValueError: If ``free_params`` is not a 1D tensor or has the wrong
                length, or if it is a dict with missing or unexpected keys.
        """
        params = self.build_params(free_params, include_fixed=False, trans=False)
        adaptee_free_params = self.param_map(params)
        return self.adaptee(adaptee_free_params)

    def manual_inverse(self, free_params=None):
        """
        Return the inverse of the reparameterised matrix from the adaptee's
        closed form.

        The adapter is
        :math:`\\symbf{V}(\\boldsymbol{\\theta}) = \\symbf{V}_{\\text{adaptee}}\\!\\big(f(\\boldsymbol{\\theta})\\big)`,
        so its inverse is

        .. math::

            \\symbf{V}^{-1}(\\boldsymbol{\\theta}) =
            \\symbf{V}_{\\text{adaptee}}^{-1}\\!\\big(f(\\boldsymbol{\\theta})\\big),

        obtained by forwarding the mapped parameters to the adaptee's
        :meth:`~torch_openreml.covariance.matrix.Matrix.manual_inverse`. The
        adapter's parameters reach ``param_map`` untransformed, exactly as in
        :meth:`__call__`, and the matrix is never inverted densely.

        Args:
            free_params (torch.Tensor or dict, optional): Free values as a
                vector or a dictionary keyed by parameter name. Omit to use
                the matrix defaults.

        Raises:
            NotImplementedError: If the adaptee has no closed-form inverse;
                the error is propagated from its ``manual_inverse``.

        Returns:
            torch.Tensor: The ``n x n`` inverse of the constructed matrix.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix, Adapter
            from torch_openreml.covariance.transform import TransformIdentity

            adaptee = DiagonalMatrix(2)

            def param_map(params):
                p = torch.sigmoid(params[0])
                return 0.5 * torch.log(torch.stack([p, 1 - p]))

            param_specs = {
                "logit": {
                    "fixed": False,
                    "default": torch.tensor([0.0]),
                    "trans": TransformIdentity(),
                }
            }

            adapter = Adapter(adaptee, param_specs, param_map)
            adapter.manual_inverse(torch.tensor([0.0]))
        """
        params = self.build_params(free_params, include_fixed=False, trans=False)
        adaptee_free_params = self.param_map(params)
        return self.adaptee.manual_inverse(adaptee_free_params)

    def manual_cholesky(self, free_params=None):
        """
        Return the lower-triangular Cholesky factor of the reparameterised
        matrix from the adaptee's closed form.

        The adapter is
        :math:`\\symbf{V}(\\boldsymbol{\\theta}) = \\symbf{V}_{\\text{adaptee}}\\!\\big(f(\\boldsymbol{\\theta})\\big)`,
        so its Cholesky factor is

        .. math::

            \\symbf{L}(\\boldsymbol{\\theta}) =
            \\symbf{L}_{\\text{adaptee}}\\!\\big(f(\\boldsymbol{\\theta})\\big),

        obtained by forwarding the mapped parameters to the adaptee's
        :meth:`~torch_openreml.covariance.matrix.Matrix.manual_cholesky`. The
        adapter's parameters reach ``param_map`` untransformed, exactly as in
        :meth:`__call__`, and the matrix is never factorised densely.

        Args:
            free_params (torch.Tensor or dict, optional): Free values as a
                vector or a dictionary keyed by parameter name. Omit to use
                the matrix defaults.

        Raises:
            NotImplementedError: If the adaptee has no closed-form Cholesky
                factor; the error is propagated from its ``manual_cholesky``.

        Returns:
            torch.Tensor: The ``n x n`` lower-triangular Cholesky factor of
            the constructed matrix.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance import DiagonalMatrix, Adapter
            from torch_openreml.covariance.transform import TransformIdentity

            adaptee = DiagonalMatrix(2)

            def param_map(params):
                p = torch.sigmoid(params[0])
                return 0.5 * torch.log(torch.stack([p, 1 - p]))

            param_specs = {
                "logit": {
                    "fixed": False,
                    "default": torch.tensor([0.0]),
                    "trans": TransformIdentity(),
                }
            }

            adapter = Adapter(adaptee, param_specs, param_map)
            adapter.manual_cholesky(torch.tensor([0.0]))
        """
        params = self.build_params(free_params, include_fixed=False, trans=False)
        adaptee_free_params = self.param_map(params)
        return self.adaptee.manual_cholesky(adaptee_free_params)

    def reset_intermediates(self):
        """
        Clear cached results for the adapter and the wrapped matrix.
        """
        super().reset_intermediates()
        self.adaptee.reset_intermediates()

    def enable_cache(self):
        """
        Enable caching for the adapter and the wrapped matrix.
        """
        super().enable_cache()
        self.adaptee.enable_cache()

    def disable_cache(self):
        """
        Disable caching and clear cached results for the adapter and the wrapped matrix.
        """
        super().disable_cache()
        self.adaptee.disable_cache()

    def manual_grad(self, free_params=None):
        """
        Compute the Jacobian of :meth:`__call__` via the chain rule.

        The gradient is obtained by pulling back the adaptee's gradient
        through the Jacobian of ``param_map``:

        .. math::
            \\frac{\\partial \\symbf{V}}{\\partial \\boldsymbol{\\theta}}
            = \\sum_k
            \\frac{\\partial \\symbf{V}_{\\text{adaptee}}}{\\partial \\phi_k}
            \\cdot
            \\frac{\\partial \\phi_k}{\\partial \\boldsymbol{\\theta}}

        where :math:`\\boldsymbol{\\phi} = f(\\boldsymbol{\\theta})` are the
        adaptee's parameters. ``free_params`` is checked by
        :meth:`~torch_openreml.covariance.matrix.Matrix.build_params`, called
        with ``include_fixed=False`` and ``trans=False``, and the free
        parameters are then passed to ``param_map`` untransformed.

        Args:
            free_params (torch.Tensor or dict): Flat 1D parameter tensor or
                parameter dictionary.
                If omitted, default values are used. Default: ``None``.

        Returns:
            tuple: ``(grad, grad_names)``, where ``grad`` is a 3D tensor of
            shape ``(num_free_params, *shape)`` and
            ``grad_names`` is a list of the corresponding parameter names.
            Returns ``(None, [])`` when the matrix has no free parameters,
            after ``free_params`` is validated via
            :meth:`~torch_openreml.covariance.matrix.Matrix.build_params`.
        """

        params = self.build_params(free_params, include_fixed=False, trans=False)
        if self.num_free_params == 0:
            return None, []

        adaptee_free_params = self.param_map(params)
        adaptee_grad, _ = self.adaptee.grad(adaptee_free_params)

        chunk_size = self.jacobian_chunk_size

        if self.jacobian_method == "jacrev":
            jacobian = torch.func.jacrev(self.param_map, chunk_size=chunk_size)(params)
        elif self.jacobian_method == "jacfwd":
            jacobian = torch.func.jacfwd(self.param_map)(params)
        elif self.jacobian_method == "jacobian":
            jacobian = torch.autograd.functional.jacobian(self.param_map, params)
        else:
            raise ValueError(f"Unknown Jacobian method {self.jacobian_method!r}! Expected one of 'jacrev', 'jacfwd', 'jacobian'.")

        grad = (jacobian[:, :, None, None] * adaptee_grad[:, None, :, :]).sum(dim=0)

        return grad, self.free_param_names

    @property
    def param_map(self):
        """
        callable: The mapping function ``f(params) -> adaptee_params`` that
        translates the adapter's free parameter tensor to the adaptee's
        parameter tensor. The parameters are untransformed.
        """
        return self._param_map

    @property
    def adaptee(self):
        """
        :class:`~torch_openreml.covariance.matrix.Matrix`: The wrapped matrix
        that this adapter reparameterises.
        """
        return self._adaptee

    @property
    def repr_dict(self):
        """
        dict: A dictionary representation for display, containing
        ``param_specs``, ``adaptee``, and a placeholder for ``param_map``.
        """
        return {"param_specs": self.param_specs, "adaptee": self.adaptee, "param_map": "<fn>"}