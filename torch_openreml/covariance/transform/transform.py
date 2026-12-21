"""
Define parameter transforms and combine them into a sequence.
"""

from abc import ABC, abstractmethod


class Transform(ABC):
    """
    Base class for element-wise parameter transforms.

    Call a transform on the free parameter to get the value used in the
    matrix. Use :meth:`inverse` to convert a value back to the input scale
    and :meth:`grad` to evaluate the derivative on that scale.
    """

    #: Domain of the transform.
    domain = "\u211D"

    #: Codomain of the transform.
    codomain = "\u211D"

    @abstractmethod
    def __call__(self, x):
        """
        Apply the forward transformation.

        Args:
            x: Input value in the transform's domain.

        Returns:
            Transformed value in the codomain.
        """
        pass

    @abstractmethod
    def inverse(self, x):
        """
        Apply the inverse transformation.

        Args:
            x: Input value in the codomain.

        Returns:
            Value mapped back to the domain.
        """
        pass

    @abstractmethod
    def grad(self, x):
        """
        Evaluate the derivative of the transform at its input.

        Args:
            x: Value on the original input scale.

        Returns:
            The derivative at ``x``, evaluated element by element.
        """
        pass

    def __repr__(self):
        """
        Return a developer-friendly representation of the transform.
        """
        return f"{self.__class__.__name__}()"

    def __str__(self):
        """
        Return a human-readable representation of the transform.
        """
        return f"{self.__class__.__name__}: {self.domain} \u21A6 {self.codomain}"


class TransformChain(Transform):
    """
    Apply a sequence of transforms as a single operation.

    For ``TransformChain([a, b])``, the forward result is ``b(a(x))``.
    The inverse applies ``b.inverse`` first and then ``a.inverse``.
    """

    def __init__(self, chain):
        """
        Initialize a transform chain.

        Args:
            chain (Transform or list/tuple of Transform): Sequence of
                transforms to compose.

        Raises:
            TypeError: If any element in chain is not a Transform instance.
        """
        if not isinstance(chain, (list, tuple)):
            chain = [chain]
        self.chain = chain

        for trans in chain:
            if not isinstance(trans, Transform):
                raise TypeError(
                    "Chain needs to be a list or a tuple of Transform objects!"
                )

    def __call__(self, x):
        """
        Apply the chained transformation forward.

        Args:
            x: Input value in the domain of the first transform.

        Returns:
            Output after applying all transforms sequentially.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance.transform import TransformExp, TransformPow, TransformChain

            t = TransformChain([TransformExp(), TransformPow(factor=2.0)])
            x = torch.tensor([1.0])
            t(x)
        """
        for trans in self.chain:
            x = trans(x)
        return x

    def inverse(self, x):
        """
        Apply the inverse of the chained transformation.

        Args:
            x: Input value in the codomain of the last transform.

        Returns:
            Value mapped back through the inverse chain to the original domain.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance.transform import TransformExp, TransformPow, TransformChain

            t = TransformChain([TransformExp(), TransformPow(factor=2.0)])
            x = torch.tensor([4.0])
            t.inverse(x)
        """
        for trans in reversed(self.chain):
            x = trans.inverse(x)
        return x

    def grad(self, x):
        """
        Compute the derivative of the full sequence using the chain rule.

        Each derivative is evaluated at the input to that transform. For
        two transforms ``a`` and ``b``, the result is ``a.grad(x) * b.grad(a(x))``.

        Args:
            x: Input value in the original domain.

        Returns:
            Combined derivative factor of all transforms in the chain.

        Example:

        .. jupyter-execute::

            import torch
            from torch_openreml.covariance.transform import TransformExp, TransformPow, TransformChain

            t = TransformChain([TransformExp(), TransformPow(factor=2.0)])
            x = torch.tensor([1.0])
            t.grad(x)
        """
        factor = None
        for trans in self.chain:
            if factor is None:
                factor = trans.grad(x)
            else:
                factor = factor * trans.grad(x)

            x = trans(x)

        return factor

    def __repr__(self):
        """
        Return a developer-friendly representation of the transform chain.
        """
        return f"{self.__class__.__name__}({self.chain!r})"

    def __str__(self):
        """
        Return a human-readable representation of the transform chain.
        """
        return f"{self.__class__.__name__}({self.chain!r})"