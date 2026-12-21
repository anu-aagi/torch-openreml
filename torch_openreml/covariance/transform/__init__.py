"""Convert free parameters to the values used in a matrix.

For example, :class:`TransformExpPow2` maps a log standard deviation
to a variance. Call the transform to apply it, ``inverse`` to go back
to the input scale, and ``grad`` to evaluate its derivative at the input.
Use :class:`TransformChain` to apply several transforms in order."""

from torch_openreml.covariance.transform.transform import Transform, TransformChain
from torch_openreml.covariance.transform.transform_identity import TransformIdentity
from torch_openreml.covariance.transform.transform_exp import TransformExp, TransformExp2, TransformExp10
from torch_openreml.covariance.transform.transform_sigmoid import TransformSigmoid
from torch_openreml.covariance.transform.transform_scale_shift import TransformScaleShift
from torch_openreml.covariance.transform.transform_pow import TransformPow
from torch_openreml.covariance.transform.transform_exppow2 import TransformExpPow2