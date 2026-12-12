"""The library's functional names, torch's top level (`nbxtensor.zeros`, `nbxtensor.add`, `nbxtensor.matmul`, ...): each
turns its arguments into one call of the op map (`ops.dispatch`), the table the graphs run through, so a name computes
what the op of the same name computes, bit for bit. No kernel lives here.

Arguments are torch's where torch has the function (same names, same order, same defaults); an argument torch has and
the library does not serve (`out=`, `generator=`, `requires_grad=True`, ...) is refused by name, never ignored. A
`device` is a `nbxtensor.Device`, its text ("metal:0") or the runtime's ordinal, None for the current device. A tensor of
this library lives on the device: a "cpu" device, or a device of a backend other than the one in force, is refused by
name (`DeviceNotNamed`); host arrays are NumPy's. `nbxtensor` re-exports every name in `__all__`, resolved at first use,
so importing the package opens no runtime.

One module per family: `creation`, `pointwise`, `reduction`, `linear`, `shape`, `sampling`, `spectral`; torch's
`torch.nn.functional` names are `nbxtensor.nn.functional`'s.
"""
from nbxtensor.functional import creation, linear, pointwise, reduction, sampling, shape, spectral, weight_quant
from nbxtensor.functional.creation import *  # noqa: F401,F403
from nbxtensor.functional.linear import *  # noqa: F401,F403
from nbxtensor.functional.pointwise import *  # noqa: F401,F403
from nbxtensor.functional.reduction import *  # noqa: F401,F403
from nbxtensor.functional.sampling import *  # noqa: F401,F403
from nbxtensor.functional.shape import *  # noqa: F401,F403
from nbxtensor.functional.spectral import *  # noqa: F401,F403
from nbxtensor.functional.weight_quant import *  # noqa: F401,F403

__all__ = [*creation.__all__, *pointwise.__all__, *reduction.__all__, *linear.__all__, *shape.__all__,
           *sampling.__all__, *spectral.__all__, *weight_quant.__all__]
