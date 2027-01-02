"""Element-wise maths by torch's names (`nbxtensor.exp`, `add`, `clamp`, `eq`, ...): each one call of the op map.

Arguments are torch's; the result is a new tensor (`out=` is refused by name, `functional._door._refuse`). A Python
number stands for a tensor where torch takes one (`add(x, 1)`)."""
from __future__ import annotations

from nbxtensor.functional._door import _op, _refuse

__all__ = ["abs", "add", "addcdiv", "addcmul", "angle", "bitwise_and", "bitwise_left_shift", "bitwise_not",
           "bitwise_or", "bitwise_right_shift", "bucketize", "ceil", "clamp", "clip", "complex", "cos", "div", "eq",
           "erf", "exp", "exp2", "fill_where", "floor", "floor_divide", "ge", "gt", "imag", "isfinite", "isin", "isinf",
           "isnan", "le", "lerp", "log", "log10", "log2", "logical_and", "logical_not", "logical_or", "logical_xor", "lt",
           "maximum", "minimum", "mul", "nan_to_num", "ne", "neg", "pow", "real", "reciprocal", "remainder", "round", "rsqrt",
           "sigmoid", "sin", "sqrt", "sub", "sub_from", "tan", "tanh", "trunc", "view_as_complex", "view_as_real"]


# --- one tensor in -------------------------------------------------------------------------------------------------

def abs(input, *, out=None):
    """|input|, element-wise (op `abs`). A complex tensor gives the modulus, in the dtype of its parts."""
    _refuse("abs", out=out)
    return _op("abs")(input)


def angle(input, *, out=None):
    """The argument of each complex entry, 0 or pi for a real one (op `angle`)."""
    _refuse("angle", out=out)
    return _op("angle")(input)


def bitwise_not(input, *, out=None):
    """~input for integer and bool tensors (op `bitwise_not`). A float or complex operand is a TypeError."""
    _refuse("bitwise_not", out=out)
    return _op("bitwise_not")(input)


def ceil(input, *, out=None):
    """The smallest integer value not below each entry (op `ceil`). Whole numbers come back as they are, a complex
    tensor is a TypeError."""
    _refuse("ceil", out=out)
    return _op("ceil")(input)


def cos(input, *, out=None):
    """cos(input), element-wise (op `cos`). An integer or bool tensor is read in float32, a complex one is a
    TypeError."""
    _refuse("cos", out=out)
    return _op("cos")(input)


def erf(input, *, out=None):
    """The error function, element-wise (op `erf`). An integer or bool tensor is read in float32, a complex one is a
    TypeError."""
    _refuse("erf", out=out)
    return _op("erf")(input)


def exp(input, *, out=None):
    """e ** input, element-wise (op `exp`). An integer or bool tensor is read in float32; a complex one is
    computed."""
    _refuse("exp", out=out)
    return _op("exp")(input)


def exp2(input, *, out=None):
    """2 ** input, element-wise (op `exp2`). An integer or bool tensor is read in float32, a complex one is a
    TypeError."""
    _refuse("exp2", out=out)
    return _op("exp2")(input)


def floor(input, *, out=None):
    """The largest integer value not above each entry (op `floor`). Whole numbers come back as they are, a complex
    tensor is a TypeError."""
    _refuse("floor", out=out)
    return _op("floor")(input)


def imag(input):
    """The imaginary parts of a complex tensor (op `imag`). Of a real tensor, zeros of its dtype on its device."""
    return _op("imag")(input)


def isfinite(input):
    """True where an entry is neither infinite nor NaN (op `isfinite`). A complex entry is finite when both its
    parts are."""
    return _op("isfinite")(input)


def isinf(input):
    """True where an entry is +inf or -inf (op `isinf`). A complex entry is infinite when either part is."""
    return _op("isinf")(input)


def isnan(input):
    """True where an entry is NaN (op `isnan`). A complex entry is NaN when either part is."""
    return _op("isnan")(input)


def log(input, *, out=None):
    """The natural logarithm, element-wise (op `log`). An integer or bool tensor is read in float32, a complex one
    is a TypeError."""
    _refuse("log", out=out)
    return _op("log")(input)


def log10(input, *, out=None):
    """The base-10 logarithm, element-wise (op `log10`). An integer or bool tensor is read in float32, a complex one
    is a TypeError."""
    _refuse("log10", out=out)
    return _op("log10")(input)


def log2(input, *, out=None):
    """The base-2 logarithm, element-wise (op `log2`). An integer or bool tensor is read in float32, a complex one
    is a TypeError."""
    _refuse("log2", out=out)
    return _op("log2")(input)


def logical_not(input, *, out=None):
    """True where an entry is zero (op `logical_not`). A complex entry is zero when both its parts are."""
    _refuse("logical_not", out=out)
    return _op("logical_not")(input)


def neg(input, *, out=None):
    """-input, element-wise (op `neg`). A complex tensor is negated part by part."""
    _refuse("neg", out=out)
    return _op("neg")(input)


def real(input):
    """The real parts of a complex tensor; a real tensor as it is (op `real`)."""
    return _op("real")(input)


def reciprocal(input, *, out=None):
    """1 / input, element-wise (op `reciprocal`). An integer or bool tensor is read in float32, a complex one is a
    TypeError."""
    _refuse("reciprocal", out=out)
    return _op("reciprocal")(input)


def round(input, *, decimals: int = 0, out=None):
    """Each entry rounded to the nearest integer, halves to even (op `round`); `decimals` other than 0 is refused.
    Whole numbers come back as they are, a complex tensor is a TypeError."""
    _refuse("round", decimals=decimals or None, out=out)
    return _op("round")(input)


def rsqrt(input, *, out=None):
    """1 / sqrt(input), element-wise (op `rsqrt`). An integer or bool tensor is read in float32, a complex one is a
    TypeError."""
    _refuse("rsqrt", out=out)
    return _op("rsqrt")(input)


def sigmoid(input, *, out=None):
    """1 / (1 + exp(-input)), element-wise (op `sigmoid`). An integer or bool tensor is read in float32, a complex
    one is a TypeError."""
    _refuse("sigmoid", out=out)
    return _op("sigmoid")(input)


def sin(input, *, out=None):
    """sin(input), element-wise (op `sin`). An integer or bool tensor is read in float32, a complex one is a
    TypeError."""
    _refuse("sin", out=out)
    return _op("sin")(input)


def sqrt(input, *, out=None):
    """The square root, element-wise (op `sqrt`). An integer or bool tensor is read in float32, a complex one is a
    TypeError."""
    _refuse("sqrt", out=out)
    return _op("sqrt")(input)


def tan(input, *, out=None):
    """tan(input), element-wise (op `tan`). An integer or bool tensor is read in float32, a complex one is a
    TypeError."""
    _refuse("tan", out=out)
    return _op("tan")(input)


def tanh(input, *, out=None):
    """The hyperbolic tangent, element-wise (op `tanh`). An integer or bool tensor is read in float32, a complex one
    is a TypeError."""
    _refuse("tanh", out=out)
    return _op("tanh")(input)


def trunc(input, *, out=None):
    """Each entry with its fractional part dropped (op `trunc`). Whole numbers come back as they are, a complex
    tensor is a TypeError."""
    _refuse("trunc", out=out)
    return _op("trunc")(input)


def view_as_complex(input):
    """A float tensor whose last dimension is 2 read as a complex tensor (op `view_as_complex`). A dtype other than
    float16, bfloat16, float32 and float64 is a TypeError; a 0-D tensor, or a last dimension other than 2, a
    RuntimeError."""
    return _op("view_as_complex")(input)


def view_as_real(input):
    """A complex tensor read as a float tensor with a last dimension of 2 (op `view_as_real`). A tensor that is not
    complex is a TypeError."""
    return _op("view_as_real")(input)


# --- two tensors in ------------------------------------------------------------------------------------------------

def add(input, other, *, alpha=1, out=None):
    """input + alpha * other (op `add`). Either may be a number or complex; the shapes broadcast."""
    _refuse("add", out=out)
    return _op("add")(input, other, alpha)


def sub(input, other, *, alpha=1, out=None):
    """input - alpha * other (op `sub`). Either may be a number or complex; the shapes broadcast."""
    _refuse("sub", out=out)
    return _op("sub")(input, other, alpha)


def mul(input, other, *, out=None):
    """input * other (op `mul`). Either may be a number or complex; the shapes broadcast."""
    _refuse("mul", out=out)
    return _op("mul")(input, other)


def div(input, other, *, rounding_mode=None, out=None):
    """input / other; `rounding_mode` None (true division), "trunc" or "floor" (op `div`). A true division takes
    complex operands (a complex divisor that is zero or infinite gives NaN); with a `rounding_mode` they are a
    TypeError."""
    _refuse("div", out=out)
    return _op("div")(input, other, rounding_mode)


def floor_divide(input, other, *, out=None):
    """input / other rounded down (op `floor_divide`). In float32 it is exact while |input / other| is below 2 **
    46, and a subnormal divisor is read as zero; a complex operand is a TypeError."""
    _refuse("floor_divide", out=out)
    return _op("floor_divide")(input, other)


def remainder(input, other, *, out=None):
    """input - floor(input / other) * other: the remainder with the divisor's sign (op `remainder`). In float32 it
    is exact while |input / other| is below 2 ** 46, and a subnormal divisor is read as zero; a complex operand is a
    TypeError."""
    _refuse("remainder", out=out)
    return _op("remainder")(input, other)


def pow(input, exponent, *, out=None):
    """input ** exponent (op `pow`). Whole numbers to a whole power are computed in integers, and to a negative
    number a RuntimeError. A number given as `exponent` is read in the tensor's dtype, float32 for a half. A complex
    operand is a TypeError."""
    _refuse("pow", out=out)
    return _op("pow")(input, exponent)


def maximum(input, other, *, out=None):
    """The larger of the two, element-wise; NaN when either is NaN (op `maximum`). -0.0 is under +0.0: maximum(-0.0,
    +0.0) is +0.0. A complex operand is a TypeError."""
    _refuse("maximum", out=out)
    return _op("maximum")(input, other)


def minimum(input, other, *, out=None):
    """The smaller of the two, element-wise; NaN when either is NaN (op `minimum`). -0.0 is under +0.0:
    minimum(-0.0, +0.0) is -0.0. A complex operand is a TypeError."""
    _refuse("minimum", out=out)
    return _op("minimum")(input, other)


def eq(input, other, *, out=None):
    """input == other, element-wise (op `eq`). Complex entries are compared by both parts."""
    _refuse("eq", out=out)
    return _op("eq")(input, other)


def ne(input, other, *, out=None):
    """input != other, element-wise (op `ne`). Complex entries are compared by both parts."""
    _refuse("ne", out=out)
    return _op("ne")(input, other)


def ge(input, other, *, out=None):
    """input >= other, element-wise (op `ge`). A complex operand is a TypeError."""
    _refuse("ge", out=out)
    return _op("ge")(input, other)


def gt(input, other, *, out=None):
    """input > other, element-wise (op `gt`). A complex operand is a TypeError."""
    _refuse("gt", out=out)
    return _op("gt")(input, other)


def le(input, other, *, out=None):
    """input <= other, element-wise (op `le`). A complex operand is a TypeError."""
    _refuse("le", out=out)
    return _op("le")(input, other)


def lt(input, other, *, out=None):
    """input < other, element-wise (op `lt`). A complex operand is a TypeError."""
    _refuse("lt", out=out)
    return _op("lt")(input, other)


def logical_and(input, other, *, out=None):
    """Both entries non-zero (op `logical_and`). A complex entry is zero when both its parts are."""
    _refuse("logical_and", out=out)
    return _op("logical_and")(input, other)


def logical_or(input, other, *, out=None):
    """Either entry non-zero (op `logical_or`). A complex entry is zero when both its parts are."""
    _refuse("logical_or", out=out)
    return _op("logical_or")(input, other)


def logical_xor(input, other, *, out=None):
    """Exactly one entry non-zero (op `logical_xor`). A complex entry is zero when both its parts are."""
    _refuse("logical_xor", out=out)
    return _op("logical_xor")(input, other)


def bitwise_and(input, other, *, out=None):
    """input & other for integer and bool tensors (op `bitwise_and`). A float or complex operand is a TypeError."""
    _refuse("bitwise_and", out=out)
    return _op("bitwise_and")(input, other)


def bitwise_or(input, other, *, out=None):
    """input | other for integer and bool tensors (op `bitwise_or`). A float or complex operand is a TypeError."""
    _refuse("bitwise_or", out=out)
    return _op("bitwise_or")(input, other)


def bitwise_left_shift(input, other, *, out=None):
    """input << other for integer tensors (op `bitwise_left_shift`). A float, complex or bool operand is a TypeError."""
    _refuse("bitwise_left_shift", out=out)
    return _op("bitwise_left_shift")(input, other)


def bitwise_right_shift(input, other, *, out=None):
    """input >> other for integer tensors, arithmetic for signed ones (op `bitwise_right_shift`). A float, complex or
    bool operand is a TypeError."""
    _refuse("bitwise_right_shift", out=out)
    return _op("bitwise_right_shift")(input, other)


def complex(real, imag, *, out=None):
    """The complex tensor real + i * imag (op `complex`). The two parts broadcast and are read in their common
    dtype."""
    _refuse("complex", out=out)
    return _op("complex")(real, imag)


# --- three tensors in, and bounds ----------------------------------------------------------------------------------

def addcdiv(input, tensor1, tensor2, *, value=1, out=None):
    """input + value * tensor1 / tensor2 (op `addcdiv`). The three broadcast and are computed in their common dtype;
    whole numbers and bools are read in float32."""
    _refuse("addcdiv", out=out)
    return _op("addcdiv")(input, tensor1, tensor2, value)


def addcmul(input, tensor1, tensor2, *, value=1, out=None):
    """input + value * tensor1 * tensor2 (op `addcmul`). The three broadcast and are computed in their common
    dtype."""
    _refuse("addcmul", out=out)
    return _op("addcmul")(input, tensor1, tensor2, value)


def lerp(input, end, weight, *, out=None):
    """input + weight * (end - input) (op `lerp`). `weight` is a number or a tensor; the operands broadcast and are
    computed in their common dtype."""
    _refuse("lerp", out=out)
    return _op("lerp")(input, end, weight)


def clamp(input, min=None, max=None, *, out=None):
    """Each entry held within [min, max]; either bound may be None, not both (op `clamp`). NaN where the entry or a
    bound is NaN; -0.0 is under +0.0. Whole numbers held to a fractional bound come back in float32; a complex
    operand is a TypeError."""
    _refuse("clamp", out=out)
    if min is None and max is None:
        raise ValueError("nbxtensor.clamp: at least one of min and max must be given (torch's rule)")
    return _op("clamp")(input, min, max)


def clip(input, min=None, max=None, *, out=None):
    """`clamp`'s other name (op `clip`). NaN where the entry or a bound is NaN; -0.0 is under +0.0. Whole numbers
    held to a fractional bound come back in float32; a complex operand is a TypeError."""
    _refuse("clip", out=out)
    if min is None and max is None:
        raise ValueError("nbxtensor.clip: at least one of min and max must be given (torch's rule)")
    return _op("clip")(input, min, max)


def nan_to_num(input, nan=0.0, posinf=None, neginf=None, *, out=None):
    """NaN replaced by `nan`, +inf by `posinf` and -inf by `neginf`; a bound left None is the largest (or lowest)
    finite value of the input's dtype; whole numbers, which hold neither, come back unchanged (op `nan_to_num`). A
    complex tensor is mapped part by part."""
    _refuse("nan_to_num", out=out)
    if input.is_complex():
        return nan_to_num(input.view_as_real(), nan, posinf, neginf).view_as_complex()
    if not input.is_floating_point():
        return input.clone()
    if posinf is None or neginf is None:
        from nbxtensor.dtype.itemsize import finfo
        info = finfo(input.nbx_dtype)
        posinf = info.max if posinf is None else posinf
        neginf = info.min if neginf is None else neginf
    return _op("nan_to_num")(input, nan, posinf, neginf)


# --- membership and bins -------------------------------------------------------------------------------------------

def isin(elements, test_elements, *, assume_unique=False, invert=False):
    """True where an entry of `elements` is in `test_elements` (False with `invert`) (op `isin`)."""
    return _op("isin")(elements, test_elements, invert=invert, assume_unique=assume_unique)


def bucketize(input, boundaries, *, out_int32=False, right=False, out=None):
    """The index of the bucket each entry falls in, `boundaries` sorted ascending (op `bucketize`).

    As ATen's `bucketize` and NumPy's `searchsorted`: entry v gets the number of boundaries below it
    (`right=False`: `boundaries[i-1] < v <= boundaries[i]`) or at or below it (`right=True`:
    `boundaries[i-1] <= v < boundaries[i]`); a NaN gets the number of boundaries (it sorts last).

    Inputs: `input` of any shape and any integer or floating dtype the library holds; `boundaries` one 1-D
    vector sorted ascending (not checked, as in ATen), of any integer or floating dtype (compared after the
    usual promotion). An empty `boundaries` gives all zeros. A complex operand is a TypeError.
    Output: a new tensor of `input`'s shape on `input`'s device, int64 (int32 with `out_int32=True`); the
    inputs are read, never written.
    Errors: `ValueError` when `boundaries` is not 1-D; `out=` is refused by name."""
    _refuse("bucketize", out=out)
    return _op("bucketize")(input, boundaries, out_int32, right)


def fill_where(input, mask, value):
    """Return a copy of `input` with `value` written where `mask` is True (op `masked_fill`)."""
    return _op("masked_fill")(input, mask, value)


def sub_from(input, other):
    """Return `other - input` element-wise (op `rsub`)."""
    return _op("rsub")(input, other)
