"""Standalone row-major neural-network operations for Python 3.9+."""
import math

MAX_ELEMENTS = 65536
_MASK = (1 << 64) - 1


def _check(ok):
    if not ok:
        raise ValueError("invalid dimension, parameter or mask")


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError("expected real number")
    x = float(x)
    _check(math.isfinite(x))
    return x


def _finite(x):
    if not math.isfinite(x):
        raise OverflowError("arithmetic out of range")
    return x


def _shape(n, d):
    _check(type(n) is int and type(d) is int and 1 <= n <= MAX_ELEMENTS
           and 1 <= d <= MAX_ELEMENTS//n)


def _vector(v, d):
    _check(len(v) == d)
    return tuple(_num(v[j]) for j in range(d))


def _matrix(x):
    n = len(x)
    _check(n > 0)
    d = len(x[0])
    _shape(n, d)
    return tuple(_vector(x[i], d) for i in range(n))


def _same(a, b):
    _check(len(a) == len(b) and len(a[0]) == len(b[0]))


def _stream(seed):
    _check(type(seed) is int and 0 <= seed <= _MASK)

    def draw():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & _MASK
        z = seed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return ((z ^ (z >> 31)) >> 11) * (2.0**-53)
    return draw


def initialize(inputs, outputs, kind, seed):
    """Return a [inputs, outputs] Xavier or He uniform weight matrix."""
    _shape(inputs, outputs)
    _check(kind in ("xavier", "he"))
    limit = math.sqrt(6 / (inputs + outputs if kind == "xavier" else inputs))
    draw = _stream(seed)
    return tuple(tuple((2*draw()-1)*limit for _ in range(outputs)) for _ in range(inputs))


def _normalize(row, eps):
    # Shift by the first feature, then scale before squaring.
    d = len(row)
    _check(eps > 0)
    delta = [_finite(x - row[0]) for x in row]
    mean = 0.0
    for v in delta:
        mean += v/d
    centered = [_finite(v-mean) for v in delta]
    root = math.sqrt(eps)
    scale = max(root, max(map(abs, centered)))
    t = root / scale
    variance = 0.0
    for v in centered:
        variance += (v/scale)*(v/scale)
    factor = 1 / math.sqrt(variance/d + t*t)
    return tuple(v/scale*factor for v in centered), factor/scale


def layer_norm(x, gamma, beta, eps=1e-5):
    """Normalize each row over its features, then apply a learned affine map."""
    x, eps = _matrix(x), _num(eps)
    d = len(x[0])
    gamma, beta = _vector(gamma, d), _vector(beta, d)
    out = []
    for row in x:
        z, _ = _normalize(row, eps)
        out.append(tuple(_finite(z[j]*gamma[j]+beta[j]) for j in range(d)))
    return tuple(out)


def layer_norm_backward(x, gamma, dy, eps=1e-5):
    """Return dx, dgamma and dbeta, summing parameter gradients over rows."""
    x, dy, eps = _matrix(x), _matrix(dy), _num(eps)
    _same(x, dy)
    d = len(x[0])
    gamma = _vector(gamma, d)
    dx, dg, db = [], [0.0]*d, [0.0]*d
    for row, up in zip(x, dy):
        z, inv = _normalize(row, eps)
        g = [_finite(a*b) for a, b in zip(up, gamma)]
        m = mz = 0.0
        for j in range(d):
            m += g[j]/d
            mz += g[j]/d*z[j]
            dg[j] = _finite(dg[j]+up[j]*z[j])
            db[j] = _finite(db[j]+up[j])
        dx.append(tuple(_finite((g[j]-m-z[j]*mz)*inv) for j in range(d)))
    return tuple(dx), tuple(dg), tuple(db)


def dropout(x, p, seed, training=True):
    """Return the output and the scaled multiplicative mask used by backward."""
    x, p = _matrix(x), _num(p)
    _check(0 <= p < 1 and type(training) is bool)
    draw = _stream(seed)
    scale = 1/(1-p) if training else 1.0
    mask = tuple(tuple(0.0 if training and draw() < p else scale for _ in row)
                 for row in x)
    return _multiply(x, mask), mask


def _multiply(x, mask):
    return tuple(tuple(_finite(a*b) for a, b in zip(row, m)) for row, m in zip(x, mask))


def dropout_backward(dy, mask):
    dy, mask = _matrix(dy), _matrix(mask)
    _same(dy, mask)
    scale = None
    for row in mask:
        for v in row:
            if v != 0:
                _check(1 <= v <= 2**53 and scale in (None, v))
                scale = v
    return _multiply(dy, mask)


def residual(x, branch):
    """Add equally shaped matrices without broadcasting."""
    x, branch = _matrix(x), _matrix(branch)
    _same(x, branch)
    return tuple(tuple(_finite(a+b) for a, b in zip(u, v)) for u, v in zip(x, branch))


def residual_backward(dy):
    g = _matrix(dy)
    return g, g
