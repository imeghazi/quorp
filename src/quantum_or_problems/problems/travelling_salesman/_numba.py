"""
quantum_or_problems/problems/travelling_salesman/_numba.py

The only import of numba (optional: `uv sync --extra fast`).

    AVAILABLE  True when numba is installed: the encodings' decode_batch and
               TSPProblem's tour costs use the compiled kernels (kernels/);
               without it, decode_batch returns None (rows decoded one by
               one) and the tour costs use numpy. Tests set it to False to
               check those paths.
    jit        numba.njit(nogil=True), or the plain function without numba.
"""

try:
    import numba
except ImportError:  # optional dependency
    numba = None

AVAILABLE = numba is not None


def jit(fn):
    """Compile fn with numba (nopython, GIL released) when it is installed."""
    return numba.njit(cache=False, nogil=True)(fn) if numba is not None else fn
