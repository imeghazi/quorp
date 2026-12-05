"""
quantum_or_problems/_optional.py

Lazy loading of this package's optional dependencies (see the `tsp`,
`influence`, ... extras in pyproject.toml). Same mechanism as
quantum_or_lib.utils.optional, with error messages pointing at the
quantum-or-problems extras.
"""

from quantum_or_lib.utils.optional import MissingDependencyError
from quantum_or_lib.utils.optional import require as _require

__all__ = ["MissingDependencyError", "require"]


def require(module, extra, *, feature=None, pip_name=None):
    """
    Import an optional module, or raise MissingDependencyError naming the
    quantum-or-problems extra that provides it.

    Args:
        module:   dotted module path, e.g. "sympy.combinatorics".
        extra:    quantum-or-problems extra providing it, or None.
        feature:  what needs it, for the message.
        pip_name: distribution to install when extra is None.

    Returns:
        The imported module.
    """
    return _require(
        module,
        extra,
        feature=feature,
        package="quantum-or-problems",
        pip_name=pip_name,
    )
