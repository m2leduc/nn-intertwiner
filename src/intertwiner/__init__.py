"""Certificate-gated neuro-symbolic physics blackboard for Spin(10) unification, RG/SINDy discovery, and Lean 4 formalization."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("intertwiner")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ["__version__"]
