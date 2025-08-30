"""Tasks package initializer for compatibility and convenient imports."""
from . import regular, cs, dcf  # noqa: F401
from .task import GeneralizationTask  # noqa: F401

__all__ = ["regular", "cs", "dcf", "GeneralizationTask"]