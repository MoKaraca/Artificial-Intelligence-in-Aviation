"""Model architectures and custom Ultralytics-compatible modules."""

from aviation_ai.models.custom_modules import (
    BiFPN_Add,
    CoordAttn,
    register_ultralytics_modules,
)

__all__ = ["BiFPN_Add", "CoordAttn", "register_ultralytics_modules"]
