from __future__ import annotations

__all__ = ["main", "try_import_torch"]


def __getattr__(name: str):
    if name in __all__:
        from .main import main, try_import_torch
        return {"main": main, "try_import_torch": try_import_torch}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
