"""Locates the compiled extension built by `make cpp-build`."""
import sys

from marketshift.config import ROOT

_path = str(ROOT / "build/release/python")
if _path not in sys.path:
    sys.path.insert(0, _path)
try:
    import marketshift_native as native
except ImportError as e:  # pragma: no cover
    raise ImportError("native module not built; run `make cpp-build`") from e

__all__ = ["native"]
