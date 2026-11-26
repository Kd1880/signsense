"""Load OpenHands INCLUDE .pkl pose files safely.

The files are pickles containing only numpy arrays. A normal pickle.load can run
arbitrary code, so this unpickler only allows the numpy classes the files need.
"""
import pickle

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


def load_pose_pkl(path):
    with open(path, "rb") as f:
        return _NumpyOnly(f).load()
