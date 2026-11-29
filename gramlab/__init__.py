

# numpy 1.x <-> 2.x pickle compatibility: arrays pickled under numpy 2 reference `numpy._core`, which numpy 1.x
# does not have. Alias the old module names so the shipped models load on either version.
def _numpy_pickle_compat():
    import sys
    try:
        import numpy
    except ImportError:
        return
    if not hasattr(numpy, "_core"):
        import numpy.core as _c
        sys.modules.setdefault("numpy._core", _c)
        for name in ("multiarray", "numeric", "umath", "_multiarray_umath", "fromnumeric", "numerictypes", "_methods", "arrayprint", "defchararray", "records", "shape_base", "function_base", "getlimits", "einsumfunc", "overrides"):
            mod = sys.modules.get("numpy.core." + name)
            if mod is None:
                try:
                    mod = __import__("numpy.core." + name, fromlist=[name])
                except Exception:
                    continue
            sys.modules.setdefault("numpy._core." + name, mod)
    elif not hasattr(numpy, "core") or "numpy.core.multiarray" not in sys.modules:
        pass        # numpy 2 keeps numpy.core as a shim already


_numpy_pickle_compat()
