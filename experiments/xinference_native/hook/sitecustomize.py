"""Opt-in import hook for the local Xinference 5.1.0 experiment."""

import os

if os.environ.get("KVR_XI_TRACE_DIR"):
    import sys
    from importlib.machinery import PathFinder, SourceFileLoader

    class _ProbeLoader(SourceFileLoader):
        def exec_module(self, module):
            super().exec_module(module)
            if getattr(sys.modules.get("xinference"), "__version__", None) == "5.1.0":
                try:
                    from kvretr_hook import install

                    install(module)
                except Exception:
                    # Optional tracing must not prevent worker startup.
                    pass

    class _ProbeFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "xinference.model.llm.transformers.utils":
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if spec and isinstance(spec.loader, SourceFileLoader):
                spec.loader = _ProbeLoader(fullname, spec.origin)
            return spec

    sys.meta_path.insert(0, _ProbeFinder())
