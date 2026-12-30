"""Observe vLLM only when this local experiment opts in. Never import it early."""

import os

if os.environ.get("KVR_XI_VLLM") == "1" and os.environ.get("KVR_VLLM_TRACE_DIR"):
    import sys
    from importlib.machinery import PathFinder, SourceFileLoader

    class _XivLoader(SourceFileLoader):
        def exec_module(self, module):
            super().exec_module(module)
            try:
                from kvr_xiv_hook import install

                install(module)
            except Exception:
                # The observer is optional. Errors loading vLLM itself still propagate.
                pass

    class _XivFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "vllm.v1.engine.output_processor":
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if spec and type(spec.loader) is SourceFileLoader:
                spec.loader = _XivLoader(fullname, spec.origin)
            return spec

    if PathFinder in sys.meta_path:
        sys.meta_path.insert(sys.meta_path.index(PathFinder), _XivFinder())
