"""Compare paired generation traces after KV restoration."""

from .batch import probe_batch, recorded_batch
from .batch_view import render_batch_html
from .causal import archive_causal, probe_causal, recorded_causal
from .causal_view import render_causal_html
from .core import audit, demo, first_difference
from .hf import run_probe
from .html import render_html
from .panel import audit_panel, recorded_panel
from .panel_view import render_panel_html
from .service import inspect_service
from .service_view import render_service_html

__all__ = [
    "archive_causal",
    "audit",
    "audit_panel",
    "demo",
    "first_difference",
    "inspect_service",
    "probe_batch",
    "probe_causal",
    "recorded_batch",
    "recorded_causal",
    "recorded_panel",
    "render_batch_html",
    "render_causal_html",
    "render_html",
    "render_panel_html",
    "render_service_html",
    "run_probe",
]
__version__ = "0.3.0"
