"""Compare paired generation traces after KV restoration."""

from .core import audit, demo, first_difference
from .hf import run_probe
from .html import render_html
from .panel import audit_panel, recorded_panel
from .panel_view import render_panel_html

__all__ = [
    "audit",
    "audit_panel",
    "demo",
    "first_difference",
    "recorded_panel",
    "render_html",
    "render_panel_html",
    "run_probe",
]
__version__ = "0.2.0"
