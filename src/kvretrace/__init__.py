"""Compare paired generation traces after KV restoration."""

from .core import audit, demo, first_difference
from .hf import run_probe
from .html import render_html

__all__ = ["audit", "demo", "first_difference", "render_html", "run_probe"]
__version__ = "0.1.1"
