"""Backward-compatible entry point.

The original single-file semantic search app now lives in ``app.py`` (with emotion
classification, verified data alignment and grounded explanations). Running
``streamlit run gita_search_app.py`` still works and launches the same app.
"""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
