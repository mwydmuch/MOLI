"""Sphinx configuration for MOLI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moli import __version__

project = "MOLI"
author = "Marek Wydmuch"
copyright = "2026 Marek Wydmuch and contributors"
release = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_rtd_theme",
]
exclude_patterns = ["_build", "README.md", "Thumbs.db", ".DS_Store"]
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

# Keep backend-dependent unions out of the rendered Python signatures.
autodoc_typehints = "none"
autodoc_member_order = "bysource"

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["moli.css"]
html_logo = "_static/moli.svg"
html_favicon = "_static/moli-icon.png"
html_theme_options = {
    "logo_only": True,
    "style_nav_header_background": "#191527",
    "navigation_depth": 3,
}
