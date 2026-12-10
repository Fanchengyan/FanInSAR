# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "FanInSAR"
copyright = "2024, Chengyan (Fancy) Fan"
author = "Chengyan (Fancy) Fan"
release = "v0.1"

import os
from myst_sphinx_gallery import GalleryConfig

myst_sphinx_gallery_config = GalleryConfig(
    # notebook_thumbnail_strategy="code",
    thumbnail_strategy="last",
)


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "myst_nb",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_togglebutton",
    "myst_sphinx_gallery"
]
# Ensure stub pages are generated for autosummary
autosummary_generate = True
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".myst": "myst-nb",
}
myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath", "deflist"]
myst_url_schemes = ["http", "https", "mailto"]
suppress_warnings = ["mystnb.unknown_mime_type"]
nb_execution_mode = "off"
autodoc_inherit_docstrings = True
# Class docstrings describe their attributes in an "Attributes" section. Render
# those entries as :ivar: fields; as ``.. attribute::`` directives they would
# register the same objects that the ``:members:`` option documents again.
napoleon_use_ivar = True
# templates_path = ['_templates']
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["css/custom.css", "css/gallery.css"]
# mermaid.js draws the diagrams embedded by the ``mermaid`` directive (see below).
html_js_files = [
    "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js",
    "js/mermaid_init.js",
]
html_logo = "_static/logo/logo.png"
html_favicon = "_static/logo/icon.svg"

# hide left sidebar for orphan pages
html_sidebars = {
    "install": [],
    "contributing/index": [],
}

# version-switcher details
version_json = "https://faninsar.readthedocs.io/en/dev/_static/version_switcher.json"
version_match = os.environ.get("READTHEDOCS_VERSION")
if not version_match:
    version_match = "latest"

html_theme_options = {
    "show_toc_level": 2,
    "show_nav_level": 1,
    "header_links_before_dropdown": 10,
    "use_edit_page_button": True,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/Fanchengyan/FanInSAR",
            "icon": "fa-brands fa-square-github",
            "type": "fontawesome",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/FanInSAR",
            "icon": "fa-brands fa-python",
            "type": "fontawesome",
        },
    ],
    "switcher": {
        "json_url": version_json,
        "version_match": version_match,
    },
    "navbar_start": ["navbar-logo", "version-switcher"],
}

video_enforce_extra_source = True

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    # "special-members": "__init__",
    "member-order": "groupwise",
    "show-inheritance": True,
    "inherited-members": True,
}
html_context = {
    "github_url": "https://github.com",
    "github_user": "Fanchengyan",
    "github_repo": "FanInSAR",
    "github_version": "main",
    "doc_path": "docs/source",
}


# connect docs in other projects
intersphinx_mapping = {
    "cartopy": (
        "https://cartopy.readthedocs.io/stable/",
        "https://cartopy.readthedocs.io/stable/objects.inv",
    ),
    "geopandas": (
        "https://geopandas.org/en/stable/",
        "https://geopandas.org/en/stable/objects.inv",
    ),
    "fiona": (
        "https://fiona.readthedocs.io/en/stable/",
        "https://fiona.readthedocs.io/en/stable/objects.inv",
    ),
    "matplotlib": (
        "https://matplotlib.org/stable/",
        "https://matplotlib.org/stable/objects.inv",
    ),
    "numpy": (
        "https://numpy.org/doc/stable/",
        "https://numpy.org/doc/stable/objects.inv",
    ),
    "pandas": (
        "https://pandas.pydata.org/pandas-docs/stable/",
        "https://pandas.pydata.org/pandas-docs/stable/objects.inv",
    ),
    "pyproj": (
        "https://pyproj4.github.io/pyproj/stable/",
        "https://pyproj4.github.io/pyproj/stable/objects.inv",
    ),
    "python": (
        "https://docs.python.org/3",
        "https://docs.python.org/3/objects.inv",
    ),
    "rasterio": (
        "https://rasterio.readthedocs.io/en/stable/",
        "https://rasterio.readthedocs.io/en/stable/objects.inv",
    ),
    "shapely": (
        "https://shapely.readthedocs.io/en/stable/",
        "https://shapely.readthedocs.io/en/stable/objects.inv",
    ),
    "torch": ("https://pytorch.org/docs/stable/", None),
    "torchgeo": (
        "https://torchgeo.readthedocs.io/en/latest/",
        "https://torchgeo.readthedocs.io/en/latest/objects.inv",
    ),
    # Scene and interferogram collections inherit xarray docstrings whose
    # references only resolve against the xarray docs and tutorial.
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "xarray-tutorial": ("https://tutorial.xarray.dev/", None),
}


# -- faninsar package ----------------------------------------------------------
import os
import sys

# Location of Sphinx files
sys.path.insert(0, os.path.abspath("./../.."))


# -- Mermaid diagrams ----------------------------------------------------------
# The InSAR guide draws its dependency graphs with Mermaid. The ``mermaid``
# directive embeds the diagram source unchanged; mermaid.js (listed in
# ``html_js_files``) draws it in the browser.

from html import escape

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective


class MermaidDirective(SphinxDirective):
    """Embed a Mermaid diagram that mermaid.js draws on page load."""

    has_content = True
    required_arguments = 0
    optional_arguments = 0
    final_argument_whitespace = True

    def run(self) -> list[nodes.Node]:
        """Return the container that holds the diagram source."""
        source = "\n".join(self.content.data)
        container = nodes.container(classes=["mermaid-container"])
        container += nodes.raw(
            "", f'<pre class="mermaid">\n{escape(source)}\n</pre>', format="html"
        )
        return [container]


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the directive; it keeps no state between pages."""
    app.add_directive("mermaid", MermaidDirective)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
