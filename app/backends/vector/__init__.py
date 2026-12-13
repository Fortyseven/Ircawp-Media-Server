"""Vectorizer backends (served by POST /images/vectorizations).

A vectorizer takes one raster image and returns an SVG. This package holds the
pieces the server and every vectorizer share; it must stay free of heavy imports
(no torch/transformers) so importing it never touches the GPU stack.
"""

# Deployment defaults, shared by the backend and the server's capability listing
# (which must not import the torch-heavy backend module).
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_NEW_TOKENS = 30000
DEFAULT_MAX_SECONDS = 600.0


class VectorizationFailed(RuntimeError):
    """The model output could not be turned into a usable SVG."""
