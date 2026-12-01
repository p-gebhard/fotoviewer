"""AI restoration tools (denoise, deblur, JPEG artifact removal, low-light enhancement,
retouching, upscaling, face restoration, object removal) based on pretrained models
loaded via spandrel.

- tools: catalog of the tools and download of their weights
- inference: loading models and running them on photos
- restorer: running a tool end to end, incl. GPU memory fallbacks and the background job
"""

from fotoviewer.services.restoration.inference import LoadedModel
from fotoviewer.services.restoration.restorer import Restorer, run_restoration_job
from fotoviewer.services.restoration.tools import (
    MAX_OUTPUT_MEGAPIXELS,
    TOOLS,
    OutputTooLargeError,
    RestorationTool,
    WeightFile,
)

__all__ = [
    "MAX_OUTPUT_MEGAPIXELS",
    "TOOLS",
    "LoadedModel",
    "OutputTooLargeError",
    "RestorationTool",
    "Restorer",
    "WeightFile",
    "run_restoration_job",
]
