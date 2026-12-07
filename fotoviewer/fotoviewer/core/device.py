import torch

from fotoviewer.core.config import Settings


def torch_device(settings: Settings) -> str:
    """The device for the models: FOTOVIEWER_DEVICE if set, else the GPU if available."""
    return settings.device or ("cuda" if torch.cuda.is_available() else "cpu")
