"""Running restoration models: loading via spandrel, tiled inference for full-resolution
photos, the downscale + guided-filter path for models that need the whole image, and the
glue to the face restoration and inpainting pipelines.

All models run in float32: half precision produces NaNs on GTX 16xx cards and is not
faster there.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fotoviewer.services.faces import FaceDetector, restore_faces
from fotoviewer.services.inpainting import inpaint
from fotoviewer.services.restoration.tools import ProgressCallback

# Long side of the downscaled copy that "global" models (see RestorationTool.mode) run on.
GLOBAL_MAX_SIDE = 1024


@dataclass
class LoadedModel:
    """A model ready for inference: fn maps a (1, 3, h, w) tensor in [0, 1] to
    (1, 3, h*scale, w*scale). Inputs must be padded to a multiple of multiple_of and be
    at least minimum pixels on each side."""

    fn: Callable[[torch.Tensor], torch.Tensor]
    scale: int = 1
    multiple_of: int = 1
    minimum: int = 0
    release: Callable[[], None] = lambda: None


def load_spandrel_model(weights_path: Path, device: str) -> LoadedModel:
    from spandrel import ModelLoader  # imported lazily: only needed when a tool is used

    descriptor = ModelLoader().load_from_file(str(weights_path))
    descriptor.model.float()
    descriptor.to(torch.device(device)).eval()
    requirements = descriptor.size_requirements

    def release() -> None:
        descriptor.to(torch.device("cpu"))

    return LoadedModel(
        fn=descriptor,
        scale=descriptor.scale,
        multiple_of=requirements.multiple_of,
        minimum=requirements.minimum,
        release=release,
    )


# --- inference -----------------------------------------------------------------------


def forward_padded(model: LoadedModel, x: torch.Tensor) -> torch.Tensor:
    """Runs the model on x (1, 3, h, w), padding to the model's size requirements."""
    h, w = x.shape[-2:]
    m = model.multiple_of
    target_h = max(math.ceil(h / m) * m, model.minimum)
    target_w = max(math.ceil(w / m) * m, model.minimum)
    if (target_h, target_w) != (h, w):
        x = F.pad(x, (0, target_w - w, 0, target_h - h), mode="replicate")
    with torch.inference_mode():
        y = model.fn(x)
    if isinstance(y, (tuple, list)):
        y = y[0]
    return y[..., : h * model.scale, : w * model.scale].clamp(0, 1)


def run_tiled(
    model: LoadedModel,
    x: torch.Tensor,
    device: str,
    tile: int,
    overlap: int = 32,
    on_progress: ProgressCallback | None = None,
) -> torch.Tensor:
    """Processes x (1, 3, H, W, on the CPU) tile by tile; each tile is extended by
    `overlap` pixels of context on every side, which is cut off again afterwards, so there
    are no visible seams. The result is assembled on the CPU."""
    _, _, height, width = x.shape
    s = model.scale
    out = torch.empty((1, 3, height * s, width * s), dtype=torch.float32)
    rows = range(0, height, tile)
    cols = range(0, width, tile)
    total = len(rows) * len(cols)
    done = 0
    for y0 in rows:
        for x0 in cols:
            y1, x1 = min(y0 + tile, height), min(x0 + tile, width)
            py0, px0 = max(0, y0 - overlap), max(0, x0 - overlap)
            py1, px1 = min(height, y1 + overlap), min(width, x1 + overlap)
            result = forward_padded(model, x[..., py0:py1, px0:px1].to(device))
            oy, ox = (y0 - py0) * s, (x0 - px0) * s
            out[..., y0 * s : y1 * s, x0 * s : x1 * s] = result[
                ..., oy : oy + (y1 - y0) * s, ox : ox + (x1 - x0) * s
            ].cpu()
            done += 1
            if on_progress:
                on_progress("processing", done, total)
    return out


def _box(x: torch.Tensor, radius: int) -> torch.Tensor:
    return F.avg_pool2d(x, 2 * radius + 1, stride=1, padding=radius, count_include_pad=False)


def guided_transfer(
    low_in: torch.Tensor, low_out: torch.Tensor, full_in: torch.Tensor, radius: int = 2
) -> torch.Tensor:
    """Fits a local per-channel linear map low_in -> low_out (guided filter coefficients),
    upsamples it and applies it to the full-resolution input. This transfers the tonal and
    color correction of a model that only ran on a downscaled copy without losing detail."""
    eps = 1e-4
    mean_i = _box(low_in, radius)
    mean_o = _box(low_out, radius)
    cov = _box(low_in * low_out, radius) - mean_i * mean_o
    var = _box(low_in * low_in, radius) - mean_i * mean_i
    a = cov / (var + eps)
    b = mean_o - a * mean_i
    a, b = _box(a, radius), _box(b, radius)
    size = full_in.shape[-2:]
    a = F.interpolate(a, size=size, mode="bilinear", align_corners=False)
    b = F.interpolate(b, size=size, mode="bilinear", align_corners=False)
    return (a * full_in + b).clamp(0, 1)


def run_global(
    model: LoadedModel, x: torch.Tensor, device: str, max_side: int, on_progress: ProgressCallback | None
) -> torch.Tensor:
    _, _, height, width = x.shape
    if on_progress:
        on_progress("processing", 0, 1)
    factor = min(1.0, max_side / max(height, width))
    if factor < 1:
        low_in = F.interpolate(x, size=(max(1, round(height * factor)), max(1, round(width * factor))), mode="area")
    else:
        low_in = x
    low_out = forward_padded(model, low_in.to(device)).cpu()
    result = low_out if factor == 1 else guided_transfer(low_in, low_out, x)
    if on_progress:
        on_progress("processing", 1, 1)
    return result


def is_out_of_memory(error: BaseException) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


def to_uint8_image(x: torch.Tensor) -> np.ndarray:
    return x[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()


def from_uint8_image(rgb: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1)[None].float().div_(255)


def run_faces(
    model: LoadedModel,
    rgb: np.ndarray,
    device: str,
    detector: FaceDetector,
    strength: float,
    on_progress: ProgressCallback | None,
) -> np.ndarray:
    def restore(face: np.ndarray) -> np.ndarray:
        return to_uint8_image(forward_padded(model, from_uint8_image(face, device)))

    def progress(done: int, total: int) -> None:
        if on_progress:
            on_progress("processing", done, total)

    return restore_faces(rgb, detector, restore, strength, progress)


def run_inpaint(
    model: LoadedModel, rgb: np.ndarray, mask: np.ndarray, device: str, on_progress: ProgressCallback | None
) -> np.ndarray:
    def fill(crop: np.ndarray, crop_mask: np.ndarray) -> np.ndarray:
        h, w = crop_mask.shape
        m = model.multiple_of
        target_h, target_w = max(math.ceil(h / m) * m, model.minimum), max(math.ceil(w / m) * m, model.minimum)
        x = F.pad(from_uint8_image(crop, device), (0, target_w - w, 0, target_h - h), mode="replicate")
        hole = torch.from_numpy(crop_mask.astype(np.float32)).to(device)[None, None]
        hole = F.pad(hole, (0, target_w - w, 0, target_h - h))
        with torch.inference_mode():
            y = model.fn(x, hole)
        return to_uint8_image(y[..., :h, :w])

    if on_progress:
        on_progress("processing", 0, 1)
    result = inpaint(rgb, mask, fill)
    if on_progress:
        on_progress("processing", 1, 1)
    return result
